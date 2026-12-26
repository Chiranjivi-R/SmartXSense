"""Regression tests for Issue 1 (multi-model benchmark preservation) and Issue 2 (dataset file availability)."""

from __future__ import annotations

import io
import json
import uuid
from pathlib import Path

import pandas as pd
import pytest

from backend.app import create_app
from backend.app.config import Config
from backend.app.extensions import db
from backend.app.models import Dataset
from backend.app.services.dataset_service import list_datasets
from backend.app.services.ml_service import _resolve_validation_benchmark, get_latest_forecast_service
from ml_engine.models.artifact_store import (
    BENCHMARK_CACHE_VERSION,
    benchmark_cache_path,
    compute_benchmark_key,
    compute_dataset_fingerprint,
    find_best_multi_model_benchmark,
)
from ml_engine.models.forecast_cache import save_forecast_cache


@pytest.fixture()
def isolated_app(tmp_path: Path):
    for sub in ("uploads", "processed", "features", "artifacts", "history"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)

    class TestCfg(Config):
        TESTING = True
        SECRET_KEY = "test-secret-key-for-benchmark-and-availability"
        JWT_SECRET_KEY = "test-jwt-secret-key-at-least-32-chars-long"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'test.db'}"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        PROCESSED_DATA_FOLDER = str(tmp_path / "processed")
        FEATURES_DATA_FOLDER = str(tmp_path / "features")
        ML_ARTIFACTS_ROOT = str(tmp_path / "artifacts")
        FORECAST_HISTORY_ROOT = str(tmp_path / "history")

    app = create_app(TestCfg)
    with app.app_context():
        db.create_all()
        yield app, tmp_path
        db.session.remove()
        db.engine.dispose()


def _register_and_login(client, email: str = "tester@example.com") -> tuple[str, dict[str, str]]:
    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Tester", "email": email, "password": "Password123!", "role": "analyst"},
    )
    assert reg.status_code == 201
    user_id = reg.get_json()["data"]["user_id"]
    login = client.post("/api/v1/auth/login", json={"email": email, "password": "Password123!"})
    assert login.status_code == 200
    token = login.get_json()["data"]["access_token"]
    return user_id, {"Authorization": f"Bearer {token}"}


def _write_benchmark(
    artifacts_root: Path,
    *,
    domain: str,
    features_id: str,
    dataset_fingerprint: str,
    models_and_rmse: list[tuple[str, float]],
    cached_at: str,
) -> Path:
    candidates = [m for m, _ in models_and_rmse]
    key = compute_benchmark_key(
        domain=domain,
        features_id=features_id,
        dataset_fingerprint=dataset_fingerprint,
        candidate_models=candidates,
        selection_metric="rmse",
    )
    path = benchmark_cache_path(domain=domain, key=key, artifacts_root=artifacts_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    ranking = [
        {"model": m, "rank": idx + 1, "validation_metrics": {"rmse": rmse, "mae": rmse * 0.8}}
        for idx, (m, rmse) in enumerate(sorted(models_and_rmse, key=lambda x: x[1]))
    ]
    payload = {
        "benchmark_version": BENCHMARK_CACHE_VERSION,
        "domain": domain,
        "features_id": features_id,
        "dataset_fingerprint": dataset_fingerprint,
        "selection_metric": "rmse",
        "selection_split": "validation",
        "candidate_models": sorted(candidates),
        "ranking": ranking,
        "recommended_model": ranking[0]["model"],
        "adaptive_selection": {"recommended_model": ranking[0]["model"]},
        "cached_at": cached_at,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_find_best_multi_model_benchmark_respects_fingerprint_and_ignores_single_model(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    fid = "features_demo_slice"

    # Stale old fingerprint with 5 models (must NOT be chosen when exact fp is supplied)
    _write_benchmark(
        artifacts,
        domain="retail",
        features_id=fid,
        dataset_fingerprint="oldfp0000001",
        models_and_rmse=[("xgboost", 10.5), ("random_forest", 11.2), ("hybrid", 11.6), ("lstm", 28.5), ("naive", 33.5)],
        cached_at="2026-08-20T00:00:00+00:00",
    )
    # Current fingerprint with 4 models (MUST be chosen)
    _write_benchmark(
        artifacts,
        domain="retail",
        features_id=fid,
        dataset_fingerprint="curfp0000002",
        models_and_rmse=[("hybrid", 7.504), ("xgboost", 7.63), ("random_forest", 7.83), ("lstm", 28.997)],
        cached_at="2026-09-06T00:00:00+00:00",
    )
    # Single-model benchmark for same fingerprint (must NOT override the 4-model benchmark)
    _write_benchmark(
        artifacts,
        domain="retail",
        features_id=fid,
        dataset_fingerprint="curfp0000002",
        models_and_rmse=[("xgboost", 7.63)],
        cached_at="2026-12-26T00:00:00+00:00",
    )

    resolved = _resolve_validation_benchmark(
        domain="retail",
        features_id=fid,
        dataset_fingerprint="curfp0000002",
        comp_res=None,
        artifacts_root=artifacts,
    )
    assert resolved is not None
    assert [r["model"] for r in resolved["ranking"]] == ["hybrid", "xgboost", "random_forest", "lstm"]
    assert resolved["recommended_model"] == "hybrid"

    # Unknown fingerprint must NOT synthesize a 1-model benchmark
    missing = _resolve_validation_benchmark(
        domain="retail",
        features_id=fid,
        dataset_fingerprint="nonexistent99",
        comp_res=None,
        artifacts_root=artifacts,
    )
    assert missing is None


def test_get_latest_forecast_hydrates_multi_model_benchmark_over_stale_one_model_cache(isolated_app):
    app, tmp_path = isolated_app
    artifacts = Path(app.config["ML_ARTIFACTS_ROOT"])
    features_dir = Path(app.config["FEATURES_DATA_FOLDER"]) / "retail" / "features_1c0c92ff-264e-4398-b83c-e0e082b956b4"
    features_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=10, freq="D"), "sales": range(10, 20)})
    df.to_parquet(features_dir / "train.parquet", index=False)
    df.to_parquet(features_dir / "validation.parquet", index=False)
    df.to_parquet(features_dir / "test.parquet", index=False)
    real_fp = compute_dataset_fingerprint(features_dir)

    _write_benchmark(
        artifacts,
        domain="retail",
        features_id=features_dir.name,
        dataset_fingerprint=real_fp,
        models_and_rmse=[("hybrid", 7.504), ("xgboost", 7.63), ("random_forest", 7.83), ("lstm", 28.997)],
        cached_at="2026-09-06T00:00:00+00:00",
    )

    # Save a standalone xgboost forecast with a stale 1-model fallback validation_benchmark
    save_forecast_cache(
        forecast_result={
            "model": "xgboost",
            "predictions": [{"timestamp": "2025-01-10T00:00:00+00:00", "actual": 19.0, "predicted": 18.8}],
            "validation_metrics": {"rmse": 7.63},
            "validation_benchmark": {
                "candidate_models": ["xgboost"],
                "ranking": [{"model": "xgboost", "validation_metrics": {"rmse": 7.63}, "rank": 1}],
                "recommended_model": "xgboost",
            },
        },
        domain="retail",
        dataset_id="demo_retail",
        features_id=features_dir.name,
        dataset_fingerprint=features_dir.name,
        model_name="xgboost",
        configuration={"n_estimators": 200},
        prediction_limit=100,
        target="sales",
        location="All Geographies",
        user_id=None,
        dataset_content_hash="demo_retail_hash",
        artifacts_root=artifacts,
        forecast_type="test",
    )

    latest = get_latest_forecast_service(dataset_id="demo_retail", domain="retail")
    assert latest["has_forecast"] is True
    vb = latest["forecast"]["validation_benchmark"]
    assert [r["model"] for r in vb["ranking"]] == ["hybrid", "xgboost", "random_forest", "lstm"]
    assert vb["recommended_model"] == "hybrid"


def test_unavailable_dataset_flagged_and_reupload_persists_in_managed_storage(isolated_app):
    app, tmp_path = isolated_app
    client = app.test_client()
    user_id, headers = _register_and_login(client)

    csv_bytes = (
        "date,demand_mw,temperature\n"
        + "\n".join(f"2025-01-{d:02d},{1000 + d * 10},{25 + d * 0.2:.1f}" for d in range(1, 31))
    ).encode("utf-8")
    import hashlib
    content_hash = hashlib.sha256(csv_bytes).hexdigest()

    # Insert a stale DB record pointing to a non-existent temp directory (never deleted)
    stale_id = str(uuid.uuid4())
    stale_path = str(Path(tmp_path.parent) / "deleted_temp_dir" / "uploads" / "missing.csv")
    stale_ds = Dataset(
        dataset_id=stale_id,
        user_id=user_id,
        filename="india_daily_full_with_generation.csv",
        domain="electricity",
        file_path=stale_path,
        file_size_bytes=len(csv_bytes),
        row_count=30,
        column_count=3,
        content_hash=content_hash,
        status="processed",
    )
    db.session.add(stale_ds)
    db.session.commit()

    # List API reports stale record as unavailable (not processed/active)
    resp = client.get("/api/v1/datasets?domain=electricity", headers=headers)
    assert resp.status_code == 200
    items = resp.get_json()["data"]["datasets"]
    stale_item = next(i for i in items if i["dataset_id"] == stale_id)
    assert stale_item["file_available"] is False
    assert stale_item["status"] == "unavailable"
    assert stale_item["features_ready"] is False
    assert "re-upload" in stale_item["unavailable_reason"].lower()

    # Demo dataset remains available
    demo_item = next(i for i in items if i["dataset_id"] == "demo_electricity")
    assert demo_item["file_available"] is True
    assert demo_item["status"] == "processed"

    # Detail endpoint still returns 404 for the missing stale file
    assert client.get(f"/api/v1/datasets/{stale_id}", headers=headers).status_code == 404

    # Re-uploading identical bytes creates a NEW managed upload inside UPLOAD_FOLDER
    up = client.post(
        "/api/v1/datasets/upload",
        data={"domain": "electricity", "file": (io.BytesIO(csv_bytes), "india_daily_full_with_generation.csv", "text/csv")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert up.status_code == 201
    new_id = up.get_json()["data"]["dataset_id"]
    assert new_id != stale_id

    # Stale record is preserved untouched
    assert db.session.get(Dataset, stale_id) is not None

    # New record file exists inside managed storage/uploads and detail endpoint succeeds
    new_rec = db.session.get(Dataset, new_id)
    assert Path(new_rec.file_path).is_file()
    Path(new_rec.file_path).resolve().relative_to(Path(app.config["UPLOAD_FOLDER"]).resolve())

    detail = client.get(f"/api/v1/datasets/{new_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.get_json()["data"]["file_available"] is True

    _, updated_items = list_datasets(user_id, domain="electricity", limit=100, offset=0)
    new_item = next(i for i in updated_items if i["dataset_id"] == new_id)
    assert new_item["file_available"] is True
    assert new_item["status"] == "uploaded"
