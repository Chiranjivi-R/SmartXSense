"""Automated integration tests for SmartXSense Latest Forecast Retrieval & Caching.

Covers:
1. Forecast result storage & schema integrity
2. Successful latest forecast retrieval (GET /api/v1/forecasting/datasets/<id>/latest)
3. Cache miss when no forecast exists
4. Dataset fingerprint mismatch invalidation
5. Preprocessing / features_id mismatch invalidation
6. Model configuration mismatch
7. Forecast horizon / prediction limit mismatch
8. Dataset ownership, authorization & isolation
9. Corrupted or incomplete cache file handling
10. Atomic write behaviour
"""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import sys
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app import create_app
from app.extensions import db
from app.models import Dataset, User
from flask_jwt_extended import create_access_token
from ml_engine.models.forecast_cache import (
    FORECAST_CACHE_VERSION,
    compute_forecast_cache_key,
    forecast_cache_path,
    forecast_pointer_path,
    get_latest_forecast_for_dataset,
    save_forecast_cache,
    try_load_forecast_cache,
    update_forecast_cache_explanation,
)


class TestConfig:
    TESTING = True
    SECRET_KEY = "test-secret-key-isolated-12345"
    JWT_SECRET_KEY = "test-jwt-secret-key-that-is-at-least-32-bytes"
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=1)
    JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=1)
    SQLALCHEMY_DATABASE_URI = "sqlite://"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    CORS_ORIGINS = ["http://localhost:5173"]


@pytest.fixture()
def app_and_client(tmp_path):
    class CustomConfig(TestConfig):
        ML_ARTIFACTS_ROOT = str(tmp_path / "artifacts")
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        PROCESSED_DATA_FOLDER = str(tmp_path / "processed")
        FEATURES_DATA_FOLDER = str(tmp_path / "features")

    app = create_app(CustomConfig)
    with app.app_context():
        db.create_all()

        # Seed test users
        u1 = User(
            user_id="user_alice_123",
            email="alice@test.local",
            password_hash="x",
            full_name="Alice Analyst",
            role="analyst",
        )
        u2 = User(
            user_id="user_bob_456",
            email="bob@test.local",
            password_hash="x",
            full_name="Bob Viewer",
            role="viewer",
        )
        db.session.add_all([u1, u2])

        # Seed test dataset owned by Alice
        ds_file = tmp_path / "uploads" / "sample.csv"
        ds_file.parent.mkdir(parents=True, exist_ok=True)
        ds_file.write_text("Date,Sales\n2024-01-01,100\n2024-01-02,120\n", encoding="utf-8")

        ds = Dataset(
            dataset_id="ds_alice_001",
            user_id="user_alice_123",
            filename="sample.csv",
            file_path=str(ds_file),
            domain="retail",
            row_count=2,
            file_size_bytes=38,
            content_hash="hash_alice_v1",
            status="uploaded",
        )
        db.session.add(ds)
        db.session.commit()

        client = app.test_client()
        yield app, client, tmp_path

        db.session.remove()
        db.drop_all()


def _sample_forecast_result():
    return {
        "model": "random_forest",
        "domain": "retail",
        "target": "sales",
        "canonical_target": "sales",
        "prediction_count": 2,
        "prediction_limit": 100,
        "predictions": [
            {"timestamp": "2024-01-03T00:00:00Z", "actual": 110.0, "predicted": 112.5, "residual": -2.5},
            {"timestamp": "2024-01-04T00:00:00Z", "actual": 115.0, "predicted": 114.0, "residual": 1.0},
        ],
        "metrics": {"rmse": 1.9, "mae": 1.75, "mape": 0.015},
        "test_metrics": {"rmse": 1.9, "mae": 1.75},
        "validation_metrics": {"rmse": 2.1, "mae": 1.8},
        "feature_names": ["lag_1", "lag_7", "promo"],
        "feature_importances": {"lag_1": 0.55, "lag_7": 0.35, "promo": 0.10},
        "artifact": {"used": True, "source": "loaded", "key": "retail/rf__feat1"},
        "execution": {"artifact_reused": True, "training_performed": False, "execution_time_ms": 12.5},
        "dataset_context": {
            "dataset_id": "ds_alice_001",
            "dataset_name": "sample.csv",
            "dataset_hash": "hash_alice_v1",
            "target": "sales",
            "location": "All Geographies",
            "geography_label": "All Geographies",
            "rows_used": 2,
        },
        "validation_benchmark": {
            "recommended_model": "random_forest",
            "candidate_models": ["random_forest"],
            "ranking": [{"model": "random_forest", "rank": 1}],
        },
        "llm_explanation": {
            "explanation": "Demand forecast shows consistent weekly patterns.",
            "status": "success",
        },
    }


# ─── 1. Forecast Result Storage & Atomic Write Behaviour ──────────────────────
def test_forecast_result_storage_and_atomic_write(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"
    res = _sample_forecast_result()

    envelope = save_forecast_cache(
        forecast_result=res,
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_abc123",
        model_name="random_forest",
        configuration={"n_estimators": 200, "max_depth": 10},
        prediction_limit=100,
        target="sales",
        location=None,
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    assert envelope is not None
    assert envelope["cache_schema_version"] == FORECAST_CACHE_VERSION
    assert envelope["domain"] == "retail"
    assert envelope["dataset_id"] == "ds_alice_001"
    assert envelope["model"] == "random_forest"
    assert envelope["forecast"]["execution"]["retrieved_from_storage"] is True

    # Verify physical file written atomically without dangling .tmp
    f_path = forecast_cache_path(domain="retail", key=envelope["cache_key"], artifacts_root=art_root)
    assert f_path.is_file()
    assert not (f_path.parent / f"{f_path.name}.tmp").exists()

    # Verify pointer file exists
    ptr = forecast_pointer_path(domain="retail", dataset_id="ds_alice_001", model=None, user_id="user_alice_123", artifacts_root=art_root)
    assert ptr.is_file()
    ptr_data = json.loads(ptr.read_text(encoding="utf-8"))
    assert ptr_data["cache_key"] == envelope["cache_key"]
    assert ptr_data["dataset_content_hash"] == "hash_alice_v1"


# ─── 2. Successful Latest Forecast Retrieval (HTTP 200 HIT) ───────────────────
def test_successful_latest_forecast_retrieval(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    # Pre-populate cache
    save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_abc123",
        model_name="random_forest",
        configuration={"n_estimators": 200},
        prediction_limit=100,
        target="sales",
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    with app.app_context():
        token = create_access_token(identity="user_alice_123")

    headers = {"Authorization": f"Bearer {token}"}
    resp = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest", headers=headers)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"

    data = body["data"]
    assert data["has_forecast"] is True
    assert data["retrieved_from_storage"] is True
    assert data["model"] == "random_forest"
    assert data["domain"] == "retail"
    assert data["dataset_id"] == "ds_alice_001"
    assert len(data["forecast"]["predictions"]) == 2
    assert data["forecast"]["metrics"]["rmse"] == 1.9


# ─── 3. Cache Miss (When No Forecast Exists) ──────────────────────────────────
def test_cache_miss_when_no_forecast(app_and_client):
    app, client, tmp_path = app_and_client

    with app.app_context():
        token = create_access_token(identity="user_alice_123")

    headers = {"Authorization": f"Bearer {token}"}
    resp = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest", headers=headers)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert body["data"]["has_forecast"] is False
    assert "No valid cached forecast" in body["data"]["message"]


# ─── 4. Dataset Fingerprint / Content Hash Mismatch Invalidation ───────────────
def test_dataset_fingerprint_mismatch_invalidation(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    # Save cache with old hash
    save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_old",
        model_name="random_forest",
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    # Simulate dataset re-upload / update by changing content_hash in DB
    with app.app_context():
        rec = db.session.get(Dataset, "ds_alice_001")
        rec.content_hash = "hash_alice_NEW_v2"
        db.session.commit()
        token = create_access_token(identity="user_alice_123")

    headers = {"Authorization": f"Bearer {token}"}
    resp = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest", headers=headers)
    assert resp.status_code == 200
    body = resp.get_json()
    # Content hash changed -> must be a cache miss
    assert body["data"]["has_forecast"] is False


# ─── 5. Preprocessing / Features ID Mismatch ──────────────────────────────────
def test_preprocessing_features_id_mismatch(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_prep_001",
        dataset_fingerprint="fp_prep_001",
        model_name="random_forest",
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    # Direct query with different expected features_id -> None
    loaded = try_load_forecast_cache(
        domain="retail",
        key=compute_forecast_cache_key(
            domain="retail",
            dataset_id="ds_alice_001",
            features_id="features_prep_001",
            dataset_fingerprint="fp_prep_001",
            model_name="random_forest",
            user_id="user_alice_123",
        ),
        expected_features_id="features_prep_DIFFERENT",
        artifacts_root=art_root,
    )
    assert loaded is None


# ─── 6. Model Configuration Mismatch ──────────────────────────────────────────
def test_model_configuration_mismatch(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    # Save RF with 100 trees
    save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_001",
        model_name="random_forest",
        configuration={"n_estimators": 100},
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    with app.app_context():
        token = create_access_token(identity="user_alice_123")

    headers = {"Authorization": f"Bearer {token}"}
    # Requesting specific model 'xgboost' when only 'random_forest' is cached -> miss
    resp = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest?model=xgboost", headers=headers)
    assert resp.status_code == 200
    assert resp.get_json()["data"]["has_forecast"] is False


# ─── 7. Forecast Horizon / Prediction Limit Mismatch ──────────────────────────
def test_forecast_horizon_cache_key_differentiation():
    k1 = compute_forecast_cache_key(
        domain="retail", dataset_id="ds1", features_id="f1",
        dataset_fingerprint="fp1", model_name="random_forest", prediction_limit=50
    )
    k2 = compute_forecast_cache_key(
        domain="retail", dataset_id="ds1", features_id="f1",
        dataset_fingerprint="fp1", model_name="random_forest", prediction_limit=100
    )
    assert k1 != k2, "Different prediction limits must produce different cache keys"


# ─── 8. Dataset Ownership & Authorization Isolation ───────────────────────────
def test_dataset_ownership_and_authorization(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    # Alice saves a forecast for her dataset
    save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_001",
        model_name="random_forest",
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    # Bob attempts to access Alice's dataset forecast
    with app.app_context():
        bob_token = create_access_token(identity="user_bob_456")

    headers_bob = {"Authorization": f"Bearer {bob_token}"}
    resp_bob = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest", headers=headers_bob)
    # Bob does not own ds_alice_001 -> HTTP 404 (or 403) from owned_dataset
    assert resp_bob.status_code in (403, 404)

    # Demo dataset access succeeds without user token
    demo_res = _sample_forecast_result()
    demo_res["dataset_context"]["dataset_id"] = "demo_retail"
    save_forecast_cache(
        forecast_result=demo_res,
        domain="retail",
        dataset_id="demo_retail",
        features_id="demo_features",
        dataset_fingerprint="fp_demo",
        model_name="random_forest",
        artifacts_root=art_root,
    )
    resp_demo = client.get("/api/v1/forecasting/datasets/demo_retail/latest")
    assert resp_demo.status_code == 200
    assert resp_demo.get_json()["data"]["has_forecast"] is True


# ─── 9. Corrupted or Incomplete Cache Files Handled Gracefully ────────────────
def test_corrupted_or_incomplete_cache_files(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    # Save initial valid cache
    envelope = save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_001",
        model_name="random_forest",
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    f_path = forecast_cache_path(domain="retail", key=envelope["cache_key"], artifacts_root=art_root)
    # Corrupt the cache file with malformed JSON
    f_path.write_text("{malformed_json: true,", encoding="utf-8")

    with app.app_context():
        token = create_access_token(identity="user_alice_123")

    headers = {"Authorization": f"Bearer {token}"}
    resp = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest", headers=headers)
    # Must NOT crash with 500; must gracefully treat corrupted cache as a miss
    assert resp.status_code == 200
    assert resp.get_json()["data"]["has_forecast"] is False


# ─── 10. Update Forecast Cache Explanation ────────────────────────────────────
def test_update_forecast_cache_explanation(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_001",
        model_name="random_forest",
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    shap_data = {
        "status": "success",
        "method": "shap",
        "features": [{"feature": "lag_1", "importance": 0.65}],
        "natural_language_explanation": "Detailed SHAP explanation computed on demand.",
    }

    updated = update_forecast_cache_explanation(
        domain="retail",
        dataset_id="ds_alice_001",
        explanation=shap_data,
        model="random_forest",
        user_id="user_alice_123",
        artifacts_root=art_root,
    )
    assert updated is True

    # Check via API that explanation is present
    with app.app_context():
        token = create_access_token(identity="user_alice_123")

    headers = {"Authorization": f"Bearer {token}"}
    resp = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest", headers=headers)
    data = resp.get_json()["data"]
    assert data["explanation"]["method"] == "shap"
    assert data["explanation"]["natural_language_explanation"] == "Detailed SHAP explanation computed on demand."



# ─── 11. Security SEC-01 & SEC-03: Unauthenticated Access to Private Dataset Blocked ──
def test_unauthenticated_request_to_private_dataset_rejected(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    # Alice saves a forecast for her private dataset
    save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_001",
        model_name="random_forest",
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )

    # 1. Unauthenticated request to private dataset must return 401 or 404, never 200 with forecast data
    resp_unauth = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest")
    assert resp_unauth.status_code in (401, 404), f"Expected 401 or 404, got {resp_unauth.status_code}"
    body = resp_unauth.get_json()
    assert body.get("status") == "error"
    assert "data" not in body or not body.get("data", {}).get("has_forecast")

    # 2. Alice authenticated can retrieve her own private forecast
    with app.app_context():
        alice_token = create_access_token(identity="user_alice_123")
    resp_alice = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest", headers={"Authorization": f"Bearer {alice_token}"})
    assert resp_alice.status_code == 200
    assert resp_alice.get_json()["data"]["has_forecast"] is True
    assert resp_alice.get_json()["data"]["forecast"]["model"] == "random_forest"

    # 3. Bob authenticated cannot retrieve Alice's private forecast
    with app.app_context():
        bob_token = create_access_token(identity="user_bob_456")
    resp_bob = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest", headers={"Authorization": f"Bearer {bob_token}"})
    assert resp_bob.status_code in (403, 404)

    # 4. Bob removing his Authorization header cannot access Alice's forecast
    resp_bob_no_auth = client.get("/api/v1/forecasting/datasets/ds_alice_001/latest")
    assert resp_bob_no_auth.status_code in (401, 404)

    # 5. Unauthenticated demo dataset retrieval continues to work as intended
    demo_res = _sample_forecast_result()
    demo_res["dataset_context"]["dataset_id"] = "demo_retail"
    save_forecast_cache(
        forecast_result=demo_res,
        domain="retail",
        dataset_id="demo_retail",
        features_id="demo_features",
        dataset_fingerprint="fp_demo",
        model_name="random_forest",
        artifacts_root=art_root,
    )
    resp_demo = client.get("/api/v1/forecasting/datasets/demo_retail/latest")
    assert resp_demo.status_code == 200
    assert resp_demo.get_json()["data"]["has_forecast"] is True


# ─── 12. Security SEC-02: Dataset Owner Identity Propagation in Forecast Context ──
def test_dataset_owner_identity_propagation_and_pointer_isolation(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    # Saving a private dataset without user_id must be strictly rejected
    rejected = save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_001",
        model_name="random_forest",
        user_id=None,
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )
    assert rejected is None, "Private dataset must not be saved under None/public user_id"

    # Save with Alice's verified user_id
    saved = save_forecast_cache(
        forecast_result=_sample_forecast_result(),
        domain="retail",
        dataset_id="ds_alice_001",
        features_id="features_001",
        dataset_fingerprint="fp_001",
        model_name="random_forest",
        user_id="user_alice_123",
        dataset_content_hash="hash_alice_v1",
        artifacts_root=art_root,
    )
    assert saved is not None

    # Pointer must be user-specific
    ptr_alice = forecast_pointer_path(domain="retail", dataset_id="ds_alice_001", user_id="user_alice_123", artifacts_root=art_root)
    assert ptr_alice.is_file()

    # Public pointer must NOT exist
    ptr_public = forecast_pointer_path(domain="retail", dataset_id="ds_alice_001", user_id=None, artifacts_root=art_root)
    assert not ptr_public.exists()


# ─── 13. Security SEC-03: Private Datasets Cannot Retrieve Public Cache Pointers ─
def test_private_dataset_cannot_retrieve_public_cache_pointer(app_and_client):
    app, client, tmp_path = app_and_client
    art_root = tmp_path / "artifacts"

    # Manually create a rogue public pointer for a private dataset
    ptr_public = forecast_pointer_path(domain="retail", dataset_id="ds_alice_001", user_id=None, artifacts_root=art_root)
    ptr_public.parent.mkdir(parents=True, exist_ok=True)
    ptr_public.write_text(json.dumps({
        "pointer_version": 1,
        "cache_key": "rogue_cache_key_12345",
        "domain": "retail",
        "dataset_id": "ds_alice_001",
        "user_id": None,
        "model": "random_forest",
        "cached_at": "2026-11-03T00:00:00Z",
    }), encoding="utf-8")

    # get_latest_forecast_for_dataset for private dataset must NEVER check or load public pointer
    result_alice = get_latest_forecast_for_dataset(
        domain="retail",
        dataset_id="ds_alice_001",
        user_id="user_alice_123",
        artifacts_root=art_root,
    )
    assert result_alice is None, "Private dataset lookup must never fall back to public pointer"

    result_unauth = get_latest_forecast_for_dataset(
        domain="retail",
        dataset_id="ds_alice_001",
        user_id=None,
        artifacts_root=art_root,
    )
    assert result_unauth is None, "Unauthenticated lookup on private dataset must return None"
