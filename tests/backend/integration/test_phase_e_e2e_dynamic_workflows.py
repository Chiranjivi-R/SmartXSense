"""Phase E End-to-End Integration Tests: Dynamic Retail & Electricity Workflows, Model Compatibility, SHAP/LIME, and LLM Fallback."""

from __future__ import annotations

from datetime import timedelta
import io
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from backend.app import create_app
from backend.app.extensions import db
from ml_engine.models.applicability import assess_model_applicability, profile_dataset_for_applicability


@pytest.fixture(autouse=True)
def _offline_llm_by_default():
    """Keep automated E2E tests fast and deterministic unless an LLM test overrides providers."""
    with patch("backend.app.services.llm_service.call_groq_api", return_value=None), patch(
        "backend.app.services.llm_service.check_ollama_model_available", return_value=False
    ):
        yield


@pytest.fixture()
def app_client(tmp_path):
    class TestConfig:
        TESTING = True
        SECRET_KEY = "phase-e-secret"
        JWT_SECRET_KEY = "phase-e-jwt-secret-at-least-32-bytes-long"
        JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=1)
        JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=1)
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'phase_e.db'}"
        SQLALCHEMY_TRACK_MODIFICATIONS = False
        CORS_ORIGINS = ["http://localhost:5173"]
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        PROCESSED_DATA_FOLDER = str(tmp_path / "processed")
        FEATURES_DATA_FOLDER = str(tmp_path / "features")
        FORECAST_HISTORY_ROOT = str(tmp_path / "history")
        ML_ARTIFACTS_ROOT = str(tmp_path / "artifacts")
        MAX_CONTENT_LENGTH = 5 * 1024 * 1024

    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        yield app.test_client(), app
        db.session.remove()
        db.drop_all()


def _auth_header(test_client, email="phasee@example.com"):
    test_client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "SecurePassword123!", "full_name": "Phase E Engineer", "role": "analyst"},
    )
    res = test_client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "SecurePassword123!"},
    )
    token = res.get_json()["data"]["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _upload_csv(test_client, headers, df: pd.DataFrame, filename: str, domain: str):
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return test_client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        data={"file": (io.BytesIO(csv_bytes), filename, "text/csv"), "domain": domain},
        content_type="multipart/form-data",
    )


def test_e2e_unfamiliar_retail_upload_validate_preprocess_compare_forecast_explain_future(app_client):
    """End-to-end Retail workflow with unfamiliar column names, StringDtype/object categories, weather, and SHAP/LIME."""
    test_client, _ = app_client
    headers = _auth_header(test_client, "e2e-retail@example.com")

    n = 75
    dates = pd.date_range("2025-01-01", periods=n, freq="D").astype(str)
    df = pd.DataFrame({
        "Temp_C": [20.0 + (i % 9) * 1.2 for i in range(n)],
        "Outlet_ID": [f"OUT_{(i % 3) + 1}" for i in range(n)],
        "Channel": ["Online" if i % 2 == 0 else "Store" for i in range(n)],
        "Is_Holiday": [1 if i % 15 == 0 else 0 for i in range(n)],
        "Net_Revenue": [500.0 + i * 6.5 + (i % 7) * 20.0 for i in range(n)],
        "Txn_Date": dates,
    })

    # 1. Upload & Profile
    up_res = _upload_csv(test_client, headers, df, "custom_retail.csv", "retail")
    assert up_res.status_code == 201
    ds_id = up_res.get_json()["data"]["dataset_id"]

    prof_res = test_client.post(f"/api/v1/datasets/{ds_id}/profile", headers=headers, json={"domain": "retail"})
    assert prof_res.status_code == 200
    prof = prof_res.get_json()["data"]
    assert prof["suitable"] is True
    assert prof["time_column"] == "Txn_Date"
    assert prof["selected_target"] == "Net_Revenue"
    assert prof["semantic_mappings"]["Temp_C"]["role"] == "weather"
    assert prof["semantic_mappings"]["Is_Holiday"]["role"] == "calendar"
    assert prof["semantic_mappings"]["Outlet_ID"]["role"] == "identifier"

    # 2. Validate & Preprocess
    val_res = test_client.post(f"/api/v1/datasets/{ds_id}/validate", headers=headers, json={"schema_type": "retail_v1", "strict_mode": True})
    assert val_res.status_code == 200
    assert val_res.get_json()["data"]["is_valid"] is True

    prep_res = test_client.post(f"/api/v1/datasets/{ds_id}/preprocess", headers=headers, json={"generate_lags": False})
    assert prep_res.status_code == 200
    prep_data = prep_res.get_json()["data"]
    assert prep_data["features_ready"] is True

    # 3. Compare Models (RF/XGBoost/Hybrid ranked cleanly; test dataset resolution via dataset_id)
    comp_res = test_client.post(
        "/api/v1/forecasting/compare",
        headers=headers,
        json={
            "domain": "retail",
            "dataset_id": ds_id,
            "models": ["random_forest", "xgboost", "hybrid"],
        },
    )
    assert comp_res.status_code == 200
    comp_data = comp_res.get_json()["data"]
    ranked_models = [r["model"] for r in comp_data["ranking"]]
    assert {"random_forest", "xgboost", "hybrid"} <= set(ranked_models)
    for row in comp_data["ranking"]:
        assert np.isfinite(row["validation_metrics"]["rmse"])

    # 4. Run Hybrid Forecast (verifying no fixed column assumptions)
    fc_res = test_client.post(
        "/api/v1/forecasting/forecast",
        headers=headers,
        json={"domain": "retail", "model": "hybrid", "dataset_id": ds_id},
    )
    assert fc_res.status_code == 200
    fc_data = fc_res.get_json()["data"]
    assert fc_data["model"] == "hybrid"
    assert len(fc_data["predictions"]) > 0
    assert all(np.isfinite(p["predicted"]) for p in fc_data["predictions"])
    run_id = fc_data["history"]["run_id"]

    # Verify report exports (PDF, CSV, JSON) contain dynamic dataset identity & predictions
    pdf_resp = test_client.get(f"/api/v1/reports/{run_id}/pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF-")

    csv_resp = test_client.get(f"/api/v1/reports/{run_id}/export/csv", headers=headers)
    assert csv_resp.status_code == 200
    assert "timestamp,predicted,actual,residual" in csv_resp.data.decode("utf-8")

    json_resp = test_client.get(f"/api/v1/reports/{run_id}/export/json", headers=headers)
    assert json_resp.status_code == 200
    export_payload = json.loads(json_resp.data.decode("utf-8"))
    assert export_payload["run_id"] == run_id
    assert export_payload["domain"] == "retail"
    assert len((export_payload.get("forecast_data") or {}).get("points") or []) > 0

    # Verify latest forecast retrieval & history preserve the multi-model benchmark
    latest_res = test_client.get(f"/api/v1/forecasting/datasets/{ds_id}/latest?domain=retail", headers=headers)
    assert latest_res.status_code == 200
    hist_res = test_client.get("/api/v1/forecasting/history?domain=retail", headers=headers)
    assert hist_res.status_code == 200
    assert len(hist_res.get_json()["data"]["runs"]) >= 1

    # 5. SHAP (global + local) & LIME Explanations on dynamically prepared features
    shap_res = test_client.post(
        "/api/v1/explainability/explain",
        headers=headers,
        json={"domain": "retail", "model": "xgboost", "dataset_id": ds_id, "explanation_type": "global"},
    )
    assert shap_res.status_code == 200
    shap_data = shap_res.get_json()["data"]
    assert shap_data.get("feature_importance") or shap_data.get("features")
    shap_feat_names = set(shap_data.get("feature_importance", {}).keys())
    assert "temp_c" in shap_feat_names or "channel" in shap_feat_names

    local_shap_res = test_client.post(
        "/api/v1/explainability/explain",
        headers=headers,
        json={"domain": "retail", "model": "xgboost", "dataset_id": ds_id, "explanation_type": "local", "method": "shap", "sample_index": 0},
    )
    assert local_shap_res.status_code == 200
    assert local_shap_res.get_json()["data"].get("shap_contributions")

    lime_res = test_client.post(
        "/api/v1/explainability/explain",
        headers=headers,
        json={"domain": "retail", "model": "xgboost", "dataset_id": ds_id, "explanation_type": "local", "method": "lime", "sample_index": 0},
    )
    assert lime_res.status_code == 200
    lime_data = lime_res.get_json()["data"]
    assert lime_data.get("method") == "lime"
    assert len(lime_data.get("feature_attributions") or []) > 0

    # 6. Future Forecast generation
    fut_res = test_client.post(
        "/api/v1/forecasting/future",
        headers=headers,
        json={"domain": "retail", "model": "hybrid", "dataset_id": ds_id, "horizon": 7},
    )
    assert fut_res.status_code == 200
    fut_data = fut_res.get_json()["data"]
    assert len(fut_data["predictions"]) == 7
    assert all(np.isfinite(p["predicted"]) for p in fut_data["predictions"])


def test_e2e_unfamiliar_electricity_hourly_workflow_and_shap_lime(app_client):
    """End-to-end hourly Electricity workflow with unfamiliar Power_Consumed, Wind_Spd, Temp_C, Recorded_Ts."""
    test_client, app = app_client
    headers = _auth_header(test_client, "e2e-elec@example.com")

    n = 160
    dates = pd.date_range("2025-02-01", periods=n, freq="h").astype(str)
    t_idx = np.arange(n, dtype=float)
    df = pd.DataFrame({
        "Temp_C": 22.0 + 4.0 * np.sin(2 * np.pi * t_idx / 24.0),
        "Wind_Spd": 5.0 + 2.0 * np.cos(2 * np.pi * t_idx / 12.0),
        "Substation_ID": [f"SUB_{(i % 2) + 1}" for i in range(n)],
        "Power_Consumed": 3000.0 + 350.0 * np.sin(2 * np.pi * t_idx / 24.0) + t_idx * 1.2,
        "Recorded_Ts": dates,
    })

    up_res = _upload_csv(test_client, headers, df, "custom_grid.csv", "electricity")
    assert up_res.status_code == 201
    ds_id = up_res.get_json()["data"]["dataset_id"]

    val_res = test_client.post(f"/api/v1/datasets/{ds_id}/validate", headers=headers, json={"schema_type": "electricity_v1", "strict_mode": True})
    assert val_res.status_code == 200
    val_data = val_res.get_json()["data"]
    assert val_data["is_valid"] is True
    assert val_data["time_column"] == "Recorded_Ts"
    assert val_data["target"] == "Power_Consumed"
    assert val_data["temporal_frequency"] == "hourly"
    assert val_data["semantic_mappings"]["Substation_ID"]["role"] == "identifier"

    prep_res = test_client.post(f"/api/v1/datasets/{ds_id}/preprocess", headers=headers, json={"generate_lags": False})
    assert prep_res.status_code == 200
    prep_data = prep_res.get_json()["data"]
    assert prep_data["features_ready"] is True

    # Resolve real feature split path inside test FEATURES_DATA_FOLDER for direct applicability audit
    from pathlib import Path
    actual_features_dir = Path(app.config["FEATURES_DATA_FOLDER"]) / "electricity" / Path(prep_data["features_dir"]).name
    app_rep = assess_model_applicability(actual_features_dir, domain="electricity")
    for m in ("arima", "random_forest", "xgboost", "hybrid"):
        assert app_rep["models"][m]["eligible"] is True

    # Compare RF, XGBoost, ARIMA, Hybrid via dataset_id
    comp_res = test_client.post(
        "/api/v1/forecasting/compare",
        headers=headers,
        json={
            "domain": "electricity",
            "dataset_id": ds_id,
            "models": ["arima", "random_forest", "xgboost", "hybrid"],
        },
    )
    assert comp_res.status_code == 200
    comp_data = comp_res.get_json()["data"]
    assert len(comp_data["ranking"]) >= 3

    # SHAP explanation on dynamically selected electricity features
    shap_res = test_client.post(
        "/api/v1/explainability/explain",
        headers=headers,
        json={"domain": "electricity", "model": "hybrid", "dataset_id": ds_id, "explanation_type": "global"},
    )
    assert shap_res.status_code == 200
    assert shap_res.get_json()["data"].get("feature_importance")

    # Future forecast (24h horizon)
    fut_res = test_client.post(
        "/api/v1/forecasting/future",
        headers=headers,
        json={"domain": "electricity", "model": "hybrid", "dataset_id": ds_id, "horizon": 24},
    )
    assert fut_res.status_code == 200
    fut_data = fut_res.get_json()["data"]
    assert len(fut_data["predictions"]) == 24
    assert all(np.isfinite(p["predicted"]) for p in fut_data["predictions"])


def test_ambiguous_target_manual_timestamp_confirmation_and_small_dataset_gating(app_client):
    """Confirm manual timestamp/target selection resolves ambiguity cleanly while small/incompatible datasets block unsuitable models."""
    test_client, _ = app_client
    headers = _auth_header(test_client, "e2e-conf@example.com")

    # 1. Ambiguous targets + multiple date columns
    dates_a = pd.date_range("2025-03-01", periods=60, freq="D").astype(str)
    dates_b = pd.date_range("2024-01-01", periods=60, freq="D").astype(str)
    amb_df = pd.DataFrame({
        "Alt_Date": dates_b,
        "Txn_Date": dates_a,
        "Net_Revenue": [1000.0 + i * 15.0 for i in range(60)],
        "Gross_Amount": [1200.0 + i * 18.0 for i in range(60)],
        "Temp_C": [21.0 + (i % 5) for i in range(60)],
    })
    ds_id = _upload_csv(test_client, headers, amb_df, "ambig_e2e.csv", "retail").get_json()["data"]["dataset_id"]

    # Unconfirmed preprocess prompts confirmation (HTTP 400)
    unconf = test_client.post(f"/api/v1/datasets/{ds_id}/preprocess", headers=headers, json={"generate_lags": False})
    assert unconf.status_code == 400
    assert str(unconf.get_json()["errors"]["requires_target_selection"]).lower() == "true"

    # Explicit confirmation of BOTH timestamp & target succeeds cleanly
    reval = test_client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        headers=headers,
        json={"schema_type": "retail_v1", "strict_mode": True, "target": "Net_Revenue", "time_column": "Txn_Date"},
    )
    assert reval.status_code == 200
    assert reval.get_json()["data"]["target"] == "Net_Revenue"
    assert reval.get_json()["data"]["time_column"] == "Txn_Date"

    prep = test_client.post(
        f"/api/v1/datasets/{ds_id}/preprocess",
        headers=headers,
        json={"generate_lags": False, "target": "Net_Revenue", "time_column": "Txn_Date"},
    )
    assert prep.status_code == 200
    assert prep.get_json()["data"]["features_ready"] is True

    # 2. Small / insufficient dataset audit in applicability engine (no forced training on small data)
    tiny_16 = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=16, freq="D"),
        "demand_mw": [100.0 + i * 3.0 for i in range(16)],
        "temp_c": [20.0 + (i % 4) for i in range(16)],
    })
    prof_16 = profile_dataset_for_applicability(tiny_16, target_column="demand_mw", domain="electricity")
    app_16 = assess_model_applicability(prof_16, domain="electricity")
    assert app_16["models"]["random_forest"]["eligible"] is True
    assert app_16["models"]["xgboost"]["eligible"] is True
    assert app_16["models"]["hybrid"]["eligible"] is True
    assert app_16["models"]["arima"]["eligible"] is False
    assert app_16["models"]["sarima"]["eligible"] is False
    assert app_16["models"]["lstm"]["eligible"] is False
    assert app_16["models"]["cnn_lstm"]["eligible"] is False
    assert app_16["models"]["arima"]["reason_code"] == "INSUFFICIENT_HISTORY"

    tiny_8 = tiny_16.head(8)
    prof_8 = profile_dataset_for_applicability(tiny_8, target_column="demand_mw", domain="electricity")
    app_8 = assess_model_applicability(prof_8, domain="electricity")
    for m in ("random_forest", "xgboost", "hybrid", "arima", "sarima", "lstm", "cnn_lstm"):
        assert app_8["models"][m]["eligible"] is False


def test_tabular_transformer_handles_pandas_string_dtype_cleanly():
    """Verify Phase E fix: pandas StringDtype columns are ordinal-encoded instead of zeroed out by numeric coercion."""
    from ml_engine.models.tabular_preprocessing import TabularFeatureTransformer

    train_df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=10, freq="D"),
        "sales": [100.0 + i for i in range(10)],
        "channel_str": pd.Series(["Online", "Store"] * 5, dtype="string"),
        "temp_c": [21.0 + i * 0.5 for i in range(10)],
    })
    transformer = TabularFeatureTransformer(target_column="sales")
    transformer.fit(train_df)
    assert "channel_str" in transformer.categorical_columns
    X = transformer.transform(train_df)
    col_idx = transformer.feature_names.index("channel_str")
    # Distinct string categories must encode to distinct values (0.0 vs 1.0), not all 0.0
    assert len(set(X[:, col_idx].tolist())) == 2
