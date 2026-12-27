"""Phase C integration and unit tests: Dataset Validation and Schema Governance."""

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
from ml_engine.preprocessing.cleaner import clean_timestamp_and_target
from ml_engine.preprocessing.feature_discovery import (
    analyze_temporal_consistency,
    discover_features_and_resolve_schema,
)
from ml_engine.preprocessing.intelligence import (
    analyze_forecasting_suitability,
    clean_and_impute_missing_values,
    profile_dataset,
)


@pytest.fixture(autouse=True)
def _disable_live_llms():
    """Keep Phase C governance tests deterministic and offline unless explicitly mocked."""
    with patch("backend.app.services.llm_service.call_groq_api", return_value=None), patch(
        "backend.app.services.llm_service.check_ollama_model_available", return_value=False
    ):
        yield


@pytest.fixture()
def client(tmp_path):
    class TestConfig:
        TESTING = True
        SECRET_KEY = "test-secret"
        JWT_SECRET_KEY = "test-jwt-secret-key-that-is-at-least-32-bytes"
        JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=1)
        JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=1)
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'phase_c.db'}"
        SQLALCHEMY_TRACK_MODIFICATIONS = False
        CORS_ORIGINS = ["http://localhost:5173"]
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        PROCESSED_DATA_FOLDER = str(tmp_path / "processed")
        FEATURES_DATA_FOLDER = str(tmp_path / "features")
        MAX_CONTENT_LENGTH = 2 * 1024 * 1024

    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        yield app.test_client(), app
        db.session.remove()
        db.drop_all()


def _auth_header(test_client, email="phasec@example.com"):
    test_client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "SecurePassword123!", "full_name": "Phase C Tester", "role": "analyst"},
    )
    res = test_client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "SecurePassword123!"},
    )
    token = res.get_json()["data"]["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _upload(test_client, headers, csv_bytes: bytes, filename: str, domain: str):
    return test_client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        data={"file": (io.BytesIO(csv_bytes), filename, "text/csv"), "domain": domain},
        content_type="multipart/form-data",
    )


def test_missing_and_invalid_timestamps_rejected_with_clear_errors(client):
    """Datasets missing timestamps or containing unparseable date columns fail validation cleanly (HTTP 422)."""
    test_client, _ = client
    headers = _auth_header(test_client, "ts-check@example.com")

    # Case A: No timestamp column at all
    no_ts_csv = b"store_name,demand_mw\nZoneA,150.0\nZoneB,180.0\nZoneC,210.0\n"
    ds_no_ts = _upload(test_client, headers, no_ts_csv, "no_ts.csv", "electricity").get_json()["data"]["dataset_id"]
    r1 = test_client.post(f"/api/v1/datasets/{ds_no_ts}/validate", headers=headers, json={"domain": "electricity"})
    assert r1.status_code == 422
    schema_errs_1 = " ".join(r1.get_json()["errors"]["schema"]).lower()
    assert "date" in schema_errs_1 or "timestamp" in schema_errs_1

    # Case B: Column literally named 'Date' containing 100% invalid non-date values
    bad_ts_csv = (
        b"Date,demand_mw\n"
        + b"\n".join([f"not_a_date_{i},{200 + i * 5}".encode() for i in range(15)])
    )
    ds_bad_ts = _upload(test_client, headers, bad_ts_csv, "bad_ts.csv", "electricity").get_json()["data"]["dataset_id"]
    r2 = test_client.post(f"/api/v1/datasets/{ds_bad_ts}/validate", headers=headers, json={"domain": "electricity"})
    assert r2.status_code == 422
    schema_errs_2 = " ".join(r2.get_json()["errors"]["schema"]).lower()
    assert "invalid" in schema_errs_2 or "unparseable" in schema_errs_2


def test_constant_non_numeric_and_infinite_targets_rejected_safely(client):
    """Constant, non-numeric, and all-infinite targets are rejected without crashing."""
    test_client, _ = client
    headers = _auth_header(test_client, "bad-target@example.com")
    dates = pd.date_range("2026-01-01", periods=25, freq="D").astype(str)

    # Constant target
    const_df = pd.DataFrame({"Date": dates, "demand_mw": [500.0] * 25})
    ds_const = _upload(test_client, headers, const_df.to_csv(index=False).encode(), "const.csv", "electricity").get_json()["data"]["dataset_id"]
    r_const = test_client.post(f"/api/v1/datasets/{ds_const}/validate", headers=headers, json={})
    assert r_const.status_code == 422
    assert "constant" in " ".join(r_const.get_json()["errors"]["schema"]).lower()

    # Non-numeric target
    str_df = pd.DataFrame({"Date": dates, "Sales": [f"label_{i}" for i in range(25)]})
    ds_str = _upload(test_client, headers, str_df.to_csv(index=False).encode(), "str_tgt.csv", "retail").get_json()["data"]["dataset_id"]
    r_str = test_client.post(f"/api/v1/datasets/{ds_str}/validate", headers=headers, json={})
    assert r_str.status_code == 422

    # All-infinite numeric target in schema resolution
    inf_df = pd.DataFrame({"Date": dates, "demand_mw": [np.inf] * 25})
    res_inf = discover_features_and_resolve_schema(inf_df, domain="electricity")
    assert res_inf.is_valid is False


def test_multiple_candidate_targets_require_explicit_confirmation(client):
    """Ambiguous multi-target datasets prompt confirmation on preprocess until target is confirmed."""
    test_client, _ = client
    headers = _auth_header(test_client, "ambig-c@example.com")
    dates = pd.date_range("2026-01-01", periods=45, freq="D").astype(str)
    df = pd.DataFrame({
        "Txn_Date": dates,
        "Net_Revenue": [1000.0 + i * 25.0 for i in range(45)],
        "Gross_Amount": [1150.0 + i * 28.0 for i in range(45)],
        "Temp_C": [22.0 + (i % 6) for i in range(45)],
    })
    ds_id = _upload(test_client, headers, df.to_csv(index=False).encode(), "ambig_retail.csv", "retail").get_json()["data"]["dataset_id"]

    # Validation succeeds and flags ambiguity cleanly
    v_res = test_client.post(f"/api/v1/datasets/{ds_id}/validate", headers=headers, json={})
    assert v_res.status_code == 200
    v_data = v_res.get_json()["data"]
    assert v_data["is_ambiguous_target"] is True
    assert {"Net_Revenue", "Gross_Amount"} <= set(v_data["ambiguous_targets"])

    # Preprocessing without explicit target requires confirmation cleanly (400)
    p_ambig = test_client.post(f"/api/v1/datasets/{ds_id}/preprocess", headers=headers, json={"generate_lags": False})
    assert p_ambig.status_code == 400
    assert str(p_ambig.get_json()["errors"]["requires_target_selection"]).lower() == "true"

    # Explicit confirmation resolves ambiguity and preprocesses cleanly (200)
    p_ok = test_client.post(
        f"/api/v1/datasets/{ds_id}/preprocess",
        headers=headers,
        json={"generate_lags": False, "generate_forecast_features": False, "target": "Net_Revenue"},
    )
    assert p_ok.status_code == 200


def test_small_dataset_governance_and_suitability():
    """Small datasets (<10 rows) are flagged unsuitable for full modeling while remaining safe to inspect."""
    dates = pd.date_range("2026-01-01", periods=6, freq="D").astype(str)
    small_df = pd.DataFrame({"Date": dates, "demand_mw": [100.0, 120.0, 115.0, 130.0, 125.0, 140.0]})

    schema = discover_features_and_resolve_schema(small_df, domain="electricity")
    assert schema.is_valid is True
    assert any("only 6 historical observation" in w.lower() for w in schema.validation_warnings)

    suit = analyze_forecasting_suitability(small_df, domain="electricity")
    assert suit["is_suitable"] is False
    assert suit["classification"] == "UNSUITABLE"
    assert any("minimum 10" in r.lower() for r in suit["reasons"])


def test_missing_values_outliers_and_infinite_values_handled_safely():
    """Missing values, statistical outliers, and +/-inf entries are surfaced and sanitized without crashing."""
    dates = pd.date_range("2026-01-01", periods=40, freq="D").astype(str)
    vals = [200.0 + (i % 5) * 4.0 for i in range(40)]
    vals[5] = np.nan
    vals[12] = np.inf
    vals[25] = 2500.0  # genuine extreme peak / outlier

    temp = [25.0 + (i % 4) for i in range(40)]
    temp[8] = np.inf
    temp[9] = np.nan

    df = pd.DataFrame({
        "Date": dates,
        "demand_mw": vals,
        "Temp_C": temp,
    })

    schema = discover_features_and_resolve_schema(df, domain="electricity")
    assert schema.is_valid is True
    assert schema.data_quality_summary["infinite_value_counts"]["demand_mw"] == 1
    assert schema.data_quality_summary["infinite_value_counts"]["Temp_C"] == 1
    assert schema.data_quality_summary["outlier_counts"]["demand_mw"] >= 1
    assert any("infinite" in w.lower() for w in schema.validation_warnings)
    assert any("outlier" in w.lower() for w in schema.validation_warnings)

    cleaned_intel, report = clean_and_impute_missing_values(df, time_col="Date", target_col="demand_mw", domain="electricity")
    assert report["infinite_values_handled"] == 2
    assert not np.isinf(cleaned_intel["demand_mw"]).any()
    assert not np.isinf(cleaned_intel["Temp_C"]).any()
    assert not cleaned_intel["Temp_C"].isna().any()

    # Cleaner sanitizes inf targets safely without letting inf enter Parquet
    df_canon = df.rename(columns={"Date": "timestamp"})
    cleaned_core, removed = clean_timestamp_and_target(df_canon, "demand_mw")
    assert removed == 2  # NaN + inf target rows removed
    assert not np.isinf(cleaned_core["demand_mw"]).any()
    # Peak outlier 2500.0 is NOT silently discarded
    assert 2500.0 in cleaned_core["demand_mw"].tolist()


@pytest.mark.parametrize(
    ("freq", "expected_label"),
    [
        ("h", "hourly"),
        ("D", "daily"),
        ("W", "weekly"),
        ("MS", "monthly"),
    ],
)
def test_hourly_daily_weekly_monthly_and_irregular_frequency_detection(freq, expected_label):
    """Detect hourly, daily, weekly, monthly, and irregular frequencies accurately."""
    dates = pd.date_range("2025-01-01", periods=30, freq=freq).astype(str)
    df = pd.DataFrame({"Date": dates, "demand_mw": [100.0 + i for i in range(30)]})
    schema = discover_features_and_resolve_schema(df, domain="electricity")
    assert schema.temporal_frequency == expected_label

    # Irregular spacing check
    irregular_dates = [
        "2025-01-01", "2025-01-02", "2025-01-09", "2025-02-20",
        "2025-02-21", "2025-05-03", "2025-05-04", "2025-08-19",
    ]
    irr_df = pd.DataFrame({"Date": irregular_dates, "demand_mw": [100.0 + i * 5 for i in range(len(irregular_dates))]})
    info = analyze_temporal_consistency(irr_df, "Date")
    assert info["is_irregular"] is True
    assert info["frequency"] == "irregular"


def test_mixed_types_unsupported_objects_duplicate_timestamps_and_headers(client):
    """Mixed scalar types, unsupported nested dicts, exact duplicate rows, and duplicate timestamps work safely."""
    test_client, _ = client
    headers = _auth_header(test_client, "mixed-dups@example.com")

    dates = ["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-02"] + [
        f"2026-01-{i:02d}" for i in range(4, 25)
    ]
    df = pd.DataFrame({
        "Txn_Date": dates,
        "Net_Revenue": [100.0 + i * 5 for i in range(len(dates))],
        "Mixed_Score": ["10", "20", "bad_text", "30"] + [str(10 + i) for i in range(len(dates) - 4)],
        "Category": ["Retail" if i % 2 == 0 else "Online" for i in range(len(dates))],
        "Nested_Meta": [{"k": i} for i in range(len(dates))],
    })

    with patch("backend.app.services.llm_service.call_groq_api", return_value=None), patch(
        "backend.app.services.llm_service.check_ollama_model_available", return_value=False
    ):
        schema = discover_features_and_resolve_schema(df, domain="retail")

    assert schema.is_valid is True
    assert "Nested_Meta" in schema.excluded_columns
    assert schema.column_roles["Nested_Meta"] == "excluded_unsupported_type"
    assert "Mixed_Score" in schema.data_quality_summary["mixed_type_columns"]
    assert schema.data_quality_summary["duplicate_timestamp_count"] >= 1
    assert schema.data_quality_summary["is_chronological"] is False
    assert any("not in ascending chronological order" in w.lower() for w in schema.validation_warnings)

    # Verify profile_dataset does not crash on unhashable Nested_Meta
    prof = profile_dataset(df, domain="retail")
    assert prof["selected_target"] == "Net_Revenue"
    assert "Nested_Meta" in prof["ignored_columns"]

    # Verify CSV upload + validation + preprocessing with mixed scalar predictor types never crashes Parquet export
    csv_mixed = pd.DataFrame({
        "Txn_Date": dates,
        "Net_Revenue": [100.0 + i * 5 for i in range(len(dates))],
        "Promo_Tag": ["1", "0", "None_Tag", "1"] + [str(i % 2) for i in range(len(dates) - 4)],
    }).to_csv(index=False).encode()
    ds_id = _upload(test_client, headers, csv_mixed, "mixed_types.csv", "retail").get_json()["data"]["dataset_id"]
    prep = test_client.post(
        f"/api/v1/datasets/{ds_id}/preprocess",
        headers=headers,
        json={"generate_lags": False, "generate_forecast_features": False},
    )
    assert prep.status_code == 200


def test_pii_and_identifier_governance_authority_and_demo_preservation(client):
    """Python governance blocks PII/IDs even over LLM suggestions, while existing demos stay untouched."""
    test_client, _ = client
    headers = _auth_header(test_client, "pii-gov@example.com")
    dates = pd.date_range("2026-01-01", periods=35, freq="D").astype(str)

    df = pd.DataFrame({
        "Txn_Date": dates,
        "Power_Consumed": [400.0 + i * 6.0 for i in range(35)],
        "Outlet_ID": [f"OUT_{(i % 4) + 1}" for i in range(35)],
        "Customer_Email": [f"user{i}@private.com" for i in range(35)],
        "Temp_C": [21.0 + (i % 5) for i in range(35)],
    })

    # Even if an LLM tried to classify PII or Outlet_ID as predictors, Python blocks them cleanly
    with patch("backend.app.services.llm_service.call_groq_api", return_value=json.dumps({
        "mappings": [
            {"column": "Customer_Email", "role": "categorical_predictor", "confidence": 0.99},
            {"column": "Outlet_ID", "role": "numeric_predictor", "confidence": 0.99},
        ]
    })):
        schema = discover_features_and_resolve_schema(df, domain="electricity")

    assert schema.is_valid is True
    assert "Customer_Email" in schema.excluded_columns
    assert "Customer_Email" not in schema.numeric_columns + schema.categorical_columns
    assert "Outlet_ID" not in schema.numeric_columns + schema.categorical_columns
    assert "Temp_C" in schema.numeric_columns

    # Existing demos profile cleanly
    retail_prof = test_client.get("/api/v1/datasets/demo_retail/profile?domain=retail", headers=headers)
    elec_prof = test_client.get("/api/v1/datasets/demo_electricity/profile?domain=electricity", headers=headers)
    assert retail_prof.status_code == 200
    assert elec_prof.status_code == 200
    assert retail_prof.get_json()["data"]["suitable"] is True
    assert elec_prof.get_json()["data"]["suitable"] is True
