"""Comprehensive end-to-end integration tests for Electricity dataset upload,
adaptive schema discovery, preprocessing, forecasting, XAI, and reporting."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from backend.app import create_app
from backend.app.config import Config
from backend.app.extensions import db


@pytest.fixture()
def isolated_client(tmp_path: Path):
    """Create an isolated Flask test client with temp DB, storage, and artifact roots."""
    for sub in ("uploads", "processed", "features", "artifacts", "history"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)

    class _TestCfg(Config):
        TESTING = True
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'test_elec.db'}"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        PROCESSED_DATA_FOLDER = str(tmp_path / "processed")
        FEATURES_DATA_FOLDER = str(tmp_path / "features")
        ML_ARTIFACTS_ROOT = str(tmp_path / "artifacts")
        FORECAST_HISTORY_ROOT = str(tmp_path / "history")

    app = create_app(_TestCfg)
    with app.app_context():
        db.create_all()
        client = app.test_client()
        client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Elec Analyst",
                "email": "elec_test@example.com",
                "password": "Password123!",
                "role": "analyst",
            },
        )
        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": "elec_test@example.com", "password": "Password123!"},
        ).get_json()
        token = login_res["data"]["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        yield client, headers, app
        db.session.remove()
        db.engine.dispose()


def _upload_df_csv(client, headers, df: pd.DataFrame, filename: str, domain: str = "electricity"):
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    return client.post(
        "/api/v1/datasets/upload",
        data={"domain": domain, "file": (buf, filename, "text/csv")},
        headers=headers,
        content_type="multipart/form-data",
    )


def _assert_full_pipeline(client, headers, ds_id: str, *, expected_target: str, expected_freq: str, expected_unit: str):
    """Run validate -> preprocess -> profile -> geo -> compare -> forecast -> future -> XAI -> reports."""
    val_resp = client.post(f"/api/v1/datasets/{ds_id}/validate", json={}, headers=headers)
    assert val_resp.status_code == 200
    val_data = val_resp.get_json()["data"]
    assert val_data["is_valid"] is True
    assert val_data["target"] == expected_target

    prep_resp = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={}, headers=headers)
    assert prep_resp.status_code == 200
    prep_data = prep_resp.get_json()["data"]
    assert prep_data["features_ready"] is True
    assert prep_data["detected_frequency"] == expected_freq
    assert prep_data["preprocessing_summary"]["detected_target"] == expected_target

    cmp_resp = client.post(
        "/api/v1/forecasting/compare",
        json={"domain": "electricity", "dataset_id": ds_id},
        headers=headers,
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.get_json()["data"]
    assert len(cmp_data["ranking"]) >= 1
    rec_model = cmp_data["recommended_model"]

    fc_resp = client.post(
        "/api/v1/forecasting/forecast",
        json={"domain": "electricity", "dataset_id": ds_id, "model": rec_model},
        headers=headers,
    )
    assert fc_resp.status_code == 200
    fc_data = fc_resp.get_json()["data"]
    assert fc_data["target"] == expected_target
    assert fc_data["unit"] == expected_unit
    assert len(fc_data["predictions"]) > 0
    assert all(np.isfinite(p["predicted"]) for p in fc_data["predictions"])

    fut_resp = client.post(
        "/api/v1/forecasting/future",
        json={"domain": "electricity", "dataset_id": ds_id, "model": "xgboost", "horizon": 5},
        headers=headers,
    )
    assert fut_resp.status_code == 200
    fut_data = fut_resp.get_json()["data"]
    assert fut_data["frequency"] == expected_freq
    assert len(fut_data["predictions"]) == 5
    assert all(np.isfinite(p["predicted"]) for p in fut_data["predictions"])
    t0 = pd.Timestamp(fut_data["predictions"][0]["timestamp"])
    t1 = pd.Timestamp(fut_data["predictions"][1]["timestamp"])
    expected_delta = pd.Timedelta(hours=1) if expected_freq == "h" else pd.Timedelta(days=1)
    assert abs((t1 - t0) - expected_delta) < pd.Timedelta(seconds=5)

    xai_resp = client.post(
        "/api/v1/explainability/explain",
        json={"domain": "electricity", "dataset_id": ds_id, "model": "xgboost", "explanation_type": "global"},
        headers=headers,
    )
    assert xai_resp.status_code == 200
    xai_data = xai_resp.get_json()["data"]
    assert xai_data["status"] == "success"
    assert len(xai_data["features"]) > 0

    reps = client.get("/api/v1/reports", headers=headers).get_json()["data"]["reports"]
    test_run_id = next(r["run_id"] for r in reps if r.get("forecast_type") == "test_evaluation")
    pdf_resp = client.get(f"/api/v1/reports/{test_run_id}/pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF")
    csv_resp = client.get(f"/api/v1/reports/{test_run_id}/export/csv", headers=headers)
    assert csv_resp.status_code == 200
    json_resp = client.get(f"/api/v1/reports/{test_run_id}/export/json", headers=headers)
    assert json_resp.status_code == 200
    exported = json_resp.get_json()
    assert exported["dataset_info"]["target"] == expected_target
    assert exported["dataset_info"]["unit"] == expected_unit

    return val_data, prep_data, cmp_data, fc_data, fut_data


def test_single_series_hourly_electricity_end_to_end(isolated_client):
    client, headers, _ = isolated_client
    n = 260
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    df = pd.DataFrame({
        "Datetime": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "AEP_MW": 14000.0 + 1500.0 * np.sin(np.arange(n) * 2 * np.pi / 24) + np.linspace(0, 300, n),
    })
    up = _upload_df_csv(client, headers, df, "single_aep.csv")
    assert up.status_code == 201
    ds_id = up.get_json()["data"]["dataset_id"]

    geo = client.get(f"/api/v1/datasets/{ds_id}/geography", headers=headers).get_json()["data"]
    assert geo["has_geography"] is False
    assert "not available" in geo["message"].lower()

    _, prep_data, _, _, _ = _assert_full_pipeline(
        client, headers, ds_id, expected_target="AEP_MW", expected_freq="h", expected_unit="MW"
    )
    assert prep_data["preprocessing_summary"]["dataset_format"] == "tabular_single"


def test_multi_feature_daily_weather_electricity_no_false_geo(isolated_client):
    client, headers, _ = isolated_client
    n = 120
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    temp = 20.0 + 10.0 * np.sin(np.arange(n) * 0.1)
    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Consumption": 1200.0 + 35.0 * temp + np.linspace(0, 80, n),
        "Temperature": temp,
        "Humidity": 55.0 + 10.0 * np.cos(np.arange(n) * 0.2),
        "WindSpeed": 8.0 + 2.0 * np.sin(np.arange(n) * 0.3),
    })
    up = _upload_df_csv(client, headers, df, "multi_weather.csv")
    assert up.status_code == 201
    ds_id = up.get_json()["data"]["dataset_id"]

    geo = client.get(f"/api/v1/datasets/{ds_id}/geography", headers=headers).get_json()["data"]
    assert geo["has_geography"] is False

    val_data, prep_data, _, _, _ = _assert_full_pipeline(
        client,
        headers,
        ds_id,
        expected_target="Consumption",
        expected_freq="D",
        expected_unit="Unspecified in source",
    )
    assert val_data["is_multiseries"] is False
    assert set(["Temperature", "Humidity", "WindSpeed"]).issubset(set(prep_data["preprocessing_summary"]["original_predictors"]))


def test_generation_and_calendar_columns_not_ambiguous_or_geo(isolated_client):
    client, headers, _ = isolated_client
    n = 110
    dates = pd.date_range("2024-06-01", periods=n, freq="D")
    wind = 4000.0 + 500.0 * np.sin(np.arange(n) * 0.2)
    solar = 8000.0 + 900.0 * np.cos(np.arange(n) * 0.15)
    demand = 160000.0 + 1.5 * wind + 1.2 * solar + np.arange(n) * 20.0
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "demand_mw": demand,
        "holiday": [1 if i % 15 == 0 else 0 for i in range(n)],
        "quarter": ((dates.month - 1) // 3) + 1,
        "season_code": [1 if m in (12, 1, 2) else 2 for m in dates.month],
        "wind_mw": wind,
        "solar_mw": solar,
        "total_generation_mw": demand + 400.0,
    })
    up = _upload_df_csv(client, headers, df, "gen_daily.csv")
    assert up.status_code == 201
    ds_id = up.get_json()["data"]["dataset_id"]

    val_data, prep_data, _, fc_data, _ = _assert_full_pipeline(
        client, headers, ds_id, expected_target="demand_mw", expected_freq="D", expected_unit="MW"
    )
    assert val_data["is_ambiguous_target"] is False
    assert val_data["is_multiseries"] is False

    # Confirm user override to forecast solar_mw generates an isolated forecast with different target
    prep_solar = client.post(
        f"/api/v1/datasets/{ds_id}/preprocess",
        json={"target": "solar_mw"},
        headers=headers,
    )
    assert prep_solar.status_code == 200
    assert prep_solar.get_json()["data"]["target"] == "solar_mw"


def test_wide_geographic_ddmmyyyy_and_parent_total_exclusion(isolated_client):
    client, headers, _ = isolated_client
    n = 90
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    punjab = 400.0 + np.arange(n) * 2.0
    haryana = 300.0 + np.arange(n) * 1.5
    rajasthan = 500.0 + np.arange(n) * 1.2
    df = pd.DataFrame({
        "Unnamed: 0": dates.strftime("%d/%m/%Y"),
        "Punjab": punjab,
        "Haryana": haryana,
        "Rajasthan": rajasthan,
        "Total_Grid": punjab + haryana + rajasthan,
    })
    up = _upload_df_csv(client, headers, df, "wide_india_ddmmyyyy.csv")
    assert up.status_code == 201
    ds_id = up.get_json()["data"]["dataset_id"]

    geo = client.get(f"/api/v1/datasets/{ds_id}/geography", headers=headers).get_json()["data"]
    assert geo["has_geography"] is True
    assert "Total_Grid" not in geo["available_locations"]
    assert set(["Punjab", "Haryana", "Rajasthan"]).issubset(set(geo["available_locations"]))

    prep = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={}, headers=headers).get_json()["data"]
    assert prep["preprocessing_summary"]["final_observations"] == n
    assert prep["detected_frequency"] == "D"

    fc_punjab = client.post(
        "/api/v1/forecasting/forecast",
        json={"domain": "electricity", "dataset_id": ds_id, "model": "xgboost", "location": "Punjab"},
        headers=headers,
    )
    assert fc_punjab.status_code == 200
    assert fc_punjab.get_json()["data"]["dataset_context"]["geography_label"] == "Punjab"


def test_composite_date_parts_string_numerics_duplicates_missing_and_footers(isolated_client):
    client, headers, _ = isolated_client
    n = 96
    ts = pd.date_range("2024-03-01", periods=n, freq="h")
    rows = []
    for i, t in enumerate(ts):
        rows.append({
            "Year": t.year,
            "Month": t.month,
            "Day": t.day,
            "Hour": t.hour,
            "Load_MW": f"{1200 + i * 3:,} MW",
            "Temperature": np.nan if i in (10, 11) else round(22.0 + (i % 12), 2),
        })
    # Duplicate timestamp row + non-date report footer row
    rows.append(dict(rows[5]))
    rows.append({"Year": "Copyright 2026 Report Footer", "Month": np.nan, "Day": np.nan, "Hour": np.nan, "Load_MW": np.nan, "Temperature": np.nan})
    df = pd.DataFrame(rows)

    up = _upload_df_csv(client, headers, df, "composite_dirty.csv")
    assert up.status_code == 201
    ds_id = up.get_json()["data"]["dataset_id"]

    val = client.post(f"/api/v1/datasets/{ds_id}/validate", json={}, headers=headers).get_json()["data"]
    assert val["is_valid"] is True
    assert val["temporal_frequency"] == "hourly"
    assert val["target"] == "Load_MW"

    prep = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={}, headers=headers).get_json()["data"]
    summary = prep["preprocessing_summary"]
    assert summary["final_observations"] == n
    assert summary["rows_removed"] >= 1
    assert summary["unit"] == "MW"


def test_ambiguous_target_prompts_and_resolves_after_confirmation(isolated_client):
    client, headers, _ = isolated_client
    n = 80
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "demand_zone_a_mw": 1000.0 + np.arange(n) * 4.0,
        "demand_zone_b_mw": 2000.0 + np.arange(n) * 6.0,
    })
    up = _upload_df_csv(client, headers, df, "ambig_targets.csv")
    ds_id = up.get_json()["data"]["dataset_id"]

    bare_prep = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={}, headers=headers)
    assert bare_prep.status_code == 400
    err_body = bare_prep.get_json()
    assert err_body["errors"]["requires_target_selection"] in (True, "True")
    assert "demand_zone_b_mw" in err_body["errors"]["ambiguous_targets"]

    confirmed = client.post(
        f"/api/v1/datasets/{ds_id}/preprocess",
        json={"target": "demand_zone_b_mw"},
        headers=headers,
    )
    assert confirmed.status_code == 200
    assert confirmed.get_json()["data"]["target"] == "demand_zone_b_mw"


def test_xlsx_split_year_date_and_compare_model_failure_resilience(isolated_client, tmp_path: Path):
    client, headers, _ = isolated_client
    n = 260
    ts = pd.date_range("2025-01-01", periods=n, freq="h")
    df = pd.DataFrame({
        "Year": ts.year.astype(object),
        "Date": ts.strftime("%d-%b %I%p").str.replace("AM", "am").str.replace("PM", "pm").str.replace(" 0", " "),
        "Hourly Demand Met (in MW)": 140000.0 + 4000.0 * np.sin(np.arange(n) * 2 * np.pi / 24),
    })
    df.loc[len(df)] = ["Copyright © 2026 NITI Aayog", np.nan, np.nan]

    xlsx_buf = io.BytesIO()
    df.to_excel(xlsx_buf, index=False)
    xlsx_buf.seek(0)

    up = client.post(
        "/api/v1/datasets/upload",
        data={
            "domain": "electricity",
            "file": (xlsx_buf, "yearly_profile.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        },
        headers=headers,
        content_type="multipart/form-data",
    )
    assert up.status_code == 201
    ds_id = up.get_json()["data"]["dataset_id"]

    prep = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={}, headers=headers).get_json()["data"]
    assert prep["features_ready"] is True
    assert prep["detected_frequency"] == "h"
    assert prep["preprocessing_summary"]["final_observations"] == n

    from backend.app.services import ml_service as ml_svc
    real_run = ml_svc.run_training_pipeline

    def _failing_sarima(*args, **kwargs):
        if kwargs.get("model_name") == "sarima":
            raise RuntimeError("Simulated SARIMA failure")
        return real_run(*args, **kwargs)

    with patch.object(ml_svc, "run_training_pipeline", side_effect=_failing_sarima):
        cmp = client.post(
            "/api/v1/forecasting/compare",
            json={"domain": "electricity", "dataset_id": ds_id},
            headers=headers,
        )
    assert cmp.status_code == 200
    cmp_data = cmp.get_json()["data"]
    assert any(f["model"] == "sarima" and "Simulated SARIMA failure" in f["reason"] for f in cmp_data["failed_models"])
    assert len(cmp_data["ranking"]) >= 3
