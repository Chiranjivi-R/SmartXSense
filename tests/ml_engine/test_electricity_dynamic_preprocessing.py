"""Tests for Electricity dynamic preprocessing, separate Year/Date timestamp combination,
and validated feature artifact reuse.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from ml_engine.preprocessing.schema import _combine_electricity_year, normalise_domain_schema
from ml_engine.preprocessing.dynamic_prep import prepare_dynamic_dataset, compute_dynamic_fingerprint
from ml_engine.models.applicability import assess_model_applicability
from backend.app.services.ml_service import _try_reuse_preprocessed_features


def _generate_synthetic_electricity_data(n_hours: int = 240, split_year_date: bool = True) -> pd.DataFrame:
    """Generate synthetic hourly electricity demand data."""
    dates = pd.date_range("2025-01-01 00:00:00", periods=n_hours, freq="h")
    # Hourly demand with diurnal pattern
    hours = dates.hour.values
    demand = 100000 + 20000 * np.sin(2 * np.pi * hours / 24) + np.random.normal(0, 1000, n_hours)

    if split_year_date:
        # Format Date like Indian CEA/POSOCO reports: '01-Jan 12am', '01-Jan 1am', etc.
        date_strs = []
        for d in dates:
            day_mon = d.strftime("%d-%b")
            hr = d.hour
            if hr == 0:
                hr_str = "12am"
            elif hr < 12:
                hr_str = f"{hr}am"
            elif hr == 12:
                hr_str = "12pm"
            else:
                hr_str = f"{hr - 12}pm"
            date_strs.append(f"{day_mon} {hr_str}")

        return pd.DataFrame({
            "Year": dates.year,
            "Date": date_strs,
            "Hourly Demand Met (in MW)": np.round(demand, 2),
        })
    else:
        return pd.DataFrame({
            "timestamp": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "Hourly Demand Met (in MW)": np.round(demand, 2),
        })


def test_1_electricity_separate_year_and_date_combines_correctly():
    """Verify separate Year and Date columns are combined into complete timestamps."""
    df = pd.DataFrame([
        {"Year": 2025, "Date": "01-Jan 12am", "Hourly Demand Met (in MW)": 146128.33},
        {"Year": 2025, "Date": "01-Jan 1am", "Hourly Demand Met (in MW)": 143058.21},
        {"Year": 2025, "Date": "01-Jan 2am", "Hourly Demand Met (in MW)": 138772.04},
    ])

    combined = _combine_electricity_year(df)

    # All rows must preserve their target values and columns
    assert "Hourly Demand Met (in MW)" in combined.columns
    assert "Year" in combined.columns
    assert "Date" in combined.columns

    # Date column must be combined with year
    assert combined["Date"].iloc[0] == "2025-01-Jan 12am"
    assert combined["Date"].iloc[1] == "2025-01-Jan 1am"
    assert combined["Date"].iloc[2] == "2025-01-Jan 2am"

    # Datetime parsing must succeed without NaT
    parsed = pd.to_datetime(combined["Date"], errors="coerce")
    assert parsed.isna().sum() == 0
    assert parsed.iloc[0] == pd.Timestamp("2025-01-01 00:00:00")
    assert parsed.iloc[1] == pd.Timestamp("2025-01-01 01:00:00")
    assert parsed.iloc[2] == pd.Timestamp("2025-01-01 02:00:00")


def test_2_casing_and_whitespace_handled_safely():
    """Verify column names with whitespace and casing variations are safely discovered."""
    df = pd.DataFrame([
        {" Year ": 2025.0, " Date ": "15-Feb 3pm", "Hourly Demand Met (in MW)": 120000.0},
        {" Year ": "2025", " Date ": "15-Feb 4pm", "Hourly Demand Met (in MW)": 125000.0},
    ])

    combined = _combine_electricity_year(df)
    # The Date column (with whitespace) should be combined
    time_col = " Date "
    assert combined[time_col].iloc[0] == "2025-15-Feb 3pm"
    assert combined[time_col].iloc[1] == "2025-15-Feb 4pm"

    parsed = pd.to_datetime(combined[time_col], errors="coerce")
    assert parsed.isna().sum() == 0
    assert parsed.iloc[0] == pd.Timestamp("2025-02-15 15:00:00")


def test_3_dynamic_preprocessing_preserves_valid_observations(tmp_path):
    """Verify dynamic preprocessing on split Year/Date electricity data preserves observations."""
    df = _generate_synthetic_electricity_data(n_hours=240, split_year_date=True)
    raw_count = len(df)
    assert raw_count == 240

    prep_res = prepare_dynamic_dataset(
        df,
        domain="electricity",
        output_root=tmp_path / "features",
        dataset_id="test_elec_dynamic",
    )

    # Valid observations must be preserved
    assert prep_res["target"] == "Hourly Demand Met (in MW)"
    assert prep_res["train_rows"] > 0
    assert prep_res["validation_rows"] > 0
    assert prep_res["test_rows"] > 0
    assert prep_res["cleaned_rows"] == 240

    # Verify features directory exists and has parquets
    features_dir = Path(prep_res["features_dir"])
    assert (features_dir / "train.parquet").exists()
    assert (features_dir / "test.parquet").exists()
    assert (features_dir / "validation.parquet").exists()

    train_df = pd.read_parquet(features_dir / "train.parquet")
    assert len(train_df) == prep_res["train_rows"]


def test_4_auto_select_receives_correctly_prepared_time_series(tmp_path):
    """Verify Auto Select candidate models are eligible on the dynamic prepared dataset."""
    df = _generate_synthetic_electricity_data(n_hours=240, split_year_date=True)

    prep_res = prepare_dynamic_dataset(
        df,
        domain="electricity",
        output_root=tmp_path / "features",
        dataset_id="test_elec_autoselect",
    )

    features_dir = Path(prep_res["features_dir"])
    applicability = assess_model_applicability(features_dir)

    assert applicability["dataset_profile"]["row_count"] == prep_res["train_rows"]
    # For a 240-row hourly series, baseline and statistical models must be eligible
    eligible = applicability["eligible_models"]
    assert "naive" in eligible
    assert "seasonal_naive" in eligible
    assert "random_forest" in eligible
    assert "xgboost" in eligible


def test_5_iso_timestamp_electricity_remains_supported(tmp_path):
    """Verify standard ISO timestamp electricity datasets remain fully supported without modification."""
    df = _generate_synthetic_electricity_data(n_hours=240, split_year_date=False)

    prep_res = prepare_dynamic_dataset(
        df,
        domain="electricity",
        output_root=tmp_path / "features",
        dataset_id="test_elec_iso",
    )

    assert prep_res["train_rows"] > 0
    assert prep_res["cleaned_rows"] == 240


def test_6_retail_datasets_remain_unaffected(tmp_path):
    """Verify Retail datasets are not affected by electricity normalization rules."""
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    retail_df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "sales": np.random.uniform(100, 500, 100),
        "store": ["Store_A"] * 100,
        "product": ["Item_1"] * 100,
    })

    prep_res = prepare_dynamic_dataset(
        retail_df,
        domain="retail",
        output_root=tmp_path / "features",
        dataset_id="test_retail_unaffected",
    )

    assert prep_res["domain"] == "retail"
    assert prep_res["target"] == "sales"
    assert prep_res["train_rows"] > 0


def test_7_geographic_filtering_works_correctly(tmp_path):
    """Verify geographic filtering selects only rows within the requested location scope."""
    df_tx = _generate_synthetic_electricity_data(n_hours=120, split_year_date=True)
    df_tx["state"] = "Texas"
    df_ca = _generate_synthetic_electricity_data(n_hours=120, split_year_date=True)
    df_ca["state"] = "California"
    combined_df = pd.concat([df_tx, df_ca]).reset_index(drop=True)

    prep_res = prepare_dynamic_dataset(
        combined_df,
        domain="electricity",
        location="Texas",
        output_root=tmp_path / "features",
        dataset_id="test_elec_geo",
    )

    assert prep_res["geography_label"] == "Texas"
    assert prep_res["rows_used"] == 120
    assert prep_res["cleaned_rows"] == 120


def test_8_compatible_feature_artifacts_are_reused(tmp_path):
    """Verify compatible preprocessed feature artifacts are reused without re-running dynamic prep."""
    # 1. Create a materialized feature directory
    feat_dir = tmp_path / "ml_engine" / "data" / "features" / "electricity" / "features_test_reuse"
    feat_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.DataFrame({"timestamp": ["2025-01-01"], "demand_mw": [100.0], "lag_1": [95.0]})
    train_df.to_parquet(feat_dir / "train.parquet", index=False)
    test_df = pd.DataFrame({"timestamp": ["2025-01-02"], "demand_mw": [110.0], "lag_1": [100.0]})
    test_df.to_parquet(feat_dir / "test.parquet", index=False)
    val_df = pd.DataFrame({"timestamp": ["2025-01-01 12:00"], "demand_mw": [105.0], "lag_1": [98.0]})
    val_df.to_parquet(feat_dir / "validation.parquet", index=False)

    # 2. Create mock source file
    src_file = tmp_path / "source.csv"
    src_file.write_text("Year,Date,Hourly Demand Met (in MW)\n2025,01-Jan 12am,100.0\n", encoding="utf-8")
    content_hash = hashlib.sha256(src_file.read_bytes()).hexdigest()

    # 3. Create mock dataset object with matching preprocessing run
    prep_run = MagicMock()
    prep_run.dataset_id = "ds_reuse_123"
    prep_run.lags_generated_json = json.dumps({
        "features_ready": True,
        "features_dir": str(feat_dir),
        "target": "Hourly Demand Met (in MW)",
        "canonical_target": "demand_mw",
    })

    ds_obj = MagicMock()
    ds_obj.dataset_id = "ds_reuse_123"
    ds_obj.domain = "electricity"
    ds_obj.filename = "source.csv"
    ds_obj.content_hash = content_hash
    ds_obj.preprocessing_runs = [prep_run]
    ds_obj.row_count = 3

    # Attempt reuse
    result = _try_reuse_preprocessed_features(
        ds_obj=ds_obj,
        domain="electricity",
        target=None,
        clean_loc=None,
        valid_filters={},
        path=src_file,
        dataset_hash="ds_reuse_123",
    )

    assert result is not None
    resolved_dir, ctx = result
    assert resolved_dir == feat_dir
    assert ctx["reused_artifact"] is True
    assert ctx["target"] == "Hourly Demand Met (in MW)"
    assert ctx["dataset_id"] == "ds_reuse_123"


def test_9_incompatible_or_stale_artifacts_are_rejected(tmp_path):
    """Verify stale hash, wrong domain, custom filters, or mismatched target reject reuse."""
    feat_dir = tmp_path / "ml_engine" / "data" / "features" / "electricity" / "features_test_reject"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": ["2025-01-01"], "demand_mw": [100.0]}).to_parquet(feat_dir / "train.parquet")
    pd.DataFrame({"timestamp": ["2025-01-02"], "demand_mw": [110.0]}).to_parquet(feat_dir / "test.parquet")

    src_file = tmp_path / "source.csv"
    src_file.write_text("data\n", encoding="utf-8")

    prep_run = MagicMock()
    prep_run.dataset_id = "ds_123"
    prep_run.lags_generated_json = json.dumps({
        "features_ready": True,
        "features_dir": str(feat_dir),
        "target": "demand_mw",
    })

    ds_obj = MagicMock()
    ds_obj.dataset_id = "ds_123"
    ds_obj.domain = "electricity"
    ds_obj.filename = "source.csv"
    ds_obj.content_hash = "correct_hash"
    ds_obj.preprocessing_runs = [prep_run]

    # Case A: Stale file hash (file on disk doesn't match db content_hash)
    res_stale = _try_reuse_preprocessed_features(
        ds_obj=ds_obj, domain="electricity", target=None, clean_loc=None,
        valid_filters={}, path=src_file, dataset_hash="ds_123"
    )
    assert res_stale is None

    # Update hash to match
    ds_obj.content_hash = hashlib.sha256(src_file.read_bytes()).hexdigest()

    # Case B: Incompatible target requested
    res_target = _try_reuse_preprocessed_features(
        ds_obj=ds_obj, domain="electricity", target="completely_different_target",
        clean_loc=None, valid_filters={}, path=src_file, dataset_hash="ds_123"
    )
    assert res_target is None

    # Case C: Domain mismatch
    res_domain = _try_reuse_preprocessed_features(
        ds_obj=ds_obj, domain="retail", target=None,
        clean_loc=None, valid_filters={}, path=src_file, dataset_hash="ds_123"
    )
    assert res_domain is None

    # Case D: Custom location requested (requires dynamic geographic slice)
    res_loc = _try_reuse_preprocessed_features(
        ds_obj=ds_obj, domain="electricity", target=None,
        clean_loc="Texas", valid_filters={}, path=src_file, dataset_hash="ds_123"
    )
    assert res_loc is None


def test_10_end_to_end_forecasting_execution(tmp_path):
    """Verify that an actual forecast executes successfully on dynamically prepared electricity data."""
    from ml_engine.models.trainer import run_training_pipeline

    df = _generate_synthetic_electricity_data(n_hours=240, split_year_date=True)

    prep_res = prepare_dynamic_dataset(
        df,
        domain="electricity",
        output_root=tmp_path / "features",
        dataset_id="test_elec_e2e",
    )

    features_dir = Path(prep_res["features_dir"])

    forecast_res = run_training_pipeline(
        domain="electricity",
        features_dir=features_dir,
        model_name="random_forest",
        n_estimators=10,
        save_artifact=False,
    )

    assert forecast_res is not None
    assert "test_metrics" in forecast_res
    metrics = forecast_res["test_metrics"]
    # RMSE and MAE must be valid finite numbers
    assert np.isfinite(metrics["rmse"])
    assert np.isfinite(metrics["mae"])
    assert metrics["rmse"] > 0
    assert metrics["mae"] > 0



# ==============================================================================
# Phase 4 Regression Tests: Dataset Intelligence & Normalization
# ==============================================================================

from ml_engine.preprocessing.intelligence import profile_dataset


def test_11_dataset_intelligence_year_date_combination():
    """Verify separate Year and Date columns are combined and recognized in Dataset Intelligence."""
    df = _generate_synthetic_electricity_data(n_hours=100, split_year_date=True)

    profile = profile_dataset(df, domain="electricity")

    assert profile["domain"] == "electricity"
    assert profile["suitable"] is True
    assert profile["confidence"] == 0.95
    assert profile["confidence_label"] == "High"
    assert profile["time_column"] == "Date"
    assert profile["selected_target"] == "Hourly Demand Met (in MW)"
    assert profile["unique_timestamps"] == 100
    assert len(profile["suitability"]["reasons"]) == 0


def test_12_dataset_intelligence_date_format_parsing():
    """Verify CEA/POSOCO-style formats (12am, 1am, 12pm, 11pm) parse correctly in intelligence."""
    df = _generate_synthetic_electricity_data(n_hours=48, split_year_date=True)

    profile = profile_dataset(df, domain="electricity")

    assert profile["suitable"] is True
    assert profile["unique_timestamps"] == 48
    # No reason complaining about invalid/unparsed dates
    for r in profile["suitability"]["reasons"]:
        assert "zero temporal observations" not in r
        assert "insufficient unique temporal" not in r


def test_13_dataset_intelligence_numeric_target_recognition():
    """Verify numeric target column is recognized and target statistics are populated."""
    df = _generate_synthetic_electricity_data(n_hours=60, split_year_date=True)

    profile = profile_dataset(df, domain="electricity")

    target_stats = profile.get("target_statistics", {})
    assert target_stats != {}
    assert target_stats["mean"] > 50000
    assert target_stats["min"] > 0
    assert target_stats["max"] > target_stats["min"]
    assert target_stats["missing_count"] == 0

    # Ensure no false unsuitability reason about zero numeric values
    for r in profile["suitability"]["reasons"]:
        assert "contains zero numeric values" not in r


def test_14_dataset_intelligence_unique_timestamp_count():
    """Verify unique timestamps count matches the distinct temporal entries."""
    df = _generate_synthetic_electricity_data(n_hours=120, split_year_date=True)

    profile = profile_dataset(df, domain="electricity")

    assert profile["unique_timestamps"] == 120
    assert profile["row_count"] == 120


def test_15_dataset_intelligence_duplicate_and_missing_reporting():
    """Verify duplicate row detection and missing-value handling are properly reported."""
    base_df = _generate_synthetic_electricity_data(n_hours=50, split_year_date=True)
    # Add 10 duplicate rows
    dupes = base_df.iloc[:10].copy()
    # Add 5 rows with missing target
    missing_target = base_df.iloc[:5].copy()
    missing_target["Hourly Demand Met (in MW)"] = np.nan
    missing_target["Date"] = [f"05-Jan {i}am" for i in range(5)]

    combined_df = pd.concat([base_df, dupes, missing_target], ignore_index=True)

    profile = profile_dataset(combined_df, domain="electricity")

    assert profile["row_count"] == 65
    assert profile["duplicate_rows"] == 10
    assert profile["duplicate_rows_removed"] == 10
    assert profile["missing_values_handled"] == 5
    assert "Hourly Demand Met (in MW)" in profile["missing_summary"]
    assert profile["missing_summary"]["Hourly Demand Met (in MW)"] == 5


def test_16_dataset_intelligence_suitability_classification():
    """Verify dataset classification is SUITABLE with High confidence when data is valid."""
    df = _generate_synthetic_electricity_data(n_hours=80, split_year_date=True)

    profile = profile_dataset(df, domain="electricity")

    assert profile["suitable"] is True
    assert profile["confidence"] == 0.95
    assert profile["confidence_label"] == "High"
    assert profile["suitability"]["classification"] == "SUITABLE"
    assert profile["suitability"]["status_label"] == "Fully Suitable"
    assert "fully suitable" in profile["explanation"].lower()


def test_17_dataset_intelligence_existing_iso_timestamps():
    """Verify that existing ISO timestamp electricity datasets profile cleanly without regression."""
    df = _generate_synthetic_electricity_data(n_hours=60, split_year_date=False)

    profile = profile_dataset(df, domain="electricity")

    assert profile["suitable"] is True
    assert profile["time_column"] == "timestamp"
    assert profile["selected_target"] == "Hourly Demand Met (in MW)"
    assert profile["unique_timestamps"] == 60


def test_18_dataset_intelligence_retail_profiling_unchanged():
    """Verify retail profiling is completely untouched and functions identically."""
    dates = pd.date_range("2024-01-01", periods=60, freq="W")
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "store_location": ["Store_A"] * 60,
        "weekly_sales": np.random.uniform(10000, 50000, 60).round(2),
        "temperature": np.random.uniform(15, 30, 60).round(1),
    })

    profile = profile_dataset(df, domain="retail")

    assert profile["domain"] == "retail"
    assert profile["suitable"] is True
    assert profile["time_column"] == "date"
    assert profile["selected_target"] == "weekly_sales"
    assert profile["unique_timestamps"] == 60


def test_19_dataset_intelligence_missing_year_or_date_handled_safely():
    """Verify NaN values in Year or Date columns do not crash the profiling pipeline."""
    df = _generate_synthetic_electricity_data(n_hours=60, split_year_date=True)
    # Inject some NaNs in Year and Date
    df.loc[0:2, "Year"] = np.nan
    df.loc[3:5, "Date"] = np.nan

    # Should run smoothly without throwing TypeError or ValueError
    profile = profile_dataset(df, domain="electricity")

    assert profile["domain"] == "electricity"
    # Remaining 54 valid rows should still allow forecasting suitability
    assert profile["suitable"] is True
    assert profile["unique_timestamps"] == 54


def test_20_dataset_intelligence_and_forecasting_consistency(tmp_path):
    """Verify Dataset Intelligence and dynamic prep agree on target and time index."""
    df = _generate_synthetic_electricity_data(n_hours=120, split_year_date=True)

    # 1. Dataset Intelligence profile
    profile = profile_dataset(df, domain="electricity")

    # 2. Dynamic preprocessing
    prep_res = prepare_dynamic_dataset(
        df,
        domain="electricity",
        output_root=tmp_path / "features",
        dataset_id="test_consistency",
    )

    # Both must select the same target and recognize adequate history
    assert profile["selected_target"] == prep_res["target"]
    assert profile["selected_target"] == "Hourly Demand Met (in MW)"
    assert profile["suitable"] is True
    assert prep_res["train_rows"] > 0
    assert prep_res["features_dir"] is not None


def test_21_profile_dataset_service_artifact_reuse(tmp_path):
    """Verify profile_dataset_service attaches validated artifact metadata when available."""
    from backend.app.services.dataset_service import profile_dataset_service

    feat_dir = tmp_path / "features_test_reuse"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": ["2025-01-01 00:00:00"], "demand": [100.0]}).to_parquet(feat_dir / "train.parquet")
    pd.DataFrame({"timestamp": ["2025-01-01 01:00:00"], "demand": [105.0]}).to_parquet(feat_dir / "validation.parquet")
    pd.DataFrame({"timestamp": ["2025-01-01 02:00:00"], "demand": [110.0]}).to_parquet(feat_dir / "test.parquet")

    src_file = tmp_path / "electricity.csv"
    raw_df = _generate_synthetic_electricity_data(n_hours=50, split_year_date=True)
    raw_df.to_csv(src_file, index=False)

    prep_run = MagicMock()
    prep_run.dataset_id = "ds_prof_reuse"
    prep_run.lags_generated_json = json.dumps({
        "features_ready": True,
        "features_dir": str(feat_dir),
        "target": "Hourly Demand Met (in MW)",
    })

    ds_obj = MagicMock()
    ds_obj.dataset_id = "ds_prof_reuse"
    ds_obj.domain = "electricity"
    ds_obj.filename = "electricity.csv"
    ds_obj.file_path = str(src_file)
    ds_obj.content_hash = hashlib.sha256(src_file.read_bytes()).hexdigest()
    ds_obj.preprocessing_runs = [prep_run]

    from unittest.mock import patch
    with patch("backend.app.services.dataset_service.managed_upload_path", return_value=src_file):
        profile = profile_dataset_service(ds_obj, domain="electricity")

    assert profile["features_ready"] is True
    assert profile["artifact_reused"] is True
    assert profile["features_dir"] == str(feat_dir)
    assert profile["training_observations"] == 1
    assert profile["validation_observations"] == 1
    assert profile["test_observations"] == 1
    # Raw profiling metadata must still be fully populated from the source file
    assert profile["row_count"] == 50
    assert profile["suitable"] is True
