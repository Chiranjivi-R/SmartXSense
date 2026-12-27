"""Phase B integration and unit tests: Unified Dynamic Dataset Column Mapping."""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from backend.app.services import llm_service
from backend.app.services.dataset_service import _schema_issues
from ml_engine.preprocessing.feature_discovery import discover_features_and_resolve_schema
from ml_engine.preprocessing.intelligence import profile_dataset


@pytest.fixture(autouse=True)
def _isolate_llm_state(monkeypatch):
    """Reset Phase A/B schema caches and isolate env credentials before each test."""
    with llm_service._cache_lock():
        llm_service._LLM_SCHEMA_CACHE.clear()
    llm_service._GROQ_COOLDOWN_UNTIL = 0.0
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    yield
    with llm_service._cache_lock():
        llm_service._LLM_SCHEMA_CACHE.clear()
    llm_service._GROQ_COOLDOWN_UNTIL = 0.0


def test_unfamiliar_retail_and_electricity_columns_resolve_without_llm():
    """Verify unfamiliar standard examples resolve deterministically when both LLM providers are unavailable."""
    dates = pd.date_range("2026-01-01", periods=45, freq="D").astype(str)

    retail_df = pd.DataFrame({
        "Txn_Date": dates,
        "Net_Revenue": [1200.0 + i * 15.0 for i in range(45)],
        "Outlet_ID": [f"OUT_{(i % 4) + 1}" for i in range(45)],
        "Temp_C": [22.0 + (i % 7) * 0.8 for i in range(45)],
        "Is_Holiday": [1 if i % 10 == 0 else 0 for i in range(45)],
    })

    elec_df = pd.DataFrame({
        "Recorded_Ts": dates,
        "Power_Consumed": [450.0 + i * 4.5 for i in range(45)],
        "Wind_Spd": [6.5 + (i % 5) * 0.9 for i in range(45)],
        "Temp_C": [18.0 + (i % 6) * 1.1 for i in range(45)],
        "Meter_ID": [f"MTR_{(i % 3) + 1}" for i in range(45)],
    })

    with patch("backend.app.services.llm_service.call_groq_api", return_value=None), patch(
        "backend.app.services.llm_service.check_ollama_model_available", return_value=False
    ):
        retail_schema = discover_features_and_resolve_schema(retail_df, domain="retail")
        elec_schema = discover_features_and_resolve_schema(elec_df, domain="electricity")

    assert retail_schema.is_valid
    assert retail_schema.time_column == "Txn_Date"
    assert retail_schema.target_column == "Net_Revenue"
    assert retail_schema.semantic_mappings["Txn_Date"]["role"] == "timestamp"
    assert retail_schema.semantic_mappings["Net_Revenue"]["role"] == "target"
    assert retail_schema.semantic_mappings["Outlet_ID"]["role"] == "identifier"
    assert retail_schema.semantic_mappings["Temp_C"]["role"] == "weather"
    assert retail_schema.semantic_mappings["Is_Holiday"]["role"] == "calendar"
    assert "Outlet_ID" not in retail_schema.numeric_columns
    assert "Outlet_ID" not in retail_schema.categorical_columns
    assert "Temp_C" in retail_schema.numeric_columns
    assert "Is_Holiday" in retail_schema.numeric_columns

    assert elec_schema.is_valid
    assert elec_schema.time_column == "Recorded_Ts"
    assert elec_schema.target_column == "Power_Consumed"
    assert elec_schema.semantic_mappings["Recorded_Ts"]["role"] == "timestamp"
    assert elec_schema.semantic_mappings["Power_Consumed"]["role"] == "target"
    assert elec_schema.semantic_mappings["Wind_Spd"]["role"] == "weather"
    assert elec_schema.semantic_mappings["Temp_C"]["role"] == "weather"
    assert elec_schema.semantic_mappings["Meter_ID"]["role"] == "identifier"
    assert "Wind_Spd" in elec_schema.numeric_columns
    assert "Temp_C" in elec_schema.numeric_columns
    assert "Meter_ID" not in elec_schema.numeric_columns


def test_batched_llm_mapping_sends_compact_masked_metadata_in_single_call(monkeypatch):
    """Verify opaque column names use ONE batched LLM call with compact, PII-masked metadata across all 9 roles."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key-phase-b")
    dates = pd.date_range("2026-02-01", periods=40, freq="D").astype(str)

    df = pd.DataFrame({
        "Chrono_Key": dates,
        "Kpi_Value": [500.0 + i * 11.2 for i in range(40)],
        "Shop_Ref": [f"REF_{i % 3}" for i in range(40)],
        "District_Label": ["North" if i % 2 == 0 else "South" for i in range(40)],
        "Outdoor_Thermal": [20.5 + (i % 8) for i in range(40)],
        "Festival_Tag": [1 if i % 7 == 0 else 0 for i in range(40)],
        "Extra_Factor": [1.5 + i * 0.1 for i in range(40)],
        "Tier_Band": ["Gold" if i % 2 == 0 else "Silver" for i in range(40)],
        "Customer_Email": [f"alice.user{i}@secretmail.com" for i in range(40)],
        "Contact_Secret": [f"123-45-{6700 + (i % 90):04d}" for i in range(40)],
    })

    captured_prompts: list[str] = []

    def fake_groq(api_key, model_name, sys_prompt, user_prompt, **kwargs):
        captured_prompts.append(user_prompt)
        return json.dumps({
            "mappings": [
                {"column": "Chrono_Key", "role": "timestamp", "semantic_family": "date_time", "confidence": 0.94, "reason": "ISO date strings"},
                {"column": "Kpi_Value", "role": "target", "semantic_family": "electricity_demand", "confidence": 0.91, "reason": "Primary varying kWh signal"},
                {"column": "Shop_Ref", "role": "identifier", "semantic_family": "entity_id", "confidence": 0.90, "reason": "Entity reference code"},
                {"column": "Outdoor_Thermal", "role": "weather", "semantic_family": "weather_climate", "confidence": 0.88, "reason": "Ambient temperature metric"},
                {"column": "Festival_Tag", "role": "calendar", "semantic_family": "calendar_holiday", "confidence": 0.86, "reason": "Binary event/holiday flag"},
                {"column": "Extra_Factor", "role": "numeric_predictor", "semantic_family": "generic_numeric", "confidence": 0.82, "reason": "Exogenous numeric factor"},
                {"column": "Tier_Band", "role": "categorical_predictor", "semantic_family": "segment", "confidence": 0.84, "reason": "Low-cardinality category"},
                {"column": "Contact_Secret", "role": "ignore_pii", "semantic_family": "pii_personal", "confidence": 0.96, "reason": "Masked identifier/PII"},
            ]
        })

    with patch("backend.app.services.llm_service.call_groq_api", side_effect=fake_groq) as mock_groq:
        schema = discover_features_and_resolve_schema(df, domain="electricity")

    assert mock_groq.call_count == 1
    assert len(captured_prompts) == 1
    prompt_body = captured_prompts[0]

    # Verify PII masking and compact sampling (never full dataset rows or raw emails/SSNs)
    assert "alice.user0@secretmail.com" not in prompt_body
    assert "123-45-6700" not in prompt_body
    assert "missing_pct" in prompt_body
    assert "unique_count" in prompt_body
    assert len(prompt_body) < 6000

    assert schema.is_valid
    assert schema.time_column == "Chrono_Key"
    assert schema.target_column == "Kpi_Value"
    assert schema.semantic_mappings["Chrono_Key"]["role"] == "timestamp"
    assert schema.semantic_mappings["Kpi_Value"]["role"] == "target"
    assert schema.semantic_mappings["Shop_Ref"]["role"] == "identifier"
    assert schema.semantic_mappings["District_Label"]["role"] == "geographic"
    assert schema.semantic_mappings["Outdoor_Thermal"]["role"] == "weather"
    assert schema.semantic_mappings["Festival_Tag"]["role"] == "calendar"
    assert schema.semantic_mappings["Extra_Factor"]["role"] == "numeric_predictor"
    assert schema.semantic_mappings["Tier_Band"]["role"] == "categorical_predictor"
    assert schema.semantic_mappings["Customer_Email"]["role"] == "ignore_pii"
    assert schema.semantic_mappings["Contact_Secret"]["role"] == "ignore_pii"

    # PII & identifiers strictly kept out of ML predictors
    for forbidden in ("Shop_Ref", "Customer_Email", "Contact_Secret"):
        assert forbidden not in schema.numeric_columns
        assert forbidden not in schema.categorical_columns

    # Weather, calendar, and predictors preserved for modeling
    for predictor in ("Outdoor_Thermal", "Festival_Tag", "Extra_Factor"):
        assert predictor in schema.numeric_columns
    assert "Tier_Band" in schema.categorical_columns


def test_python_validation_blocks_invalid_llm_suggestions_and_pii_overrides(monkeypatch):
    """Ensure LLM cannot pick invalid dates, missing/constant targets, hallucinated cols, or promote PII."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key-validation")
    dates = pd.date_range("2026-03-01", periods=36, freq="D").astype(str)

    sparse_vals = [100.0 if i < 10 else np.nan for i in range(36)]  # > 70% missing
    df = pd.DataFrame({
        "Bad_Date_Text": [f"not_a_date_{i}" for i in range(36)],
        "Obs_Dt": dates,
        "Const_Num": [42.0] * 36,
        "Sparse_Metric": sparse_vals,
        "Valid_Demand": [300.0 + i * 5.0 for i in range(36)],
        "Personal_Email": [f"person{i}@company.org" for i in range(36)],
        "Numeric_Phone_ID": [9800000000 + i for i in range(36)],
    })

    def adversarial_llm(api_key, model_name, sys_prompt, user_prompt, **kwargs):
        return json.dumps({
            "mappings": [
                {"column": "Hallucinated_Col", "role": "target", "semantic_family": "target", "confidence": 0.99, "reason": "fake"},
                {"column": "Bad_Date_Text", "role": "timestamp", "semantic_family": "date_time", "confidence": 0.99, "reason": "bogus ts"},
                {"column": "Const_Num", "role": "target", "semantic_family": "power_energy", "confidence": 0.95, "reason": "constant"},
                {"column": "Sparse_Metric", "role": "target", "semantic_family": "power_energy", "confidence": 0.95, "reason": "sparse"},
                {"column": "Personal_Email", "role": "categorical_predictor", "semantic_family": "segment", "confidence": 0.92, "reason": "try leak pii"},
                {"column": "Numeric_Phone_ID", "role": "target", "semantic_family": "power_energy", "confidence": 0.93, "reason": "phone as target"},
                {"column": "Obs_Dt", "role": "timestamp", "semantic_family": "date_time", "confidence": 0.91, "reason": "real dates"},
                {"column": "Valid_Demand", "role": "target", "semantic_family": "power_energy", "confidence": 0.89, "reason": "varying valid target"},
            ]
        })

    with patch("backend.app.services.llm_service.call_groq_api", side_effect=adversarial_llm):
        schema = discover_features_and_resolve_schema(df, domain="electricity")

    assert schema.is_valid
    assert schema.time_column == "Obs_Dt"
    assert schema.target_column == "Valid_Demand"
    assert "Hallucinated_Col" not in schema.semantic_mappings
    assert "Const_Num" in schema.excluded_columns
    assert "Personal_Email" in schema.excluded_columns
    assert "Numeric_Phone_ID" in schema.excluded_columns
    assert schema.semantic_mappings["Personal_Email"]["role"] == "ignore_pii"
    assert schema.semantic_mappings["Numeric_Phone_ID"]["role"] == "ignore_pii"
    assert "Personal_Email" not in schema.categorical_columns
    assert "Numeric_Phone_ID" not in schema.numeric_columns


def test_confidence_thresholds_enforce_reject_confirm_allow(monkeypatch):
    """Verify <0.50 rejected, 0.50-0.69 flagged for confirmation, >=0.70 allowed cleanly."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key-conf")
    dates = pd.date_range("2026-04-01", periods=35, freq="D").astype(str)

    # 1. Confidence < 0.50 on opaque target -> rejected; no valid target detected
    df_low = pd.DataFrame({
        "Stamp_X": dates,
        "Opaque_V1": [10.0 + i for i in range(35)],
    })

    def low_conf_llm(api_key, model_name, sys_prompt, user_prompt, **kwargs):
        return json.dumps({
            "mappings": [
                {"column": "Stamp_X", "role": "timestamp", "semantic_family": "date_time", "confidence": 0.88, "reason": "valid date"},
                {"column": "Opaque_V1", "role": "target", "semantic_family": "retail", "confidence": 0.42, "reason": "uncertain"},
            ]
        })

    with patch("backend.app.services.llm_service.call_groq_api", side_effect=low_conf_llm):
        schema_low = discover_features_and_resolve_schema(df_low, domain="retail")

    assert not schema_low.is_valid
    assert schema_low.target_column is None

    # 2. Confidence 0.50-0.69 on opaque target -> requires confirmation
    with llm_service._cache_lock():
        llm_service._LLM_SCHEMA_CACHE.clear()

    def mid_conf_llm(api_key, model_name, sys_prompt, user_prompt, **kwargs):
        return json.dumps({
            "mappings": [
                {"column": "Stamp_X", "role": "timestamp", "semantic_family": "date_time", "confidence": 0.90, "reason": "valid date"},
                {"column": "Opaque_V1", "role": "target", "semantic_family": "retail", "confidence": 0.62, "reason": "possible revenue"},
            ]
        })

    with patch("backend.app.services.llm_service.call_groq_api", side_effect=mid_conf_llm):
        schema_mid = discover_features_and_resolve_schema(df_low, domain="retail")

    assert schema_mid.is_valid
    assert schema_mid.target_column == "Opaque_V1"
    assert schema_mid.is_ambiguous_target is True
    assert schema_mid.semantic_mappings["Opaque_V1"]["requires_confirmation"] is True
    assert schema_mid.semantic_mappings["Opaque_V1"]["validation_status"] == "requires_confirmation"

    # 3. Confidence >= 0.70 -> automatically accepted without ambiguity confirmation
    with llm_service._cache_lock():
        llm_service._LLM_SCHEMA_CACHE.clear()

    def high_conf_llm(api_key, model_name, sys_prompt, user_prompt, **kwargs):
        return json.dumps({
            "mappings": [
                {"column": "Stamp_X", "role": "timestamp", "semantic_family": "date_time", "confidence": 0.91, "reason": "valid date"},
                {"column": "Opaque_V1", "role": "target", "semantic_family": "retail", "confidence": 0.84, "reason": "confirmed retail target"},
            ]
        })

    with patch("backend.app.services.llm_service.call_groq_api", side_effect=high_conf_llm):
        schema_high = discover_features_and_resolve_schema(df_low, domain="retail")

    assert schema_high.is_valid
    assert schema_high.target_column == "Opaque_V1"
    assert schema_high.is_ambiguous_target is False
    assert schema_high.semantic_mappings["Opaque_V1"]["requires_confirmation"] is False


def test_ambiguous_targets_and_malformed_llm_fallback():
    """Verify competing ambiguous targets flag selection and malformed LLM JSON falls back cleanly."""
    dates = pd.date_range("2026-05-01", periods=40, freq="D").astype(str)
    df_ambig = pd.DataFrame({
        "Txn_Date": dates,
        "Net_Revenue": [1000.0 + i * 20.0 for i in range(40)],
        "Gross_Amount": [1100.0 + i * 22.0 for i in range(40)],
        "Temp_C": [25.0 + (i % 5) for i in range(40)],
    })

    # Even if Ollama returns malformed garbage JSON, deterministic discovery completes cleanly
    with patch("backend.app.services.llm_service.check_ollama_model_available", return_value=True), patch(
        "backend.app.services.llm_service.call_ollama_api", return_value="{broken_json: ["
    ):
        issues, meta = _schema_issues(df_ambig, "retail", True)

    assert not issues
    assert meta["is_ambiguous_target"] is True
    assert "Net_Revenue" in meta["ambiguous_targets"]
    assert "Gross_Amount" in meta["ambiguous_targets"]
    assert "semantic_mappings" in meta
    assert meta["semantic_mappings"]["Txn_Date"]["role"] == "timestamp"
    assert meta["semantic_mappings"]["Temp_C"]["role"] == "weather"


def test_batched_llm_ollama_fallback_and_profile_dataset_integration():
    """Verify Groq -> Ollama fallback on classify_dataset_columns_llm and profile_dataset exposure."""
    dates = pd.date_range("2026-06-01", periods=40, freq="D").astype(str)
    df = pd.DataFrame({
        "Recorded_Stamp": dates,
        "Electricity_Load_Idx": [350.0 + i * 3.0 for i in range(40)],
        "Ambient_Heat": [28.0 + (i % 4) for i in range(40)],
    })

    ollama_payload = json.dumps({
        "mappings": [
            {"column": "Recorded_Stamp", "role": "timestamp", "semantic_family": "date_time", "confidence": 0.92, "reason": "dates"},
            {"column": "Electricity_Load_Idx", "role": "target", "semantic_family": "power_energy", "confidence": 0.89, "reason": "load metric"},
            {"column": "Ambient_Heat", "role": "weather", "semantic_family": "weather_climate", "confidence": 0.85, "reason": "temperature"},
        ]
    })

    with patch("backend.app.services.llm_service.check_ollama_model_available", return_value=True), patch(
        "backend.app.services.llm_service.call_ollama_api", return_value=ollama_payload
    ) as mock_ollama:
        prof = profile_dataset(df, domain="electricity")

    assert mock_ollama.call_count == 1
    assert prof["suitable"] is True
    assert prof["time_column"] == "Recorded_Stamp"
    assert prof["selected_target"] == "Electricity_Load_Idx"
    assert prof["semantic_mappings"]["Ambient_Heat"]["role"] == "weather"


def test_existing_retail_and_electricity_demo_schemas_remain_intact():
    """Verify canonical demo dataset schemas continue to validate deterministically with zero regressions."""
    dates = pd.date_range("2026-01-01", periods=60, freq="D").astype(str)

    retail_demo = pd.DataFrame({
        "date": dates,
        "sales": [200.0 + (i % 14) * 12.0 + i for i in range(60)],
        "store_id": [f"S_{(i % 3) + 1}" for i in range(60)],
        "city": ["Mumbai" if i % 2 == 0 else "Delhi" for i in range(60)],
        "price": [49.9 + (i % 4) for i in range(60)],
        "is_holiday": [1 if i % 15 == 0 else 0 for i in range(60)],
    })

    elec_demo = pd.DataFrame({
        "date": dates,
        "demand_mw": [170000.0 + i * 250.0 for i in range(60)],
        "temperature": [26.0 + (i % 8) for i in range(60)],
        "humidity": [55.0 + (i % 10) for i in range(60)],
        "wind_speed": [8.0 + (i % 5) for i in range(60)],
        "holiday": [1 if i % 20 == 0 else 0 for i in range(60)],
    })

    with patch("backend.app.services.llm_service.call_groq_api", side_effect=AssertionError("Demo schema should resolve deterministically")), patch(
        "backend.app.services.llm_service.call_ollama_api", side_effect=AssertionError("Demo schema should resolve deterministically")
    ):
        retail_issues, retail_meta = _schema_issues(retail_demo, "retail", True)
        elec_issues, elec_meta = _schema_issues(elec_demo, "electricity", True)

    assert not retail_issues
    assert retail_meta["target"] == "sales"
    assert retail_meta["time_column"] == "date"
    assert retail_meta["semantic_mappings"]["store_id"]["role"] == "identifier"
    assert retail_meta["semantic_mappings"]["city"]["role"] == "geographic"

    assert not elec_issues
    assert elec_meta["target"] == "demand_mw"
    assert elec_meta["time_column"] == "date"
    assert elec_meta["semantic_mappings"]["temperature"]["role"] == "weather"
    assert elec_meta["semantic_mappings"]["holiday"]["role"] == "calendar"
