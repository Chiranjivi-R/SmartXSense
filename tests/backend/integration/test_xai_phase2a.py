"""Phase 2A targeted backend tests for minimal XAI improvements."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from backend.app import create_app
from backend.app.services.ml_service import (
    MLError,
    explain_service,
    generate_xai_narrative_service,
)
from ml_engine.explainability.forecast_explainer import (
    ExplainabilityError,
    ForecastExplainer,
)


def test_shap_global_unchanged_and_non_negative():
    res = explain_service(
        {
            "domain": "retail",
            "model": "random_forest",
            "dataset_id": "demo_retail",
            "explanation_type": "global",
            "method": "shap",
        }
    )
    assert res["explanation_status"] == "success"
    assert res["explanation_type"] == "global"
    assert res["method"] == "shap"
    assert res["features"]
    assert all(float(f["importance"]) >= 0.0 for f in res["features"])
    assert res["feature_importance"]
    nl = res["natural_language_explanation"].lower()
    assert "overall feature influence" in nl
    assert "magnitude only, not direction" in nl
    assert "positive contribution" not in nl
    assert "plays an important predictive role" not in nl


def test_shap_local_signed_nl_timestamp_actual_and_no_cache_overwrite():
    with patch("ml_engine.models.forecast_cache.update_forecast_cache_explanation") as mock_cache:
        res = explain_service(
            {
                "domain": "retail",
                "model": "xgboost",
                "dataset_id": "demo_retail",
                "explanation_type": "local",
                "method": "shap",
                "sample_index": 2,
            }
        )
    mock_cache.assert_not_called()
    assert res["explanation_status"] == "success"
    assert res["explanation_type"] == "local"
    assert res["sample_index"] == 2
    assert res["sample_count"] > 2
    assert "timestamp" in res and res["timestamp"]
    assert "actual_value" in res
    assert isinstance(res["shap_contributions"], dict) and res["shap_contributions"]
    assert any(float(v) != 0.0 for v in res["shap_contributions"].values())
    assert res["features"]
    nl = res["natural_language_explanation"]
    assert "For this prediction (" in nl
    assert ("pushes the prediction higher" in nl or "pushes the prediction lower" in nl or "near-zero impact" in nl)
    assert "driven by historical target trends" not in nl


def test_lime_local_signed_nl_timestamp_actual_and_no_cache_overwrite():
    with patch("ml_engine.models.forecast_cache.update_forecast_cache_explanation") as mock_cache:
        res = explain_service(
            {
                "domain": "retail",
                "model": "random_forest",
                "dataset_id": "demo_retail",
                "explanation_type": "local",
                "method": "lime",
                "sample_index": 1,
            }
        )
    mock_cache.assert_not_called()
    assert res["explanation_status"] == "success"
    assert res["method"] == "lime"
    assert res["explanation_type"] == "local"
    assert res["sample_index"] == 1
    assert "timestamp" in res and res["timestamp"]
    assert "actual_value" in res
    assert isinstance(res["feature_attributions"], list) and res["feature_attributions"]
    assert res["features"]
    nl = res["natural_language_explanation"]
    assert "For this prediction (" in nl
    assert ("pushes the prediction higher" in nl or "pushes the prediction lower" in nl or "near-zero impact" in nl)
    assert "driven by historical target trends" not in nl


def test_hybrid_local_shap_returns_signed_contributions():
    res = explain_service(
        {
            "domain": "retail",
            "model": "hybrid",
            "dataset_id": "demo_retail",
            "explanation_type": "local",
            "method": "shap",
            "sample_index": 0,
        }
    )
    assert res["explanation_status"] == "success"
    assert res["model"] == "hybrid"
    assert res["explanation_type"] == "local"
    assert res["shap_contributions"]
    assert res["local_attributions"]
    assert res["features"]
    assert "timestamp" in res and res["timestamp"]
    assert "actual_value" in res
    assert "Hybrid ensemble combines" in res["natural_language_explanation"]


def test_unsupported_lime_combinations_raise_structured_errors():
    for bad_payload in (
        {"domain": "retail", "model": "hybrid", "dataset_id": "demo_retail", "explanation_type": "local", "method": "lime"},
        {"domain": "retail", "model": "lstm", "dataset_id": "demo_retail", "explanation_type": "local", "method": "lime"},
        {"domain": "retail", "model": "random_forest", "dataset_id": "demo_retail", "explanation_type": "global", "method": "lime"},
    ):
        with pytest.raises(MLError) as exc:
            explain_service(bad_payload)
        assert exc.value.code == 400

    # Also verify ForecastExplainer itself refuses fabricated LIME values
    class _Dummy:
        pass

    explainer = ForecastExplainer(_Dummy(), model_name="hybrid")
    with pytest.raises(ExplainabilityError):
        explainer.explain_local(pd.DataFrame({"timestamp": ["2024-01-01"], "sales": [10]}), sample_index=0, method="lime")


def test_ai_narrative_uses_attributions_without_rerunning_forecast():
    fake_llm = {
        "provider": "deterministic",
        "model": "local_template",
        "explanation": "Stubbed narrative for testing.",
        "structured_summary": {"headline": "Stubbed"},
    }
    payload = {
        "domain": "retail",
        "model": "xgboost",
        "dataset_id": "demo_retail",
        "method": "shap",
        "explanation_type": "local",
        "sample_index": 2,
        "timestamp": "2024-01-03",
        "features": [
            {"feature": "lag_7", "contribution": 12.5},
            {"feature": "customer_email", "contribution": 99.0},
            {"feature": "customer_id", "contribution": 50.0},
            {"feature": "rolling_mean_7", "contribution": -4.2},
        ],
    }

    with patch("backend.app.services.ml_service.forecast_service") as mock_fc, \
         patch("backend.app.services.llm_service.generate_xai_narrative", return_value=fake_llm) as mock_llm:
        result = generate_xai_narrative_service(payload)

    mock_fc.assert_not_called()
    mock_llm.assert_called_once()
    ctx = mock_llm.call_args.args[0]
    feat_names = [f["feature"] for f in ctx["shap_features"]]
    assert "lag_7" in feat_names
    assert "customer_id" not in feat_names
    assert result["explanation"] == "Stubbed narrative for testing."

    app = create_app()
    client = app.test_client()
    with patch("backend.app.services.ml_service.forecast_service") as mock_fc2, \
         patch("backend.app.services.llm_service.generate_xai_narrative", return_value=fake_llm):
        resp = client.post("/api/v1/explainability/narrative", json=payload)
    mock_fc2.assert_not_called()
    assert resp.status_code == 200
    assert resp.get_json()["data"]["explanation"] == "Stubbed narrative for testing."


def test_xai_narrative_plain_text_grounding_global_local_and_lime():
    """Verify 6-8 sentence plain-text narratives respect Global magnitude vs Local signed rules."""
    import re
    from backend.app.services.llm_service import (
        _strip_narrative_markdown,
        generate_deterministic_xai_narrative,
    )

    # Markdown/emoji sanitizer
    cleaned = _strip_narrative_markdown("### Heading\n**Bold** *italic* lag_7 🚀")
    assert "#" not in cleaned and "*" not in cleaned and "🚀" not in cleaned
    assert "lag_7" in cleaned

    # Global SHAP narrative: magnitude only, no higher/lower claims
    global_ctx = {
        "domain": "electricity",
        "target": "demand_mw",
        "selected_model": "xgboost",
        "method": "shap",
        "explanation_type": "global",
        "shap_features": [
            {"feature": "lag_24", "importance": 120.0, "share_pct": 50.0},
            {"feature": "rolling_mean_24", "importance": 60.0, "share_pct": 25.0},
            {"feature": "hour", "importance": 36.0, "share_pct": 15.0},
            {"feature": "day_of_week", "importance": 24.0, "share_pct": 10.0},
        ],
    }
    global_text = generate_deterministic_xai_narrative(global_ctx)
    global_sentences = [s for s in re.split(r"(?<=[.!?])\s+", global_text.strip()) if s]
    assert 6 <= len(global_sentences) <= 8
    assert "#" not in global_text and "*" not in global_text
    assert "lag_24" in global_text and "50.0%" in global_text
    lower_g = global_text.lower()
    assert "pushes higher" not in lower_g and "pushes lower" not in lower_g
    assert "positive contribution" not in lower_g and "negative contribution" not in lower_g

    # Local SHAP narrative: signed direction required
    local_shap_ctx = {
        "domain": "retail",
        "target": "sales",
        "selected_model": "random_forest",
        "method": "shap",
        "explanation_type": "local",
        "timestamp": "2024-02-07",
        "prediction": 85.5,
        "shap_features": [
            {"feature": "lag_7", "contribution": 12.5, "importance": 12.5},
            {"feature": "rolling_mean_7", "contribution": -6.2, "importance": -6.2},
            {"feature": "is_weekend", "contribution": 3.1, "importance": 3.1},
        ],
    }
    local_text = generate_deterministic_xai_narrative(local_shap_ctx)
    local_sentences = [s for s in re.split(r"(?<=[.!?])\s+", local_text.strip()) if s]
    assert 5 <= len(local_sentences) <= 8
    assert "#" not in local_text and "*" not in local_text
    assert "lag_7" in local_text and "+12.5000" in local_text and "higher" in local_text.lower()
    assert "rolling_mean_7" in local_text and "-6.2000" in local_text and "downward" in local_text.lower()

    # LIME Local narrative: rule strings & actual signs
    lime_ctx = {
        "domain": "retail",
        "target": "sales",
        "selected_model": "random_forest",
        "method": "lime",
        "explanation_type": "local",
        "timestamp": "2024-02-07",
        "prediction": 85.5,
        "shap_features": [
            {"feature": "lag_7 > 50.0", "contribution": -4.25, "importance": -4.25},
            {"feature": "temperature > 25.0", "contribution": 2.1, "importance": 2.1},
        ],
    }
    lime_text = generate_deterministic_xai_narrative(lime_ctx)
    assert "#" not in lime_text and "*" not in lime_text
    assert "lag_7 > 50.0" in lime_text and "lower" in lime_text.lower()
    assert "temperature > 25.0" in lime_text and "+2.1000" in lime_text


def test_xai_narrative_all_six_modes_and_provider_fallback_honesty():
    """Verify all 6 method/view combinations produce distinct narratives and never misreport GROQ."""
    from backend.app.services.llm_service import (
        generate_deterministic_xai_narrative,
        generate_xai_narrative,
    )

    combos = [
        ("shap", "global", "individual", [{"feature": "lag_24", "importance": 100.0, "share_pct": 60.0}, {"feature": "hour", "importance": 66.7, "share_pct": 40.0}]),
        ("shap", "global", "groups", [{"feature": "Historical Demand", "importance": 120.0, "share_pct": 70.0, "member_features": ["lag_24", "rolling_mean_24"]}, {"feature": "Calendar", "importance": 51.4, "share_pct": 30.0, "member_features": ["hour", "day_of_week"]}]),
        ("shap", "local", "individual", [{"feature": "lag_24", "contribution": 45.2, "importance": 45.2}, {"feature": "hour", "contribution": -18.5, "importance": -18.5}]),
        ("shap", "local", "groups", [{"feature": "Historical Demand", "contribution": 30.0, "importance": 30.0, "member_features": ["lag_24", "lag_1"]}, {"feature": "Calendar", "contribution": -12.0, "importance": -12.0, "member_features": ["hour"]}]),
        ("lime", "local", "individual", [{"feature": "lag_24 > 500", "contribution": -22.1, "importance": -22.1}, {"feature": "hour <= 12", "contribution": 10.4, "importance": 10.4}]),
        ("lime", "local", "groups", [{"feature": "Historical Demand", "contribution": -22.1, "importance": -22.1, "member_features": ["lag_24"]}, {"feature": "Calendar", "contribution": 10.4, "importance": 10.4, "member_features": ["hour"]}]),
    ]

    outputs = []
    for method, exp_type, view_mode, feats in combos:
        text = generate_deterministic_xai_narrative({
            "domain": "electricity",
            "target": "demand_mw",
            "selected_model": "xgboost",
            "method": method,
            "explanation_type": exp_type,
            "view_mode": view_mode,
            "timestamp": "2024-02-07 10:00:00",
            "prediction": 1520.5,
            "shap_features": feats,
        })
        assert "#" not in text and "*" not in text
        if exp_type == "global":
            assert "pushes the prediction higher" not in text.lower()
            assert "pushes the prediction lower" not in text.lower()
        if view_mode == "groups":
            assert "Historical Demand" in text
            assert "group" in text.lower() or "category" in text.lower()
        outputs.append(text)

    # All 6 combinations must produce distinct narratives
    assert len(set(outputs)) == 6

    # Provider honesty: when Groq fails & Ollama fails, provider must be 'deterministic' (never 'groq')
    with patch("backend.app.services.llm_service._get_config_var", side_effect=lambda k, d=None: "mock_key" if k == "GROQ_API_KEY" else d), \
         patch("backend.app.services.llm_service.call_groq_api", return_value=None), \
         patch("backend.app.services.llm_service.check_ollama_model_available", return_value=False):
        res = generate_xai_narrative({
            "domain": "electricity",
            "target": "demand_mw",
            "selected_model": "xgboost",
            "method": "shap",
            "explanation_type": "global",
            "view_mode": "groups",
            "shap_features": combos[1][3],
        })
    assert res["provider"] == "deterministic"
    assert res["fallback_used"] is True
    assert "groq_unavailable_or_rate_limited" in (res["fallback_reason"] or "")

    # Provider honesty: when Groq fails & Ollama succeeds with disable_think=True, provider must be 'ollama'
    with patch("backend.app.services.llm_service._get_config_var", side_effect=lambda k, d=None: "mock_key" if k == "GROQ_API_KEY" else d), \
         patch("backend.app.services.llm_service.call_groq_api", return_value=None), \
         patch("backend.app.services.llm_service.check_ollama_model_available", return_value=True), \
         patch("backend.app.services.llm_service.call_ollama_api", return_value="Ollama narrative text.") as mock_ol:
        res_ol = generate_xai_narrative({
            "domain": "electricity",
            "target": "demand_mw",
            "selected_model": "xgboost",
            "method": "shap",
            "explanation_type": "global",
            "view_mode": "individual",
            "shap_features": combos[0][3],
        })
    assert res_ol["provider"] == "ollama"
    assert res_ol["fallback_used"] is True
    assert mock_ol.call_args.kwargs.get("disable_think") is True

    # Provider honesty: when Groq succeeds, provider must be 'groq' and fallback_used False
    with patch("backend.app.services.llm_service._get_config_var", side_effect=lambda k, d=None: "mock_key" if k == "GROQ_API_KEY" else d), \
         patch("backend.app.services.llm_service.call_groq_api", return_value="Groq narrative text.") as mock_gr:
        res_gr = generate_xai_narrative({
            "domain": "electricity",
            "target": "demand_mw",
            "selected_model": "xgboost",
            "method": "shap",
            "explanation_type": "global",
            "view_mode": "individual",
            "shap_features": combos[0][3],
        })
    assert res_gr["provider"] == "groq"
    assert res_gr["fallback_used"] is False
    assert res_gr["fallback_reason"] is None
    assert mock_gr.called


def test_pii_filtered_from_lime_feature_attributions_rules():
    """Verify forbidden PII/identifier tokens cannot leak through LIME rule strings."""
    from backend.app.services.ml_service import clear_explain_cache
    clear_explain_cache()
    mocked_lime = {
        "explanation_type": "local",
        "method": "lime",
        "model": "random_forest",
        "sample_index": 0,
        "prediction": 42.0,
        "intercept": 30.0,
        "feature_attributions": [
            {"rule": "customer_id <= 123.0", "weight": 8.5},
            {"rule": "10.0 < Customer Name <= 20.0", "weight": -4.1},
            {"rule": "order_id > 9", "weight": 3.0},
            {"rule": "lag_7 <= 50.0", "weight": 6.2},
        ],
        "features": [
            {"feature": "customer_id <= 123.0", "importance": 8.5, "contribution": 8.5},
            {"feature": "lag_7 <= 50.0", "importance": 6.2, "contribution": 6.2},
        ],
        "explanation_status": "success",
    }
    with patch.object(ForecastExplainer, "explain_local", return_value=mocked_lime):
        res = explain_service(
            {
                "domain": "retail",
                "model": "random_forest",
                "dataset_id": "demo_retail",
                "explanation_type": "local",
                "method": "lime",
                "sample_index": 0,
            }
        )
    rules = [item["rule"] for item in res["feature_attributions"]]
    assert rules == ["lag_7 <= 50.0"]
    feat_names = [item["feature"] for item in res["features"]]
    assert feat_names == ["lag_7 <= 50.0"]
    assert res["forbidden_features_count"] >= 1


def test_pii_filtered_from_hybrid_local_shap_responses():
    """Verify forbidden PII/identifier fields cannot leak through Hybrid Local SHAP outputs."""
    from backend.app.services.ml_service import clear_explain_cache
    clear_explain_cache()
    class _FakeExplainer:
        def explain_local(self, eval_df, sample_index=0):
            return {
                "base_value": 10.0,
                "prediction": 25.0,
                "shap_contributions": {
                    "customer_id": 12.0,
                    "postal_code": -5.0,
                    "lag_7": 8.0,
                    "rolling_mean_7": -2.0,
                },
            }

    with patch("backend.app.services.ml_service.ShapTreeExplainer", return_value=_FakeExplainer()):
        res = explain_service(
            {
                "domain": "retail",
                "model": "hybrid",
                "dataset_id": "demo_retail",
                "explanation_type": "local",
                "method": "shap",
                "sample_index": 0,
            }
        )
    for dict_key in ("feature_importance", "shap_contributions", "local_attributions"):
        keys = set(res[dict_key].keys())
        assert "customer_id" not in keys
        assert "postal_code" not in keys
        assert "lag_7" in keys
    for list_key in ("features", "top_positive_contributors", "top_negative_contributors"):
        names = {item["feature"] for item in res[list_key]}
        assert "customer_id" not in names
        assert "postal_code" not in names
    assert res["forbidden_features_count"] >= 2


def test_lime_background_cap_at_2000_rows_preserves_sample_alignment():
    """Verify >2,000-row train_df is capped to tail(2000) without shifting eval_df or sample_index."""
    train_df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=2500, freq="D"),
        "sales": range(2500),
        "lag_7": range(2500),
    })
    eval_df = pd.DataFrame({
        "timestamp": pd.date_range("2026-11-05", periods=5, freq="D"),
        "sales": [10, 20, 30, 40, 50],
        "lag_7": [1, 2, 3, 4, 5],
    })
    captured = {}

    class _FakeLime:
        def __init__(self, forecaster, train_df):
            captured["train_rows"] = len(train_df)
            captured["first_ts"] = train_df["timestamp"].iloc[0]
            captured["last_ts"] = train_df["timestamp"].iloc[-1]

        def explain_local(self, df, sample_index=0):
            captured["eval_rows"] = len(df)
            captured["sample_index"] = sample_index
            return {
                "explanation_type": "local",
                "method": "lime",
                "sample_index": sample_index,
                "prediction": 20.0,
                "intercept": 15.0,
                "feature_attributions": [{"rule": "lag_7 > 1", "weight": 5.0}],
            }

    class _Dummy:
        pass

    explainer = ForecastExplainer(_Dummy(), model_name="random_forest")
    with patch("ml_engine.explainability.forecast_explainer.LimeTabularExplainer", _FakeLime):
        res = explainer.explain_local(eval_df, sample_index=3, method="lime", train_df=train_df)

    assert captured["train_rows"] == 2000
    assert captured["first_ts"] == train_df["timestamp"].iloc[500]
    assert captured["last_ts"] == train_df["timestamp"].iloc[-1]
    assert captured["eval_rows"] == 5
    assert captured["sample_index"] == 3
    assert res["background_sample_count"] == 2000
    assert res["timestamp"] == str(eval_df.iloc[3]["timestamp"])
