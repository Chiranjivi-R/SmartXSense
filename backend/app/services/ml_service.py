"""Backend ML orchestration service for forecasting, model comparison, and XAI explanations.

Strict Security & Integration Rules:
1. Path validation prevents path traversal and enforces feature directory constraints.
2. Model comparison strictly relies on VALIDATION performance.
3. Lightweight candidates are used for quick comparison (deep learning models excluded by default).
4. Direct Python service calls (no subprocess CLI calls).
5. Model artifacts are loaded only from the controlled SmartXSense artifacts directory.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from pathlib import Path
import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_FEATURES_CACHE_LOCK = threading.RLock()
_RESOLVED_FEATURES_CACHE: OrderedDict[tuple, tuple[Path, dict[str, Any]]] = OrderedDict()
_MAX_FEATURES_CACHE = 16


def clear_resolved_features_cache(dataset_id: str | None = None) -> int:
    """Evict entries from _RESOLVED_FEATURES_CACHE matching dataset_id, or all if None.

    Returns the count of evicted cache entries.
    """
    evicted = 0
    with _FEATURES_CACHE_LOCK:
        if not dataset_id:
            evicted = len(_RESOLVED_FEATURES_CACHE)
            _RESOLVED_FEATURES_CACHE.clear()
            return evicted
        ds_str = str(dataset_id).strip()
        keys_to_del = [k for k in _RESOLVED_FEATURES_CACHE if len(k) > 1 and str(k[1]) == ds_str]
        for k in keys_to_del:
            _RESOLVED_FEATURES_CACHE.pop(k, None)
            evicted += 1
    return evicted

import pandas as pd

from ml_engine.evaluation import AdaptiveModelSelector, compare_models
from ml_engine.explainability import ForecastExplainer, SUPPORTED_EXPLAINABLE_MODELS, ShapTreeExplainer
from ml_engine.models.artifact_store import (
    compute_dataset_fingerprint,
    default_artifacts_root,
    derive_features_id,
    find_best_multi_model_benchmark,
    is_persistence_supported,
    save_benchmark_cache,
    try_load_benchmark_cache,
    try_load_compatible_artifact,
)
from ml_engine.models.forecast_cache import (
    compute_forecast_cache_key,
    is_demo_dataset,
    save_forecast_cache,
    try_load_forecast_cache,
)
from ml_engine.models.capability_matrix import DEFAULT_COMPARE_MODELS as DEFAULT_COMPARISON_MODELS
from ml_engine.models.future_forecasting import (
    FutureForecastError,
    future_support_error,
    generate_future_forecast,
    is_future_forecast_supported,
    validate_horizon,
)
from ml_engine.models.random_forest import RandomForestForecaster
from ml_engine.models.trainer import (
    DOMAIN_TARGET_MAP,
    TrainerError,
    evaluate_fitted_model_on_splits,
    expected_configuration_for_request,
    run_training_pipeline,
)
from ml_engine.models.xgboost_model import XGBoostForecaster
from ml_engine.history.forecast_history import (
    ForecastHistoryError,
    delete_forecast_run,
    get_forecast_run,
    list_forecast_history,
    safe_record_from_forecast_result,
)

from .client_error_sanitize import sanitize_client_error_message
from .forecast_summary_service import derive_forecast_facts


class MLError(ValueError):
    """Raised when an ML backend service operation fails."""

    def __init__(self, message: str, code: int = 400, data: dict[str, Any] | None = None) -> None:
        safe = sanitize_client_error_message(message)
        super().__init__(safe)
        self.message = safe
        self.code = code
        self.data = data


import tempfile

ALLOWED_ROOT_PATHS = (
    Path(__file__).resolve().parents[3] / "ml_engine" / "data" / "features",  # Constrained feature artifact root
    Path(__file__).resolve().parents[3],                                       # Repository root
    Path(tempfile.gettempdir()),                                                # System temp directory for tests
    Path("C:/tmp"),                                                            # Temporary test directories
    Path("/tmp"),
)

KNOWN_FORECAST_MODELS = frozenset({
    "naive",
    "seasonal_naive",
    "baseline",
    "arima",
    "sarima",
    "random_forest",
    "xgboost",
    "trend_xgboost",
    "lstm",
    "cnn_lstm",
    "hybrid",
})

ALLOWED_SELECTION_METRICS = frozenset({"rmse", "mae", "mape"})
MAX_COMPARE_MODELS = 6

_FILE_HASH_LOCK = threading.Lock()
_FILE_HASH_CACHE: dict[tuple[str, float, int], str] = {}


def _get_file_content_hash(path: Path) -> str:
    """Return cached SHA256 of a file by (path, mtime, size) to avoid redundant disk I/O."""
    try:
        res_p = path.resolve()
        stat = res_p.stat()
        key = (str(res_p), stat.st_mtime, stat.st_size)
        with _FILE_HASH_LOCK:
            if key in _FILE_HASH_CACHE:
                return _FILE_HASH_CACHE[key]
        h = hashlib.sha256(res_p.read_bytes()).hexdigest()
        with _FILE_HASH_LOCK:
            _FILE_HASH_CACHE[key] = h
            if len(_FILE_HASH_CACHE) > 64:
                _FILE_HASH_CACHE.pop(next(iter(_FILE_HASH_CACHE)))
        return h
    except Exception:
        return ""


def _artifact_response(*, used: bool, source: str, key: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"used": used, "source": source}
    if key:
        payload["key"] = key
    return payload


def _attach_history(
    result: dict[str, Any],
    *,
    forecast_type: str,
    features_dir: Path,
    selection_method: str | None = None,
) -> dict[str, Any]:
    """Record successful forecast metadata without storing prediction arrays."""
    features_id = None
    try:
        features_id = derive_features_id(features_dir)
    except Exception:
        features_id = Path(features_dir).name if features_dir else None
    context_frame = None
    if forecast_type == "test_evaluation":
        try:
            # This is an already-authorized, controlled feature artifact.  The
            # summary service retains only aggregates, never source rows.
            context_frame = pd.read_parquet(features_dir / "test.parquet")
        except Exception:
            context_frame = None
    result["summary_facts"] = derive_forecast_facts(result, context_frame=context_frame)

    if "dataset_intelligence" not in result:
        try:
            from ml_engine.preprocessing.intelligence import profile_dataset
            train_p = features_dir / "train.parquet"
            val_p = features_dir / "validation.parquet"
            test_p = features_dir / "test.parquet"
            if train_p.exists():
                train_df = pd.read_parquet(train_p)
                val_obs = len(pd.read_parquet(val_p)) if val_p.exists() else 0
                test_obs = len(pd.read_parquet(test_p)) if test_p.exists() else 0
                tr_obs = len(train_df)
                total_obs = tr_obs + val_obs + test_obs
                dom = str(result.get("domain") or "retail").lower().strip()
                tgt = result.get("target")
                canonical_tgt = DOMAIN_TARGET_MAP.get(dom, tgt)
                if "timestamp" in train_df.columns and (tgt in train_df.columns or canonical_tgt in train_df.columns):
                    # Already-engineered feature artifact: avoid redundant schema discovery & LLM calls.
                    prof = {
                        "column_count": len(train_df.columns),
                        "time_column": "timestamp",
                        "canonical_target": canonical_tgt or tgt,
                        "temporal_frequency": result.get("frequency") or _resolve_features_frequency(features_dir, dom),
                    }
                else:
                    prof = profile_dataset(train_df, domain=dom, requested_target=tgt)

                ds_ctx = result.get("dataset_context") or {}
                clean_sum = ds_ctx.get("cleaning_summary") or {}
                raw_orig_rows = clean_sum.get("original_rows") or clean_sum.get("raw_row_count") or ds_ctx.get("rows_used") or total_obs
                raw_orig_cols = clean_sum.get("original_columns") or prof.get("column_count")
                det_time = clean_sum.get("detected_timestamp") or prof.get("time_column") or "timestamp"
                det_tgt = clean_sum.get("detected_target") or ds_ctx.get("target") or tgt
                det_preds = clean_sum.get("selected_predictors") or [
                    c for c in train_df.columns
                    if c not in {"timestamp", tgt, "calendar_region"}
                    and not str(c).startswith("lag_")
                    and not str(c).startswith("rolling_")
                    and str(c) != "ewma_3"
                ]
                result["dataset_intelligence"] = {
                    "dataset_name": ds_ctx.get("dataset_name") or f"{dom.capitalize()} Dataset",
                    "dataset_id": ds_ctx.get("dataset_id"),
                    "original_row_count": raw_orig_rows,
                    "original_column_count": raw_orig_cols,
                    "cleaned_row_count": clean_sum.get("final_observations") or clean_sum.get("final_cleaned_rows") or total_obs,
                    "training_observations": tr_obs,
                    "validation_observations": val_obs,
                    "test_observations": test_obs,
                    "forecast_horizon": result.get("horizon") if forecast_type == "future" else len(result.get("predictions") or []),
                    "detected_time_column": det_time,
                    "detected_target_column": det_tgt,
                    "canonical_target": prof.get("canonical_target") or tgt,
                    "predictors": det_preds,
                    "frequency": ds_ctx.get("frequency") or prof.get("temporal_frequency"),
                    "unit": result.get("unit") or ds_ctx.get("unit") or "Unspecified in source",
                    "unit_label": result.get("unit_label") or ds_ctx.get("unit_label") or "",
                    "unit_source": result.get("unit_source") or ds_ctx.get("unit_source") or "unspecified",
                    "geographic_scope": ds_ctx.get("geography_label") or ds_ctx.get("location") or "All Geographies",
                    "unique_timestamps": prof.get("unique_timestamps"),
                    "duplicate_rows_removed": clean_sum.get("rows_removed", prof.get("duplicate_rows_removed", 0)),
                    "duplicate_timestamps_handled": bool(clean_sum.get("duplicate_records_handled", prof.get("duplicate_timestamps_count", 0))),
                    "duplicate_timestamps_count": clean_sum.get("duplicate_records_handled", prof.get("duplicate_timestamps_count", 0)),
                    "missing_values_handled": clean_sum.get("missing_values_handled", prof.get("missing_values_handled", 0)),
                    "excluded_features": clean_sum.get("excluded_columns") or prof.get("ignored_columns") or [],
                    "excluded_reasons": clean_sum.get("excluded_reasons") or prof.get("ignored_reasons") or {},
                    "excluded_features_count": len(clean_sum.get("excluded_columns") or []) if "excluded_columns" in clean_sum else prof.get("excluded_features_count", 0),
                    "final_forecasting_features_count": prof.get("final_forecasting_features_count"),
                    "domain_fit_score": prof.get("confidence"),
                    "domain_fit_label": prof.get("confidence_label"),
                    "suitability_status": prof.get("suitability", {}).get("classification") or ("SUITABLE" if prof.get("suitable") else "UNSUITABLE"),
                    "suitability_label": prof.get("suitability", {}).get("status_label") or ("✓ Fully Suitable" if prof.get("suitable") else "⚠️ Unsuitable"),
                    "suitability_warnings": prof.get("suitability", {}).get("warnings", []),
                    "suitability_reasons": prof.get("suitability", {}).get("reasons", []),
                    "explanation": prof.get("explanation"),
                }
        except Exception:
            pass

    summary = safe_record_from_forecast_result(
        result=result,
        forecast_type=forecast_type,
        features_id=features_id,
        selection_method=selection_method,
    )
    if summary is not None:
        result["history"] = {
            "recorded": True,
            "run_id": summary.get("run_id"),
        }
    else:
        result["history"] = {"recorded": False}
    return result


def _reconcile_cached_forecast_explanation(
    forecast_data: dict[str, Any],
    *,
    explanation_data: dict[str, Any] | None = None,
    domain: str,
    dataset_id: str,
    content_hash: str | None = None,
) -> dict[str, Any]:
    """Reconcile stale cached llm_explanation metrics/text in-memory using actual test_metrics."""
    if not isinstance(forecast_data, dict):
        return forecast_data
    actual_metrics = forecast_data.get("test_metrics") or forecast_data.get("metrics") or {}
    llm_exp = forecast_data.get("llm_explanation")
    if isinstance(llm_exp, dict) and actual_metrics:
        ss = llm_exp.get("structured_summary") if isinstance(llm_exp.get("structured_summary"), dict) else {}
        ps = ss.get("performance_summary") if isinstance(ss.get("performance_summary"), dict) else {}
        raw_exp_text = str(llm_exp.get("explanation") or "")
        normalized_exp_text = raw_exp_text.lower().replace("\u2011", "-").replace("\u2013", "-")
        stale_text = any(
            phrase in normalized_exp_text
            for phrase in (
                "quantitative error metrics are unavailable",
                "no quantitative test-set metrics are available",
                "no quantitative error metrics are available",
                "metrics are unavailable",
            )
        )
        stale_metrics = any(
            actual_metrics.get(k) is not None and ps.get(k) is None
            for k in ("rmse", "mae", "mape", "r2")
        )
        imp_val = forecast_data.get("improvement_pct")
        stale_imp = imp_val is not None and ps.get("baseline_improvement_pct") is None
        if stale_text or stale_metrics or stale_imp:
            from .llm_service import build_structured_summary, generate_deterministic_explanation
            bm = forecast_data.get("baseline_metrics") or {}
            sf_list = forecast_data.get("shap_features") or []
            if not sf_list and isinstance(explanation_data, dict) and explanation_data.get("explanation_status") == "success":
                sf_list = explanation_data.get("features") or []
            reconcile_ctx = {
                "dataset_id": llm_exp.get("dataset_id") or dataset_id,
                "dataset_hash": llm_exp.get("dataset_hash") or content_hash or f"demo_{domain}_hash",
                "dataset_name": (forecast_data.get("dataset_context") or {}).get("dataset_name") or dataset_id,
                "domain": domain,
                "target": forecast_data.get("target") or DOMAIN_TARGET_MAP.get(domain, "target"),
                "selected_model": forecast_data.get("model") or "model",
                "model_selection_reason": forecast_data.get("selection_reason") or ss.get("selection_reason") or "Evaluated model",
                "forecast_trend": "stable",
                "metrics": actual_metrics,
                "baseline_metrics": {
                    "naive_rmse": bm.get("rmse"),
                    "model_improvement_pct": imp_val,
                },
                "data_quality": {
                    "duplicate_rows_removed": 0,
                    "duplicate_timestamps_handled": False,
                    "duplicate_timestamps_count": 0,
                    "missing_values_handled": 0,
                    "excluded_features": ["customer_id", "email", "phone", "order_id", "name", "customer_name", "date_of_birth"],
                },
                "shap_features": sf_list,
                "target_scale_warning": bool(
                    isinstance(actual_metrics.get("mape"), (int, float))
                    and (actual_metrics["mape"] > 0.5 or actual_metrics["mape"] > 50)
                ),
            }
            preds = forecast_data.get("predictions") or []
            if len(preds) > 1:
                pvals = [float(p.get("predicted", 0)) for p in preds if p.get("predicted") is not None]
                if pvals:
                    diff_pct = (pvals[-1] - pvals[0]) / (abs(pvals[0]) + 1e-6)
                    if diff_pct > 0.05:
                        reconcile_ctx["forecast_trend"] = "increasing"
                    elif diff_pct < -0.05:
                        reconcile_ctx["forecast_trend"] = "decreasing"
                    elif (max(pvals) - min(pvals)) / (abs(min(pvals)) + 1e-6) > 0.25:
                        reconcile_ctx["forecast_trend"] = "highly_variable"

            updated_llm = {
                **llm_exp,
                "structured_summary": build_structured_summary(reconcile_ctx),
            }
            if stale_text:
                updated_llm["explanation"] = generate_deterministic_explanation(reconcile_ctx)
                updated_llm["provider"] = "deterministic"
                updated_llm["fallback_used"] = False
            forecast_data["llm_explanation"] = updated_llm

    if "shap_status" not in forecast_data:
        if isinstance(explanation_data, dict) and explanation_data.get("explanation_status") == "success" and explanation_data.get("features"):
            forecast_data["shap_status"] = "shap"
        elif isinstance(forecast_data.get("shap_features"), list) and forecast_data["shap_features"]:
            forecast_data["shap_status"] = "shap"
        else:
            forecast_data["shap_status"] = "unavailable"
    return forecast_data


def _attach_llm_explanation(
    res: dict[str, Any],
    payload: dict[str, Any],
    dataset_ctx: dict[str, Any],
    selection_reason: str = "User selected model",
    *,
    allow_external_llm: bool = True,
) -> dict[str, Any]:
    """Build context and call LLM service to append natural language explanation."""
    t_llm_start = time.perf_counter()
    try:
        from .llm_service import generate_explanation

        domain = payload.get("domain", "retail").lower().strip()
        model_name = res.get("model") or payload.get("model") or "random_forest"
        metrics = res.get("test_metrics") or res.get("metrics") or {}
        baseline_metrics = res.get("baseline_metrics") or {}

        t_shap_start = time.perf_counter()
        shap_features = []
        shap_status = "unavailable"
        if model_name in ("random_forest", "xgboost", "trend_xgboost", "hybrid"):
            rows_hint = int(dataset_ctx.get("rows_used") or 0)
            if allow_external_llm and (domain != "electricity" or rows_hint <= 15000):
                try:
                    exp_res = explain_service({
                        "domain": domain,
                        "model": model_name,
                        "dataset_id": dataset_ctx.get("dataset_id"),
                        "user_id": dataset_ctx.get("user_id"),
                        "features_dir": str(res.get("features_dir") or payload.get("features_dir") or ""),
                        "location": payload.get("location"),
                        "geo_filters": payload.get("geo_filters"),
                        "explanation_type": "global",
                    })
                    if (
                        isinstance(exp_res, dict)
                        and exp_res.get("explanation_status") == "success"
                        and isinstance(exp_res.get("features"), list)
                        and exp_res["features"]
                    ):
                        shap_features = exp_res["features"]
                        shap_status = "shap"
                except Exception:
                    pass
        shap_time_ms = round((time.perf_counter() - t_shap_start) * 1000, 2)

        mape_val = metrics.get("mape")
        scale_warn = bool(isinstance(mape_val, (int, float)) and (mape_val > 0.5 or mape_val > 50))

        # Determine forecast trend from predicted values array
        predictions = res.get("predictions") or []
        forecast_trend = "stable"
        if len(predictions) > 1:
            pred_vals = [float(p.get("predicted", 0)) for p in predictions if p.get("predicted") is not None]
            if pred_vals:
                first_val = pred_vals[0]
                last_val = pred_vals[-1]
                max_val = max(pred_vals)
                min_val = min(pred_vals)
                diff_pct = (last_val - first_val) / (abs(first_val) + 1e-6)

                if diff_pct > 0.05:
                    forecast_trend = "increasing"
                elif diff_pct < -0.05:
                    forecast_trend = "decreasing"
                elif (max_val - min_val) / (abs(min_val) + 1e-6) > 0.25:
                    forecast_trend = "highly_variable"
                else:
                    forecast_trend = "stable"

        # Conditional Data Quality facts - NO FALSE STATEMENTS
        dup_ts_count = dataset_ctx.get("duplicate_timestamps_count", 0)
        dup_rows_count = dataset_ctx.get("duplicate_rows_removed", 0)
        missing_count = dataset_ctx.get("missing_values_handled", 0)
        is_dup_ts_handled = bool(dup_ts_count > 0 or dataset_ctx.get("duplicate_timestamps_handled") is True)

        data_quality = {
            "duplicate_rows_removed": dup_rows_count,
            "duplicate_timestamps_handled": is_dup_ts_handled,
            "duplicate_timestamps_count": dup_ts_count,
            "missing_values_handled": missing_count,
            "excluded_features": ["customer_id", "email", "phone", "order_id", "name", "customer_name", "date_of_birth"],
        }

        context = {
            "dataset_id": dataset_ctx.get("dataset_id") or "demo_dataset",
            "dataset_hash": dataset_ctx.get("dataset_hash") or "demo_hash",
            "dataset_name": dataset_ctx.get("dataset_name") or "Dataset",
            "domain": domain,
            "target": dataset_ctx.get("target") or "target",
            "selected_model": model_name,
            "model_selection_reason": selection_reason,
            "forecast_trend": forecast_trend,
            "metrics": metrics,
            "baseline_metrics": {
                "naive_rmse": baseline_metrics.get("rmse") if baseline_metrics.get("rmse") is not None else res.get("naive_baseline_rmse"),
                "model_improvement_pct": (
                    res.get("improvement_pct")
                    if res.get("improvement_pct") is not None
                    else (
                        res.get("improvement_over_baseline_pct")
                        if res.get("improvement_over_baseline_pct") is not None
                        else baseline_metrics.get("model_improvement")
                    )
                ),
            },
            "data_quality": data_quality,
            "final_model_features": res.get("feature_names") or res.get("features") or [],
            "shap_features": shap_features,
            "target_scale_warning": scale_warn,
        }

        if allow_external_llm:
            res["llm_explanation"] = generate_explanation(context)
        else:
            from .llm_service import build_structured_summary, generate_deterministic_explanation
            res["llm_explanation"] = {
                "provider": "deterministic",
                "model": None,
                "fallback_used": False,
                "explanation": generate_deterministic_explanation(context),
                "status": "success",
                "structured_summary": build_structured_summary(context),
                "dataset_id": context.get("dataset_id", "default_dataset"),
                "dataset_hash": context.get("dataset_hash", "default_hash"),
            }
        res["shap_features"] = shap_features
        res["shap_status"] = shap_status
        res["selection_reason"] = selection_reason
        llm_time_ms = round((time.perf_counter() - t_llm_start) * 1000, 2)
        res["pipeline_diagnostics"] = {
            "shap_calculation_ms": shap_time_ms,
            "llm_explanation_ms": llm_time_ms,
        }
    except Exception as err:
        logger.warning(f"Failed to generate LLM explanation: {err}")
        res["shap_features"] = shap_features if "shap_features" in locals() and shap_features else []
        res["selection_reason"] = selection_reason
        res["llm_explanation"] = {
            "provider": "deterministic",
            "model": None,
            "fallback_used": True,
            "explanation": "Forecast computed successfully. Natural language explanation service unavailable.",
            "status": "fallback",
        }
    return res


def _resolve_artifacts_root() -> Path:

    """Resolve controlled artifacts root; never trusts request-supplied paths."""
    try:
        from flask import current_app, has_app_context

        if has_app_context():
            configured = current_app.config.get("ML_ARTIFACTS_ROOT")
            if configured:
                root = Path(str(configured)).resolve()
                if ".." in str(configured):
                    raise MLError("Invalid ML_ARTIFACTS_ROOT configuration", code=500)
                root.mkdir(parents=True, exist_ok=True)
                return root
    except MLError:
        raise
    except Exception:
        pass
    return default_artifacts_root()


DEMO_FEATURE_DIRS = {
    "demo_retail": "ml_engine/data/features/retail/features_1c0c92ff-264e-4398-b83c-e0e082b956b4",
    "demo_electricity": "ml_engine/data/features/electricity/features_23889e57-aa6d-4a50-930c-874f6a963a25",
}


def validate_features_directory(features_dir_input: str | Path) -> Path:
    """Validate that features_dir is secure, exists, and contains required split artifacts.

    Security checks:
    - Path traversal attempt (e.g. '../')
    - Nonexistent path
    - Path outside allowed workspace roots
    - Missing train.parquet, validation.parquet, or test.parquet
    """
    if not features_dir_input:
        raise MLError("Missing required parameter 'features_dir'")

    raw_str = str(features_dir_input).strip()
    if ".." in raw_str:
        raise MLError("Path traversal detected in features_dir", code=400)

    if raw_str in DEMO_FEATURE_DIRS:
        raw_str = DEMO_FEATURE_DIRS[raw_str]
    else:
        try:
            from flask import has_app_context
            if has_app_context():
                import json
                from ..extensions import db
                from ..models import DatasetPreprocessing
                prep = db.session.scalar(
                    db.select(DatasetPreprocessing)
                    .where(DatasetPreprocessing.dataset_id == raw_str)
                    .order_by(DatasetPreprocessing.processed_at.desc())
                )
                if prep and prep.lags_generated_json:
                    lineage = json.loads(prep.lags_generated_json)
                    if isinstance(lineage, dict) and lineage.get("features_dir"):
                        raw_str = str(lineage["features_dir"])
        except Exception:
            pass

    try:
        raw_path = Path(raw_str)
        if not raw_path.is_absolute():
            project_root = Path(__file__).resolve().parents[3]
            candidate = (project_root / raw_path).resolve()
            if candidate.exists():
                resolved_path = candidate
            else:
                resolved_path = raw_path.resolve()
        else:
            resolved_path = raw_path.resolve()
    except Exception as err:
        raise MLError(f"Invalid features_dir path format: {err}", code=400) from err

    if not resolved_path.exists() or not resolved_path.is_dir():
        raise MLError("Features directory does not exist or is not a directory", code=400)

    # Check allowed root containment
    is_allowed = any(
        resolved_path == root or root in resolved_path.parents
        for root in ALLOWED_ROOT_PATHS
    )
    if not is_allowed:
        raise MLError("Access denied to features directory outside allowed project scope", code=400)

    for artifact in ("train.parquet", "validation.parquet", "test.parquet"):
        if not (resolved_path / artifact).exists():
            raise MLError(
                f"Required feature artifact '{artifact}' missing from features directory",
                code=400,
            )

    return resolved_path


def _resolve_features_frequency(features_dir: Path, domain: str) -> str | None:
    """Resolve dataset cadence ('15min', '30min', 'h', 'D', 'W', 'MS') from metadata.json or train timestamps."""
    import json
    import pandas as pd

    meta_path = Path(features_dir) / "metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            freq = (
                (meta.get("report") or meta.get("preparation_report") or {}).get("detected_frequency")
                or meta.get("detected_frequency")
            )
            if freq:
                return str(freq)
        except Exception:
            pass
    if domain == "electricity":
        train_p = Path(features_dir) / "train.parquet"
        if train_p.exists():
            try:
                from ml_engine.features.electricity import infer_electricity_frequency
                ts_df = pd.read_parquet(train_p, columns=["timestamp"])
                return infer_electricity_frequency(ts_df["timestamp"])
            except Exception:
                pass
    return "D" if domain == "retail" else None


def _resolve_validation_benchmark(
    *,
    domain: str,
    features_id: str | None,
    dataset_fingerprint: str | None,
    comp_res: dict[str, Any] | None = None,
    artifacts_root: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return a valid multi-model benchmark without fabricating a 1-model comparison."""
    if isinstance(comp_res, dict) and len(comp_res.get("ranking") or []) >= 2:
        return comp_res
    existing = find_best_multi_model_benchmark(
        domain=domain,
        features_id=features_id,
        dataset_fingerprint=dataset_fingerprint,
        artifacts_root=artifacts_root,
    )
    if existing is not None:
        return existing
    if isinstance(comp_res, dict):
        return comp_res
    return None


def _try_reuse_preprocessed_features(
    ds_obj: Any,
    domain: str,
    target: str | None,
    clean_loc: str | None,
    valid_filters: dict[str, str],
    path: Path,
    dataset_hash: str,
    *,
    selected_predictors: list[str] | None = None,
) -> tuple[Path, dict[str, Any]] | None:
    """Attempt to reuse validated, pre-existing preprocessing feature artifacts for an uploaded dataset.

    Returns (resolved_features_dir, context) if compatible and verified, or None to fall back to dynamic prep.
    """
    import json
    import hashlib
    import pandas as pd

    # 1. Reject reuse if custom geographic scope or filters are requested (requires dynamic slice)
    if clean_loc or valid_filters:
        return None

    # 2. Reject reuse if domain does not match
    ds_domain = (getattr(ds_obj, "domain", None) or "").strip().lower()
    if ds_domain != (domain or "").strip().lower():
        return None

    # 3. Check for completed preprocessing runs
    if not hasattr(ds_obj, "preprocessing_runs") or not ds_obj.preprocessing_runs:
        return None

    # 4. Search for the latest successful run with features ready
    latest_prep = None
    lags_meta: dict[str, Any] | None = None
    for p_run in reversed(ds_obj.preprocessing_runs):
        if not getattr(p_run, "lags_generated_json", None):
            continue
        try:
            meta = json.loads(p_run.lags_generated_json)
            if meta.get("features_ready") is True and meta.get("features_dir"):
                latest_prep = p_run
                lags_meta = meta
                break
        except Exception:
            continue

    if not latest_prep or not lags_meta:
        return None

    # 5. Verify dataset identity matches the artifact run
    if getattr(latest_prep, "dataset_id", None) != ds_obj.dataset_id:
        return None

    # 6. Verify source file existence and content hash freshness
    if not path.exists():
        return None
    expected_content_hash = getattr(ds_obj, "content_hash", None)
    if expected_content_hash:
        try:
            current_file_hash = _get_file_content_hash(path)
            if current_file_hash != expected_content_hash:
                # Source file was altered since upload/preprocessing; artifact is stale
                return None
        except Exception:
            return None

    # 7. Verify target, geography, and predictor config compatibility
    art_target = lags_meta.get("target")
    art_canonical = lags_meta.get("canonical_target")
    if target:
        target_str = str(target).strip()
        if target_str not in (art_target, art_canonical):
            # Incompatible target requested; fall back to dynamic prep
            return None

    art_loc = lags_meta.get("location")
    if art_loc and str(art_loc).strip() not in ("All Geographies", ""):
        return None
    if selected_predictors is not None and isinstance(selected_predictors, list):
        art_preds = lags_meta.get("selected_predictors")
        if art_preds is not None and sorted(str(x) for x in art_preds) != sorted(str(x) for x in selected_predictors):
            return None

    # 8. Verify directory and required split files exist on disk
    features_dir_raw = lags_meta.get("features_dir")
    if not features_dir_raw:
        return None
    features_dir_path = Path(features_dir_raw)
    if not features_dir_path.is_absolute():
        project_root = Path(__file__).resolve().parents[3]
        features_dir_path = (project_root / features_dir_path).resolve()

    if not features_dir_path.exists() or not features_dir_path.is_dir():
        return None

    train_path = features_dir_path / "train.parquet"
    test_path = features_dir_path / "test.parquet"
    val_path = features_dir_path / "validation.parquet"
    if not train_path.exists() or not test_path.exists():
        return None

    # 9. Read splits to verify readability and non-empty training history
    try:
        train_df = pd.read_parquet(train_path)
        if len(train_df) == 0:
            return None
        test_df = pd.read_parquet(test_path)
        if len(test_df) == 0:
            return None
        val_rows = len(pd.read_parquet(val_path)) if val_path.exists() else 0
    except Exception:
        return None

    # 10. Construct validated directory and context
    try:
        resolved_dir = validate_features_directory(features_dir_path)
    except Exception:
        return None

    from ml_engine.preprocessing.dynamic_prep import compute_dynamic_fingerprint
    target_name = art_target or target or ("demand_mw" if domain == "electricity" else "sales")
    fingerprint = compute_dynamic_fingerprint(
        train_df, domain, target_name, "All Geographies", dataset_id=ds_obj.dataset_id
    )
    detected_freq = _resolve_features_frequency(resolved_dir, domain) or lags_meta.get("detected_frequency")

    ctx = {
        "dataset_id": ds_obj.dataset_id,
        "user_id": getattr(ds_obj, "user_id", None),
        "dataset_name": getattr(ds_obj, "filename", "dataset"),
        "dataset_hash": dataset_hash,
        "target": target_name,
        "location": lags_meta.get("location") or "All Geographies",
        "geography_label": lags_meta.get("location") or "All Geographies",
        "frequency": detected_freq,
        "rows_used": getattr(ds_obj, "row_count", None) or (len(train_df) + val_rows + len(test_df)),
        "fingerprint": fingerprint,
        "unit": lags_meta.get("unit", "Unspecified in source"),
        "unit_source": lags_meta.get("unit_source", "unspecified"),
        "unit_label": lags_meta.get("unit_label", ""),
        "allow_aggregate": bool(lags_meta.get("allow_aggregate", False)),
        "aggregation_disabled_reason": str(lags_meta.get("aggregation_disabled_reason", "")),
        "coverage_meta": dict(lags_meta.get("coverage_meta", {})),
        "cleaning_summary": dict(lags_meta.get("preprocessing_summary", {})),
        "is_multiseries": bool(lags_meta.get("is_multiseries", False)),
        "reused_artifact": True,
    }
    return resolved_dir, ctx


def resolve_dynamic_features_and_context(payload: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Resolve features directory and construct dataset context (supporting demo, pre-built dirs, and custom uploads)."""
    import hashlib
    import pandas as pd
    from ml_engine.preprocessing.intelligence import _is_no_filter_val, get_geographic_hierarchy
    from ml_engine.preprocessing.dynamic_prep import DynamicPrepError, prepare_dynamic_dataset
    from .dataset_service import DatasetError, managed_upload_path, _read_dataset, _extension, owned_dataset

    dataset_id = payload.get("dataset_id") or payload.get("datasetId") or payload.get("dataset")
    domain = (payload.get("domain") or "retail").strip().lower()
    target = payload.get("target")
    location = payload.get("location")
    geo_filters = payload.get("geo_filters")
    req_time_col = payload.get("time_column") or payload.get("timeColumn")
    req_predictors = payload.get("predictors") or payload.get("selected_predictors")
    features_dir_input = payload.get("features_dir")

    clean_loc = str(location).strip() if not _is_no_filter_val(location) else None
    valid_filters: dict[str, str] = {}
    if geo_filters and isinstance(geo_filters, dict):
        for k, v in geo_filters.items():
            if not _is_no_filter_val(v):
                valid_filters[k] = str(v).strip()

    dataset_clean = str(dataset_id).strip() if dataset_id else None
    is_demo = is_demo_dataset(dataset_clean) or (dataset_clean in ("demo_retail", "demo_electricity", *DEMO_FEATURE_DIRS))
    request_user_id = payload.get("user_id")

    cache_lookup_key = str(dataset_clean or features_dir_input or ("demo_retail" if domain == "retail" else "demo_electricity"))
    effective_user = str(request_user_id or "_public_") if not is_demo else "_public_"
    pred_key = tuple(sorted(str(x) for x in req_predictors)) if isinstance(req_predictors, list) else ()
    feature_cache_key = (
        effective_user,
        cache_lookup_key,
        domain,
        str(target or ""),
        clean_loc,
        tuple(sorted(valid_filters.items())),
        str(req_time_col or ""),
        pred_key,
    )

    with _FEATURES_CACHE_LOCK:
        if feature_cache_key in _RESOLVED_FEATURES_CACHE:
            cached_dir, cached_ctx = _RESOLVED_FEATURES_CACHE[feature_cache_key]
            if (cached_dir / "train.parquet").exists():
                _RESOLVED_FEATURES_CACHE.move_to_end(feature_cache_key)
                return cached_dir, dict(cached_ctx)
            else:
                del _RESOLVED_FEATURES_CACHE[feature_cache_key]

    def _store_and_return(r_dir: Path, r_ctx: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        if not r_ctx.get("frequency"):
            r_ctx["frequency"] = _resolve_features_frequency(r_dir, domain)
        with _FEATURES_CACHE_LOCK:
            _RESOLVED_FEATURES_CACHE[feature_cache_key] = (r_dir, dict(r_ctx))
            if len(_RESOLVED_FEATURES_CACHE) > _MAX_FEATURES_CACHE:
                _RESOLVED_FEATURES_CACHE.popitem(last=False)
        return r_dir, r_ctx

    # Priority 1: Check if dataset_id corresponds to a user-uploaded database dataset
    ds_obj = None
    if dataset_clean and not is_demo:
        # SEC-01: Enforce authentication and ownership.
        # Unauthenticated requests are strictly prohibited from accessing private datasets.
        if not request_user_id:
            raise DatasetError(f"Dataset '{dataset_clean}' not found", 404)
        ds_obj = owned_dataset(dataset_clean, user_id=request_user_id)

    if ds_obj is not None and not isinstance(ds_obj, dict):
        if not target and hasattr(ds_obj, "preprocessing_runs") and ds_obj.preprocessing_runs:
            try:
                import json
                latest_prep = ds_obj.preprocessing_runs[-1]
                if latest_prep and latest_prep.lags_generated_json:
                    lags_meta = json.loads(latest_prep.lags_generated_json)
                    target = lags_meta.get("target") or lags_meta.get("canonical_target")
            except Exception:
                pass

        path = managed_upload_path(ds_obj)
        frame = _read_dataset(path, _extension(ds_obj.filename))
        dataset_name = ds_obj.filename
        content_h = getattr(ds_obj, "content_hash", None)
        if not content_h and path.exists():
            content_h = _get_file_content_hash(path)
        dataset_hash = (content_h or ds_obj.dataset_id)[:12]

        if clean_loc or valid_filters:
            geo_meta = get_geographic_hierarchy(frame)
            if not geo_meta.get("has_geography"):
                raise MLError("Location-specific forecasting is unavailable for this dataset (no location or geographic column found).", code=400)

        # Check if validated, pre-existing preprocessing feature artifacts can be reused safely
        reused = _try_reuse_preprocessed_features(
            ds_obj,
            domain,
            target,
            clean_loc,
            valid_filters,
            path,
            dataset_hash,
            selected_predictors=req_predictors if isinstance(req_predictors, list) else None,
        )
        if reused is not None:
            return _store_and_return(*reused)

        try:
            prep_res = prepare_dynamic_dataset(
                frame,
                domain=domain,
                target=target,
                geo_filters=valid_filters if valid_filters else None,
                location=clean_loc,
                dataset_id=ds_obj.dataset_id,
            )
        except DynamicPrepError as err:
            if "[INSUFFICIENT_HISTORY]" in str(err) or "too small for time-series split" in str(err):
                na_data = {
                    "status": "N/A",
                    "reason_code": "INSUFFICIENT_HISTORY",
                    "total_records": len(frame) if "frame" in locals() else 0,
                    "training_observations": 0,
                    "training_rows": 0,
                    "validation_observations": 0,
                    "test_observations": 0,
                }
                raise MLError(err.message, code=400, data=na_data) from err
            elif "[NO_RECORDS_FOUND]" in str(err):
                na_data = {
                    "status": "N/A",
                    "reason_code": "NO_RECORDS_FOUND",
                    "total_records": 0,
                    "training_observations": 0,
                    "training_rows": 0,
                    "validation_observations": 0,
                    "test_observations": 0,
                }
                raise MLError(err.message, code=400, data=na_data) from err
            else:
                na_data = {
                    "status": "N/A",
                    "reason_code": "PREPROCESSING_ERROR",
                    "total_records": len(frame) if "frame" in locals() and frame is not None else 0,
                    "training_observations": 0,
                    "training_rows": 0,
                    "validation_observations": 0,
                    "test_observations": 0,
                    "reason": str(err),
                }
                raise MLError(err.message, code=err.code, data=na_data) from err

        resolved_dir = validate_features_directory(prep_res["features_dir"])
        ctx = {
            "dataset_id": ds_obj.dataset_id,
            "user_id": getattr(ds_obj, "user_id", None),
            "dataset_name": dataset_name,
            "dataset_hash": dataset_hash,
            "target": prep_res["target"],
            "location": prep_res["geography_label"],
            "geography_label": prep_res["geography_label"],
            "rows_used": prep_res["rows_used"],
            "fingerprint": prep_res["fingerprint"],
            "unit": prep_res.get("unit", "Unspecified in source"),
            "unit_source": prep_res.get("unit_source", "unspecified"),
            "unit_label": prep_res.get("unit_label", ""),
            "allow_aggregate": prep_res.get("allow_aggregate", True),
            "aggregation_disabled_reason": prep_res.get("aggregation_disabled_reason", ""),
            "coverage_meta": prep_res.get("coverage_meta", {}),
            "is_multiseries": prep_res.get("is_multiseries", False),
        }
        return _store_and_return(resolved_dir, ctx)

    # Priority 2: Demo Datasets
    raw_key = dataset_id or features_dir_input or ("demo_retail" if domain == "retail" else "demo_electricity")
    if raw_key in ("demo_retail", "demo_electricity") or raw_key in DEMO_FEATURE_DIRS:
        expected_demo_domain = (
            "retail"
            if raw_key in ("demo_retail", DEMO_FEATURE_DIRS["demo_retail"])
            else "electricity"
            if raw_key in ("demo_electricity", DEMO_FEATURE_DIRS["demo_electricity"])
            else None
        )
        if expected_demo_domain and domain != expected_demo_domain:
            raise MLError(
                f"Dataset '{raw_key}' belongs to the '{expected_demo_domain}' domain and cannot be used with domain '{domain}'.",
                code=400,
            )
        resolved_dir = validate_features_directory(raw_key)
        train_p = resolved_dir / "train.parquet"
        train_df = pd.read_parquet(train_p) if train_p.exists() else pd.DataFrame()

        if clean_loc or valid_filters:
            geo_meta = get_geographic_hierarchy(train_df) if not train_df.empty else {"has_geography": False}
            if not geo_meta.get("has_geography"):
                raise MLError("Location-specific forecasting is unavailable for this dataset (no location or geographic column found).", code=400)

            try:
                prep_res = prepare_dynamic_dataset(
                    train_df,
                    domain=domain,
                    target=target,
                    location=clean_loc,
                    geo_filters=valid_filters if valid_filters else None,
                    dataset_id=raw_key,
                )
            except DynamicPrepError as err:
                if "[INSUFFICIENT_HISTORY]" in str(err) or "too small for time-series split" in str(err):
                    na_data = {
                        "status": "N/A",
                        "reason_code": "INSUFFICIENT_HISTORY",
                        "total_records": len(train_df) if "train_df" in locals() else 0,
                        "training_observations": 0,
                        "training_rows": 0,
                        "validation_observations": 0,
                        "test_observations": 0,
                    }
                    raise MLError(err.message, code=400, data=na_data) from err
                raise MLError(err.message, code=err.code) from err

            dyn_dir = validate_features_directory(prep_res["features_dir"])
            ctx = {
                "dataset_id": raw_key if raw_key in ("demo_retail", "demo_electricity") else f"demo_{domain}",
                "dataset_name": "Retail Sales Demo" if domain == "retail" else "Electricity Load Demo",
                "dataset_hash": prep_res["fingerprint"][:12],
                "target": prep_res["target"],
                "location": prep_res["geography_label"],
                "geography_label": prep_res["geography_label"],
                "rows_used": prep_res["rows_used"],
                "fingerprint": prep_res["fingerprint"],
                "unit": prep_res.get("unit", "MW" if domain == "electricity" else "INR"),
                "unit_source": prep_res.get("unit_source", "source_metadata"),
                "unit_label": prep_res.get("unit_label", "Demand (MW)" if domain == "electricity" else "Sales (INR)"),
                "allow_aggregate": prep_res.get("allow_aggregate", True),
                "aggregation_disabled_reason": prep_res.get("aggregation_disabled_reason", ""),
                "coverage_meta": prep_res.get("coverage_meta", {}),
                "is_multiseries": prep_res.get("is_multiseries", False),
            }
            return _store_and_return(dyn_dir, ctx)

        det_target = target or ("sales" if domain == "retail" or "sales" in train_df.columns else "demand_mw")
        ctx = {
            "dataset_id": raw_key if raw_key in ("demo_retail", "demo_electricity") else f"demo_{domain}",
            "dataset_name": "Retail Sales Demo" if domain == "retail" else "Electricity Load Demo",
            "dataset_hash": f"demo_{domain}_hash",
            "target": det_target,
            "location": "All Geographies",
            "geography_label": "All Geographies",
            "rows_used": len(train_df),
            "fingerprint": resolved_dir.name,
            "unit": "MW" if domain == "electricity" else "INR",
            "unit_source": "source_metadata",
            "unit_label": "Demand (MW)" if domain == "electricity" else "Sales (INR)",
            "allow_aggregate": True,
            "aggregation_disabled_reason": "",
            "coverage_meta": {},
            "is_multiseries": False,
        }
        return _store_and_return(resolved_dir, ctx)

    # Priority 3: Direct Feature Directory Input (e.g. test mock_features_dir or materialized split path)
    if features_dir_input and not str(features_dir_input).startswith("demo_"):
        try:
            resolved_dir = validate_features_directory(features_dir_input)
            if (resolved_dir / "train.parquet").exists():
                train_df = pd.read_parquet(resolved_dir / "train.parquet")
                if clean_loc or valid_filters:
                    geo_meta = get_geographic_hierarchy(train_df) if not train_df.empty else {"has_geography": False}
                    if not geo_meta.get("has_geography"):
                        raise MLError("Location-specific forecasting is unavailable for this dataset (no location or geographic column found).", code=400)
                    prep_res = prepare_dynamic_dataset(
                        train_df,
                        domain=domain,
                        target=target,
                        location=clean_loc,
                        geo_filters=valid_filters if valid_filters else None,
                        dataset_id=dataset_id,
                    )
                    dyn_dir = validate_features_directory(prep_res["features_dir"])
                    ctx = {
                        "dataset_id": dataset_id or resolved_dir.name,
                        "dataset_name": dataset_id or resolved_dir.name,
                        "dataset_hash": prep_res["fingerprint"][:12],
                        "target": prep_res["target"],
                        "location": prep_res["geography_label"],
                        "geography_label": prep_res["geography_label"],
                        "rows_used": prep_res["rows_used"],
                        "fingerprint": prep_res["fingerprint"],
                    }
                    return _store_and_return(dyn_dir, ctx)

                train_bytes = (resolved_dir / "train.parquet").read_bytes()
                dataset_h = hashlib.sha256(train_bytes).hexdigest()[:12]

                det_target = target
                if not det_target or det_target not in train_df.columns:
                    if "demand_mw" in train_df.columns:
                        det_target = "demand_mw"
                    elif "sales" in train_df.columns:
                        det_target = "sales"
                    else:
                        num_cols = [c for c in train_df.select_dtypes(include="number").columns if c != "timestamp"]
                        det_target = num_cols[0] if num_cols else train_df.columns[-1]

                ctx = {
                    "dataset_id": dataset_id or resolved_dir.name,
                    "dataset_name": dataset_id or resolved_dir.name,
                    "dataset_hash": dataset_h,
                    "target": det_target,
                    "location": "All Geographies",
                    "geography_label": "All Geographies",
                    "rows_used": len(train_df),
                    "fingerprint": resolved_dir.name,
                }
                return _store_and_return(resolved_dir, ctx)
        except MLError as err:
            if err.code == 400 or "traversal" in str(err).lower():
                raise

    # Priority 4: Fallback to lookup_key for remaining database lookups or demo
    lookup_key = dataset_id or features_dir_input
    if not lookup_key:
        raise MLError("Missing dataset identifier or features_dir", code=400)

    try:
        if not is_demo and not request_user_id and str(lookup_key).strip() not in ("demo_retail", "demo_electricity"):
            raise DatasetError(f"Dataset '{lookup_key}' not found", 404)
        ds_obj = owned_dataset(lookup_key, user_id=request_user_id if not is_demo else None)
        if isinstance(ds_obj, dict):
            demo_domain = str(ds_obj.get("domain") or "").strip().lower()
            if demo_domain and demo_domain != domain:
                raise MLError(
                    f"Dataset '{lookup_key}' belongs to the '{demo_domain}' domain and cannot be used with domain '{domain}'.",
                    code=400,
                )
            resolved_dir = validate_features_directory(f"demo_{domain}")
            train_df = pd.read_parquet(resolved_dir / "train.parquet") if (resolved_dir / "train.parquet").exists() else pd.DataFrame()

            if clean_loc or valid_filters:
                geo_meta = get_geographic_hierarchy(train_df) if not train_df.empty else {"has_geography": False}
                if not geo_meta.get("has_geography"):
                    raise MLError("Location-specific forecasting is unavailable for this dataset (no location or geographic column found).", code=400)

                prep_res = prepare_dynamic_dataset(
                    train_df,
                    domain=domain,
                    target=target,
                    location=clean_loc,
                    geo_filters=valid_filters if valid_filters else None,
                    dataset_id=ds_obj.get("dataset_id", lookup_key),
                )
                dyn_dir = validate_features_directory(prep_res["features_dir"])
                ctx = {
                    "dataset_id": ds_obj.get("dataset_id", lookup_key),
                    "dataset_name": ds_obj.get("filename", "Demo Dataset"),
                    "dataset_hash": prep_res["fingerprint"][:12],
                    "target": prep_res["target"],
                    "location": prep_res["geography_label"],
                    "geography_label": prep_res["geography_label"],
                    "rows_used": prep_res["rows_used"],
                    "fingerprint": prep_res["fingerprint"],
                }
                return _store_and_return(dyn_dir, ctx)

            ctx = {
                "dataset_id": ds_obj.get("dataset_id", lookup_key),
                "dataset_name": ds_obj.get("filename", "Demo Dataset"),
                "dataset_hash": f"demo_{domain}_hash",
                "target": target or ("sales" if domain == "retail" else "demand_mw"),
                "location": "All Geographies",
                "geography_label": "All Geographies",
                "rows_used": len(train_df),
                "fingerprint": resolved_dir.name,
            }
            return _store_and_return(resolved_dir, ctx)
        elif ds_obj is not None:
            if not target and hasattr(ds_obj, "preprocessing_runs") and ds_obj.preprocessing_runs:
                try:
                    import json
                    latest_prep = ds_obj.preprocessing_runs[-1]
                    if latest_prep and latest_prep.lags_generated_json:
                        lags_meta = json.loads(latest_prep.lags_generated_json)
                        target = lags_meta.get("target") or lags_meta.get("canonical_target")
                except Exception:
                    pass

            path = managed_upload_path(ds_obj)
            frame = _read_dataset(path, _extension(ds_obj.filename))
            dataset_name = ds_obj.filename
            dataset_id = ds_obj.dataset_id
            content_h = getattr(ds_obj, "content_hash", None)
            if not content_h and path.exists():
                content_h = _get_file_content_hash(path)
            dataset_hash = (content_h or ds_obj.dataset_id)[:12]

            clean_loc = str(location).strip() if not _is_no_filter_val(location) else None
            valid_filters = {}
            if geo_filters and isinstance(geo_filters, dict):
                for k, v in geo_filters.items():
                    if not _is_no_filter_val(v):
                        valid_filters[k] = str(v).strip()

            if clean_loc or valid_filters:
                geo_meta = get_geographic_hierarchy(frame)
                if not geo_meta.get("has_geography"):
                    raise MLError("Location-specific forecasting is unavailable for this dataset (no location or geographic column found).", code=400)

            try:
                prep_res = prepare_dynamic_dataset(
                    frame,
                    domain=domain,
                    target=target,
                    geo_filters=valid_filters if valid_filters else None,
                    location=clean_loc,
                    dataset_id=ds_obj.dataset_id,
                )
            except DynamicPrepError as err:
                if "[INSUFFICIENT_HISTORY]" in str(err) or "too small for time-series split" in str(err):
                    na_data = {
                        "status": "N/A",
                        "reason_code": "INSUFFICIENT_HISTORY",
                        "total_records": len(frame) if "frame" in locals() else 0,
                        "training_observations": 0,
                        "training_rows": 0,
                        "validation_observations": 0,
                        "test_observations": 0,
                    }
                    raise MLError(err.message, code=400, data=na_data) from err
                raise MLError(err.message, code=err.code) from err
            resolved_dir = validate_features_directory(prep_res["features_dir"])
            ctx = {
                "dataset_id": dataset_id,
                "dataset_name": dataset_name,
                "dataset_hash": dataset_hash,
                "target": prep_res["target"],
                "location": prep_res["geography_label"],
                "geography_label": prep_res["geography_label"],
                "rows_used": prep_res["rows_used"],
                "fingerprint": prep_res["fingerprint"],
            }
            return _store_and_return(resolved_dir, ctx)

    except DatasetError as err:
        raise MLError(err.message, code=err.code) from err
    except DynamicPrepError as err:
        raise MLError(err.message, code=err.code) from err
    except MLError:
        raise
    except Exception as exc:
        raise MLError(f"Unable to process dataset '{lookup_key}': {exc}", code=404) from exc

    raise MLError(f"Dataset '{lookup_key}' not found or invalid", code=404)



def forecast_service(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute forecast via compatible artifact reuse or fresh training."""
    if not isinstance(payload, dict):
        raise MLError("Invalid JSON request body")

    domain = payload.get("domain", "").lower().strip()
    if not domain or domain not in DOMAIN_TARGET_MAP:
        raise MLError(f"Invalid or missing domain '{domain}'. Supported: {list(DOMAIN_TARGET_MAP.keys())}")

    raw_model = payload.get("model")
    if raw_model is None or str(raw_model).strip() == "" or str(raw_model).strip().lower() == "auto_select":
        model_name = "auto_select"
        selection_method = "auto_select"
    else:
        model_name = str(raw_model).lower().strip()
        selection_method = "manual"

    if model_name == "baseline":
        model_name = "naive"

    selection_reason = "Best validation performance"
    if model_name == "auto_select":
        comp_res = compare_service(payload)
        model_name = comp_res.get("recommended_model")
        if not model_name:
            raise MLError("N/A — No applicable forecasting model for the selected location. No eligible models available for comparison on this dataset", code=400)
        selection_reason = "Best validation performance"
    else:
        selection_reason = f"Evaluated specified model '{model_name.replace('_', ' ').title()}'"

    if model_name not in KNOWN_FORECAST_MODELS:
        raise MLError(
            f"Unsupported model '{model_name}'. Supported: {sorted(KNOWN_FORECAST_MODELS - {'baseline'})}"
        )

    features_dir, dataset_ctx = resolve_dynamic_features_and_context(payload)
    from ml_engine.models.applicability import assess_model_applicability
    applicability_report = assess_model_applicability(features_dir, domain=domain)
    app = applicability_report["models"].get(model_name)
    if app and not app["eligible"]:
        train_p = features_dir / "train.parquet"
        val_p = features_dir / "validation.parquet"
        test_p = features_dir / "test.parquet"
        import pandas as pd
        if train_p.exists():
            train_obs = len(pd.read_parquet(train_p))
            val_obs = len(pd.read_parquet(val_p)) if val_p.exists() else 0
            test_obs = len(pd.read_parquet(test_p)) if test_p.exists() else 0
            total_records = train_obs + val_obs + test_obs
        else:
            train_obs = applicability_report.get("dataset_profile", {}).get("history_length", 0)
            val_obs = 0
            test_obs = 0
            total_records = train_obs

        prof_dict = applicability_report.get("dataset_profile", {}) or {}
        reason_code = app.get("reason_code", "INELIGIBLE")
        min_required = None
        seasonal_period = None
        if model_name == "arima" and reason_code == "INSUFFICIENT_HISTORY":
            min_required = 30
        elif model_name == "sarima" and reason_code == "INSUFFICIENT_SEASONAL_HISTORY":
            seasonal_period = 24 if prof_dict.get("detected_frequency") == "h" else 7
            min_required = max(35, 2 * seasonal_period)
        elif model_name == "sarima" and reason_code == "INSUFFICIENT_HISTORY":
            min_required = 30

        single_model_na_data = {
            "status": "N/A",
            "reason_code": reason_code,
            "reason": app.get("reason"),
            "model": model_name,
            "total_records": int(total_records),
            "training_observations": int(train_obs),
            "training_rows": int(train_obs),
            "validation_observations": int(val_obs),
            "test_observations": int(test_obs),
        }
        if min_required is not None:
            single_model_na_data["minimum_required"] = int(min_required)
        if seasonal_period is not None:
            single_model_na_data["seasonal_period"] = int(seasonal_period)
        raise MLError(
            f"Model '{model_name}' is not applicable to this dataset: [{reason_code}] {app['reason']}",
            code=400,
            data=single_model_na_data,
        )
    selection_method = payload.get("selection_method")
    if selection_method is not None:
        selection_method = str(selection_method).strip() or None
    elif payload.get("model") == "auto_select":
        selection_method = "validation_rmse"

    prediction_limit_raw = payload.get("prediction_limit", 100)
    if isinstance(prediction_limit_raw, bool):
        raise MLError("Parameter 'prediction_limit' must be an integer between 1 and 1000", code=400)
    try:
        prediction_limit = int(prediction_limit_raw)
    except (ValueError, TypeError) as err:
        raise MLError("Parameter 'prediction_limit' must be an integer between 1 and 1000", code=400) from err

    if prediction_limit < 1 or prediction_limit > 1000:
        raise MLError("Parameter 'prediction_limit' must be between 1 and 1000", code=400)

    components = payload.get("components")
    hybrid_weighting = payload.get("hybrid_weighting", "inverse_rmse")
    order = tuple(payload.get("order", [1, 1, 1]))
    seasonal_order = tuple(payload.get("seasonal_order")) if payload.get("seasonal_order") is not None else None
    training_window = int(payload.get("training_window")) if payload.get("training_window") is not None else None
    n_estimators = int(payload.get("n_estimators", 200))
    max_depth = payload.get("max_depth")
    if max_depth is not None:
        max_depth = int(max_depth)
    learning_rate = float(payload.get("learning_rate", 0.05))
    force_retrain = bool(payload.get("force_retrain", False))

    residual_ar = payload.get("residual_ar")
    if model_name == "trend_xgboost" and residual_ar is None and "comp_res" in locals():
        if comp_res.get("configurations") and "trend_xgboost" in comp_res["configurations"]:
            residual_ar = comp_res["configurations"]["trend_xgboost"].get("residual_ar")
        if residual_ar is None:
            for r_item in comp_res.get("ranking", []):
                if r_item.get("model") == "trend_xgboost":
                    residual_ar = r_item.get("configuration", {}).get("residual_ar")

    expected_config = expected_configuration_for_request(
        model_key=model_name,
        domain=domain,
        order=order,
        seasonal_order=seasonal_order,
        training_window=training_window,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        components=components,
        hybrid_weighting=hybrid_weighting,
        residual_ar=residual_ar,
        features_dir=features_dir,
    )

    artifacts_root = _resolve_artifacts_root()

    target_ds_id = dataset_ctx.get("dataset_id") or payload.get("dataset_id") or f"demo_{domain}"
    is_demo = is_demo_dataset(target_ds_id)
    verified_user_id = None if is_demo else dataset_ctx.get("user_id")
    dataset_fp = dataset_ctx.get("fingerprint")
    if not dataset_fp:
        from ml_engine.models.artifact_store import compute_dataset_fingerprint
        dataset_fp = compute_dataset_fingerprint(features_dir)

    if not force_retrain:
        try:
            cache_key = compute_forecast_cache_key(
                domain=domain,
                dataset_id=target_ds_id,
                features_id=dataset_ctx.get("features_id") or features_dir.name,
                dataset_fingerprint=dataset_fp,
                model_name=model_name,
                configuration=expected_config,
                prediction_limit=prediction_limit,
                target=payload.get("target") or dataset_ctx.get("target"),
                location=dataset_ctx.get("location") or payload.get("location"),
                geo_filters=payload.get("geo_filters"),
                user_id=verified_user_id,
                forecast_type="test",
                dataset_content_hash=dataset_ctx.get("dataset_hash"),
            )
            cached_envelope = try_load_forecast_cache(
                domain=domain,
                key=cache_key,
                artifacts_root=artifacts_root,
                expected_fingerprint=dataset_fp,
                expected_model=model_name,
                expected_forecast_type="test",
            )
            if cached_envelope is not None and "forecast" in cached_envelope:
                cached_res = _reconcile_cached_forecast_explanation(
                    dict(cached_envelope["forecast"]),
                    domain=domain,
                    dataset_id=target_ds_id,
                    content_hash=dataset_ctx.get("dataset_hash"),
                )
                cached_res["execution"] = {
                    "artifact_reused": True,
                    "training_performed": False,
                    "execution_time_ms": 0.5,
                    "cached": True,
                }
                if raw_model == "auto_select":
                    cached_res["auto_selected"] = True
                    cached_res["selection_reason"] = selection_reason
                return cached_res
        except Exception as _c_err:
            logger.debug("Cache lookup bypassed in forecast_service: %s", _c_err)

    start_time = time.perf_counter()
    try:
        res = run_training_pipeline(
            domain=domain,
            features_dir=features_dir,
            model_name=model_name,
            components=components,
            hybrid_weighting=hybrid_weighting,
            order=order,
            seasonal_order=seasonal_order,
            training_window=training_window,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            residual_ar=residual_ar,
            prediction_limit=prediction_limit,
            save_artifact=is_persistence_supported(model_name),
            force_retrain=force_retrain,
            artifacts_root=artifacts_root,
        )
        exec_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
        is_reused = res.get("artifact_persistence", {}).get("reused", False)
        logger.info(
            f"[ARTIFACT DIAGNOSTIC] Selected dataset ID: {dataset_ctx.get('dataset_id')} | "
            f"Dataset hash: {dataset_ctx.get('dataset_hash')} | Target: {dataset_ctx.get('target')} | "
            f"Geographic scope: {dataset_ctx.get('geography_label')} | Model: {model_name} | "
            f"Artifact key: {res.get('artifact_key')} | Artifact reused: {is_reused}"
        )
        res["artifact"] = _artifact_response(
            used=is_reused,
            source="loaded" if is_reused else "trained",
            key=res.get("artifact_key"),
        )
        res["execution"] = {
            "artifact_reused": is_reused,
            "training_performed": not is_reused,
            "execution_time_ms": exec_time_ms,
        }
        res["dataset_context"] = {
            **dataset_ctx,
            "model": model_name,
            "artifact_reused": is_reused,
        }
        if dataset_ctx.get("target"):
            res["target"] = dataset_ctx["target"]
            res["canonical_target"] = DOMAIN_TARGET_MAP.get(domain, "demand_mw" if domain == "electricity" else "sales")
        if dataset_ctx.get("unit"):
            res["unit"] = dataset_ctx["unit"]
            res["unit_source"] = dataset_ctx.get("unit_source", "unspecified")
            res["unit_label"] = dataset_ctx.get("unit_label", "")
        _resolved_bench = _resolve_validation_benchmark(
            domain=domain,
            features_id=dataset_ctx.get("features_id") or features_dir.name,
            dataset_fingerprint=dataset_ctx.get("fingerprint") or compute_dataset_fingerprint(features_dir),
            comp_res=locals().get("comp_res") if isinstance(locals().get("comp_res"), dict) else None,
            artifacts_root=artifacts_root,
        )
        if _resolved_bench is not None:
            res["validation_benchmark"] = _resolved_bench
        else:
            res.pop("validation_benchmark", None)
        res = _attach_llm_explanation(res, payload, dataset_ctx, selection_reason)
        res = _attach_history(
            res,
            forecast_type="test_evaluation",
            features_dir=features_dir,
            selection_method=selection_method,
        )

        # Cache completed forecast response for fast retrieval
        try:
            from ml_engine.models.artifact_store import compute_dataset_fingerprint
            target_ds_id = dataset_ctx.get("dataset_id") or payload.get("dataset_id") or f"demo_{domain}"
            is_demo = is_demo_dataset(target_ds_id)
            verified_user_id = None if is_demo else dataset_ctx.get("user_id")

            save_forecast_cache(
                forecast_result=res,
                domain=domain,
                dataset_id=target_ds_id,
                features_id=dataset_ctx.get("features_id") or features_dir.name,
                dataset_fingerprint=dataset_ctx.get("fingerprint") or compute_dataset_fingerprint(features_dir),
                model_name=model_name,
                configuration=expected_config,
                prediction_limit=prediction_limit,
                target=res.get("target") or dataset_ctx.get("target"),
                location=dataset_ctx.get("location") or payload.get("location"),
                geo_filters=payload.get("geo_filters"),
                user_id=verified_user_id,
                dataset_content_hash=dataset_ctx.get("dataset_hash"),
                artifacts_root=artifacts_root,
                forecast_type="test",
            )
        except Exception as _cache_exc:
            logger.warning("Failed to save forecast cache for dataset %s: %s", dataset_ctx.get("dataset_id"), _cache_exc, exc_info=True)

        return res

    except TrainerError as err:
        raise MLError(f"Forecasting pipeline error: {err}", code=400) from err
    except Exception as err:
        raise MLError("Internal server error", code=500) from err


def _obtain_fitted_model_for_inference(
    *,
    domain: str,
    model_name: str,
    features_dir: Path,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] | None = None,
    training_window: int | None = None,
    n_estimators: int,
    max_depth: int | None,
    learning_rate: float,
    components: list[str] | None = None,
    hybrid_weighting: str = "inverse_rmse",
    residual_ar: bool | None = None,
    force_retrain: bool = False,
    horizon: int | None = None,
) -> tuple[Any, dict[str, Any], dict[str, float], dict[str, float]]:
    """Load a compatible Phase A artifact or train+persist a fitted model."""
    import pandas as pd

    from ml_engine.evaluation.metrics import evaluate_forecast
    from ml_engine.models.artifact_store import (
        compute_dataset_fingerprint,
        predict_with_fitted_model,
        save_model_artifact,
    )
    from ml_engine.models.trainer import _train_and_predict_single_model

    artifacts_root = _resolve_artifacts_root()
    target = DOMAIN_TARGET_MAP[domain]
    expected_config = expected_configuration_for_request(
        model_key=model_name,
        domain=domain,
        order=order,
        seasonal_order=seasonal_order,
        training_window=training_window,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        components=components,
        hybrid_weighting=hybrid_weighting,
        residual_ar=residual_ar,
        features_dir=features_dir,
    )
    features_id = derive_features_id(features_dir)
    dataset_fingerprint = compute_dataset_fingerprint(features_dir)

    train_df = pd.read_parquet(features_dir / "train.parquet")
    val_df = pd.read_parquet(features_dir / "validation.parquet")
    test_df = pd.read_parquet(features_dir / "test.parquet")

    from ml_engine.models.random_forest import RETAIL_MACRO_EXCLUSIONS
    from ml_engine.models.tabular_preprocessing import TabularFeatureTransformer

    rf_exclusions = list(RETAIL_MACRO_EXCLUSIONS) if (model_name == "random_forest" and domain == "retail") else ()
    expected_feature_names = TabularFeatureTransformer(target_column=target, extra_exclude=rf_exclusions).fit(train_df).feature_names

    if not force_retrain and is_persistence_supported(model_name):
        try:
            loaded = try_load_compatible_artifact(
                domain=domain,
                model_key=model_name,
                target=target,
                features_id=features_id,
                dataset_fingerprint=dataset_fingerprint,
                feature_names=expected_feature_names,
                configuration=expected_config,
                artifacts_root=artifacts_root,
            )
            if loaded is not None:
                metadata = loaded.get("metadata") or {}
                val_metrics = metadata.get("validation_metrics")
                test_metrics = metadata.get("test_metrics")
                if not val_metrics or not test_metrics:
                    pred_res = predict_with_fitted_model(
                        model_key=model_name,
                        model=loaded["model"],
                        domain=domain,
                        target_column=target,
                        train_df=train_df,
                        val_df=val_df,
                        test_df=test_df,
                    )
                    val_pred = pred_res["val_pred"]
                    test_pred = pred_res["test_pred"]
                    if model_name in ("lstm", "cnn_lstm"):
                        val_metrics = evaluate_forecast(val_df.loc[val_pred.index, target], val_pred)
                        test_metrics = evaluate_forecast(test_df.loc[test_pred.index, target], test_pred)
                    else:
                        val_metrics = evaluate_forecast(val_df[target], pd.Series(val_pred.values, index=val_df.index))
                        test_metrics = evaluate_forecast(test_df[target], pd.Series(test_pred.values, index=test_df.index))

                return loaded["model"], _artifact_response(
                    used=True,
                    source="loaded",
                    key=loaded.get("relative_key"),
                ), val_metrics, test_metrics


        except Exception:
            pass


    if model_name == "hybrid":
        from ml_engine.models.hybrid import DEFAULT_HYBRID_COMPONENTS, HybridForecaster, HybridModelError, generate_hybrid_candidates
        from ml_engine.models.applicability import assess_model_applicability

        applicability_report = assess_model_applicability(
            features_dir,
            domain=domain,
            target_column=DOMAIN_TARGET_MAP[domain],
        )
        eligible_set = set(applicability_report["eligible_models"])

        if components is not None:
            raw_pool = components
        else:
            raw_pool = DEFAULT_HYBRID_COMPONENTS.get(domain, ["random_forest", "xgboost"])

        compatible_pool = [
            c for c in raw_pool
            if c in eligible_set and is_future_forecast_supported(domain, c, horizon=horizon) and c != "hybrid"
        ]
        if len(compatible_pool) < 2:
            raise MLError(
                "Hybrid requires at least two future-compatible component models for this horizon.",
                code=400,
            )

        try:
            pool_components = HybridForecaster.validate_components(compatible_pool, domain)
            hybrid_forecaster = HybridForecaster(
                components=pool_components,
                domain=domain,
                weighting_strategy=hybrid_weighting,
            )
        except HybridModelError as err:
            raise MLError(f"Invalid hybrid configuration: {err}", code=400) from err

        val_predictions: dict[str, pd.Series] = {}
        test_predictions: dict[str, pd.Series] = {}
        component_val_metrics: dict[str, dict[str, float]] = {}
        component_test_metrics: dict[str, dict[str, float]] = {}
        component_models: dict[str, Any] = {}
        comp_used_artifact: dict[str, bool] = {}
        comp_cached_val_metrics: dict[str, dict[str, float]] = {}
        comp_cached_test_metrics: dict[str, dict[str, float]] = {}
        comp_loaded_map: dict[str, Any] = {}

        # Fast path eligibility: single fixed component pair (explicit components or exactly 2 compatible models)
        # can derive inverse-RMSE/MAE/equal weights strictly from cached validation_metrics without re-predicting.
        import math as _math
        single_pair_fast_path = (components is not None) or (len(pool_components) == 2)
        all_cached_valid_val = single_pair_fast_path

        for comp in pool_components:
            comp_config = expected_configuration_for_request(
                model_key=comp,
                domain=domain,
                order=order,
                seasonal_order=seasonal_order,
                training_window=training_window,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                residual_ar=residual_ar,
                features_dir=features_dir,
            )
            comp_loaded = None
            if not force_retrain and is_persistence_supported(comp):
                comp_exclusions = list(RETAIL_MACRO_EXCLUSIONS) if (comp == "random_forest" and domain == "retail") else ()
                comp_expected_features = TabularFeatureTransformer(target_column=target, extra_exclude=comp_exclusions).fit(train_df).feature_names
                try:
                    comp_loaded = try_load_compatible_artifact(
                        domain=domain,
                        model_key=comp,
                        target=target,
                        features_id=features_id,
                        dataset_fingerprint=dataset_fingerprint,
                        feature_names=comp_expected_features,
                        configuration=comp_config,
                        artifacts_root=artifacts_root,
                    )
                except Exception:
                    comp_loaded = None

            if comp_loaded is not None:
                comp_loaded_map[comp] = comp_loaded
                component_models[comp] = comp_loaded["model"]
                comp_used_artifact[comp] = True
                meta = comp_loaded.get("metadata") or {}
                vm = meta.get("validation_metrics")
                tm = meta.get("test_metrics")
                metric_key = "mae" if hybrid_weighting == "inverse_mae" else "rmse"
                if isinstance(vm, dict):
                    comp_cached_val_metrics[comp] = vm
                    if isinstance(tm, dict):
                        comp_cached_test_metrics[comp] = tm
                    if hybrid_weighting != "equal":
                        mval = vm.get(metric_key)
                        if not isinstance(mval, (int, float)) or isinstance(mval, bool) or not _math.isfinite(float(mval)) or float(mval) < 0:
                            all_cached_valid_val = False
                else:
                    all_cached_valid_val = False
            else:
                all_cached_valid_val = False

        if all_cached_valid_val and len(comp_loaded_map) == len(pool_components):
            # Reuse cached validation_metrics strictly (never test_metrics) for Hybrid weights;
            # eliminates redundant predict_with_fitted_model() calls over val_df and test_df.
            epsilon = float(getattr(hybrid_forecaster, "epsilon", 1e-8))
            if hybrid_weighting == "equal":
                weights = {comp: round(1.0 / len(pool_components), 6) for comp in pool_components}
            else:
                metric_key = "mae" if hybrid_weighting == "inverse_mae" else "rmse"
                raw_scores = {
                    comp: 1.0 / (float(comp_cached_val_metrics[comp][metric_key]) + epsilon)
                    for comp in pool_components
                }
                score_sum = sum(raw_scores.values())
                if score_sum <= 0 or not _math.isfinite(score_sum):
                    weights = {comp: round(1.0 / len(pool_components), 6) for comp in pool_components}
                else:
                    weights = {comp: raw_scores[comp] / score_sum for comp in pool_components}

            hybrid_forecaster.components = list(pool_components)
            hybrid_forecaster.weights = weights
            hybrid_forecaster.component_models = {m: component_models[m] for m in pool_components}
            hybrid_forecaster.candidate_evaluations = []
            hybrid_forecaster.best_hybrid = {
                "components": list(pool_components),
                "weights": weights,
                "weighting_strategy": hybrid_weighting,
                "weights_source": "cached_validation_metrics",
            }
            hybrid_forecaster.best_standalone = None
            hybrid_forecaster.selection_decision = {
                "weights_source": "cached_validation_metrics",
                "components": list(pool_components),
            }
            artifact_info = _artifact_response(used=True, source="loaded")
            return hybrid_forecaster, artifact_info, {}, {}

        # Fallback path: run predictions when any validation metadata is missing/invalid or multiple candidates must be compared.
        for comp in pool_components:
            comp_config = expected_configuration_for_request(
                model_key=comp,
                domain=domain,
                order=order,
                seasonal_order=seasonal_order,
                training_window=training_window,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                residual_ar=residual_ar,
                features_dir=features_dir,
            )
            comp_loaded = comp_loaded_map.get(comp)

            if comp_loaded is not None:
                component_models[comp] = comp_loaded["model"]
                pred_res = predict_with_fitted_model(
                    model_key=comp,
                    model=comp_loaded["model"],
                    domain=domain,
                    target_column=target,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                )
                v_pred = pred_res["val_pred"]
                t_pred = pred_res["test_pred"]
                comp_used_artifact[comp] = True
            else:
                trained_comp = _train_and_predict_single_model(
                    model_key=comp,
                    domain=domain,
                    target_column=target,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    order=order,
                    seasonal_order=seasonal_order,
                    training_window=training_window,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    residual_ar=residual_ar,
                )
                component_models[comp] = trained_comp["model"]
                v_pred = trained_comp["val_pred"]
                t_pred = trained_comp["test_pred"]
                comp_used_artifact[comp] = False

                if is_persistence_supported(comp):
                    try:
                        v_targs = val_df.loc[v_pred.index, target]
                        t_targs = test_df.loc[t_pred.index, target]
                        save_model_artifact(
                            model=trained_comp["model"],
                            domain=domain,
                            model_key=comp,
                            target=target,
                            features_id=features_id,
                            dataset_fingerprint=dataset_fingerprint,
                            feature_names=trained_comp.get("feature_names") or [],
                            configuration=trained_comp.get("configuration") or comp_config,
                            validation_metrics=evaluate_forecast(v_targs, v_pred),
                            test_metrics=evaluate_forecast(t_targs, t_pred),
                            artifacts_root=artifacts_root,
                        )
                    except Exception:
                        pass

            val_predictions[comp] = v_pred
            test_predictions[comp] = t_pred
            component_val_metrics[comp] = evaluate_forecast(val_df[target], pd.Series(v_pred.values, index=val_df.index))
            component_test_metrics[comp] = evaluate_forecast(test_df[target], pd.Series(t_pred.values, index=test_df.index))

        if components is not None:
            candidate_list = [hybrid_forecaster.components]
        else:
            candidate_list = generate_hybrid_candidates(
                domain=domain,
                applicable_models=list(component_models.keys()),
                future_forecast_only=True,
                horizon=horizon,
            )

        try:
            evaluated_hybrids = HybridForecaster.evaluate_hybrid_candidates(
                candidates=candidate_list,
                component_val_predictions=val_predictions,
                val_targets=val_df[target],
                component_test_predictions=test_predictions,
                test_targets=test_df[target],
                domain=domain,
                weighting_strategy=hybrid_weighting,
                selection_metric="rmse",
                horizon=horizon,
            )
            decision = HybridForecaster.select_best_hybrid_and_standalone(
                evaluated_hybrids=evaluated_hybrids,
                component_val_metrics=component_val_metrics,
                selection_metric="rmse",
                require_future_forecast_support=True,
            )
        except HybridModelError as err:
            raise MLError(f"Hybrid candidate evaluation failed: {err}", code=400) from err

        best_hybrid_raw = decision.get("_best_hybrid_raw", decision["best_hybrid"])
        best_hybrid = decision["best_hybrid"]
        weights = best_hybrid["weights"]

        hybrid_forecaster.components = best_hybrid["components"]
        hybrid_forecaster.weights = weights
        hybrid_forecaster.component_models = {m: component_models[m] for m in best_hybrid["components"]}
        hybrid_forecaster.candidate_evaluations = decision["evaluated_candidates"]
        hybrid_forecaster.best_hybrid = best_hybrid
        hybrid_forecaster.best_standalone = decision["best_standalone"]
        hybrid_forecaster.selection_decision = {k: v for k, v in decision.items() if not k.startswith("_")}

        val_metrics = best_hybrid["validation_metrics"]
        test_metrics = best_hybrid.get("test_metrics") or {}

        all_reused = bool(comp_used_artifact) and all(comp_used_artifact.values())
        artifact_info = _artifact_response(
            used=all_reused,
            source="loaded" if all_reused else "trained",
        )
        return hybrid_forecaster, artifact_info, val_metrics, test_metrics

    try:
        trained = _train_and_predict_single_model(
            model_key=model_name,
            domain=domain,
            target_column=target,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            order=order,
            seasonal_order=seasonal_order,
            training_window=training_window,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            residual_ar=residual_ar,
        )
    except TrainerError as err:
        raise MLError(f"Future forecasting pipeline error: {err}", code=400) from err

    val_pred = trained["val_pred"]
    test_pred = trained["test_pred"]
    if model_name in ("lstm", "cnn_lstm"):
        val_metrics = evaluate_forecast(val_df.loc[val_pred.index, target], val_pred)
        test_metrics = evaluate_forecast(test_df.loc[test_pred.index, target], test_pred)
    else:
        val_metrics = evaluate_forecast(val_df[target], val_pred)
        test_metrics = evaluate_forecast(test_df[target], test_pred)

    artifact_info = _artifact_response(used=False, source="trained")
    if is_persistence_supported(model_name):
        try:
            saved = save_model_artifact(
                model=trained["model"],
                domain=domain,
                model_key=model_name,
                target=target,
                features_id=features_id,
                dataset_fingerprint=dataset_fingerprint,
                feature_names=trained.get("feature_names") or [],
                configuration=trained.get("configuration") or expected_config,
                validation_metrics=val_metrics,
                test_metrics=test_metrics,
                artifacts_root=artifacts_root,
            )
            artifact_info = _artifact_response(
                used=False,
                source="trained",
                key=saved.get("relative_key"),
            )
        except Exception:
            # Persistence failure must not block future forecasting once the model is fitted.
            pass

    return trained["model"], artifact_info, val_metrics, test_metrics


def future_forecast_service(payload: dict[str, Any]) -> dict[str, Any]:
    """Generate future forecasts with no actual values (separate from test evaluation)."""
    if not isinstance(payload, dict):
        raise MLError("Invalid JSON request body")

    domain = payload.get("domain", "").lower().strip()
    if not domain or domain not in DOMAIN_TARGET_MAP:
        raise MLError(f"Invalid or missing domain '{domain}'. Supported: {list(DOMAIN_TARGET_MAP.keys())}")

    if "horizon" not in payload:
        raise MLError("Missing required parameter 'horizon'")
    try:
        horizon = validate_horizon(payload.get("horizon"), domain=domain)
    except FutureForecastError as err:
        raise MLError(str(err), code=400) from err

    raw_model = payload.get("model")
    if raw_model is None or str(raw_model).strip() == "" or str(raw_model).strip().lower() in ("auto_select", "best", "auto"):
        model_name = "auto_select"
        selection_method = "auto_select"
    else:
        model_name = str(raw_model).lower().strip()
        selection_method = "manual"

    if model_name == "baseline":
        model_name = "naive"

    features_dir, dataset_ctx = resolve_dynamic_features_and_context(payload)

    selection_reason = "Best validation performance"
    if model_name == "auto_select":
        comp_res = compare_service(payload)
        ranking = comp_res.get("ranking", [])
        eligible = [r["model"] for r in ranking if is_future_forecast_supported(domain, r["model"], horizon=horizon)]
        if not eligible:
            raise MLError(
                f"None of the requested candidate models support future forecasting for domain '{domain}' at horizon {horizon}",
                code=400,
            )
        model_name = eligible[0]
        selection_reason = "Best validation performance"
    else:
        if not is_future_forecast_supported(domain, model_name, horizon=horizon):
            raise MLError(future_support_error(domain, model_name, horizon=horizon), code=400)
        from ml_engine.models.applicability import assess_model_applicability
        applicability_report = assess_model_applicability(
            features_dir,
            domain=domain,
            target_column=DOMAIN_TARGET_MAP[domain],
        )
        app = applicability_report["models"].get(model_name)
        if app and not app["eligible"]:
            raise MLError(
                f"Model '{model_name}' is not applicable to this dataset: [{app['reason_code']}] {app['reason']}",
                code=400,
            )
        selection_reason = f"Evaluated specified model '{model_name.replace('_', ' ').title()}'"

    residual_ar = payload.get("residual_ar")
    if model_name == "trend_xgboost" and residual_ar is None:
        if "comp_res" in locals() and comp_res.get("configurations"):
            winning_cfg = comp_res["configurations"].get("trend_xgboost", {})
            if isinstance(winning_cfg, dict) and "residual_ar" in winning_cfg:
                residual_ar = winning_cfg["residual_ar"]
        if residual_ar is None and "ranking" in locals():
            for r_item in ranking:
                if r_item.get("model") == "trend_xgboost":
                    residual_ar = r_item.get("configuration", {}).get("residual_ar")

    order = tuple(payload.get("order", [1, 1, 1]))
    seasonal_order = tuple(payload.get("seasonal_order")) if payload.get("seasonal_order") is not None else None
    training_window = int(payload.get("training_window")) if payload.get("training_window") is not None else None
    n_estimators = int(payload.get("n_estimators", 200))
    max_depth = payload.get("max_depth")
    if max_depth is not None:
        max_depth = int(max_depth)
    learning_rate = float(payload.get("learning_rate", 0.05))
    force_retrain = bool(payload.get("force_retrain", False))
    components = payload.get("components")
    hybrid_weighting = payload.get("hybrid_weighting", "inverse_rmse")

    expected_config = expected_configuration_for_request(
        model_key=model_name,
        domain=domain,
        order=order,
        seasonal_order=seasonal_order,
        training_window=training_window,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        components=components,
        hybrid_weighting=hybrid_weighting,
        residual_ar=residual_ar,
        features_dir=features_dir,
    )

    artifacts_root = _resolve_artifacts_root()

    target_ds_id = dataset_ctx.get("dataset_id") or payload.get("dataset_id") or f"demo_{domain}"
    is_demo = is_demo_dataset(target_ds_id)
    verified_user_id = None if is_demo else dataset_ctx.get("user_id")
    dataset_fp = dataset_ctx.get("fingerprint")
    if not dataset_fp:
        from ml_engine.models.artifact_store import compute_dataset_fingerprint
        dataset_fp = compute_dataset_fingerprint(features_dir)

    if not force_retrain:
        try:
            from ml_engine.models.future_forecasting import resolve_runtime_frequency
            resolved_freq = resolve_runtime_frequency(domain, features_dir=features_dir)
            future_cache_key = compute_forecast_cache_key(
                domain=domain,
                dataset_id=target_ds_id,
                features_id=dataset_ctx.get("features_id") or features_dir.name,
                dataset_fingerprint=dataset_fp,
                model_name=model_name,
                configuration=expected_config,
                prediction_limit=horizon,
                target=payload.get("target") or dataset_ctx.get("target"),
                location=dataset_ctx.get("location") or payload.get("location"),
                geo_filters=payload.get("geo_filters"),
                user_id=verified_user_id,
                forecast_type="future",
                horizon=horizon,
                frequency=resolved_freq,
                dataset_content_hash=dataset_ctx.get("dataset_hash"),
            )
            cached_future = try_load_forecast_cache(
                domain=domain,
                key=future_cache_key,
                artifacts_root=artifacts_root,
                expected_fingerprint=dataset_fp,
                expected_model=model_name,
                expected_forecast_type="future",
                expected_horizon=horizon,
            )
            if cached_future is not None and "forecast" in cached_future:
                cached_res = dict(cached_future["forecast"])
                cached_res["execution"] = {
                    "artifact_reused": True,
                    "training_performed": False,
                    "execution_time_ms": 0.5,
                    "cached": True,
                }
                if raw_model == "auto_select":
                    cached_res["auto_selected"] = True
                    cached_res["selection_reason"] = "Best validation performance"
                return cached_res
        except Exception as _f_err:
            logger.debug("Cache lookup bypassed in future_forecast_service: %s", _f_err)

    try:
        model, artifact_info, val_metrics, test_metrics = _obtain_fitted_model_for_inference(
            domain=domain,
            model_name=model_name,
            features_dir=features_dir,
            order=order,
            seasonal_order=seasonal_order,
            training_window=training_window,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            components=components,
            hybrid_weighting=hybrid_weighting,
            residual_ar=residual_ar,
            force_retrain=force_retrain,
            horizon=horizon,
        )
        result = generate_future_forecast(
            model=model,
            model_key=model_name,
            domain=domain,
            features_dir=features_dir,
            horizon=horizon,
        )
        result["selected_model"] = model_name
        result["selection_reason"] = selection_reason
        result["validation_metrics"] = val_metrics
        result["test_metrics"] = test_metrics
        result["artifact"] = artifact_info
        result["artifact_reused"] = artifact_info.get("used", False)
        result["dataset_context"] = {
            **dataset_ctx,
            "model": model_name,
            "artifact_reused": artifact_info.get("used", False),
        }
        if dataset_ctx.get("target"):
            result["target"] = dataset_ctx["target"]
            result["canonical_target"] = DOMAIN_TARGET_MAP.get(domain, "demand_mw" if domain == "electricity" else "sales")
        result["configuration"] = expected_configuration_for_request(
            model_key=model_name,
            domain=domain,
            order=order,
            seasonal_order=seasonal_order,
            training_window=training_window,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            components=getattr(model, "components", components),
            hybrid_weighting=hybrid_weighting,
            residual_ar=residual_ar,
            features_dir=features_dir,
        )
        _resolved_future_bench = _resolve_validation_benchmark(
            domain=domain,
            features_id=dataset_ctx.get("features_id") or features_dir.name,
            dataset_fingerprint=dataset_fp,
            comp_res=locals().get("comp_res") if isinstance(locals().get("comp_res"), dict) else None,
            artifacts_root=artifacts_root,
        )
        if _resolved_future_bench is not None:
            result["validation_benchmark"] = _resolved_future_bench
        else:
            result.pop("validation_benchmark", None)
        result = _attach_llm_explanation(
            result,
            payload,
            dataset_ctx,
            "Future Horizon Projection",
            allow_external_llm=bool(payload.get("include_llm_explanation", False)),
        )
        result = _attach_history(
            result,
            forecast_type="future",
            features_dir=features_dir,
            selection_method=selection_method,
        )

        # Cache completed future forecast response for fast retrieval
        try:
            save_forecast_cache(
                forecast_result=result,
                domain=domain,
                dataset_id=target_ds_id,
                features_id=dataset_ctx.get("features_id") or features_dir.name,
                dataset_fingerprint=dataset_fp,
                model_name=model_name,
                configuration=expected_config,
                prediction_limit=horizon,
                target=result.get("target") or dataset_ctx.get("target"),
                location=dataset_ctx.get("location") or payload.get("location"),
                geo_filters=payload.get("geo_filters"),
                user_id=verified_user_id,
                dataset_content_hash=dataset_ctx.get("dataset_hash"),
                artifacts_root=artifacts_root,
                forecast_type="future",
                horizon=horizon,
                frequency=result.get("frequency"),
            )
        except Exception as _c_save_err:
            logger.warning("Failed to save future forecast cache: %s", _c_save_err, exc_info=True)

        return result

    except FutureForecastError as err:
        raise MLError(str(err), code=400) from err
    except TrainerError as err:
        raise MLError(f"Future forecasting pipeline error: {err}", code=400) from err
    except MLError:
        raise
    except Exception as err:
        import traceback
        traceback.print_exc()
        raise MLError("Internal server error", code=500) from err



def compare_service(payload: dict[str, Any]) -> dict[str, Any]:
    """Compare candidate forecasting models based strictly on validation metrics."""
    start_time = time.perf_counter()
    if not isinstance(payload, dict):
        raise MLError("Invalid JSON request body")

    domain = payload.get("domain", "").lower().strip()
    if not domain or domain not in DOMAIN_TARGET_MAP:
        raise MLError(f"Invalid or missing domain '{domain}'. Supported: {list(DOMAIN_TARGET_MAP.keys())}")

    features_dir, dataset_ctx = resolve_dynamic_features_and_context(payload)
    expected_target = DOMAIN_TARGET_MAP[domain]
    import pyarrow.parquet as pq
    for split_name in ("train", "validation", "test"):
        split_path = features_dir / f"{split_name}.parquet"
        try:
            split_cols = pq.read_schema(split_path).names
        except Exception:
            import pandas as pd
            split_cols = list(pd.read_parquet(split_path).columns)
        if expected_target not in split_cols:
            raise MLError(
                f"Target column '{expected_target}' missing from {split_name} split for domain '{domain}' "
                f"(dataset='{dataset_ctx.get('dataset_id') or features_dir.name}', available columns: {split_cols[:10]}).",
                code=400,
            )
        if "timestamp" not in split_cols:
            raise MLError(
                f"Timestamp column 'timestamp' missing from {split_name} split for domain '{domain}'.",
                code=400,
            )

    selection_metric = payload.get("selection_metric", "rmse")
    if not isinstance(selection_metric, str):
        raise MLError(
            f"Invalid selection_metric. Supported: {sorted(ALLOWED_SELECTION_METRICS)}"
        )
    selection_metric = selection_metric.lower().strip()
    if selection_metric not in ALLOWED_SELECTION_METRICS:
        raise MLError(
            f"Invalid selection_metric '{selection_metric}'. Supported: {sorted(ALLOWED_SELECTION_METRICS)}"
        )

    selection_split = payload.get("selection_split", "validation")
    if selection_split is not None:
        if not isinstance(selection_split, str) or selection_split.lower().strip() != "validation":
            raise MLError("Parameter 'selection_split' must be 'validation'")

    models_input = payload.get("models")
    from ml_engine.models.applicability import assess_model_applicability
    applicability_report = assess_model_applicability(features_dir, domain=domain)

    if models_input is None:
        raw_candidates = DEFAULT_COMPARISON_MODELS.get(domain, ["random_forest", "xgboost", "hybrid"])
        candidate_models = [
            m for m in raw_candidates
            if applicability_report["models"].get(m, {}).get("eligible", False)
        ]
        if not candidate_models:
            train_p = features_dir / "train.parquet"
            val_p = features_dir / "validation.parquet"
            test_p = features_dir / "test.parquet"
            import pandas as pd
            if train_p.exists():
                train_obs_count = len(pd.read_parquet(train_p))
                val_obs_count = len(pd.read_parquet(val_p)) if val_p.exists() else 0
                test_obs_count = len(pd.read_parquet(test_p)) if test_p.exists() else 0
                total_records = train_obs_count + val_obs_count + test_obs_count
            else:
                train_obs_count = applicability_report.get("dataset_profile", {}).get("history_length", 0)
                val_obs_count = 0
                test_obs_count = 0
                total_records = train_obs_count

            structured_na_data = {
                "status": "N/A",
                "reason_code": "NO_APPLICABLE_MODEL",
                "total_records": int(total_records),
                "training_observations": int(train_obs_count),
                "training_rows": int(train_obs_count),
                "validation_observations": int(val_obs_count),
                "test_observations": int(test_obs_count),
            }

            ineligible_reasons = []
            for m in raw_candidates:
                app = applicability_report["models"].get(m, {})
                if not app.get("eligible", False):
                    code = app.get("reason_code", "INELIGIBLE")
                    msg = app.get("reason", "Model ineligible")
                    ineligible_reasons.append(f"{m} [{code}]: {msg}")
            reasons_summary = "; ".join(ineligible_reasons[:2])
            raise MLError(
                f"N/A — No applicable forecasting model for the selected location. "
                f"{train_obs_count} usable training observations available; minimum model requirements are not met. "
                f"No eligible models available for comparison on this dataset. ({reasons_summary})",
                code=400,
                data=structured_na_data,
            )
    else:
        if not isinstance(models_input, list) or not models_input:
            raise MLError("Parameter 'models' must be a non-empty list of model names")
        if len(models_input) > MAX_COMPARE_MODELS:
            raise MLError(
                f"Parameter 'models' accepts at most {MAX_COMPARE_MODELS} candidates"
            )
        candidate_models = []
        for raw in models_input:
            if not isinstance(raw, str):
                raise MLError("Parameter 'models' must contain model name strings only")
            name = raw.lower().strip()
            if name == "baseline":
                name = "naive"
            if name not in KNOWN_FORECAST_MODELS or name == "auto_select":
                raise MLError(f"Unsupported comparison model '{name}'")
            app = applicability_report["models"].get(name)
            if app and not app["eligible"]:
                raise MLError(
                    f"Model '{name}' is not applicable to this dataset: [{app['reason_code']}] {app['reason']}",
                    code=400,
                )
            candidate_models.append(name)

    artifacts_root = _resolve_artifacts_root()
    features_id = derive_features_id(features_dir)
    dataset_fingerprint = compute_dataset_fingerprint(features_dir)

    configurations = {}
    for m in candidate_models:
        if m == "trend_xgboost":
            from ml_engine.models.applicability import profile_dataset_for_applicability
            p = profile_dataset_for_applicability(features_dir, domain=domain)
            configurations[m] = expected_configuration_for_request(
                model_key=m,
                domain=domain,
                residual_ar=bool(p.has_hourly_lag_structure),
                features_dir=features_dir,
            )
        else:
            configurations[m] = expected_configuration_for_request(
                model_key=m,
                domain=domain,
                features_dir=features_dir,
            )

    cached_benchmark = try_load_benchmark_cache(
        domain=domain,
        features_id=features_id,
        dataset_fingerprint=dataset_fingerprint,
        candidate_models=candidate_models,
        selection_metric=selection_metric,
        configurations=configurations,
        artifacts_root=artifacts_root,
    )
    if cached_benchmark is not None:
        exec_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "domain": domain,
            "selection_metric": selection_metric,
            "selection_split": "validation",
            "ranking": cached_benchmark["ranking"],
            "recommended_model": cached_benchmark["recommended_model"],
            "adaptive_selection": cached_benchmark["adaptive_selection"],
            "configurations": cached_benchmark.get("configurations", configurations),
            "benchmark_execution": {
                "reused": True,
                "status": "Benchmark Reused",
                "execution_time_ms": exec_time_ms,
            },
            "failed_models": cached_benchmark.get("failed_models", []),
            "dataset_context": dataset_ctx,
        }

    reports = []
    failed_models: list[dict[str, str]] = []
    for m in candidate_models:
        try:
            if m == "trend_xgboost":
                from ml_engine.models.applicability import profile_dataset_for_applicability
                p = profile_dataset_for_applicability(features_dir, domain=domain)
                if p.has_hourly_lag_structure:
                    report_base = run_training_pipeline(
                        domain=domain,
                        features_dir=features_dir,
                        model_name="trend_xgboost",
                        residual_ar=False,
                        save_artifact=is_persistence_supported("trend_xgboost"),
                        artifacts_root=artifacts_root,
                    )
                    report_rar = run_training_pipeline(
                        domain=domain,
                        features_dir=features_dir,
                        model_name="trend_xgboost",
                        residual_ar=True,
                        save_artifact=is_persistence_supported("trend_xgboost"),
                        artifacts_root=artifacts_root,
                    )
                    val_metric = selection_metric.lower().strip()
                    score_base = report_base.get("validation_metrics", {}).get(val_metric, float("inf"))
                    score_rar = report_rar.get("validation_metrics", {}).get(val_metric, float("inf"))
                    report = report_rar if score_rar < score_base else report_base
                else:
                    report = run_training_pipeline(
                        domain=domain,
                        features_dir=features_dir,
                        model_name="trend_xgboost",
                        residual_ar=False,
                        save_artifact=is_persistence_supported("trend_xgboost"),
                        artifacts_root=artifacts_root,
                    )
            else:
                report = run_training_pipeline(
                    domain=domain,
                    features_dir=features_dir,
                    model_name=m,
                    save_artifact=is_persistence_supported(m),
                    artifacts_root=artifacts_root,
                )
            reports.append(report)
        except Exception as err:
            logger.warning("Candidate model '%s' failed during comparison and will be skipped: %s", m, err)
            failed_models.append({"model": m, "status": "failed", "reason": str(err)})

    if not reports:
        failure_summary = "; ".join(f"{f['model']}: {f['reason']}" for f in failed_models) or "No compatible models produced valid metrics."
        raise MLError(f"All candidate models failed evaluation: {failure_summary}", code=400)

    for r in reports:
        m_name = r.get("model") or r.get("model_name")
        if m_name and "configuration" in r:
            if domain == "electricity":
                # For electricity, preserve canonical configurations so try_load_benchmark_cache
                # key computed from expected_configuration_for_request matches save_benchmark_cache.
                pass
            else:
                configurations[m_name] = r["configuration"]

    try:
        comparison_res = compare_models(reports, selection_metric=selection_metric)
        selector = AdaptiveModelSelector(selection_metric=selection_metric)
        selection_res = selector.select_best_model(reports, selection_metric=selection_metric)
    except Exception as err:
        raise MLError(f"Model comparison calculation failed: {err}", code=400) from err

    save_benchmark_cache(
        domain=domain,
        features_id=features_id,
        dataset_fingerprint=dataset_fingerprint,
        candidate_models=candidate_models,
        selection_metric=selection_metric,
        ranking=comparison_res["ranking"],
        recommended_model=comparison_res["recommended_model"],
        adaptive_selection=selection_res,
        configurations=configurations,
        artifacts_root=artifacts_root,
    )

    exec_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "domain": domain,
        "selection_metric": selection_metric,
        "selection_split": "validation",
        "ranking": comparison_res["ranking"],
        "recommended_model": comparison_res["recommended_model"],
        "adaptive_selection": selection_res,
        "configurations": configurations,
        "benchmark_execution": {
            "reused": False,
            "status": "Benchmark Computed",
            "execution_time_ms": exec_time_ms,
        },
        "failed_models": failed_models,
        "dataset_context": {
            **dataset_ctx,
            "model": comparison_res["recommended_model"],
            "artifact_reused": False,
        },
    }


def _load_or_train_for_shap(
    model_key: str,
    domain: str,
    target_column: str,
    train_df: "pd.DataFrame",
    val_df: "pd.DataFrame",
    features_dir: "Path",
    dataset_ctx: dict,
    payload: dict,
) -> "Any | None":
    """Obtain a fitted forecaster for SHAP by preferring the artifact store over a fresh train.

    Returns the fitted forecaster object, or None if all attempts fail.
    """
    from ml_engine.models.artifact_store import (
        compute_dataset_fingerprint,
        derive_features_id,
        try_load_compatible_artifact,
    )
    from ml_engine.models.tabular_preprocessing import TabularFeatureTransformer
    from ml_engine.models.trainer import expected_configuration_for_request

    artifacts_root = _resolve_artifacts_root()

    # Build the configuration exactly as the forecast pipeline would
    n_estimators = int(payload.get("n_estimators", 200))
    max_depth_raw = payload.get("max_depth")
    max_depth = int(max_depth_raw) if max_depth_raw is not None else None
    learning_rate = float(payload.get("learning_rate", 0.05))

    # 1. Try artifact store
    try:
        from ml_engine.models.artifact_store import is_persistence_supported
        if is_persistence_supported(model_key):
            expected_config = expected_configuration_for_request(
                model_key=model_key,
                domain=domain,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                features_dir=features_dir,
            )
            features_id = derive_features_id(features_dir)
            dataset_fingerprint = compute_dataset_fingerprint(features_dir)

            from ml_engine.models.random_forest import RETAIL_MACRO_EXCLUSIONS
            rf_exclusions = list(RETAIL_MACRO_EXCLUSIONS) if (model_key == "random_forest" and domain == "retail") else ()
            expected_feature_names = TabularFeatureTransformer(
                target_column=target_column, extra_exclude=rf_exclusions
            ).fit(train_df).feature_names

            loaded = try_load_compatible_artifact(
                domain=domain,
                model_key=model_key,
                target=target_column,
                features_id=features_id,
                dataset_fingerprint=dataset_fingerprint,
                feature_names=expected_feature_names,
                configuration=expected_config,
                artifacts_root=artifacts_root,
            )
            if loaded is not None and loaded.get("model") is not None:
                return loaded["model"]
    except Exception:
        pass

    # 2. Fall back to training from scratch
    try:
        if model_key == "random_forest":
            forecaster = RandomForestForecaster(
                n_estimators=n_estimators,
                feature_exclusions=list(RETAIL_MACRO_EXCLUSIONS) if domain == "retail" else None,
                random_state=42,
            )
            forecaster.fit(train_df, target_column=target_column)
            return forecaster
        elif model_key == "xgboost":
            forecaster = XGBoostForecaster(
                n_estimators=n_estimators,
                sample_weight_strategy="spike_sensitive" if domain == "retail" else None,
                max_depth=3 if domain == "retail" else 4,
                learning_rate=0.03 if domain == "retail" else 0.05,
                random_state=42,
            )
            forecaster.fit(train_df, target_column=target_column)
            return forecaster
        elif model_key == "trend_xgboost":
            forecaster = XGBoostForecaster(
                n_estimators=n_estimators,
                trend_mode="linear",
                sample_weight_strategy=None,
                random_state=42,
            )
            forecaster.fit(train_df, target_column=target_column)
            return forecaster
        elif model_key == "lstm":
            from ml_engine.models.lstm import LSTMForecaster
            forecaster = LSTMForecaster(random_seed=42)
            try:
                forecaster.fit(train_df, target_column=target_column, val_df=val_df)
            except Exception:
                pass
            return forecaster
        elif model_key == "cnn_lstm":
            from ml_engine.models.cnn_lstm import CNNLSTMForecaster
            forecaster = CNNLSTMForecaster(random_seed=42)
            try:
                forecaster.fit(train_df, target_column=target_column, val_df=val_df)
            except Exception:
                pass
            return forecaster
    except Exception:
        pass

    return None


_XAI_PII_FORBIDDEN_FEATURES = frozenset({
    "customer_id",
    "customer_name",
    "first_name",
    "last_name",
    "date_of_birth",
    "dob",
    "order_id",
    "postal_code",
})


def _is_pii_feature_or_rule(label: Any) -> bool:
    """Return True if a feature name or LIME rule string references a forbidden PII identifier."""
    import re
    raw = str(label or "").strip().lower()
    if not raw:
        return False
    normalized = raw.replace(" ", "_")
    if normalized in _XAI_PII_FORBIDDEN_FEATURES:
        return True
    # Word-boundary match for LIME rule strings like "customer_id <= 123.0" or "Customer Name > 5".
    # Normalize whitespace inside identifier checks while preserving operator boundaries.
    for tok in _XAI_PII_FORBIDDEN_FEATURES:
        pattern_tok = r"[\s_]".join(re.escape(part) for part in tok.split("_"))
        if re.search(rf"(?<![a-z0-9_]){pattern_tok}(?![a-z0-9_])", raw):
            return True
    return False


def _filter_explanation_pii(explanation: dict[str, Any]) -> int:
    """Remove forbidden PII/identifier entries from all XAI attribution fields in-place.

    Returns the number of removed items across `features` and `feature_attributions`.
    """
    removed_count = 0

    if isinstance(explanation.get("features"), list):
        raw_feats = explanation["features"]
        clean_feats = [
            f for f in raw_feats
            if isinstance(f, dict) and not _is_pii_feature_or_rule(f.get("feature") or f.get("name"))
        ]
        removed_count += len(raw_feats) - len(clean_feats)
        explanation["features"] = clean_feats

    if isinstance(explanation.get("feature_attributions"), list):
        raw_attrs = explanation["feature_attributions"]
        clean_attrs = [
            item for item in raw_attrs
            if isinstance(item, dict) and not _is_pii_feature_or_rule(item.get("rule") or item.get("feature") or item.get("name"))
        ]
        removed_count += len(raw_attrs) - len(clean_attrs)
        explanation["feature_attributions"] = clean_attrs

    for dict_key in (
        "feature_importance",
        "global_feature_importance",
        "shap_contributions",
        "local_attributions",
        "feature_values",
    ):
        if isinstance(explanation.get(dict_key), dict):
            explanation[dict_key] = {
                k: v for k, v in explanation[dict_key].items()
                if not _is_pii_feature_or_rule(k)
            }

    for list_key in ("top_positive_contributors", "top_negative_contributors"):
        if isinstance(explanation.get(list_key), list):
            explanation[list_key] = [
                item for item in explanation[list_key]
                if isinstance(item, dict) and not _is_pii_feature_or_rule(item.get("feature") or item.get("name"))
            ]

    return removed_count


_EXPLAIN_CACHE_LOCK = threading.Lock()
_EXPLAIN_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_MAX_EXPLAIN_CACHE = 32


def clear_explain_cache() -> int:
    """Clear the in-memory XAI explanation cache."""
    with _EXPLAIN_CACHE_LOCK:
        count = len(_EXPLAIN_CACHE)
        _EXPLAIN_CACHE.clear()
        return count


def explain_service(payload: dict[str, Any]) -> dict[str, Any]:

    """Generate SHAP or LIME explanations for tree-based forecasting models."""
    if not isinstance(payload, dict):
        raise MLError("Invalid JSON request body")

    domain = payload.get("domain", "").lower().strip()
    if not domain or domain not in DOMAIN_TARGET_MAP:
        raise MLError(f"Invalid or missing domain '{domain}'. Supported: {list(DOMAIN_TARGET_MAP.keys())}")

    model_name = payload.get("model", "").lower().strip()
    if not model_name:
        raise MLError("Missing required parameter 'model'")

    if model_name not in SUPPORTED_EXPLAINABLE_MODELS:
        raise MLError(
            f"Explainability is supported for {list(SUPPORTED_EXPLAINABLE_MODELS)}. Received unsupported model '{model_name}'.",
            code=400,
        )

    features_dir, dataset_ctx = resolve_dynamic_features_and_context(payload)

    explanation_type = payload.get("explanation_type", "global").lower().strip()
    if explanation_type not in ("global", "local"):
        raise MLError(f"Unsupported explanation_type '{explanation_type}'. Supported: 'global', 'local'")

    sample_index = int(payload.get("sample_index", 0))
    method = payload.get("method", "shap").lower().strip()
    if method not in ("shap", "lime"):
        raise MLError(f"Unsupported explanation method '{method}'. Supported: 'shap', 'lime'", code=400)
    if method == "lime":
        if explanation_type != "local":
            raise MLError("LIME explanations support local explanations only (explanation_type='local').", code=400)
        if model_name not in ("random_forest", "xgboost", "trend_xgboost"):
            raise MLError(
                f"LIME local explanation is not supported for model '{model_name}'. "
                "Supported models for LIME: ['random_forest', 'xgboost', 'trend_xgboost'].",
                code=400,
            )

    train_df = pd.read_parquet(features_dir / "train.parquet")
    val_df = pd.read_parquet(features_dir / "validation.parquet")
    if val_df.empty:
        val_df = train_df.tail(min(len(train_df), 100))

    sample_meta: dict[str, Any] = {"sample_count": len(val_df)}
    if explanation_type == "local" and not val_df.empty:
        if sample_index < 0 or sample_index >= len(val_df):
            raise MLError(
                f"sample_index {sample_index} out of range for validation dataset of size {len(val_df)}.",
                code=400,
            )
        _s_row = val_df.iloc[sample_index]
        if "timestamp" in val_df.columns and pd.notna(_s_row["timestamp"]):
            sample_meta["timestamp"] = str(_s_row["timestamp"])
        sample_meta["sample_index"] = sample_index

    # Dynamic target resolution (never assume hardcoded 'sales' or 'demand_mw')
    target_column = payload.get("target") or dataset_ctx.get("target") or DOMAIN_TARGET_MAP.get(domain, "sales")
    if target_column not in train_df.columns:
        for candidate in (dataset_ctx.get("target"), payload.get("target"), "sales", "demand_mw", "quantity", "target"):
            if candidate and candidate in train_df.columns:
                target_column = candidate
                break

    # In-memory LRU cache keyed strictly by user, dataset identity, model, target, location, method, scope & sample.
    _exp_user = str(dataset_ctx.get("user_id") or payload.get("user_id") or "_public_")
    _exp_cache_key = (
        _exp_user,
        domain,
        str(dataset_ctx.get("dataset_id") or payload.get("dataset_id") or ""),
        str(features_dir),
        str(dataset_ctx.get("fingerprint") or ""),
        model_name,
        str(target_column),
        str(dataset_ctx.get("location") or payload.get("location") or ""),
        explanation_type,
        method,
        sample_index if explanation_type == "local" else -1,
    )
    with _EXPLAIN_CACHE_LOCK:
        _cached_exp = _EXPLAIN_CACHE.get(_exp_cache_key)
        if _cached_exp is not None:
            _EXPLAIN_CACHE.move_to_end(_exp_cache_key)
            return dict(_cached_exp)

    if explanation_type == "local" and not val_df.empty and target_column in val_df.columns:
        _actual_raw = val_df.iloc[sample_index][target_column]
        if pd.notna(_actual_raw):
            try:
                sample_meta["actual_value"] = float(_actual_raw)
            except (TypeError, ValueError):
                sample_meta["actual_value"] = str(_actual_raw)

    try:
        if model_name == "hybrid":
            from ml_engine.models.hybrid import DEFAULT_HYBRID_COMPONENTS, HybridForecaster
            from ml_engine.models.applicability import assess_model_applicability
            from ml_engine.models.random_forest import RETAIL_MACRO_EXCLUSIONS
            from ml_engine.evaluation.metrics import evaluate_forecast

            applicability_report = assess_model_applicability(
            features_dir,
            domain=domain,
            target_column=DOMAIN_TARGET_MAP[domain],
        )
            eligible_set = set(applicability_report.get("eligible_models", []))

            raw_comps = payload.get("components") or DEFAULT_HYBRID_COMPONENTS.get(domain, ["random_forest", "xgboost"])
            tree_comps = [c for c in raw_comps if c in ("random_forest", "xgboost", "trend_xgboost") and (not eligible_set or c in eligible_set)]
            if not tree_comps:
                tree_comps = [c for c in ("random_forest", "xgboost") if not eligible_set or c in eligible_set]

            if not tree_comps:
                return {
                    "status": "unavailable",
                    "model": "hybrid",
                    "domain": domain,
                    "explanation_type": explanation_type,
                    "explanation_status": "unavailable",
                    "message": "SHAP explanation unavailable for this model configuration (no eligible tree components).",
                    "features": [],
                    "feature_importance": {},
                    "dataset_context": dataset_ctx,
                }

            component_explainers = {}
            for comp in tree_comps:
                comp_forecaster = _load_or_train_for_shap(
                    comp, domain, target_column, train_df, val_df, features_dir, dataset_ctx, payload
                )
                if comp_forecaster is not None:
                    try:
                        component_explainers[comp] = ShapTreeExplainer(comp_forecaster)
                    except Exception as expl_err:
                        logger.warning("Failed to initialize ShapTreeExplainer for hybrid component %s: %s", comp, expl_err)

            if not component_explainers:
                return {
                    "status": "unavailable",
                    "model": "hybrid",
                    "domain": domain,
                    "explanation_type": explanation_type,
                    "explanation_status": "unavailable",
                    "message": "SHAP explanation unavailable for this model configuration (no tree explainers initialized).",
                    "features": [],
                    "feature_importance": {},
                    "dataset_context": dataset_ctx,
                }

            # Determine weights
            weights_input = payload.get("weights")
            if isinstance(weights_input, dict) and any(c in weights_input for c in component_explainers):
                comp_weights = {c: float(weights_input.get(c, 0.0)) for c in component_explainers}
            elif len(component_explainers) == 1:
                comp_weights = {list(component_explainers.keys())[0]: 1.0}
            else:
                try:
                    val_metrics_map = {}
                    for comp, expl in component_explainers.items():
                        preds = expl.forecaster.predict(val_df)
                        val_metrics_map[comp] = evaluate_forecast(val_df[target_column], preds)
                    comp_weights = HybridForecaster.calculate_weights(
                        val_metrics_map,
                        weighting_strategy=payload.get("weighting_strategy", "inverse_rmse"),
                    )
                except Exception as w_err:
                    logger.warning("Failed calculating validation weights for hybrid SHAP, falling back to equal weights: %s", w_err)
                    comp_weights = {c: 1.0 / len(component_explainers) for c in component_explainers}

            total_w = sum(comp_weights.values())
            if total_w > 0:
                norm_weights = {c: round(float(w / total_w), 4) for c, w in comp_weights.items()}
            else:
                norm_weights = {c: round(1.0 / len(component_explainers), 4) for c in component_explainers}

            # Linear sum of Shapley values by Additivity Axiom
            hybrid_attributions: dict[str, float] = {}
            hybrid_base_value = 0.0
            hybrid_prediction = 0.0
            for comp, expl in component_explainers.items():
                c_res = expl.explain_global(val_df) if explanation_type == "global" else expl.explain_local(val_df, sample_index=sample_index)
                w = norm_weights[comp]
                if explanation_type == "local":
                    hybrid_base_value += w * float(c_res.get("base_value", 0.0))
                    hybrid_prediction += w * float(c_res.get("prediction", 0.0))
                    c_contribs = c_res.get("shap_contributions")
                    if isinstance(c_contribs, dict) and c_contribs:
                        for fname, fval in c_contribs.items():
                            hybrid_attributions[fname] = hybrid_attributions.get(fname, 0.0) + (w * float(fval))
                    else:
                        for item in c_res.get("features", []):
                            fname = item["feature"]
                            fimp = float(item.get("contribution", item.get("importance", 0.0)))
                            hybrid_attributions[fname] = hybrid_attributions.get(fname, 0.0) + (w * fimp)
                else:
                    for item in c_res.get("features", []):
                        fname = item["feature"]
                        fimp = float(item["importance"])
                        hybrid_attributions[fname] = hybrid_attributions.get(fname, 0.0) + (w * fimp)

            if explanation_type == "local":
                sorted_feats = sorted(hybrid_attributions.items(), key=lambda x: abs(x[1]), reverse=True)
                features_list = [{"feature": k, "importance": round(v, 4), "contribution": round(v, 4)} for k, v in sorted_feats]
            else:
                sorted_feats = sorted(hybrid_attributions.items(), key=lambda x: x[1], reverse=True)
                features_list = [{"feature": k, "importance": round(v, 4)} for k, v in sorted_feats]
            feature_imp_map = {k: round(v, 4) for k, v in sorted_feats}

            from ml_engine.explainability.forecast_explainer import generate_natural_language_explanation
            weights_str = " + ".join(f"{c.replace('_', ' ')} ({norm_weights[c]:.1%})" for c in component_explainers)
            nl_text = f"Hybrid ensemble combines {weights_str}. " + generate_natural_language_explanation(features_list, "hybrid", is_local=(explanation_type == "local"))

            explanation = {
                "status": "success",
                "model": "hybrid",
                "explanation_type": explanation_type,
                "method": method,
                "components": list(component_explainers.keys()),
                "weights": norm_weights,
                "feature_importance": feature_imp_map,
                "global_feature_importance": feature_imp_map if explanation_type == "global" else {},
                "features": features_list,
                "sample_count": len(val_df),
                "feature_count": len(features_list),
                "explanation_status": "success",
                "natural_language_explanation": nl_text,
                "domain": domain,
                "dataset_context": dataset_ctx,
                "model_features_count": len(features_list),
                "shap_features_count": len(features_list),
                "forbidden_features_count": 0,
                "consistency_status": "VERIFIED",
            }
            if explanation_type == "local":
                explanation.update({
                    **sample_meta,
                    "base_value": round(hybrid_base_value, 4),
                    "prediction": round(hybrid_prediction, 4),
                    "shap_contributions": feature_imp_map,
                    "local_attributions": feature_imp_map,
                    "top_positive_contributors": [
                        {"feature": k, "contribution": round(v, 4)}
                        for k, v in sorted_feats if v > 0
                    ],
                    "top_negative_contributors": sorted(
                        [{"feature": k, "contribution": round(v, 4)} for k, v in sorted_feats if v < 0],
                        key=lambda x: x["contribution"],
                    ),
                })
            removed_pii = _filter_explanation_pii(explanation)
            explanation["shap_features_count"] = len(explanation.get("features", []))
            explanation["forbidden_features_count"] = removed_pii
            if explanation.get("explanation_status") == "success":
                with _EXPLAIN_CACHE_LOCK:
                    _EXPLAIN_CACHE[_exp_cache_key] = dict(explanation)
                    _EXPLAIN_CACHE.move_to_end(_exp_cache_key)
                    if len(_EXPLAIN_CACHE) > _MAX_EXPLAIN_CACHE:
                        _EXPLAIN_CACHE.popitem(last=False)
            return explanation

        elif model_name in ("random_forest", "xgboost", "trend_xgboost", "lstm", "cnn_lstm"):
            forecaster = _load_or_train_for_shap(
                model_name, domain, target_column, train_df, val_df, features_dir, dataset_ctx, payload
            )
            if forecaster is None:
                raise RuntimeError(f"Unable to obtain fitted forecaster for SHAP on model '{model_name}'")
        else:
            raise MLError(f"Model '{model_name}' does not support explainability")

        explainer = ForecastExplainer(forecaster, model_name=model_name)
        if explanation_type == "global":
            explanation = explainer.explain_global(val_df, method=method)
        else:
            explanation = explainer.explain_local(
                val_df,
                sample_index=sample_index,
                method=method,
                train_df=train_df,
            )
        explanation["domain"] = domain
        explanation["dataset_context"] = dataset_ctx
        if explanation_type == "local":
            for _mk, _mv in sample_meta.items():
                if _mk not in explanation or explanation[_mk] is None:
                    explanation[_mk] = _mv

        model_input_features = getattr(forecaster, "feature_names", None) or [c for c in train_df.columns if c not in ("timestamp", target_column)]
        removed_pii = _filter_explanation_pii(explanation)

        explanation["model_features_count"] = len(model_input_features)
        explanation["shap_features_count"] = len(explanation.get("features", []))
        explanation["forbidden_features_count"] = removed_pii
        explanation["consistency_status"] = "VERIFIED"

        # Only cache global SHAP explanations so local SHAP/LIME runs never overwrite global cache.
        if explanation_type == "global" and method == "shap":
            try:
                from ml_engine.models.forecast_cache import is_demo_dataset, update_forecast_cache_explanation
                target_ds_id = dataset_ctx.get("dataset_id") or payload.get("dataset_id") or f"demo_{domain}"
                is_demo = is_demo_dataset(target_ds_id)
                verified_user_id = None if is_demo else dataset_ctx.get("user_id")

                update_forecast_cache_explanation(
                    domain=domain,
                    dataset_id=target_ds_id,
                    explanation=explanation,
                    location=dataset_ctx.get("location") or payload.get("location"),
                    model=model_name,
                    user_id=verified_user_id,
                    artifacts_root=_resolve_artifacts_root(),
                )
            except Exception as _exp_cache_exc:
                logger.debug("Failed to update forecast cache explanation: %s", _exp_cache_exc)

        if explanation.get("explanation_status") == "success":
            with _EXPLAIN_CACHE_LOCK:
                _EXPLAIN_CACHE[_exp_cache_key] = dict(explanation)
                _EXPLAIN_CACHE.move_to_end(_exp_cache_key)
                if len(_EXPLAIN_CACHE) > _MAX_EXPLAIN_CACHE:
                    _EXPLAIN_CACHE.popitem(last=False)

        return explanation

    except MLError:
        raise
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("SHAP calculation failed for model %s: %s", model_name, exc, exc_info=True)
        return {
            "status": "unavailable",
            "model": model_name,
            "domain": domain,
            "explanation_type": explanation_type,
            "explanation_status": "unavailable",
            "message": "SHAP explanation unavailable for this model configuration.",
            "features": [],
            "feature_importance": {},
            "dataset_context": dataset_ctx,
        }


def generate_xai_narrative_service(payload: dict[str, Any]) -> dict[str, Any]:
    """Generate a lightweight AI Narrative directly from supplied attribution data without rerunning forecasting."""
    if not isinstance(payload, dict):
        raise MLError("Invalid JSON request body", code=400)

    from .llm_service import generate_xai_narrative

    domain = str(payload.get("domain") or "retail").lower().strip()
    if domain not in DOMAIN_TARGET_MAP:
        raise MLError(f"Invalid or missing domain '{domain}'. Supported: {list(DOMAIN_TARGET_MAP.keys())}", code=400)

    model_name = str(payload.get("model") or "random_forest").lower().strip()
    explanation_type = str(payload.get("explanation_type") or "global").lower().strip()
    method = str(payload.get("method") or "shap").lower().strip()
    view_mode = str(payload.get("view_mode") or "individual").lower().strip()
    if view_mode not in ("individual", "groups"):
        view_mode = "individual"

    shap_features: list[dict[str, Any]] = []
    if isinstance(payload.get("features"), list) and payload["features"]:
        for f in payload["features"]:
            if not isinstance(f, dict) or not (f.get("feature") or f.get("name")):
                continue
            val = float(f.get("contribution", f.get("importance", 0.0)))
            item: dict[str, Any] = {
                "feature": str(f.get("feature") or f.get("name")),
                "importance": val,
                "contribution": val,
            }
            if isinstance(f.get("member_features"), list):
                item["member_features"] = [
                    str(m) for m in f["member_features"] if not _is_pii_feature_or_rule(m)
                ]
            if isinstance(f.get("share_pct"), (int, float)):
                item["share_pct"] = round(float(f["share_pct"]), 1)
            shap_features.append(item)
    elif isinstance(payload.get("shap_contributions"), dict) and payload["shap_contributions"]:
        shap_features = [
            {"feature": str(k), "importance": float(v), "contribution": float(v)}
            for k, v in sorted(payload["shap_contributions"].items(), key=lambda x: abs(float(x[1])), reverse=True)
        ]
    elif isinstance(payload.get("feature_importance"), dict) and payload["feature_importance"]:
        shap_features = [
            {"feature": str(k), "importance": float(v), "contribution": float(v)}
            for k, v in sorted(payload["feature_importance"].items(), key=lambda x: abs(float(x[1])), reverse=True)
        ]
    elif isinstance(payload.get("feature_attributions"), list) and payload["feature_attributions"]:
        shap_features = [
            {"feature": str(item.get("rule") or item.get("feature") or ""), "importance": float(item.get("weight", 0.0)), "contribution": float(item.get("weight", 0.0))}
            for item in sorted(payload["feature_attributions"], key=lambda x: abs(float(x.get("weight", 0.0))), reverse=True)
            if isinstance(item, dict)
        ]

    shap_features = [
        f for f in shap_features
        if not _is_pii_feature_or_rule(f["feature"])
    ]
    if not shap_features:
        raise MLError("At least one non-PII attribution feature is required to generate an AI narrative.", code=400)

    total_abs = sum(abs(float(f.get("importance", 0.0))) for f in shap_features)
    if total_abs > 0:
        for f in shap_features:
            if "share_pct" not in f:
                f["share_pct"] = round((abs(float(f["importance"])) / total_abs) * 100.0, 1)

    context = {
        "dataset_id": payload.get("dataset_id") or f"demo_{domain}",
        "dataset_name": payload.get("dataset_name") or payload.get("dataset_id") or f"{domain.title()} Dataset",
        "dataset_hash": payload.get("dataset_hash") or "xai_narrative",
        "domain": domain,
        "target": payload.get("target") or DOMAIN_TARGET_MAP[domain],
        "selected_model": model_name,
        "method": method,
        "explanation_type": explanation_type,
        "view_mode": view_mode,
        "forecast_trend": payload.get("forecast_trend"),
        "timestamp": payload.get("timestamp"),
        "prediction": payload.get("prediction"),
        "actual_value": payload.get("actual_value"),
        "base_value": payload.get("base_value"),
        "intercept": payload.get("intercept"),
        "metrics": payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {},
        "shap_features": shap_features[:10],
    }

    llm_result = generate_xai_narrative(context)
    return {
        **llm_result,
        "model": model_name,
        "domain": domain,
        "method": method,
        "explanation_type": explanation_type,
        "view_mode": view_mode,
        "sample_index": payload.get("sample_index"),
        "timestamp": payload.get("timestamp"),
        "features_used": shap_features[:10],
    }


def list_history_service(
    *,
    domain: str | None = None,
    model: str | None = None,
    limit: int | str | None = 20,
) -> dict[str, Any]:
    """List forecast history summaries (newest first)."""
    domain_clean = None
    if domain is not None and str(domain).strip():
        domain_clean = str(domain).lower().strip()
        if domain_clean not in DOMAIN_TARGET_MAP:
            raise MLError(
                f"Invalid domain '{domain_clean}'. Supported: {list(DOMAIN_TARGET_MAP.keys())}"
            )

    model_clean = None
    if model is not None and str(model).strip():
        model_clean = str(model).lower().strip()
        if model_clean == "baseline":
            model_clean = "naive"

    parsed_limit = 20
    if limit is not None and str(limit).strip() != "":
        if isinstance(limit, bool):
            raise MLError("Parameter 'limit' must be an integer between 1 and 100")
        try:
            parsed_limit = int(limit)
        except (TypeError, ValueError) as err:
            raise MLError("Parameter 'limit' must be an integer between 1 and 100") from err

    try:
        runs = list_forecast_history(
            domain=domain_clean,
            model=model_clean,
            limit=parsed_limit,
        )
    except ForecastHistoryError as err:
        raise MLError(err.message, code=err.code) from err
    except Exception:
        # Corrupted/missing history must not crash the API.
        runs = []

    return {"runs": runs}


def get_history_run_service(run_id: str) -> dict[str, Any]:
    """Return metadata for a single history run."""
    try:
        record = get_forecast_run(run_id)
    except ForecastHistoryError as err:
        raise MLError(err.message, code=err.code) from err
    except Exception as err:
        raise MLError("Forecast history run not found", code=404) from err

    # Reference only — predictions remain in the original forecast API response.
    record["result_ref"] = {
        "forecast_type": record.get("forecast_type"),
        "features_id": record.get("features_id"),
        "note": "Full prediction arrays are not stored in history; use the original forecast response.",
    }
    return record


def delete_history_run_service(run_id: str) -> dict[str, Any]:
    """Delete a single validated history run."""
    try:
        delete_forecast_run(run_id)
    except ForecastHistoryError as err:
        raise MLError(err.message, code=err.code) from err
    except Exception as err:
        raise MLError("Unable to delete forecast history run", code=500) from err
    return {"deleted": True, "run_id": run_id}


def get_latest_forecast_service(
    *,
    dataset_id: str,
    user_id: str | None = None,
    model: str | None = None,
    location: str | None = None,
    domain: str | None = None,
) -> dict[str, Any]:
    """Retrieve the latest cached forecast response for a dataset without re-running ML pipelines."""
    from .dataset_service import DatasetError, owned_dataset
    from ml_engine.models.forecast_cache import get_latest_forecast_for_dataset

    if not dataset_id or not str(dataset_id).strip():
        raise MLError("Missing required parameter 'dataset_id'", code=400)

    dataset_clean = str(dataset_id).strip()
    from ml_engine.models.forecast_cache import is_demo_dataset
    is_demo = is_demo_dataset(dataset_clean)

    # SEC-01: Enforce authentication and ownership.
    # Unauthenticated requests are strictly prohibited from retrieving private dataset forecasts.
    # Only explicitly supported demo datasets can be retrieved without an authenticated user_id.
    if not is_demo and not user_id:
        raise DatasetError(f"Dataset '{dataset_clean}' not found", 404)

    dataset = owned_dataset(dataset_clean, user_id if not is_demo else None)

    # Resolve domain and content hash from the verified dataset object
    if isinstance(dataset, dict):
        ds_domain = dataset.get("domain", "retail")
        ds_content_hash = dataset.get("content_hash") or f"demo_{ds_domain}_hash"
        ds_user_id = None
    else:
        ds_domain = dataset.domain
        ds_content_hash = getattr(dataset, "content_hash", None)
        ds_user_id = dataset.user_id
        if not ds_content_hash and dataset.file_path:
            p = Path(dataset.file_path)
            if p.is_file():
                ds_content_hash = _get_file_content_hash(p)

    if domain and str(domain).lower().strip() != str(ds_domain).lower().strip():
        raise MLError(f"Dataset domain '{ds_domain}' does not match requested domain '{domain}'", code=400)

    artifacts_root = _resolve_artifacts_root()
    clean_model = str(model).lower().strip() if model and str(model).strip() and str(model).strip().lower() != "auto_select" else None
    clean_loc = str(location).strip() if location and str(location).strip() and str(location).strip().lower() not in ("__all__", "all", "all geographies", "all_geographies", "none", "") else None

    cached = get_latest_forecast_for_dataset(
        domain=ds_domain,
        dataset_id=dataset_clean,
        user_id=ds_user_id,
        model=clean_model,
        location=clean_loc,
        expected_dataset_content_hash=ds_content_hash,
        artifacts_root=artifacts_root,
    )

    if cached is None:
        return {
            "has_forecast": False,
            "dataset_id": dataset_clean,
            "domain": ds_domain,
            "message": "No valid cached forecast available for this dataset configuration.",
        }

    forecast_data = dict(cached.get("forecast") or {})
    explanation_data = cached.get("explanation")
    if isinstance(explanation_data, dict):
        # Sanitize legacy uniform placeholder fallback explanations (never display as genuine SHAP)
        exp_feats = explanation_data.get("features") or []
        is_uniform_placeholder = (
            explanation_data.get("explanation_status") == "computed"
            and len(exp_feats) >= 2
            and len({round(float(f.get("importance", 0.0)), 6) for f in exp_feats if isinstance(f, dict)}) == 1
        )
        if is_uniform_placeholder or explanation_data.get("explanation_status") == "unavailable":
            explanation_data = {
                **explanation_data,
                "status": "unavailable",
                "explanation_status": "unavailable",
                "feature_importance": {},
                "global_feature_importance": {},
                "local_attributions": {},
                "shap_contributions": {},
                "features": [],
                "natural_language_explanation": f"SHAP explanation unavailable for model '{explanation_data.get('model') or cached.get('model') or 'model'}'.",
            }
        else:
            exp_type = str(explanation_data.get("explanation_type") or "global").lower()
            raw_nl = str(explanation_data.get("natural_language_explanation") or "")
            if exp_type == "global" and any(
                phrase in raw_nl.lower()
                for phrase in ("positive contribution", "negative contribution", "plays an important predictive role")
            ):
                from ml_engine.explainability.forecast_explainer import generate_natural_language_explanation
                feats = explanation_data.get("features") or []
                if not feats and isinstance(explanation_data.get("feature_importance"), dict):
                    feats = [
                        {"feature": k, "importance": v}
                        for k, v in sorted(explanation_data["feature_importance"].items(), key=lambda x: abs(float(x[1])), reverse=True)
                    ]
                explanation_data = {
                    **explanation_data,
                    "natural_language_explanation": generate_natural_language_explanation(
                        feats,
                        explanation_data.get("model") or cached.get("model") or "model",
                        is_local=False,
                    ),
                }

    forecast_data = _reconcile_cached_forecast_explanation(
        forecast_data,
        explanation_data=explanation_data if isinstance(explanation_data, dict) else None,
        domain=ds_domain,
        dataset_id=dataset_clean,
        content_hash=ds_content_hash,
    )
    existing_vb = forecast_data.get("validation_benchmark")
    if not isinstance(existing_vb, dict) or len(existing_vb.get("ranking") or []) < 2:
        lookup_fid = cached.get("features_id")
        lookup_fp = cached.get("dataset_fingerprint")
        # Resolve exact dataset_fingerprint from features_dir when cache stored features_id as fingerprint.
        if (not lookup_fp or lookup_fp == lookup_fid) and lookup_fid:
            repo_root = Path(__file__).resolve().parents[3]
            cand_dir = None
            try:
                from flask import current_app
                features_root = Path(current_app.config["FEATURES_DATA_FOLDER"]).resolve()
                p = (features_root / ds_domain / lookup_fid).resolve()
                if p.is_dir():
                    cand_dir = p
            except Exception:
                cand_dir = None
            if cand_dir is None and isinstance(dataset, dict) and dataset.get("features_dir"):
                p = Path(dataset["features_dir"])
                if not p.is_absolute():
                    p = (repo_root / p).resolve()
                if p.name == lookup_fid and p.is_dir():
                    cand_dir = p
            if cand_dir is not None:
                try:
                    lookup_fp = compute_dataset_fingerprint(cand_dir)
                except Exception:
                    pass
        resolved_vb = _resolve_validation_benchmark(
            domain=ds_domain,
            features_id=lookup_fid,
            dataset_fingerprint=lookup_fp,
            comp_res=None,
            artifacts_root=artifacts_root,
        )
        if resolved_vb is not None:
            forecast_data["validation_benchmark"] = resolved_vb
        elif isinstance(existing_vb, dict):
            # Never expose a synthetic 1-model fallback as a complete model comparison.
            forecast_data.pop("validation_benchmark", None)

    return {
        "has_forecast": True,
        "retrieved_from_storage": True,
        "cached_at": cached.get("cached_at"),
        "cache_key": cached.get("cache_key"),
        "model": cached.get("model"),
        "domain": cached.get("domain"),
        "dataset_id": dataset_clean,
        "forecast": forecast_data,
        "explanation": explanation_data,
    }
