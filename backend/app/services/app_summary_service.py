"""Application summary services for Dashboard, Reports, Models, and Settings.

Derives read-only facts from forecast history and the authoritative capability matrix.
Does not invent metrics or expose arbitrary filesystem paths.
"""

from __future__ import annotations

from typing import Any

from ml_engine.history.forecast_history import (
    ForecastHistoryError,
    get_all_forecast_history_index,
    get_forecast_run,
    list_forecast_history,
)
from ml_engine.models.capability_matrix import (
    DEFAULT_COMPARE_MODELS,
    SUPPORTED_DOMAINS,
    get_models_catalog_payload,
)
from ml_engine.models.trainer import DOMAIN_TARGET_MAP
from .forecast_summary_service import build_forecast_summary


class AppSummaryError(ValueError):
    def __init__(self, message: str, code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


def _safe_history_runs(limit: int = 100) -> list[dict[str, Any]]:
    try:
        return list_forecast_history(limit=limit)
    except ForecastHistoryError:
        return []
    except Exception:
        return []


def _safe_all_history_runs() -> list[dict[str, Any]]:
    try:
        return get_all_forecast_history_index()
    except ForecastHistoryError:
        return []
    except Exception:
        return []


def _domain_distribution(runs: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {domain: 0 for domain in SUPPORTED_DOMAINS}
    for run in runs:
        domain = str(run.get("domain") or "").lower()
        if domain in counts:
            counts[domain] += 1
        elif domain:
            counts[domain] = counts.get(domain, 0) + 1
    return counts


def _model_distribution(runs: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for run in runs:
        model = str(run.get("model") or "").lower()
        if not model:
            continue
        counts[model] = counts.get(model, 0) + 1
    return counts


def get_dashboard_summary(*, recent_limit: int = 10, domain: str | None = None) -> dict[str, Any]:
    """Build a real dashboard summary from complete forecast history metadata.

    When `domain` is supplied ('retail' or 'electricity'), KPI cards, latest execution,
    latest valid evaluation metrics, model distribution, and recent runs are scoped to
    that domain, while `overall_total_runs` and `domain_distribution` always reflect
    complete counts across all domains.
    """
    if isinstance(recent_limit, bool) or not isinstance(recent_limit, int):
        raise AppSummaryError("Parameter 'recent_limit' must be an integer between 1 and 50")
    if recent_limit < 1 or recent_limit > 50:
        raise AppSummaryError("Parameter 'recent_limit' must be between 1 and 50")

    domain_clean: str | None = None
    if domain is not None and str(domain).strip():
        domain_clean = str(domain).lower().strip()
        if domain_clean not in DOMAIN_TARGET_MAP:
            raise AppSummaryError(
                f"Invalid domain '{domain_clean}'. Supported: {SUPPORTED_DOMAINS}"
            )

    all_runs = _safe_all_history_runs()
    overall_total_runs = len(all_runs)
    domain_dist = _domain_distribution(all_runs)
    latest_overall = all_runs[0] if all_runs else None

    scoped_runs = (
        [r for r in all_runs if str(r.get("domain") or "").lower() == domain_clean]
        if domain_clean
        else all_runs
    )

    total_runs = len(scoped_runs)
    future_count = sum(1 for run in scoped_runs if run.get("forecast_type") == "future")
    test_count = sum(1 for run in scoped_runs if run.get("forecast_type") == "test_evaluation")

    latest = scoped_runs[0] if scoped_runs else None

    # Use the latest execution in scope that actually carries valid evaluation metrics
    # (future forecast runs do not have actuals / RMSE / MAPE).
    latest_metrics_run = next(
        (
            r for r in scoped_runs
            if isinstance(r.get("metrics"), dict)
            and (r["metrics"].get("rmse") is not None or r["metrics"].get("mape") is not None)
        ),
        None,
    )
    latest_metrics = None
    if latest_metrics_run and isinstance(latest_metrics_run.get("metrics"), dict):
        latest_metrics = {
            key: latest_metrics_run["metrics"].get(key)
            for key in ("mae", "rmse", "mape", "r2")
            if latest_metrics_run["metrics"].get(key) is not None
        }

    latest_future_run = next(
        (r for r in scoped_runs if r.get("forecast_type") == "future" and r.get("horizon") is not None),
        None,
    )

    catalog = get_models_catalog_payload()
    return {
        "selected_domain": domain_clean,
        "overall_total_runs": overall_total_runs,
        "total_forecast_runs": total_runs,
        "domain_total_runs": total_runs,
        "test_evaluation_runs": test_count,
        "future_forecast_runs": future_count,
        "latest_horizon": latest_future_run.get("horizon") if latest_future_run else None,
        "available_domains": SUPPORTED_DOMAINS,
        "available_models": [item["key"] for item in catalog["models"]],
        "domain_distribution": domain_dist,
        "model_distribution": _model_distribution(scoped_runs),
        "latest_forecast": latest,
        "latest_domain": latest.get("domain") if latest else None,
        "latest_overall_domain": latest_overall.get("domain") if latest_overall else None,
        "latest_model": latest.get("model") if latest else None,
        "latest_metrics": latest_metrics,
        "latest_metrics_run_id": latest_metrics_run.get("run_id") if latest_metrics_run else None,
        "latest_metrics_model": latest_metrics_run.get("model") if latest_metrics_run else None,
        "latest_metrics_timestamp": latest_metrics_run.get("timestamp") if latest_metrics_run else None,
        "recent_runs": scoped_runs[:recent_limit],
        "default_compare_models": DEFAULT_COMPARE_MODELS,
    }


def list_reports(*, domain: str | None = None, limit: int = 20) -> dict[str, Any]:
    """List report summaries from forecast history (metadata only)."""
    domain_clean = None
    if domain is not None and str(domain).strip():
        domain_clean = str(domain).lower().strip()
        if domain_clean not in DOMAIN_TARGET_MAP:
            raise AppSummaryError(
                f"Invalid domain '{domain_clean}'. Supported: {SUPPORTED_DOMAINS}"
            )

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise AppSummaryError("Parameter 'limit' must be an integer between 1 and 100")
    if limit < 1 or limit > 100:
        raise AppSummaryError("Parameter 'limit' must be between 1 and 100")

    try:
        runs = list_forecast_history(domain=domain_clean, limit=limit)
    except ForecastHistoryError as err:
        raise AppSummaryError(err.message, code=err.code) from err
    except Exception:
        runs = []

    reports = []
    for run in runs:
        reports.append(
            {
                "report_id": run.get("run_id"),
                "run_id": run.get("run_id"),
                "timestamp": run.get("timestamp"),
                "domain": run.get("domain"),
                "model": run.get("model"),
                "target": run.get("target"),
                "forecast_type": run.get("forecast_type"),
                "metrics": run.get("metrics"),
                "prediction_count": run.get("prediction_count"),
                "horizon": run.get("horizon"),
                "artifact_source": run.get("artifact_source"),
                "features_id": run.get("features_id"),
            }
        )
    return {"reports": reports, "count": len(reports)}


def get_report(run_id: str) -> dict[str, Any]:
    try:
        record = get_forecast_run(run_id)
    except ForecastHistoryError as err:
        raise AppSummaryError(err.message, code=err.code) from err
    except Exception as err:
        raise AppSummaryError("Report not found", code=404) from err

    clean = {key: value for key, value in record.items() if key != "predictions"}
    clean["report_id"] = clean.get("run_id")
    clean["forecast_summary"] = build_forecast_summary(clean)

    ds_info = clean.get("dataset_info") or {}
    ds_intel = clean.get("dataset_intelligence") or {}
    unit = ds_info.get("unit") or ds_intel.get("unit") or clean.get("unit") or "Unspecified in source"
    unit_source = ds_info.get("unit_source") or ds_intel.get("unit_source") or clean.get("unit_source") or "unspecified"
    unit_label = ds_info.get("unit_label") or ds_intel.get("unit_label") or clean.get("unit_label") or ""
    clean["unit"] = unit
    clean["unit_source"] = unit_source
    clean["unit_label"] = unit_label
    if isinstance(clean.get("dataset_intelligence"), dict):
        clean["dataset_intelligence"]["unit"] = unit
        clean["dataset_intelligence"]["unit_source"] = unit_source
        clean["dataset_intelligence"]["unit_label"] = unit_label
    if isinstance(clean.get("dataset_info"), dict):
        clean["dataset_info"]["unit"] = unit
        clean["dataset_info"]["unit_source"] = unit_source
        clean["dataset_info"]["unit_label"] = unit_label
    return clean


def get_models_catalog() -> dict[str, Any]:
    return get_models_catalog_payload()


def get_system_info() -> dict[str, Any]:
    """Read-only system information for Settings."""
    catalog = get_models_catalog()
    return {
        "application": "SmartXSense",
        "frontend_version": "1.0.0",
        "api_version": "v1",
        "backend_status": "ok",
        "supported_domains": SUPPORTED_DOMAINS,
        "supported_models": [item["key"] for item in catalog["models"]],
        "apis": {
            "forecasting": True,
            "future_forecasting": True,
            "explainability": True,
            "datasets": True,
            "history": True,
            "dashboard": True,
            "reports": True,
            "settings": True,
            "health": True,
        },
        "capabilities": {
            "model_persistence": True,
            "forecast_history": True,
            "client_side_export": True,
            "dataset_upload": True,
        },
        "notes": [
            "Settings are read-only system facts derived from the live application.",
            "User preference toggles are not persisted in this academic build.",
            "Forecast history and model artifacts use controlled file-based storage.",
        ],
    }
