"""Orchestration between dataset persistence and ML preprocessing utilities."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from flask import current_app
from sqlalchemy.exc import SQLAlchemyError

from ml_engine.features.artifacts import materialize_forecasting_features
from ml_engine.features.common import FeatureEngineeringError
from ml_engine.preprocessing.cleaner import PreprocessingError
from ml_engine.preprocessing.calendar_features import SUPPORTED_REGIONS
from ml_engine.preprocessing.domain import preprocess_frame
from ml_engine.splitting.time_series import TimeSeriesSplitError

from ..extensions import db
from ..models import Dataset, DatasetPreprocessing
from .dataset_service import DatasetError, _extension, _read_dataset, managed_upload_path


ALLOWED_IMPUTATION = {"linear", "mean", "knn", "none"}
ALLOWED_SCALERS = {"standard", "minmax", "robust", "none"}
ALLOWED_OUTLIER_METHODS = {"iqr", "none"}


def _options(payload: object) -> dict:
    body = payload if isinstance(payload, dict) else {}
    imputation = body.get("imputation_strategy", "none")
    scaler = body.get("scaler", "none")
    outlier_method = body.get("outlier_method", "none")
    generate_lags = body.get("generate_lags", False)
    lag_intervals = body.get("lag_intervals", [])
    # Default True: connect upload flow to existing forecasting feature pipeline.
    generate_forecast_features = body.get("generate_forecast_features", True)
    dataset_region = str(body.get("dataset_region", "other")).lower().strip()
    target = body.get("target")
    time_column = body.get("time_column")
    column_mapping = body.get("column_mapping")
    if imputation not in ALLOWED_IMPUTATION or scaler not in ALLOWED_SCALERS or outlier_method not in ALLOWED_OUTLIER_METHODS:
        raise DatasetError("Invalid preprocessing parameters", errors={"preprocessing": ["Unsupported imputation, scaler, or outlier method."]})
    if not isinstance(generate_lags, bool) or not isinstance(lag_intervals, list) or not all(isinstance(value, int) and value > 0 for value in lag_intervals):
        raise DatasetError("Invalid preprocessing parameters", errors={"generate_lags": ["Must be a boolean."], "lag_intervals": ["Must contain positive integers."]})
    if generate_lags:
        raise DatasetError("Invalid preprocessing parameters", errors={"generate_lags": ["Lag features are not available during preprocessing."]})
    if not isinstance(generate_forecast_features, bool):
        raise DatasetError(
            "Invalid preprocessing parameters",
            errors={"generate_forecast_features": ["Must be a boolean."]},
        )
    if dataset_region not in SUPPORTED_REGIONS:
        raise DatasetError("Invalid preprocessing parameters", errors={"dataset_region": ["Must be India, UK, or Other."]})
    return {
        "imputation": imputation,
        "scaler": scaler,
        "outlier_method": outlier_method,
        "generate_forecast_features": generate_forecast_features,
        "dataset_region": dataset_region,
        "target": str(target).strip() if target else None,
        "time_column": str(time_column).strip() if time_column else None,
        "column_mapping": column_mapping if isinstance(column_mapping, dict) else None,
    }


def _processed_root() -> Path:
    return Path(current_app.config["PROCESSED_DATA_FOLDER"]).resolve()


def _features_root() -> Path:
    configured = current_app.config.get("FEATURES_DATA_FOLDER")
    if configured:
        return Path(str(configured)).resolve()
    return (Path(__file__).resolve().parents[3] / "ml_engine" / "data" / "features").resolve()


def _safe_relative_path(path: Path) -> str:
    project_root = Path(__file__).resolve().parents[3]
    try:
        return path.resolve().relative_to(project_root).as_posix()
    except ValueError:
        # Configuration may deliberately use external managed storage. Do not
        # expose it; the API still returns a stable managed-file identifier.
        return f"ml_engine/data/processed/{path.parent.name}/{path.name}"


def _is_managed_features(path: Path) -> bool:
    try:
        path.resolve().relative_to(_features_root())
        return True
    except ValueError:
        return False


def preprocess_dataset(dataset: Dataset, payload: object) -> tuple[DatasetPreprocessing, dict]:
    """Create cleaned Parquet data and optional forecasting feature splits.

    Feature splits reuse ``prepare_forecasting_data`` (same pipeline as demo
    datasets). Small datasets that cannot satisfy chronological split rules
    still succeed for cleaning, with ``features_ready=false``.
    """
    options = _options(payload)
    raw_path = managed_upload_path(dataset)
    preprocessing_id = str(uuid.uuid4())
    output_dir = _processed_root() / dataset.domain
    output_path = output_dir / f"proc_{preprocessing_id}.parquet"
    features_dir_path: Path | None = None

    from ml_engine.preprocessing.feature_discovery import discover_features_and_resolve_schema

    try:
        frame = _read_dataset(raw_path, _extension(dataset.filename))
        schema_res = discover_features_and_resolve_schema(
            frame,
            domain=dataset.domain,
            explicit_target=options["target"],
            explicit_time_col=options["time_column"],
            explicit_mapping=options["column_mapping"],
        )

        if not schema_res.is_valid:
            raise DatasetError(
                "Dataset preprocessing failed: " + " ".join(schema_res.validation_issues),
                400,
                {"schema": schema_res.validation_issues},
            )

        if schema_res.is_ambiguous_target and not options["target"]:
            raise DatasetError(
                schema_res.explanation,
                400,
                {
                    "schema": [schema_res.explanation],
                    "ambiguous_targets": schema_res.ambiguous_targets,
                    "target_candidates": schema_res.target_candidates,
                    "time_column": schema_res.time_column,
                    "predictors": list(schema_res.numeric_columns) + list(schema_res.categorical_columns),
                    "requires_target_selection": True,
                    "actionable_hint": "Select the target column you want to forecast from the candidates below and confirm.",
                },
            )

        raw_body = payload if isinstance(payload, dict) else {}
        req_location = str(raw_body.get("location")).strip() if raw_body.get("location") else None
        req_predictors = raw_body.get("predictors") or raw_body.get("selected_predictors")

        if getattr(schema_res, "is_multiseries", False):
            if req_location and req_location in getattr(schema_res, "detected_geographic_series", []):
                schema_res.target_column = req_location
            adapted_frame = schema_res.adapt_frame(frame)
            eff_target = schema_res.canonical_target
            eff_time = "timestamp"
        elif getattr(schema_res, "synthetic_time_parts", []):
            adapted_frame = schema_res.adapt_frame(frame)
            eff_target = schema_res.canonical_target
            eff_time = "timestamp"
        else:
            adapted_frame = frame
            eff_target = schema_res.target_column
            eff_time = schema_res.time_column

        original_rows = int(len(frame))
        original_columns = int(len(frame.columns))
        raw_missing_cells = int(frame.isna().sum().sum())

        processed, features, _removed_rows = preprocess_frame(
            adapted_frame,
            dataset.domain,
            region=options["dataset_region"],
            target=eff_target,
            time_column=eff_time,
        )
        if req_predictors and isinstance(req_predictors, list) and not getattr(schema_res, "is_multiseries", False):
            from ml_engine.preprocessing.schema import normalise_column_name
            allowed_norms = {normalise_column_name(p) for p in req_predictors if str(p).strip()}
            keep_cols = [
                c for c in processed.columns
                if c in {"timestamp", schema_res.canonical_target, "calendar_region"}
                or c in features
                or c in allowed_norms
            ]
            if keep_cols:
                processed = processed[keep_cols]

        processed["calendar_region"] = options["dataset_region"]
        # Safely sanitize any mixed-scalar or unsupported object columns before Parquet export
        unsupported_norm_cols = {
            c for c in list(processed.columns)
            if any(
                schema_res.column_roles.get(orig) == "excluded_unsupported_type"
                and (orig == c or orig.lower().replace(" ", "_") == c)
                for orig in schema_res.column_roles
            )
        }
        if unsupported_norm_cols:
            processed = processed.drop(columns=[c for c in unsupported_norm_cols if c in processed.columns])
        for obj_col in processed.select_dtypes(include=["object"]).columns:
            non_null_obj = processed[obj_col].dropna()
            if non_null_obj.map(lambda v: isinstance(v, (dict, list, set, tuple, bytes))).any():
                processed = processed.drop(columns=[obj_col])
            elif non_null_obj.map(type).nunique() > 1:
                processed[obj_col] = processed[obj_col].where(
                    processed[obj_col].isna(),
                    processed[obj_col].astype(str),
                )
        output_dir.mkdir(parents=True, exist_ok=True)
        processed.to_parquet(output_path, index=False)
    except (DatasetError, PreprocessingError) as exc:
        output_path.unlink(missing_ok=True)
        if isinstance(exc, DatasetError):
            raise
        raise DatasetError("Dataset preprocessing failed", 400, {"schema": [str(exc)]}) from exc
    except (OSError, ValueError, ImportError) as exc:
        output_path.unlink(missing_ok=True)
        raise DatasetError("Dataset preprocessing failed", 500) from exc

    features_payload: dict = {
        "features_ready": False,
        "feature_names": [],
        "features_dir": None,
        "train_rows": 0,
        "validation_rows": 0,
        "test_rows": 0,
        "target": schema_res.target_column,
        "canonical_target": schema_res.canonical_target,
        "time_column": schema_res.time_column,
        "column_mapping": schema_res.canonical_mapping,
    }
    lineage: dict = {
        "lags": [],
        "features_ready": False,
        "target": schema_res.target_column,
        "canonical_target": schema_res.canonical_target,
        "time_column": schema_res.time_column,
        "column_mapping": schema_res.canonical_mapping,
    }

    if options["generate_forecast_features"]:
        try:
            # Reconstruct a typed frame for feature engineering (parquet round-trip).
            processed_frame = pd_read_parquet_safe(output_path)
            materialized = materialize_forecasting_features(
                processed_frame,
                dataset.domain,
                output_root=_features_root(),
                artifact_id=preprocessing_id,
            )
            features_dir_path = Path(materialized["features_dir"])
            relative_features = _safe_relative_path(features_dir_path)
            det_freq = (materialized.get("report") or {}).get("detected_frequency") or getattr(schema_res, "temporal_frequency", None)
            active_predictors = [
                c for c in processed.columns
                if c not in {"timestamp", schema_res.canonical_target, "calendar_region"}
                and c not in set(features)
            ]
            geo_info = {
                "has_geography": bool(getattr(schema_res, "is_multiseries", False) or getattr(schema_res, "geographic_columns", [])),
                "dataset_format": getattr(schema_res, "dataset_format", "tabular_single"),
                "geographic_level": getattr(schema_res, "geographic_level", None),
                "detected_geographic_series": list(getattr(schema_res, "detected_geographic_series", [])),
                "geographic_columns": list(getattr(schema_res, "geographic_columns", [])),
                "parent_totals": list(getattr(schema_res, "detected_parent_totals", [])),
                "allow_aggregate": bool(getattr(schema_res, "allow_aggregate", False)),
                "aggregation_disabled_reason": str(getattr(schema_res, "aggregation_disabled_reason", "")),
                "coverage_meta": dict(getattr(schema_res, "aggregation_coverage", {})),
                "selected_location": req_location or "All Geographies",
            }
            dup_handled = int(schema_res.duplicate_timestamps)
            removed_reason = (
                f"Removed or consolidated {_removed_rows} invalid, blank/footer, or duplicate timestamp rows."
                if _removed_rows > 0
                else "No rows removed; all observations had valid timestamps and numeric targets."
            )
            preprocessing_summary = {
                "original_rows": original_rows,
                "original_columns": original_columns,
                "dataset_format": getattr(schema_res, "dataset_format", "tabular_single"),
                "is_multiseries": bool(getattr(schema_res, "is_multiseries", False)),
                "detected_timestamp": schema_res.time_column,
                "detected_frequency": det_freq,
                "detected_target": schema_res.target_column,
                "canonical_target": schema_res.canonical_target,
                "unit": getattr(schema_res, "unit", "Unspecified in source"),
                "unit_label": getattr(schema_res, "unit_label", ""),
                "unit_source": getattr(schema_res, "unit_source", "unspecified"),
                "selected_predictors": active_predictors,
                "original_predictors": list(schema_res.numeric_columns) + list(schema_res.categorical_columns),
                "excluded_columns": list(schema_res.excluded_columns),
                "excluded_reasons": dict(schema_res.excluded_reasons),
                "missing_values_handled": raw_missing_cells,
                "duplicate_records_handled": dup_handled,
                "rows_removed": int(_removed_rows),
                "rows_removed_reason": removed_reason,
                "final_observations": int(len(processed)),
                "train_rows": materialized["train_rows"],
                "validation_rows": materialized["validation_rows"],
                "test_rows": materialized["test_rows"],
                "geographic_info": geo_info,
                "validation_warnings": list(schema_res.validation_warnings),
            }
            features_payload = {
                "features_ready": True,
                "feature_names": materialized["feature_names"],
                "features_dir": relative_features,
                "features_id": materialized["features_id"],
                "train_rows": materialized["train_rows"],
                "validation_rows": materialized["validation_rows"],
                "test_rows": materialized["test_rows"],
                "feature_report": materialized["report"],
                "target": schema_res.target_column,
                "canonical_target": schema_res.canonical_target,
                "time_column": schema_res.time_column,
                "column_mapping": schema_res.canonical_mapping,
                "detected_frequency": det_freq,
                "unit": getattr(schema_res, "unit", "Unspecified in source"),
                "unit_label": getattr(schema_res, "unit_label", ""),
                "unit_source": getattr(schema_res, "unit_source", "unspecified"),
                "is_multiseries": bool(getattr(schema_res, "is_multiseries", False)),
                "dataset_format": getattr(schema_res, "dataset_format", "tabular_single"),
                "selected_predictors": active_predictors,
                "excluded_columns": list(schema_res.excluded_columns),
                "excluded_reasons": dict(schema_res.excluded_reasons),
                "geographic_info": geo_info,
                "preprocessing_summary": preprocessing_summary,
            }
            lineage = {
                "lags": list(materialized["feature_names"]),
                "features_ready": True,
                "features_dir": relative_features,
                "features_id": materialized["features_id"],
                "target": schema_res.target_column,
                "canonical_target": schema_res.canonical_target,
                "time_column": schema_res.time_column,
                "column_mapping": schema_res.canonical_mapping,
                "detected_frequency": det_freq,
                "location": req_location or "All Geographies",
                "selected_predictors": active_predictors,
                "unit": getattr(schema_res, "unit", "Unspecified in source"),
                "unit_label": getattr(schema_res, "unit_label", ""),
                "unit_source": getattr(schema_res, "unit_source", "unspecified"),
                "is_multiseries": bool(getattr(schema_res, "is_multiseries", False)),
                "dataset_format": getattr(schema_res, "dataset_format", "tabular_single"),
                "allow_aggregate": bool(getattr(schema_res, "allow_aggregate", False)),
                "aggregation_disabled_reason": str(getattr(schema_res, "aggregation_disabled_reason", "")),
                "coverage_meta": dict(getattr(schema_res, "aggregation_coverage", {})),
                "preprocessing_summary": preprocessing_summary,
            }
        except (FeatureEngineeringError, TimeSeriesSplitError, ValueError, OSError) as exc:
            if features_dir_path is not None and _is_managed_features(features_dir_path):
                shutil.rmtree(features_dir_path, ignore_errors=True)
            features_payload = {
                "features_ready": False,
                "feature_names": [],
                "features_dir": None,
                "train_rows": 0,
                "validation_rows": 0,
                "test_rows": 0,
                "features_error": (
                    "Forecasting feature splits could not be generated from this dataset. "
                    f"Reason: {exc}. Ensure the dataset has enough chronological observations "
                    "after cleaning (at least 3 unique timestamps; lag warm-up may remove early rows)."
                ),
            }
            lineage = {"lags": [], "features_ready": False, "features_error": str(exc)}

    try:
        record = DatasetPreprocessing(
            preprocessing_id=preprocessing_id,
            dataset_id=dataset.dataset_id,
            imputation_strategy=options["imputation"],
            scaler_type=options["scaler"],
            lags_generated_json=json.dumps(lineage),
            processed_file_path=str(output_path),
        )
        db.session.add(record)
        dataset.status = "processed"
        db.session.commit()
    except SQLAlchemyError as exc:
        db.session.rollback()
        output_path.unlink(missing_ok=True)
        if features_dir_path is not None and _is_managed_features(features_dir_path):
            shutil.rmtree(features_dir_path, ignore_errors=True)
        raise DatasetError("Unable to save preprocessing results", 500) from exc

    return record, {
        "processed_dataset_id": record.preprocessing_id,
        "processed_rows": len(processed),
        "features_generated": features,
        "output_file_path": _safe_relative_path(output_path),
        **features_payload,
    }


def pd_read_parquet_safe(path: Path):
    import pandas as pd

    return pd.read_parquet(path)


def cleanup_feature_artifacts_for_preprocessing(record: DatasetPreprocessing) -> None:
    """Remove managed feature-split directories referenced by a preprocessing record."""
    if not record.lags_generated_json:
        return
    try:
        payload = json.loads(record.lags_generated_json)
    except json.JSONDecodeError:
        return
    if not isinstance(payload, dict):
        return
    features_dir = payload.get("features_dir")
    if not features_dir:
        return
    path = Path(str(features_dir))
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[3]
        path = (project_root / path).resolve()
    else:
        path = path.resolve()
    if _is_managed_features(path) and path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
