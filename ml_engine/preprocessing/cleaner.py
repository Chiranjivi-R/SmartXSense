"""Leakage-safe, conservative shared time-series cleaning helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from .calendar_features import add_region_calendar_features


class PreprocessingError(ValueError):
    """Raised when a file cannot form a usable forecasting dataset."""


def require_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise PreprocessingError(f"Missing required columns: {', '.join(missing)}")


def clean_timestamp_and_target(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, int]:
    """Drop rows with unusable timestamp/target values and sort chronologically."""
    from .feature_discovery import fast_to_datetime, to_numeric_clean
    from .schema import deduplicate_columns

    result, _ = deduplicate_columns(frame.copy())
    parsed_ts = fast_to_datetime(result["timestamp"], errors="coerce")
    if pd.api.types.is_datetime64_any_dtype(parsed_ts):
        if getattr(parsed_ts.dt, "tz", None) is None:
            result["timestamp"] = parsed_ts.dt.tz_localize("UTC")
        else:
            result["timestamp"] = parsed_ts.dt.tz_convert("UTC")
    else:
        result["timestamp"] = pd.to_datetime(parsed_ts, errors="coerce", utc=True)

    result[target] = to_numeric_clean(result[target]).replace([np.inf, -np.inf], np.nan)
    for num_col in result.select_dtypes(include="number").columns:
        if num_col != target and np.isinf(result[num_col].to_numpy(dtype="float64", na_value=np.nan)).any():
            result[num_col] = result[num_col].replace([np.inf, -np.inf], np.nan)
    before = len(result)
    result = result.dropna(subset=["timestamp", target])
    try:
        result = result.drop_duplicates()
    except TypeError:
        pass
    result = result.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if result.empty:
        raise PreprocessingError("No valid timestamp and numeric target rows remain after cleaning")
    return result, before - len(result)


def add_calendar_features(frame: pd.DataFrame, *, region: str = "other") -> tuple[pd.DataFrame, list[str]]:
    """Create deterministic calendar features only; no lag or rolling values."""
    result = frame.copy()
    timestamp = result["timestamp"].dt
    result["year"] = timestamp.year
    result["month"] = timestamp.month
    result["day"] = timestamp.day
    result["day_of_week"] = timestamp.dayofweek
    result["quarter"] = timestamp.quarter
    result["is_weekend"] = (timestamp.dayofweek >= 5).astype("int8")
    features = ["year", "month", "day", "day_of_week", "quarter", "is_weekend"]
    if timestamp.hour.nunique() > 1 or (timestamp.hour != 0).any():
        result["hour"] = timestamp.hour
        features.append("hour")
    result, region_features = add_region_calendar_features(result, region=region)
    features.extend(region_features)
    # Parquet represents timezone-aware values consistently; retaining UTC
    # eliminates ambiguous local timestamps from mixed source files.
    result["timestamp"] = result["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return result, features
