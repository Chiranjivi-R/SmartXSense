"""Domain-aware retail and electricity preprocessing transformations."""

from __future__ import annotations

import pandas as pd

from .cleaner import PreprocessingError, add_calendar_features, clean_timestamp_and_target, require_columns
from .schema import normalise_domain_schema


def preprocess_retail(
    frame: pd.DataFrame,
    *,
    region: str = "other",
    target: str | None = None,
    time_column: str | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    """Normalize heterogeneous retail datasets to timestamp and numeric sales."""
    result = normalise_domain_schema(frame, "retail", target=target, time_column=time_column)
    require_columns(result, {"timestamp", "sales"})
    cleaned, removed = clean_timestamp_and_target(result, "sales")
    cleaned, features = add_calendar_features(cleaned, region=region)
    return cleaned, features, removed


def preprocess_electricity(
    frame: pd.DataFrame,
    *,
    region: str = "other",
    target: str | None = None,
    time_column: str | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    """Normalize electricity demand profiles to canonical timestamp and demand_mw cleanly across frequencies."""
    result = normalise_domain_schema(frame, "electricity", target=target, time_column=time_column)
    require_columns(result, {"timestamp", "demand_mw"})

    # Drop irrelevant index and zero-variance constant predictor columns before modeling
    drop_cols: list[str] = []
    for col in list(result.columns):
        if col in ("timestamp", "demand_mw"):
            continue
        col_low = str(col).strip().lower()
        if col_low.startswith("unnamed") or col_low in {"index", "row_id", "level_0", "id"}:
            drop_cols.append(col)
        elif result[col].dropna().nunique() <= 1 and len(result) > 1:
            drop_cols.append(col)
    if drop_cols:
        result = result.drop(columns=drop_cols)

    cleaned, removed = clean_timestamp_and_target(result, "demand_mw")

    # Exact source-row duplicates are removed above. Timestamp-only duplicates are resolved
    # deterministically keeping first valid observation without inventing synthetic demand values.
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    removed += before - len(cleaned)

    # Bounded imputation on exogenous numeric predictors (never zero-fill target demand)
    for col in cleaned.columns:
        if col in ("timestamp", "demand_mw"):
            continue
        if pd.api.types.is_numeric_dtype(cleaned[col]) and cleaned[col].isna().any():
            filled = cleaned[col].interpolate(method="linear", limit=3, limit_direction="both")
            if filled.isna().any():
                med = filled.median()
                if pd.notna(med):
                    filled = filled.fillna(med)
            cleaned[col] = filled

    cleaned, features = add_calendar_features(cleaned, region=region)
    return cleaned, features, removed


def preprocess_frame(
    frame: pd.DataFrame,
    domain: str,
    *,
    region: str = "other",
    target: str | None = None,
    time_column: str | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    if domain == "retail":
        return preprocess_retail(frame, region=region, target=target, time_column=time_column)
    if domain == "electricity":
        return preprocess_electricity(frame, region=region, target=target, time_column=time_column)
    raise PreprocessingError("Unsupported dataset domain")
