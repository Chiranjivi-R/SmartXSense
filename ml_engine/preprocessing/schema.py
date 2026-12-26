"""Column-name normalization and source-schema alias resolution."""

from __future__ import annotations

import re
from typing import Any
import unicodedata

import pandas as pd


RETAIL_ALIASES = {
    "timestamp": {
        "date", "invoice_date", "datetime", "date_time", "transaction_date", "order_date",
        "invoicedate", "orderdate", "transactiondate", "purchase_date", "sales_date",
        "created_at", "updated_at", "event_time", "event_date", "timestamp_utc",
    },
    "sales": {
        "units_sold", "units", "quantity", "qty", "demand", "sales_units",
        "quantity_sold", "demand_units", "orders", "order_count", "revenue",
        "amount", "volume", "sales_revenue", "total_sales",
    },
    "product_id": {"item_id", "sku", "brand", "stock_code", "stockcode"},
    "store_id": {"store", "store_code", "store_format", "location"},

    "price": {"selling_price", "base_price_inr", "base_price", "price_inr", "unit_price", "unitprice"},
    "revenue": {"revenue_inr", "sales_revenue"},
    "holiday_flag": {"holiday", "is_holiday"},
    "festival_flag": {"festival", "is_festival"},
    "temperature_c": {"temperature", "temperature_celsius"},
}


ELECTRICITY_ALIASES = {
    "timestamp": {"date_time", "datetime", "date", "time", "datehour", "date_hour", "timestamp_utc"},
    "demand_mw": {
        "hourly_demand_met_mw",
        "hourly_demand_met_in_mw",
        "hourly_demand_met",
        "demand_met_mw",
        "demand_met",
        "grid_load_mw",
        "grid_load",
        "load_mw",
        "load",
        "demand",
        "power",
        "power_consumption",
        "electricity_demand",
        "electricity_consumption",
        "energy_consumption",
        "energy_usage",
        "active_power",
        "total_load",
        "actual_load",
        "system_load",
        "net_load",
        "consumption",
        "energy",
        "usage",
    },
}

DOMAIN_TARGETS = {"retail": "sales", "electricity": "demand_mw"}


def normalise_column_name(name: object) -> str:
    """Convert source-specific headings to stable snake_case names."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return re.sub(r"_+", "_", text)


def normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize headings and make duplicate normalized headings unique."""
    result = frame.copy()
    used: dict[str, int] = {}
    normalized: list[str] = []
    for column in result.columns:
        base = normalise_column_name(column) or "unnamed_column"
        used[base] = used.get(base, 0) + 1
        normalized.append(base if used[base] == 1 else f"{base}_{used[base]}")
    result.columns = normalized
    return result


def rename_aliases(frame: pd.DataFrame, aliases: dict[str, set[str]]) -> pd.DataFrame:
    """Rename the first available source alias for each canonical concept."""
    result = frame.copy()
    rename_map: dict[str, str] = {}
    existing = set(result.columns)
    for canonical, candidates in aliases.items():
        if canonical in existing:
            continue
        match = next((candidate for candidate in candidates if candidate in existing), None)
        if match is not None:
            rename_map[match] = canonical
            existing.remove(match)
            existing.add(canonical)
    return result.rename(columns=rename_map)


def _combine_electricity_year(
    frame: pd.DataFrame,
    *,
    time_column: str | None = None,
    year_column: str | None = None,
) -> pd.DataFrame:
    """Attach a separate Year value when the timestamp source lacks one.

    Safely discovers year and time/date columns even with casing and whitespace differences
    (e.g., 'Year' / ' Date '), cleans float/numeric year strings (e.g. 2025.0 -> '2025'),
    and preserves original column names and all observations.
    """
    if frame.empty:
        return frame

    time_col = time_column if time_column and time_column in frame.columns else None
    year_col = year_column if year_column and year_column in frame.columns else None

    # Discover time column if not explicitly supplied
    if not time_col:
        if "timestamp" in frame.columns:
            time_col = "timestamp"
        else:
            time_candidates = {
                "timestamp", "date_time", "datetime", "date", "time",
                "datehour", "date_hour", "timestamp_utc",
            }
            for col in frame.columns:
                norm_c = normalise_column_name(col)
                if norm_c in time_candidates or str(col).strip().lower() in time_candidates:
                    time_col = col
                    break

    # Discover year column if not explicitly supplied
    if not year_col:
        if "year" in frame.columns:
            year_col = "year"
        else:
            for col in frame.columns:
                norm_c = normalise_column_name(col)
                if norm_c == "year" or str(col).strip().lower() == "year":
                    year_col = col
                    break

    if not time_col or not year_col or time_col == year_col:
        return frame
    if normalise_column_name(time_col) in {"month", "day", "hour", "minute", "second", "quarter", "week"}:
        return frame

    timestamp_text = frame[time_col].astype("string").str.strip()
    has_year = timestamp_text.str.contains(r"\b\d{4}\b", na=False)
    if has_year.all():
        return frame

    # Clean year values: extract 4-digit year, handling floats like 2025.0, ints, and strings
    year_text = frame[year_col].astype("string").str.strip()
    extracted_year = year_text.str.extract(r"(\b\d{4}\b)")[0]
    fallback_year = pd.to_numeric(frame[year_col], errors="coerce").fillna(0).astype("int64").astype("string")
    clean_year = extracted_year.fillna(fallback_year)

    valid_year_mask = (
        (~has_year)
        & timestamp_text.notna()
        & (timestamp_text != "")
        & (clean_year != "0")
        & clean_year.str.match(r"^\d{4}$")
    )
    if not valid_year_mask.any():
        return frame

    result = frame.copy()
    result[time_col] = timestamp_text
    result.loc[valid_year_mask, time_col] = (
        clean_year[valid_year_mask] + "-" + timestamp_text[valid_year_mask]
    )
    return result


def deduplicate_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Resolve duplicate column headers safely without losing distinct data.

    Identical duplicate columns (same header and identical values) drop the redundant
    copy; distinct columns sharing a duplicate header receive unique numeric suffixes
    so column indexing always returns a Series rather than a DataFrame.
    """
    if frame.columns.is_unique:
        return frame, []

    actions: list[str] = []
    seen_counts: dict[str, int] = {}
    keep_indices: list[int] = []
    new_names: list[str] = []
    first_series_by_name: dict[str, pd.Series] = {}

    for idx, raw_name in enumerate(frame.columns):
        name = str(raw_name)
        series = frame.iloc[:, idx]
        if name not in first_series_by_name:
            first_series_by_name[name] = series
            seen_counts[name] = 1
            keep_indices.append(idx)
            new_names.append(name)
            continue

        ref_series = first_series_by_name[name]
        try:
            identical = bool(series.equals(ref_series))
        except Exception:
            identical = False

        if identical:
            actions.append(f"Removed identical duplicate column '{name}'.")
            continue

        seen_counts[name] = seen_counts.get(name, 1) + 1
        disambiguated = f"{name}_{seen_counts[name]}"
        while disambiguated in first_series_by_name or disambiguated in new_names:
            seen_counts[name] += 1
            disambiguated = f"{name}_{seen_counts[name]}"
        first_series_by_name[disambiguated] = series
        keep_indices.append(idx)
        new_names.append(disambiguated)
        actions.append(f"Renamed distinct duplicate column '{name}' to '{disambiguated}'.")

    result = frame.iloc[:, keep_indices].copy()
    result.columns = new_names
    return result, actions


def combine_date_parts(
    frame: pd.DataFrame,
    *,
    existing_time_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Synthesize a unified 'timestamp' column when dates are split across Year/Month/Day[/Hour] columns."""
    meta: dict[str, Any] = {"synthetic_timestamp": False, "source_columns": []}
    if frame.empty or (existing_time_col and existing_time_col in frame.columns):
        return frame, meta

    norm_map: dict[str, str] = {}
    for col in frame.columns:
        c_norm = normalise_column_name(col)
        if c_norm and c_norm not in norm_map:
            norm_map[c_norm] = str(col)

    # Do not override if an explicit full single timestamp column already exists
    single_time_aliases = {"timestamp", "datetime", "date_time", "datehour", "date_hour", "timestamp_utc", "ds"}
    if any(alias in norm_map for alias in single_time_aliases):
        return frame, meta
    if "date" in norm_map:
        sample_date = frame[norm_map["date"]].dropna().head(20)
        if not sample_date.empty:
            parsed = pd.to_datetime(sample_date, errors="coerce", format="mixed")
            if float(parsed.notna().mean()) >= 0.70:
                return frame, meta

    year_col = norm_map.get("year") or norm_map.get("yr")
    month_col = norm_map.get("month") or norm_map.get("mo")
    day_col = norm_map.get("day") or norm_map.get("day_of_month") or norm_map.get("dom")
    hour_col = norm_map.get("hour") or norm_map.get("hr")
    minute_col = norm_map.get("minute") or norm_map.get("min")

    if not year_col or not month_col:
        return frame, meta

    y_vals = pd.to_numeric(frame[year_col], errors="coerce")
    m_vals = pd.to_numeric(frame[month_col], errors="coerce")
    valid_ym = y_vals.between(1900, 2100) & m_vals.between(1, 12)
    if float(valid_ym.mean()) < 0.70:
        return frame, meta

    parts: dict[str, pd.Series] = {"year": y_vals, "month": m_vals}
    used_cols = [year_col, month_col]

    if day_col:
        d_vals = pd.to_numeric(frame[day_col], errors="coerce")
        if float(d_vals.between(1, 31).mean()) >= 0.70:
            parts["day"] = d_vals
            used_cols.append(day_col)
        else:
            parts["day"] = pd.Series(1, index=frame.index)
    else:
        parts["day"] = pd.Series(1, index=frame.index)

    combined = pd.to_datetime(parts, errors="coerce")

    if hour_col:
        h_vals = pd.to_numeric(frame[hour_col], errors="coerce")
        if float(h_vals.between(0, 24).mean()) >= 0.70:
            if (h_vals == 24).any() and not (h_vals == 0).any():
                h_vals = h_vals - 1
            combined = combined + pd.to_timedelta(h_vals.fillna(0), unit="h")
            used_cols.append(hour_col)

    if minute_col:
        min_vals = pd.to_numeric(frame[minute_col], errors="coerce")
        if float(min_vals.between(0, 59).mean()) >= 0.70:
            combined = combined + pd.to_timedelta(min_vals.fillna(0), unit="m")
            used_cols.append(minute_col)

    if float(combined.notna().mean()) < 0.70:
        return frame, meta

    out = frame.copy()
    target_name = "timestamp" if "timestamp" not in out.columns else "__synthesized_timestamp__"
    out[target_name] = combined
    meta = {
        "synthetic_timestamp": True,
        "timestamp_column": target_name,
        "source_columns": used_cols,
    }
    return out, meta


def prepare_composite_timestamps(
    frame: pd.DataFrame,
    *,
    domain: str = "electricity",
    time_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply safe column deduplication and split date/year-part synthesis without destroying valid inputs."""
    deduped, dup_actions = deduplicate_columns(frame)
    domain_clean = (domain or "retail").strip().lower()
    work = deduped
    if domain_clean == "electricity":
        work = _combine_electricity_year(work, time_column=time_column)
    work, date_part_meta = combine_date_parts(work, existing_time_col=time_column)
    date_part_meta["duplicate_column_actions"] = dup_actions
    return work, date_part_meta


def normalise_domain_schema(
    frame: pd.DataFrame,
    domain: str,
    *,
    target: str | None = None,
    time_column: str | None = None,
) -> pd.DataFrame:
    """Apply automatic feature-role resolution and alias mapping for a dataset domain."""
    domain_clean = (domain or "retail").lower().strip()
    if domain_clean not in ("retail", "electricity"):
        raise ValueError(f"Unsupported dataset domain: {domain}")

    # Step 1: Pre-normalize duplicate headers and composite Year/Date or Year/Month/Day[/Hour] parts
    from .feature_discovery import discover_features_and_resolve_schema

    work_frame, _ = prepare_composite_timestamps(frame, domain=domain_clean, time_column=time_column)
    try:
        resolved = discover_features_and_resolve_schema(
            work_frame,
            domain=domain_clean,
            explicit_target=target,
            explicit_time_col=time_column,
        )
        if resolved.time_column and resolved.target_column:
            # Adapt frame non-destructively
            adapted = resolved.adapt_frame(work_frame)
        else:
            adapted = normalise_columns(work_frame)
    except Exception:
        adapted = normalise_columns(work_frame)

    # Step 2: Apply legacy alias mapping for secondary concept normalization (store, product, price, etc.)
    norm_frame = normalise_columns(adapted)
    aliases = RETAIL_ALIASES if domain_clean == "retail" else ELECTRICITY_ALIASES
    result = rename_aliases(norm_frame, aliases)

    if domain_clean == "electricity":
        result = _combine_electricity_year(result)

    return result
