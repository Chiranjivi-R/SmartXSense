"""Centralized Automatic Feature Discovery and Schema Resolution Layer.

SmartXSense Framework — Dataset-Adaptive Schema Resolution.

Architectural Guarantees:
1. Multi-signal inference: inspects column names, aliases, data types, sample values,
   missingness, temporal frequency, unique counts, and variance.
2. Non-destructive mapping: distinguishes between original uploaded column names,
   inferred semantic roles, and internal canonical names expected by ML models.
3. Explicit user selection precedence: explicit user selections for target, timestamp,
   product, or location are respected and never silently replaced.
4. Safe ambiguity detection: flags datasets with multiple competing plausible targets
   instead of silently guessing.
5. Rich validation diagnostics: provides actionable explanations for constant targets,
   missing timestamps, insufficient history, or incompatible structures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import difflib
import math
import re
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Keyword Dictionaries & Regex Patterns
# ---------------------------------------------------------------------------

TIME_KEYWORDS = {
    "date", "datetime", "timestamp", "time", "day", "month", "year",
    "invoice_date", "order_date", "transaction_date", "purchase_date",
    "sales_date", "created_at", "updated_at", "event_time", "event_date",
    "invoicedate", "orderdate", "transactiondate", "date_time", "datehour",
    "date_hour", "period", "timestamp_utc", "time_stamp", "ds",
    "time_index", "datum", "observation_date", "record_date", "read_date",
    "measurement_date", "period_start", "period_end",
    "txn_date", "txn_datetime", "tx_date", "txdate", "trans_date",
    "recorded_at", "recorded_ts", "obs_time", "obs_date", "billing_date",
}

PERSONAL_DATE_KEYWORDS = {
    "date_of_birth", "dob", "birth_date", "birthdate", "expiry_date", "due_date",
}

# Unit and concept patterns for electricity demand
ELECTRICITY_PRIMARY_DEMAND_KEYWORDS = {
    "load", "demand", "demand_mw", "demand_kwh", "demand_mwh", "grid_load",
    "grid_load_mw", "hourly_demand_met_mw", "hourly_demand_met", "hourly_demand_met_in_mw",
    "load_mw", "demand_met", "demand_met_mw", "consumption", "energy_consumption",
    "power_consumption", "electricity_consumption", "electricity_demand",
    "energy_usage", "power_usage", "electricity_usage", "power_consumed",
    "energy_consumed", "electricity_consumed", "grid_consumption", "energy_demand",
    "net_load", "active_power", "total_load", "actual_load",
    "system_load", "aep_mw",
}

ELECTRICITY_SUPPLY_TOKENS = {
    "wind", "solar", "hydro", "thermal", "nuclear", "coal", "gas", "pv",
    "biomass", "geothermal", "renewable", "generation", "supply",
}

ELECTRICITY_TARGET_KEYWORDS = ELECTRICITY_PRIMARY_DEMAND_KEYWORDS | {
    "power", "energy", "usage", "mw", "kwh", "mwh", "kw", "gw", "gwh",
    "megawatts", "kilowatts", "generation",
}

ELECTRICITY_TARGET_REGEX = re.compile(
    r"(?:^|_)(?:mw|mwh|kw|kwh|gw|gwh|power|load|demand|consumption|usage|energy|grid_load|generation|net_load)(?:$|_)",
    re.IGNORECASE,
)

# Concept patterns for retail sales and demand
RETAIL_TARGET_KEYWORDS = {
    "sales", "quantity", "qty", "units", "units_sold", "quantity_sold",
    "sales_units", "demand", "demand_units", "orders", "order_count",
    "revenue", "amount", "sale_amount", "volume", "sales_revenue", "total_sales",
    "item_count", "item_qty", "units_sold_qty", "order_qty", "sold_qty",
    "sales_qty", "turnover", "gross_sales", "net_sales", "purchases", "unit_sales",
}

RETAIL_TARGET_REGEX = re.compile(
    r"(?:^|_)(?:sales|units_sold|quantity_sold|qty_sold|units|quantity|qty|revenue|turnover|orders|order_count|volume|demand|amount)(?:$|_)",
    re.IGNORECASE,
)

PRICE_KEYWORDS = {
    "price", "unit_price", "selling_price", "cost", "rate", "mrp", "base_price",
    "unit_cost", "base_price_inr", "fee", "cpi_combined", "cpi_food", "wpi_index",
    "fuel_price_petrol", "msrp", "unitprice",
}

PROMO_KEYWORDS = {
    "promotion", "promo", "discount", "offer", "coupon", "is_promo", "holiday",
    "discount_pct", "discount_percentage", "discount_amount", "deal_size", "offer_pct",
    "event", "festival", "festival_flag",
}

GEOGRAPHIC_KEYWORDS = {
    "country", "country_name", "country_code", "nation", "state", "state_name",
    "province", "district", "district_name", "city", "city_name", "town",
    "region", "location", "place", "area", "zone", "territory", "county",
    "zipcode", "zip_code", "postal_code", "pincode", "pin_code", "postcode",
    "site", "branch", "store", "store_location", "market", "depot", "hub",
    "terminal", "facility", "station", "address",
}

ENTITY_ID_KEYWORDS = {
    "id", "no", "number", "code", "sku", "key", "index", "customer", "invoice",
    "stock", "product", "store", "store_id", "store_code", "product_id", "item_id",
    "item", "user", "order_id", "invoice_no", "stock_code", "customer_id",
    "invoiceno", "stockcode", "customerid", "meter_id", "meter_no", "meter",
    "substation", "feeder", "sensor_id", "outlet_id", "outlet", "branch_id",
    "warehouse_id", "facility_id", "plant_id", "site_id", "terminal_id", "account_id",
}

WEATHER_KEYWORDS = {
    "temp", "temp_c", "temp_f", "temperature", "temperature_c", "temperature_f",
    "avg_temp", "min_temp", "max_temp", "ambient_temp", "weather_temp",
    "humidity", "humidity_pct", "relative_humidity", "rh",
    "wind", "wind_spd", "wind_speed", "windspeed", "wind_gust",
    "rainfall", "rainfall_mm", "rain", "precipitation", "precip",
    "pressure", "barometric_pressure", "cloud", "cloud_cover",
    "dew_point", "heat_index", "weather", "weather_code",
    "solar_irradiance", "irradiance", "ghi", "dni", "sunshine",
}

CALENDAR_KEYWORDS = {
    "holiday", "is_holiday", "holiday_flag", "day_before_holiday", "day_after_holiday",
    "holiday_name", "weekday", "day_of_week", "dayofweek", "weekend", "is_weekend",
    "month", "quarter", "week", "season", "season_code", "payday", "payday_week",
    "working_day", "is_working_day", "business_day", "festival", "festival_flag",
}

PII_NAME_TOKENS = {
    "email", "e_mail", "phone", "mobile", "tel", "cell", "ssn", "sin",
    "passport", "license", "credit_card", "card_no", "card_num", "dob",
    "birth_date", "birthdate", "first_name", "last_name", "full_name",
    "customer_name", "user_name", "username", "password", "secret",
    "token", "ip_address",
}
_PII_EMAIL_VALUE_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PII_SSN_VALUE_RE = re.compile(r"^\d{3}[-\s]?\d{2}[-\s]?\d{4}$")
_PII_PHONE_VALUE_RE = re.compile(r"^(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}$")


def _detect_pii_column(col_str: str, clean: str, series: pd.Series | None = None) -> tuple[bool, str]:
    """Deterministically identify PII columns via naming conventions or sample value patterns."""
    clean_no_sep = clean.replace("_", "")
    clean_tokens = set(clean.split("_"))

    explicit_pii_names = {
        "customer_id", "customer_name", "first_name", "last_name", "full_name", "name",
        "date_of_birth", "dob", "birth_date", "birthdate", "phone", "mobile",
        "email", "e_mail", "address", "postal_code", "zipcode", "zip_code", "pincode",
        "ssn", "credit_card", "passport", "ip_address", "user_name", "username",
    }
    if (
        clean in explicit_pii_names
        or any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in PII_NAME_TOKENS)
        or bool(clean_tokens & PII_NAME_TOKENS)
    ):
        return True, f"PII attribute '{col_str}' excluded by deterministic privacy governance."

    if series is not None:
        sample = series.dropna().astype(str).str.strip().head(20)
        if not sample.empty:
            email_hits = sum(bool(_PII_EMAIL_VALUE_RE.match(v)) for v in sample)
            ssn_hits = sum(bool(_PII_SSN_VALUE_RE.match(v)) for v in sample)
            phone_hits = sum(bool(_PII_PHONE_VALUE_RE.match(v)) for v in sample)
            threshold = max(1, int(len(sample) * 0.5))
            if email_hits >= threshold:
                return True, f"Column '{col_str}' contains email PII values and is excluded."
            if ssn_hits >= threshold:
                return True, f"Column '{col_str}' contains SSN-like PII values and is excluded."
            if phone_hits >= threshold and not pd.api.types.is_numeric_dtype(series):
                return True, f"Column '{col_str}' contains phone PII values and is excluded."

    return False, ""

EXCLUDED_PERSONAL_OR_IDENTIFIER_KEYWORDS = {
    "customer_id", "customer_name", "first_name", "last_name", "name",
    "date_of_birth", "dob", "birth_date", "birthdate", "phone", "mobile",
    "email", "address", "postal_code", "zipcode", "zip_code", "pincode",
    "order_id", "transaction_id", "invoice_no", "invoice_id", "product_id",
    "product_name", "sku_id", "user_id", "index", "unnamed_0", "uuid", "row_id",
    "ssn", "credit_card", "customerid", "invoiceno", "stockcode", "orderid",
    "ship_date", "shipdate", "profit", "net_profit", "margin", "gross_profit",
}

LEAKAGE_COLUMNS = {
    "retail": {"revenue", "sales_revenue", "gross_revenue", "net_revenue", "profit", "margin"},
    "electricity": set(),
}

CANONICAL_TARGETS = {
    "retail": "sales",
    "electricity": "demand_mw",
}


def _clean_name(name: Any) -> str:
    """Normalize arbitrary header strings to clean snake_case."""
    s = str(name).strip()
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s).lower().strip("_")
    return re.sub(r"_+", "_", s)


_STRING_NUMERIC_UNIT_RE = re.compile(
    r"^\s*([+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:mw|mwh|kw|kwh|gw|gwh|inr|usd|eur)?\s*$",
    re.IGNORECASE,
)


def to_numeric_clean(series: pd.Series) -> pd.Series:
    """Convert numeric series or string-encoded numbers (e.g. '13,478.0', '120 MW', '$45.2') safely."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    s = series.astype("string").str.strip()
    s = s.str.replace(",", "", regex=False)
    s = s.str.replace(r"^(?:INR|USD|EUR|Rs\.?|\$|₹|€)\s*", "", regex=True)
    s = s.str.replace(r"\s*(?:mw|mwh|kw|kwh|gw|gwh|inr|usd|eur)\s*$", "", regex=True, case=False)
    return pd.to_numeric(s, errors="coerce")


def _format_parse_smoothness(parsed: pd.Series) -> tuple[int, int]:
    """Return (valid_count, large_jump_penalties) to disambiguate DD/MM vs MM/DD chronological formats."""
    valid = parsed.dropna()
    n_valid = int(len(valid))
    if n_valid < 3:
        return n_valid, 0
    # Check sequential non-zero diffs: genuine daily/hourly sequence avoids repeated ~30-day flips
    diffs_days = valid.iloc[:250].diff().dropna().dt.total_seconds().abs() / 86400.0
    neg_jumps = int((valid.iloc[:250].diff().dropna().dt.total_seconds() < 0).sum())
    large_jumps = int((diffs_days > 10.0).sum())
    return n_valid, -(neg_jumps * 10 + large_jumps)


def fast_to_datetime(series: pd.Series, *, errors: str = "coerce") -> pd.Series:
    """Optimized datetime conversion avoiding element-by-element dateutil fallback.

    Sniffs standard datetime formats across a stratified sample from the entire series,
    disambiguates DD/MM vs MM/DD across all non-null observations, and applies vectorized parsing.
    """
    if series.empty or pd.api.types.is_datetime64_any_dtype(series):
        return series

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, errors=errors)

    non_null = series.dropna()
    if non_null.empty:
        return pd.to_datetime(series, errors=errors)

    n_valid_total = len(non_null)
    if n_valid_total <= 200:
        sample = non_null.astype(str).str.strip().tolist()
    else:
        idx_head = list(range(0, min(60, n_valid_total)))
        stride = max(1, n_valid_total // 120)
        idx_mid = list(range(0, n_valid_total, stride))[:120]
        idx_tail = list(range(max(0, n_valid_total - 20), n_valid_total))
        chosen_idx = sorted(set(idx_head + idx_mid + idx_tail))
        sample = non_null.iloc[chosen_idx].astype(str).str.strip().tolist()

    if not sample:
        return pd.to_datetime(series, errors=errors)

    candidate_formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y-%d-%b %I%p",
        "%Y-%d-%b %I:%M%p",
        "%d-%b-%Y %H:%M:%S",
        "%d-%b-%Y %H:%M",
        "%d-%b-%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%m/%d/%Y",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
        "ISO8601",
    ]

    slash_counterparts = {
        "%m/%d/%Y %H:%M:%S": "%d/%m/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M": "%d/%m/%Y %H:%M",
        "%m/%d/%Y": "%d/%m/%Y",
    }

    cleaned_series = series.astype("string").str.strip() if series.dtype == object or str(series.dtype) == "string" else series
    matched_fmt = None
    for fmt in candidate_formats:
        try:
            if fmt == "ISO8601":
                parsed_sample = pd.to_datetime(sample, format="ISO8601")
            else:
                parsed_sample = pd.to_datetime(sample, format=fmt)
            if parsed_sample.notna().all():
                # Disambiguate MM/DD vs DD/MM using full series validity + chronological smoothness
                if fmt in slash_counterparts:
                    alt_fmt = slash_counterparts[fmt]
                    full_a = pd.to_datetime(cleaned_series, format=fmt, errors="coerce")
                    full_b = pd.to_datetime(cleaned_series, format=alt_fmt, errors="coerce")
                    cnt_a, smooth_a = _format_parse_smoothness(full_a)
                    cnt_b, smooth_b = _format_parse_smoothness(full_b)
                    if cnt_b > cnt_a or (cnt_b == cnt_a and smooth_b > smooth_a):
                        matched_fmt = alt_fmt
                    else:
                        matched_fmt = fmt
                    break

                # Verify full series parse ratio in case trailing/unseen rows differ from sample
                full_test = (
                    pd.to_datetime(cleaned_series, format="ISO8601", errors="coerce")
                    if fmt == "ISO8601"
                    else pd.to_datetime(cleaned_series, format=fmt, errors="coerce")
                )
                valid_ratio = float(full_test.loc[non_null.index].notna().mean()) if n_valid_total > 0 else 1.0
                if valid_ratio >= 0.70:
                    matched_fmt = fmt
                    break
        except Exception:
            continue

    if matched_fmt:
        try:
            if matched_fmt == "ISO8601":
                return pd.to_datetime(cleaned_series, format="ISO8601", errors=errors)
            return pd.to_datetime(cleaned_series, format=matched_fmt, errors=errors)
        except Exception:
            pass

    try:
        return pd.to_datetime(cleaned_series, format="mixed", errors=errors)
    except Exception:
        return pd.to_datetime(cleaned_series, errors=errors)


def detect_target_unit(
    col_name: str | None,
    domain: str = "retail",
    user_unit: str | None = None,
) -> tuple[str, str, str]:
    """Detect target measurement unit, source of knowledge, and user-facing display label.
    
    Returns (unit, unit_source, unit_label):
    - unit: 'MW', 'kWh', 'MWh', 'GW', 'INR', 'USD', 'units', or 'Unspecified in source'
    - unit_source: 'user_confirmed', 'source_metadata', or 'unspecified'
    - unit_label: e.g. 'Demand (MW)', 'Electricity Demand (unit unspecified)', 'Sales (INR)', etc.
    """
    clean_dom = (domain or "retail").lower().strip()

    if user_unit and str(user_unit).strip():
        u = str(user_unit).strip()
        lbl = f"Demand ({u})" if clean_dom == "electricity" else f"Sales / Quantity ({u})"
        return u, "user_confirmed", lbl

    if not col_name:
        def_lbl = "Electricity Demand (unit unspecified)" if clean_dom == "electricity" else "Sales / Quantity (unit unspecified)"
        return "Unspecified in source", "unspecified", def_lbl

    clean = _clean_name(col_name)
    raw_lower = str(col_name).lower()

    if clean_dom == "electricity":
        # 1. Check explicit Megawatts markers in header
        if any(m in clean for m in ("load_mw", "demand_mw", "grid_load_mw", "_mw", "mw_", "megawatts", "in_mw")) or any(p in raw_lower for p in ("(mw)", "[mw]", " mw", "_mw", "megawatt")):
            return "MW", "source_metadata", "Demand (MW)"
        # 2. Check explicit Kilowatt-hours markers
        if any(m in clean for m in ("_kwh", "kwh_", "in_kwh", "kilowatt_hours", "kwh")) or any(p in raw_lower for p in ("(kwh)", "[kwh]", " kwh", "_kwh")):
            return "kWh", "source_metadata", "Demand (kWh)"
        # 3. Check explicit Megawatt-hours markers
        if any(m in clean for m in ("_mwh", "mwh_", "in_mwh")) or any(p in raw_lower for p in ("(mwh)", "[mwh]", " mwh", "_mwh")):
            return "MWh", "source_metadata", "Demand (MWh)"
        # 4. Check explicit Gigawatts markers
        if any(m in clean for m in ("_gw", "gw_", "in_gw")) or any(p in raw_lower for p in ("(gw)", "[gw]", " gw")):
            return "GW", "source_metadata", "Demand (GW)"

        # Default for electricity when unit is unverified in source column name
        return "Unspecified in source", "unspecified", "Electricity Demand (unit unspecified)"

    if clean_dom == "retail":
        if any(m in clean for m in ("_inr", "inr_", "price_inr", "sales_inr", "revenue_inr")) or any(p in raw_lower for p in ("(inr)", "[inr]", " inr", "₹", "rs")):
            return "INR", "source_metadata", "Sales (INR)"
        if any(m in clean for m in ("_usd", "usd_")) or any(p in raw_lower for p in ("(usd)", "[usd]", " usd", "$")):
            return "USD", "source_metadata", "Sales (USD)"
        if any(m in clean for m in ("_eur", "eur_")) or any(p in raw_lower for p in ("(eur)", "[eur]", " eur", "€")):
            return "EUR", "source_metadata", "Sales (EUR)"
        if any(m in clean for m in ("units_sold", "quantity", "qty", "item_count", "sales_units")):
            return "units", "source_metadata", "Quantity (units)"

        return "Unspecified in source", "unspecified", "Retail Sales (unit unspecified)"


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class ColumnProfile:
    """Statistical and semantic characteristics of a single column."""
    original_name: str
    clean_name: str
    inferred_type: str
    non_null_count: int
    missing_count: int
    missing_ratio: float
    unique_count: int
    unique_ratio: float
    is_constant: bool
    is_numeric: bool
    is_temporal: bool
    sample_values: list[Any] = field(default_factory=list)
    numeric_variance: float = 0.0
    inf_count: int = 0
    outlier_count: int = 0
    is_mixed_type: bool = False
    is_unsupported_type: bool = False
    semantic_role: str = "unknown"
    confidence: float = 0.0
    role_reason: str = ""


@dataclass
class ResolvedSchema:
    """Authoritative resolved schema mapping between original and canonical spaces."""
    domain: str
    original_columns: list[str]
    time_column: str | None
    target_column: str | None
    canonical_target: str
    time_confidence: float
    target_confidence: float
    is_valid: bool
    is_ambiguous_target: bool
    ambiguous_targets: list[str] = field(default_factory=list)
    target_candidates: list[dict[str, Any]] = field(default_factory=list)
    time_candidates: list[dict[str, Any]] = field(default_factory=list)
    column_roles: dict[str, str] = field(default_factory=dict)
    canonical_mapping: dict[str, str] = field(default_factory=dict)
    reverse_mapping: dict[str, str] = field(default_factory=dict)
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    geographic_columns: list[str] = field(default_factory=list)
    entity_columns: list[str] = field(default_factory=list)
    excluded_columns: list[str] = field(default_factory=list)
    excluded_reasons: dict[str, str] = field(default_factory=dict)
    temporal_frequency: str = "unknown"
    unique_timestamps: int = 0
    duplicate_timestamps: int = 0
    is_panel: bool = False
    panel_entities: list[str] = field(default_factory=list)
    validation_issues: list[str] = field(default_factory=list)
    validation_warnings: list[str] = field(default_factory=list)
    explanation: str = ""
    column_profiles: dict[str, Any] = field(default_factory=dict)
    is_multiseries: bool = False
    dataset_format: str = "tabular_single"
    detected_geographic_series: list[str] = field(default_factory=list)
    geographic_level: str | None = None
    parent_level: str | None = None
    detected_parent_totals: list[str] = field(default_factory=list)
    excluded_series_info: dict[str, str] = field(default_factory=dict)
    aggregation_coverage: dict[str, Any] = field(default_factory=dict)
    unit: str = "Unspecified in source"
    unit_source: str = "unspecified"
    unit_label: str = ""
    allow_aggregate: bool = True
    aggregation_disabled_reason: str = ""
    synthetic_time_parts: list[str] = field(default_factory=list)
    semantic_mappings: dict[str, dict[str, Any]] = field(default_factory=dict)
    confirmation_required_columns: list[dict[str, Any]] = field(default_factory=list)
    data_quality_summary: dict[str, Any] = field(default_factory=dict)
    actionable_hints: list[str] = field(default_factory=list)

    @property
    def frequency(self) -> str:
        """Alias for temporal_frequency."""
        return self.temporal_frequency

    @property
    def errors(self) -> list[str]:
        """Alias for validation_issues."""
        return self.validation_issues

    @property
    def is_chronological(self) -> bool:
        """Whether the detected time column is chronologically ordered."""
        if self.time_column and self.column_profiles:
            prof = self.column_profiles.get(self.time_column)
            if prof and hasattr(prof, "is_chronological"):
                return bool(prof.is_chronological)
        return True

    @property
    def target_profile(self) -> Any:
        """Profile metadata of the detected or chosen target column."""
        if self.target_column and self.column_profiles:
            prof = self.column_profiles.get(self.target_column)
            if isinstance(prof, dict):
                class _ProfWrapper(dict):
                    def __getattr__(self, name):
                        return self.get(name)
                return _ProfWrapper(prof)
            return prof
        return None

    @property
    def time_profile(self) -> Any:
        """Profile metadata of the detected or chosen timestamp column."""
        if self.time_column and self.column_profiles:
            prof = self.column_profiles.get(self.time_column)
            if isinstance(prof, dict):
                class _ProfWrapper(dict):
                    def __getattr__(self, name):
                        return self.get(name)
                return _ProfWrapper(prof)
            return prof
        return None

    def adapt_frame(
        self,
        df: pd.DataFrame,
        *,
        drop_excluded: bool = False,
        impute_target_time: bool = False,
        preserve_original: bool = False,
    ) -> pd.DataFrame:
        """Create an adapted DataFrame with canonical columns expected by internal models.
        
        Maps the identified timestamp and target to internal canonical roles
        ('timestamp' and 'demand_mw' / 'sales').
        If preserve_original=True, adds canonical alias columns without removing original columns.
        Handles both row-based and wide-format multi-series geographic datasets transparently.
        """
        from .schema import prepare_composite_timestamps

        work_df, _ = prepare_composite_timestamps(
            df,
            domain=self.domain,
            time_column=self.time_column if (self.time_column and self.time_column in df.columns and not self.synthetic_time_parts) else None,
        )

        # Wide-format geographic dataset adaptation
        if getattr(self, "is_multiseries", False):
            res = pd.DataFrame()
            # 1. Timestamp column
            if self.time_column and self.time_column in work_df.columns:
                res["timestamp"] = fast_to_datetime(work_df[self.time_column], errors="coerce")
            else:
                res["timestamp"] = pd.date_range("2024-01-01", periods=len(work_df), freq="D")

            # 2. Target variable adaptation
            canonical = self.canonical_target or ("demand_mw" if self.domain == "electricity" else "sales")
            target_col = getattr(self, "target_column", None)

            if target_col and target_col in work_df.columns:
                # Single location series selected
                s = to_numeric_clean(work_df[target_col])
                # Bounded interpolation (limit=3, no silent 0 fill or indefinite forward fill)
                res[canonical] = s.interpolate(method="linear", limit=3).bfill(limit=2)
            else:
                # Aggregation requested: verify allow_aggregate
                if not getattr(self, "allow_aggregate", True):
                    reason = getattr(self, "aggregation_disabled_reason", "aggregation restricted due to incompatible series units or scale disparity")
                    raise ValueError(f"Geographic aggregation is unavailable for this dataset: {reason}")

                # Valid aggregate across detected compatible component series
                valid_series = [c for c in getattr(self, "detected_geographic_series", []) if c in work_df.columns]
                if valid_series:
                    comp_df = work_df[valid_series].apply(to_numeric_clean)
                    # Transparent bounded interpolation per series (limit=3)
                    comp_interp = comp_df.interpolate(method="linear", limit=3).bfill(limit=2)
                    res[canonical] = comp_interp.sum(axis=1)
                elif target_col and target_col in work_df.columns:
                    res[canonical] = to_numeric_clean(work_df[target_col]).interpolate(method="linear", limit=3).bfill(limit=2)
                else:
                    raise ValueError("No valid geographic series or target column available for wide-format adaptation.")

            if preserve_original:
                out = work_df.copy()
                out["timestamp"] = res["timestamp"]
                out[canonical] = res[canonical]
                return out

            return res

        result = work_df.copy()

        # Coerce string-formatted numeric target and selected numeric predictors cleanly
        if self.target_column and self.target_column in result.columns:
            result[self.target_column] = to_numeric_clean(result[self.target_column])
        for num_col in getattr(self, "numeric_columns", []):
            if num_col in result.columns and not pd.api.types.is_numeric_dtype(result[num_col]):
                coerced_pred = to_numeric_clean(result[num_col])
                if float(coerced_pred.notna().mean()) >= 0.50:
                    result[num_col] = coerced_pred

        # Handle column drop of excluded personal attributes if requested
        if drop_excluded and self.excluded_columns:
            drop_cols = [c for c in self.excluded_columns if c in result.columns and c not in (self.time_column, self.target_column)]
            if drop_cols:
                result = result.drop(columns=drop_cols)

        if preserve_original:
            if self.target_column and self.target_column in result.columns and self.canonical_target not in result.columns:
                result[self.canonical_target] = result[self.target_column]
            if self.time_column and self.time_column in result.columns and "timestamp" not in result.columns:
                result["timestamp"] = result[self.time_column]
            return result

        rename_dict: dict[str, str] = {}

        # 1. Target column adaptation
        if self.target_column and self.target_column in result.columns:
            if self.target_column != self.canonical_target:
                # If canonical target already exists in columns as a different column, protect it
                if self.canonical_target in result.columns and self.canonical_target != self.target_column:
                    result = result.rename(columns={self.canonical_target: f"{self.canonical_target}_orig"})
                rename_dict[self.target_column] = self.canonical_target

        # 2. Time column adaptation
        if self.time_column and self.time_column in result.columns:
            if self.time_column != "timestamp":
                if "timestamp" in result.columns and "timestamp" != self.time_column:
                    result = result.rename(columns={"timestamp": "timestamp_orig"})
                rename_dict[self.time_column] = "timestamp"

        if rename_dict:
            result = result.rename(columns=rename_dict)

        return result

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        d = asdict(self)
        # Ensure clean serialization
        return d


def adapt_frame(
    df: pd.DataFrame,
    schema: ResolvedSchema,
    *,
    drop_excluded: bool = False,
    impute_target_time: bool = False,
    preserve_original: bool = False,
) -> pd.DataFrame:
    """Convenience module helper to adapt DataFrame using a ResolvedSchema."""
    return schema.adapt_frame(
        df,
        drop_excluded=drop_excluded,
        impute_target_time=impute_target_time,
        preserve_original=preserve_original,
    )


# ---------------------------------------------------------------------------
# Feature Discovery Engine
# ---------------------------------------------------------------------------

def profile_columns(df: pd.DataFrame, domain: str = "retail") -> dict[str, ColumnProfile]:
    """Inspect every column in the dataframe across statistical and semantic dimensions."""
    profiles: dict[str, ColumnProfile] = {}
    n_rows = len(df)
    domain_clean = (domain or "retail").lower().strip()

    for col in df.columns:
        col_str = str(col)
        clean = _clean_name(col_str)
        series = df[col]
        non_null = series.dropna()
        non_null_count = len(non_null)
        missing_count = n_rows - non_null_count
        missing_ratio = float(missing_count / n_rows) if n_rows > 0 else 1.0
        has_unhashable = bool(
            not non_null.empty
            and non_null.head(50).map(lambda v: isinstance(v, (dict, list, set, tuple, bytes))).any()
        )
        if has_unhashable:
            unique_count = non_null_count
        else:
            try:
                unique_count = int(non_null.nunique()) if non_null_count > 0 else 0
            except TypeError:
                has_unhashable = True
                unique_count = non_null_count
        unique_ratio = float(unique_count / non_null_count) if non_null_count > 0 else 0.0
        is_const = bool(unique_count <= 1 and n_rows > 1 and not has_unhashable)

        # Statistical type inference
        is_num = False
        is_temp = False
        inferred_type = "string"
        variance = 0.0
        inf_count = 0
        outlier_count = 0
        is_mixed_type = False
        is_unsupported_type = False

        def _count_iqr_outliers(finite_series: pd.Series) -> int:
            if len(finite_series) < 8:
                return 0
            q1 = float(finite_series.quantile(0.25))
            q3 = float(finite_series.quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                return 0
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            return int(((finite_series < lower) | (finite_series > upper)).sum())

        if pd.api.types.is_numeric_dtype(series):
            is_num = True
            inferred_type = "integer" if pd.api.types.is_integer_dtype(series) else "float"
            num_vals = pd.to_numeric(non_null, errors="coerce")
            inf_mask = np.isinf(num_vals.to_numpy(dtype="float64", na_value=np.nan)) if not num_vals.empty else np.array([], dtype=bool)
            inf_count = int(inf_mask.sum()) if len(inf_mask) else 0
            finite_vals = num_vals[~inf_mask].dropna() if len(inf_mask) else num_vals.dropna()
            unique_count = int(finite_vals.nunique()) if not finite_vals.empty else 0
            unique_ratio = float(unique_count / non_null_count) if non_null_count > 0 else 0.0
            is_const = bool(unique_count <= 1 and n_rows > 1)
            if len(finite_vals) > 1:
                variance = float(finite_vals.var())
            outlier_count = _count_iqr_outliers(finite_vals)
        elif pd.api.types.is_datetime64_any_dtype(series):
            is_temp = True
            inferred_type = "datetime"
        else:
            sample_head = non_null.head(100)
            if not sample_head.empty:
                if sample_head.map(lambda v: isinstance(v, (dict, list, set, tuple, bytes))).any():
                    is_unsupported_type = True
                    inferred_type = "unsupported_object"
                else:
                    sample_strs = sample_head.astype("string").str.strip()
                    numeric_like_mask = sample_strs.str.match(_STRING_NUMERIC_UNIT_RE).fillna(False)
                    coerced_num = to_numeric_clean(sample_head.where(numeric_like_mask, other=np.nan))
                    num_ratio = float(coerced_num.notna().mean())
                    target_kw_match = any(kw in clean for kw in ("sales", "units", "demand", "load", "qty", "volume", "mw", "kwh", "mwh", "price", "count"))
                    num_thresh = 0.40 if target_kw_match else 0.60
                    if num_ratio >= num_thresh:
                        is_num = True
                        inferred_type = "numeric_coercible"
                        finite_sample = coerced_num.replace([np.inf, -np.inf], np.nan).dropna()
                        if len(finite_sample) > 1:
                            variance = float(finite_sample.var())
                        outlier_count = _count_iqr_outliers(finite_sample)
                        if num_ratio < 0.98:
                            is_mixed_type = True
                    else:
                        # Test datetime sample coercibility only on strings containing digits
                        has_digits_ratio = float(sample_strs.str.contains(r"\d", regex=True).fillna(False).mean())
                        parsed_date_ok = False
                        if clean not in PERSONAL_DATE_KEYWORDS and has_digits_ratio >= 0.50:
                            try:
                                coerced_date = fast_to_datetime(sample_head, errors="coerce")
                                if float(coerced_date.notna().mean()) > 0.70:
                                    is_temp = True
                                    inferred_type = "datetime_coercible"
                                    parsed_date_ok = True
                            except Exception:
                                pass
                        if not parsed_date_ok and 0.15 <= num_ratio < num_thresh:
                            is_mixed_type = True

        sample_vals = [val for val in non_null.head(5).tolist()]

        profiles[col_str] = ColumnProfile(
            original_name=col_str,
            clean_name=clean,
            inferred_type=inferred_type,
            non_null_count=non_null_count,
            missing_count=missing_count,
            missing_ratio=round(missing_ratio, 4),
            unique_count=unique_count,
            unique_ratio=round(unique_ratio, 4),
            is_constant=is_const,
            is_numeric=is_num,
            is_temporal=is_temp,
            sample_values=sample_vals,
            numeric_variance=round(variance, 4) if not math.isnan(variance) else 0.0,
            inf_count=inf_count,
            outlier_count=outlier_count,
            is_mixed_type=is_mixed_type,
            is_unsupported_type=is_unsupported_type,
        )

    return profiles


def detect_candidate_timestamps(
    df: pd.DataFrame,
    profiles: dict[str, ColumnProfile],
) -> list[tuple[str, float, str]]:
    """Detect and rank candidate date/timestamp columns using multiple signals."""
    candidates: list[tuple[str, float, str]] = []

    for col_str, prof in profiles.items():
        clean = prof.clean_name
        clean_no_sep = clean.replace("_", "")

        # Personal dates (DOB, etc.) are excluded
        if clean in PERSONAL_DATE_KEYWORDS or any(kw in clean for kw in PERSONAL_DATE_KEYWORDS):
            continue

        score = 0.0
        reason_parts = []

        is_exact_time_kw = any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in TIME_KEYWORDS if kw != "year")
        is_sub_time_kw = any(kw in clean for kw in TIME_KEYWORDS if len(kw) >= 4 and kw != "year")

        if is_exact_time_kw:
            score += 0.55
            reason_parts.append(f"Name matched timestamp keyword '{clean}'")
        elif is_sub_time_kw:
            score += 0.35
            reason_parts.append(f"Substring matched timestamp keyword")
        elif clean == "year":
            score += 0.20
            reason_parts.append("Matched Year column")

        if prof.is_temporal:
            if prof.inferred_type == "datetime":
                score += 0.50
                reason_parts.append("Native datetime dtype")
            else:
                score += 0.40
                reason_parts.append("Successfully parsed datetime sample (>70% valid dates)")

        # Verify actual date parseability for keyword-matched columns so invalid date strings are rejected
        if (is_exact_time_kw or is_sub_time_kw) and not prof.is_temporal and prof.inferred_type not in {"integer", "float"}:
            sample_s = df[col_str].dropna().head(200)
            if sample_s.empty:
                continue
            try:
                parsed_ratio = float(fast_to_datetime(sample_s, errors="coerce").notna().mean())
            except Exception:
                parsed_ratio = 0.0
            if parsed_ratio < 0.50:
                continue

        # Monotonicity check on non-null values
        if prof.is_temporal or is_exact_time_kw:
            sample_s = df[col_str].dropna().head(200)
            if not sample_s.empty:
                try:
                    parsed_s = fast_to_datetime(sample_s, errors="coerce")
                    valid_parsed = parsed_s.dropna()
                    if len(valid_parsed) > 5 and valid_parsed.is_monotonic_increasing:
                        score += 0.10
                        reason_parts.append("Monotonically increasing chronological order")
                except Exception:
                    pass

        # Check generic headers (e.g. Unnamed: 0, index) containing valid timestamps
        is_generic_header = clean in {"unnamed_0", "unnamed", "index", "col_0", "column_0"} or clean.startswith("unnamed")
        if is_generic_header and prof.is_temporal:
            score += 0.45
            reason_parts.append(f"Generic header '{col_str}' contains valid chronological timestamps")
        elif is_generic_header and prof.inferred_type == "integer":
            score -= 0.60

        # Penalize integer IDs and standalone numeric calendar parts (month/day/hour) masquerading as full timestamps
        if prof.inferred_type in {"integer", "float"} and clean in {"month", "day", "hour", "minute", "second"}:
            score -= 0.45
        elif prof.inferred_type == "integer" and clean not in {"year", "date", "time", "datetime", "timestamp"}:
            score -= 0.30

        if score >= 0.35:
            candidates.append((col_str, min(1.0, round(score, 2)), "; ".join(reason_parts)))

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates


def detect_candidate_targets(
    df: pd.DataFrame,
    profiles: dict[str, ColumnProfile],
    domain: str = "retail",
) -> list[tuple[str, float, str]]:
    """Detect and rank candidate forecasting target columns using multiple signals."""
    domain_clean = (domain or "retail").lower().strip()
    target_kws = RETAIL_TARGET_KEYWORDS if domain_clean == "retail" else ELECTRICITY_TARGET_KEYWORDS
    target_regex = RETAIL_TARGET_REGEX if domain_clean == "retail" else ELECTRICITY_TARGET_REGEX
    n_rows = len(df)

    candidates: list[tuple[str, float, str]] = []

    for col_str, prof in profiles.items():
        clean = prof.clean_name
        clean_no_sep = clean.replace("_", "")

        # Target must be numeric (or coercible to numeric), finite, and never PII
        if not prof.is_numeric:
            continue
        if prof.inf_count > 0 and prof.unique_count == 0:
            continue
        is_pii, _ = _detect_pii_column(col_str, clean, df[col_str])
        if is_pii:
            continue

        # Zero variance (constant target) is disqualified from time-series forecasting
        if n_rows > 1 and (prof.is_constant or prof.numeric_variance <= 1e-8):
            continue

        # High missingness (> 50%) disqualified
        if prof.missing_ratio > 0.50:
            continue

        if domain_clean == "retail":
            score = 0.25
            reason_parts = [f"Numeric column with positive variance (var={prof.numeric_variance:.2f})"]

            exact_kw = any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in target_kws)
            regex_kw = bool(target_regex.search(clean))
            sub_kw = any(kw in clean for kw in target_kws if len(kw) >= 3)

            if exact_kw:
                score += 0.65
                reason_parts.append(f"Exact match for retail target keyword '{clean}'")
            elif regex_kw:
                score += 0.50
                reason_parts.append("Regex pattern matched retail demand/sales unit")
            elif sub_kw:
                score += 0.35
                reason_parts.append("Matched substring retail target keyword")

            if clean in {"sales", "units_sold", "quantity", "qty", "sales_units", "quantity_sold"}:
                score += 0.15
                reason_parts.append("Matched primary retail target concept")
        else:
            # Electricity domain calibration: separate primary demand/load targets from generation predictors
            score = 0.20
            reason_parts = [f"Numeric column with positive variance (var={prof.numeric_variance:.2f})"]

            clean_tokens = set(clean.split("_"))
            exact_primary = any(
                clean == kw or clean_no_sep == kw.replace("_", "")
                for kw in ELECTRICITY_PRIMARY_DEMAND_KEYWORDS
            )
            exact_kw = any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in target_kws)
            regex_kw = bool(target_regex.search(clean))
            sub_kw = any(kw in clean for kw in target_kws if len(kw) >= 3)
            has_supply_token = bool(clean_tokens & ELECTRICITY_SUPPLY_TOKENS) and not any(
                d in clean for d in ("demand", "load", "consumption", "consumed", "usage")
            )

            if exact_kw:
                score += 0.50
                reason_parts.append(f"Exact match for electricity target keyword '{clean}'")
            elif regex_kw:
                score += 0.40
                reason_parts.append("Regex pattern matched electricity demand/energy unit")
            elif sub_kw:
                score += 0.25
                reason_parts.append("Matched substring electricity target keyword")

            if any(unit in clean for unit in ("_mw", "mw_", "mw", "_kwh", "kwh", "_mwh", "mwh", "_gw", "gw_", "grid_load", "demand_met")):
                score += 0.10
                reason_parts.append("Matched electricity measurement unit (MW/kWh/MWh)")

            if exact_primary or (
                any(d in clean for d in ("demand", "load", "consumption", "consumed", "usage")) and not has_supply_token
            ):
                score += 0.20
                reason_parts.append("Matched primary electricity demand/load/consumption concept")
            elif has_supply_token:
                score -= 0.10
                reason_parts.append("Generation/supply energy column (lower target priority than demand/load)")

        # Penalize ID-like names
        is_id = any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in ENTITY_ID_KEYWORDS) or (
            any(kw in clean for kw in {"id", "code", "no", "number", "index", "sku"}) and not exact_kw
        )
        if is_id:
            score -= 0.55
            reason_parts.append("Penalized for identifier/code naming convention")

        # Penalize high-uniqueness integer columns without target keywords (e.g. auto-increment IDs)
        if prof.unique_ratio > 0.90 and prof.inferred_type == "integer" and n_rows > 50 and not exact_kw and not regex_kw:
            score -= 0.40
            reason_parts.append("Penalized for high-cardinality integer pattern")

        # Penalize pure temporal/calendar indicator columns (year, month, quarter, day_of_week, holiday, season_code)
        if clean in {
            "year", "month", "day", "hour", "minute", "second", "quarter", "week",
            "day_of_week", "dayofweek", "weekday", "weekend", "is_weekend",
            "holiday", "is_holiday", "day_before_holiday", "day_after_holiday",
            "season", "season_code", "payday", "payday_week",
        }:
            score -= 0.30
            reason_parts.append("Identified as calendar/temporal indicator rather than target")

        # Price / Cost / Rate penalty for retail target (price is an exogenous predictor, not sales)
        if domain_clean == "retail" and any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in PRICE_KEYWORDS):
            score -= 0.35
            reason_parts.append("Identified as price/cost predictor rather than target volume")

        if score >= 0.35:
            candidates.append((col_str, min(1.0, round(score, 2)), "; ".join(reason_parts)))

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates


def analyze_temporal_consistency(
    df: pd.DataFrame,
    time_col: str | None,
) -> dict[str, Any]:
    """Inspect temporal frequency, invalid timestamps, duplicate timestamps, gaps, and sorting."""
    default_info: dict[str, Any] = {
        "frequency": "unknown",
        "unique_timestamps": 0,
        "duplicate_timestamps": 0,
        "is_chronological": False,
        "invalid_timestamp_count": 0,
        "invalid_timestamp_ratio": 0.0,
        "regularity_ratio": 0.0,
        "gap_count": 0,
        "dominant_interval_seconds": None,
        "is_irregular": False,
    }
    if not time_col or time_col not in df.columns or df.empty:
        return default_info

    non_null_raw = df[time_col].dropna()
    parsed = fast_to_datetime(df[time_col], errors="coerce")
    valid = parsed.dropna()
    total_non_null = int(len(non_null_raw))
    total_valid = int(len(valid))
    invalid_count = max(0, total_non_null - total_valid)
    invalid_ratio = round(float(invalid_count / total_non_null), 4) if total_non_null > 0 else 0.0

    if total_valid == 0:
        return {
            **default_info,
            "invalid_timestamp_count": invalid_count,
            "invalid_timestamp_ratio": invalid_ratio,
        }

    unique_ts = int(valid.nunique())
    dup_ts = total_valid - unique_ts
    is_chronological = bool(valid.is_monotonic_increasing)

    detected_freq = "unknown"
    regularity_ratio = 1.0 if unique_ts <= 2 else 0.0
    gap_count = 0
    dominant_secs: float | None = None
    is_irregular = False

    if unique_ts > 2:
        sorted_ts = valid.drop_duplicates().sort_values()
        diffs = sorted_ts.diff().dropna()
        diff_secs = diffs.dt.total_seconds()
        positive_diffs = diff_secs[diff_secs > 0]
        mode_diff = diffs.mode()
        if not mode_diff.empty and not positive_diffs.empty:
            td = mode_diff.iloc[0]
            secs = float(td.total_seconds())
            dominant_secs = secs
            if 800 <= secs <= 1000:
                detected_freq = "15min"
            elif 1700 <= secs <= 1900:
                detected_freq = "30min"
            elif 3500 <= secs <= 3700:
                detected_freq = "hourly"
            elif 86000 <= secs <= 87000:
                detected_freq = "daily"
            elif 600000 <= secs <= 610000:
                detected_freq = "weekly"
            elif 2400000 <= secs <= 2700000:
                detected_freq = "monthly"
            elif 7600000 <= secs <= 8050000:
                detected_freq = "quarterly"
            elif 31400000 <= secs <= 31700000:
                detected_freq = "yearly"
            else:
                detected_freq = str(td)

            if detected_freq == "monthly":
                consistent_mask = (positive_diffs >= 2400000) & (positive_diffs <= 2700000)
            elif detected_freq == "quarterly":
                consistent_mask = (positive_diffs >= 7600000) & (positive_diffs <= 8050000)
            elif detected_freq == "yearly":
                consistent_mask = (positive_diffs >= 31400000) & (positive_diffs <= 31700000)
            else:
                tol = max(60.0, 0.15 * secs)
                consistent_mask = (positive_diffs >= (secs - tol)) & (positive_diffs <= (secs + tol))

            regularity_ratio = round(float(consistent_mask.mean()), 4)
            gap_count = int((positive_diffs > (secs * 1.5)).sum()) if secs > 0 else 0
            if len(positive_diffs) >= 4 and regularity_ratio < 0.60:
                is_irregular = True
                detected_freq = "irregular"
        else:
            is_irregular = True
            detected_freq = "irregular"

    return {
        "frequency": detected_freq,
        "unique_timestamps": unique_ts,
        "duplicate_timestamps": dup_ts,
        "is_chronological": is_chronological,
        "invalid_timestamp_count": invalid_count,
        "invalid_timestamp_ratio": invalid_ratio,
        "regularity_ratio": regularity_ratio,
        "gap_count": gap_count,
        "dominant_interval_seconds": dominant_secs,
        "is_irregular": is_irregular,
    }


def detect_frequency_and_temporal_stats(
    df: pd.DataFrame,
    time_col: str | None,
) -> tuple[str, int, int, bool]:
    """Inspect temporal frequency, unique timestamps, duplicates, and sorting."""
    info = analyze_temporal_consistency(df, time_col)
    return (
        info["frequency"],
        info["unique_timestamps"],
        info["duplicate_timestamps"],
        info["is_chronological"],
    )


def detect_wide_geographic_series(
    df: pd.DataFrame,
    profiles: dict[str, ColumnProfile],
    time_col: str | None,
    domain: str = "electricity",
) -> dict[str, Any]:
    """Detect independent geographic time series formatted as separate numeric columns.

    Guarantees:
    - Never hardcodes specific countries, states, or location lists.
    - Excludes index columns (e.g. 'Unnamed: 0', auto-increment integers) and time columns.
    - Excludes non-geographic metrics (temperature, price, promo, holiday, identifiers).
    - Detects parent-level totals (via name keyword or mathematical scale check where column mean approx sum of child means) to prevent double-counting.
    - Validates unit and scale compatibility across component series.
    - Transparently measures missingness and reports coverage percentage.
    """
    n_rows = len(df)
    if n_rows < 5 or len(df.columns) < 3:
        return {
            "is_multiseries": False,
            "dataset_format": "tabular_single",
            "geographic_level": None,
            "parent_level": None,
            "component_series": [],
            "parent_totals": [],
            "excluded_series": {},
            "coverage_meta": {},
            "allow_aggregate": False,
        }

    # If the dataset contains row-based non-numeric geographic columns (e.g. City, State, Country),
    # it is row-based and must not be treated as wide-multiseries.
    row_geo_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and (
            any(_clean_name(c) == kw for kw in GEOGRAPHIC_KEYWORDS)
            or any(kw in _clean_name(c) for kw in ("country", "state", "city", "region", "district", "location", "zone"))
        )
    ]
    if row_geo_cols:
        return {
            "is_multiseries": False,
            "dataset_format": "tabular_single",
            "geographic_level": None,
            "parent_level": None,
            "component_series": [],
            "parent_totals": [],
            "excluded_series": {},
            "coverage_meta": {},
            "allow_aggregate": False,
        }

    excluded_info: dict[str, str] = {}
    candidate_cols: list[str] = []

    NON_GEO_KEYWORDS = {
        "temp", "temperature", "humidity", "wind", "wind_speed", "pressure", "rainfall", "rain",
        "cloud", "irradiance", "ghi", "dni", "solar", "hydro", "thermal", "nuclear", "coal", "gas",
        "generation", "biomass", "geothermal", "renewable", "supply", "output", "voltage", "current",
        "frequency", "price", "cost", "fee", "mrp", "rate", "holiday", "promo", "discount",
        "order_id", "customer_id", "sku", "code", "index", "row_id", "unnamed",
        "cpi", "ewma", "lag", "rolling", "mean", "std", "min", "max", "var", "diff",
        "sales", "revenue", "demand", "consumption", "usage", "energy", "power", "load",
        "quantity", "qty", "count", "day", "month", "quarter", "season", "year", "week",
        "hour", "minute", "second", "dayofweek", "day_of_week", "weekday", "weekend",
        "is_weekend", "payday", "day_before", "day_after",
    }

    for col_str, prof in profiles.items():
        if col_str == time_col:
            continue

        clean = prof.clean_name
        clean_low = col_str.strip().lower()

        # 1. Exclude index columns
        if (
            clean_low.startswith("unnamed")
            or clean in ("index", "id", "row_id", "level_0", "record_id")
            or re.match(r"^unnamed[_\s:]*\d+$", clean_low)
        ):
            excluded_info[col_str] = "Identified as row index / identifier column"
            continue

        if prof.inferred_type == "integer" and prof.unique_ratio > 0.95:
            s_num = to_numeric_clean(df[col_str]).dropna()
            if len(s_num) > 10 and (
                (s_num.min() == 0 and s_num.max() == len(s_num) - 1)
                or (s_num.min() == 1 and s_num.max() == len(s_num))
            ):
                excluded_info[col_str] = "Identified as sequential row index integer"
                continue

        # 2. Exclude non-numeric or constant columns
        if not prof.is_numeric:
            excluded_info[col_str] = "Non-numeric column"
            continue
        if prof.is_constant or prof.numeric_variance <= 0:
            excluded_info[col_str] = "Constant column with zero variance"
            continue

        # 2b. Exclude binary flags & low-cardinality calendar integer indicators (e.g. quarter 1..4, is_weekend 0/1)
        if prof.inferred_type == "integer" and prof.unique_count <= 12:
            s_int = to_numeric_clean(df[col_str]).dropna()
            if not s_int.empty and float(s_int.min()) >= -1 and float(s_int.max()) <= 53:
                excluded_info[col_str] = "Low-cardinality integer indicator / calendar code"
                continue

        # 3. Exclude non-geographic metrics
        clean_tokens = set(clean.split("_"))
        is_non_geo = (
            any(clean == k or clean.startswith(f"{k}_") or clean.endswith(f"_{k}") for k in NON_GEO_KEYWORDS)
            or bool(clean_tokens & NON_GEO_KEYWORDS)
        )
        if is_non_geo:
            excluded_info[col_str] = "Non-geographic physical metric / parameter"
            continue

        # 4. Canonical target name in already formatted tabular single datasets
        if domain == "electricity" and clean in ELECTRICITY_PRIMARY_DEMAND_KEYWORDS:
            continue

        candidate_cols.append(col_str)

    if len(candidate_cols) < 2:
        return {
            "is_multiseries": False,
            "dataset_format": "tabular_single",
            "geographic_level": None,
            "parent_level": None,
            "component_series": [],
            "parent_totals": [],
            "excluded_series": excluded_info,
            "coverage_meta": {},
            "allow_aggregate": False,
        }

    # Classify candidate columns via LLM routing / deterministic fallback
    llm_map: dict[str, dict[str, Any]] = {}
    try:
        from backend.app.services.llm_service import classify_geographic_columns_llm
        llm_map = classify_geographic_columns_llm(candidate_cols)
    except Exception:
        llm_map = {}

    geo_units: list[str] = []
    parent_totals: list[str] = []
    detected_levels: list[str] = []

    TOTAL_KWS = {"total", "sum", "all", "overall", "aggregate", "national", "grand_total", "all_india", "us_total", "world_total"}

    means = {}
    for col in candidate_cols:
        s = to_numeric_clean(df[col]).dropna()
        means[col] = float(s.mean()) if not s.empty else 0.0

    for col in candidate_cols:
        clean = _clean_name(col)
        meta = llm_map.get(col, {})
        # Never default unknown columns blindly to geographic; require explicit positive evidence
        is_geo = bool(meta.get("is_geographic", False))
        geo_level = meta.get("geographic_level", "none")

        # Check total / aggregate keywords
        is_total_kw = clean in TOTAL_KWS or clean.startswith("total_") or clean.endswith("_total")
        if is_total_kw or geo_level == "aggregate_total":
            parent_totals.append(col)
            excluded_info[col] = "Parent aggregate total column (excluded from child summation to prevent double-counting)"
            continue

        if not is_geo:
            excluded_info[col] = "Classified as non-geographic parameter"
            continue

        geo_units.append(col)
        if geo_level and geo_level not in ("none", "aggregate_total"):
            detected_levels.append(geo_level)

    # Scale check for parent-level totals (requires >= 3 series so 2 equal sibling locations are never confused):
    # If one column's mean is approximately equal to the sum of the means of >= 2 other candidate series (+- 15%),
    # it is a pre-aggregated parent total!
    sum_child_means = sum(means[c] for c in geo_units)
    verified_children: list[str] = []
    if len(geo_units) >= 3:
        for c in geo_units:
            c_mean = means[c]
            other_means_sum = sum_child_means - c_mean
            if other_means_sum > 0 and abs(c_mean - other_means_sum) / other_means_sum <= 0.15:
                parent_totals.append(c)
                excluded_info[c] = "Parent aggregate total column detected by mathematical scale check (preventing double-counting)"
            else:
                verified_children.append(c)
    else:
        verified_children = list(geo_units)

    if len(verified_children) < 2:
        return {
            "is_multiseries": False,
            "dataset_format": "tabular_single",
            "geographic_level": None,
            "parent_level": None,
            "component_series": [],
            "parent_totals": parent_totals,
            "excluded_series": excluded_info,
            "coverage_meta": {},
            "allow_aggregate": False,
            "aggregation_disabled_reason": "Fewer than 2 independent geographic series detected",
            "unit": "Unspecified in source",
            "unit_source": "unspecified",
            "unit_label": "Electricity Demand (unit unspecified)" if domain == "electricity" else "Sales / Quantity (unit unspecified)",
        }

    # Unit compatibility check across child series
    allow_aggregate = True
    aggregation_disabled_reason = ""
    dataset_unit = "Unspecified in source"
    dataset_unit_source = "unspecified"
    dataset_unit_label = "Electricity Demand (unit unspecified)" if domain == "electricity" else "Sales / Quantity (unit unspecified)"

    child_units = {}
    verified_unit_names = set()
    for c in verified_children:
        u, u_src, u_lbl = detect_target_unit(c, domain=domain)
        child_units[c] = (u, u_src, u_lbl)
        if u_src in ("source_metadata", "user_confirmed"):
            verified_unit_names.add(u)

    if len(verified_unit_names) > 1:
        # Incompatible verified units across candidate series
        allow_aggregate = False
        aggregation_disabled_reason = f"Conflicting measurement units ({', '.join(sorted(verified_unit_names))}) detected across series. Incompatible units cannot be summed."
    elif len(verified_unit_names) == 1:
        dataset_unit = next(iter(verified_unit_names))
        dataset_unit_source = "source_metadata"
        dataset_unit_label = f"Demand ({dataset_unit})" if domain == "electricity" else f"Sales ({dataset_unit})"

    # Scale compatibility check across child series
    valid_means = [means[c] for c in verified_children if means[c] > 0]
    if valid_means and allow_aggregate:
        min_m, max_m = min(valid_means), max(valid_means)
        if min_m > 0 and (max_m / min_m) > 1000:
            allow_aggregate = False
            aggregation_disabled_reason = f"Extreme scale disparity (ratio {max_m / min_m:.1f}x > 1000x) across geographic series indicates differing measurement schemes or mixed physical quantities."

    # Determine dominant geographic level
    primary_level = "state"
    if detected_levels:
        from collections import Counter
        primary_level = Counter(detected_levels).most_common(1)[0][0]

    parent_level = "country" if primary_level in ("state", "province") else ("state" if primary_level == "city" else "national")

    # Coverage metrics
    total_cells = len(df) * len(verified_children)
    missing_cells = int(df[verified_children].isna().sum().sum())
    coverage_pct = round(100.0 * (1.0 - (missing_cells / max(1, total_cells))), 2)

    return {
        "is_multiseries": True,
        "dataset_format": "wide_multiseries",
        "geographic_level": primary_level,
        "parent_level": parent_level,
        "component_series": sorted(verified_children),
        "parent_totals": sorted(parent_totals),
        "excluded_series": excluded_info,
        "coverage_meta": {
            "coverage_pct": coverage_pct,
            "total_cells": total_cells,
            "missing_cells": missing_cells,
            "included_count": len(verified_children),
            "assumptions": f"Sum across compatible {primary_level} series with bounded linear interpolation" if allow_aggregate else f"Individual series forecasting only (aggregation disabled: {aggregation_disabled_reason})",
        },
        "unit": dataset_unit,
        "unit_source": dataset_unit_source,
        "unit_label": dataset_unit_label,
        "allow_aggregate": allow_aggregate,
        "aggregation_disabled_reason": aggregation_disabled_reason,
    }


def discover_features_and_resolve_schema(
    df: pd.DataFrame,
    domain: str = "retail",
    explicit_target: str | None = None,
    explicit_time_col: str | None = None,
    explicit_mapping: dict[str, str] | None = None,
    strict: bool = False,
) -> ResolvedSchema:
    """Centralized schema resolution and automatic feature-role discovery.
    
    Inspects:
    - Column names, aliases, types, sample values, missingness, and variance.
    - Timestamp parsing, temporal frequency, duplicates, and ordering.
    - Numeric target candidates, variance, and ambiguity.
    - Geographic and entity identifier candidates.
    - Excluded personal attributes, row indices, and leakage columns.
    
    Returns authoritative ResolvedSchema without destructive renaming.
    """
    from .schema import prepare_composite_timestamps

    domain_clean = (domain or "retail").lower().strip()
    original_cols = [str(c) for c in df.columns]
    work_df, comp_meta = prepare_composite_timestamps(
        df,
        domain=domain_clean,
        time_column=explicit_time_col,
    )
    synth_parts: list[str] = list(comp_meta.get("source_columns", [])) if comp_meta.get("synthetic_timestamp") else []
    n_rows = len(work_df)
    n_cols = len(original_cols)

    validation_issues: list[str] = []
    validation_warnings: list[str] = list(comp_meta.get("duplicate_column_actions", []))

    # 1. Profile all columns (on deduplicated & composite-timestamp frame)
    profiles = profile_columns(work_df, domain=domain_clean)

    # 2. Time column discovery & resolution
    time_candidates = detect_candidate_timestamps(work_df, profiles)
    selected_time: str | None = None
    time_conf = 0.0

    if explicit_time_col and explicit_time_col in work_df.columns:
        # User explicit selection takes absolute precedence
        sample = work_df[explicit_time_col].dropna().head(50)
        parsed_ok = True
        if not sample.empty:
            try:
                parsed_sample = fast_to_datetime(sample, errors="coerce")
                if float(parsed_sample.notna().mean()) < 0.50:
                    parsed_ok = False
            except Exception:
                parsed_ok = False
        if parsed_ok:
            selected_time = explicit_time_col
            time_conf = 1.0
        else:
            validation_issues.append(
                f"Explicitly selected timestamp column '{explicit_time_col}' could not be parsed as valid dates."
            )
    elif time_candidates:
        selected_time, time_conf, _ = time_candidates[0]

    # 3. Target & Wide-Format Geographic Pre-Discovery
    is_multiseries = False
    dataset_format = "tabular_single"
    detected_geographic_series: list[str] = []
    geographic_level: str | None = None
    parent_level: str | None = None
    detected_parent_totals: list[str] = []
    excluded_series_info: dict[str, str] = {}
    aggregation_coverage: dict[str, Any] = {}

    target_candidates = detect_candidate_targets(work_df, profiles, domain=domain_clean)
    selected_target: str | None = None
    target_conf = 0.0
    is_ambiguous = False
    ambiguous_targets: list[str] = []

    canonical_target = CANONICAL_TARGETS.get(domain_clean, "target")
    leakage_set = LEAKAGE_COLUMNS.get(domain_clean, set())

    wide_geo_meta = detect_wide_geographic_series(work_df, profiles, selected_time, domain=domain_clean)
    allow_aggregate = False
    aggregation_disabled_reason = ""
    unit = "Unspecified in source"
    unit_source = "unspecified"
    unit_label = "Electricity Demand (unit unspecified)" if domain_clean == "electricity" else "Sales / Quantity (unit unspecified)"

    def _apply_wide_geo(meta: dict[str, Any]) -> None:
        nonlocal is_multiseries, dataset_format, detected_geographic_series, geographic_level
        nonlocal parent_level, detected_parent_totals, excluded_series_info, aggregation_coverage
        nonlocal allow_aggregate, aggregation_disabled_reason, unit, unit_source, unit_label
        if meta.get("is_multiseries"):
            is_multiseries = True
            dataset_format = "wide_multiseries"
            detected_geographic_series = meta["component_series"]
            geographic_level = meta["geographic_level"]
            parent_level = meta["parent_level"]
            detected_parent_totals = meta["parent_totals"]
            excluded_series_info = meta["excluded_series"]
            aggregation_coverage = meta["coverage_meta"]
            allow_aggregate = meta.get("allow_aggregate", True)
            aggregation_disabled_reason = meta.get("aggregation_disabled_reason", "")
            unit = meta.get("unit", "Unspecified in source")
            unit_source = meta.get("unit_source", "unspecified")
            unit_label = meta.get("unit_label", "Electricity Demand (unit unspecified)")

    _apply_wide_geo(wide_geo_meta)

    # 3b. ONE Batched Semantic Mapping Call ONLY for genuinely unresolved columns
    need_ts_llm = (not selected_time or time_conf < 0.70) and not explicit_time_col
    need_tgt_llm = (not target_candidates or target_candidates[0][1] < 0.70) and not is_multiseries and not explicit_target
    strong_target_cols = {c[0] for c in target_candidates if c[1] >= 0.70}
    target_kws = RETAIL_TARGET_KEYWORDS if domain_clean == "retail" else ELECTRICITY_TARGET_KEYWORDS
    target_regex = RETAIL_TARGET_REGEX if domain_clean == "retail" else ELECTRICITY_TARGET_REGEX

    def _is_known_deterministically(col_str: str, prof: ColumnProfile) -> bool:
        clean = prof.clean_name
        clean_no_sep = clean.replace("_", "")
        if col_str in synth_parts:
            return True
        if col_str == explicit_time_col or col_str == explicit_target or (isinstance(explicit_mapping, dict) and col_str in explicit_mapping):
            return True
        if col_str == selected_time and time_conf >= 0.70:
            return True
        if col_str in strong_target_cols:
            return True
        if is_multiseries and (col_str in detected_geographic_series or col_str in detected_parent_totals):
            return True
        if clean in leakage_set or prof.is_constant:
            return True
        is_pii, _ = _detect_pii_column(col_str, clean, work_df[col_str])
        if is_pii or any(clean.endswith(sfx) for sfx in ("_id", "_no", "_key", "_sku")):
            return True
        for kw_set in (
            EXCLUDED_PERSONAL_OR_IDENTIFIER_KEYWORDS,
            ENTITY_ID_KEYWORDS,
            GEOGRAPHIC_KEYWORDS,
            WEATHER_KEYWORDS,
            CALENDAR_KEYWORDS,
            PRICE_KEYWORDS,
            PROMO_KEYWORDS,
            TIME_KEYWORDS,
            target_kws,
        ):
            if any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in kw_set):
                return True
        if target_regex.search(clean):
            return True
        if any(kw in clean for kw in ("country", "state", "city", "region", "district", "location", "zone", "temp", "wind", "humid", "rain", "holiday")):
            return True
        # Engineered time-series, calendar, festival, and standard macro/catalog descriptors
        # do not require external LLM semantic classification.
        if (
            clean in {"hour", "week_of_month", "payday_week", "category", "city_tier", "inflation_rate", "repo_rate", "unemployment_rate", "baseline_trend", "residual_ar_correction"}
            or clean.startswith(("lag_", "rolling_", "ewma_", "ewm_", "diff_", "pct_change", "fest_", "festival", "cpi_", "wpi_", "gdp_", "fuel_price_"))
            or re.match(r"^(?:lag|rolling|roll)\d+", clean)
        ):
            return True
        return False

    unresolved_columns: list[str] = []
    if len(work_df.columns) > 0 and not (explicit_time_col and explicit_target):
        for col_str, prof in profiles.items():
            if col_str in synth_parts:
                continue
            if is_multiseries and (col_str in detected_geographic_series or col_str in detected_parent_totals):
                continue
            if not _is_known_deterministically(col_str, prof):
                unresolved_columns.append(col_str)
            elif need_ts_llm and (col_str == selected_time or prof.is_temporal) and col_str != explicit_time_col:
                if col_str not in unresolved_columns:
                    unresolved_columns.append(col_str)
            elif need_tgt_llm and prof.is_numeric and col_str != selected_time and prof.missing_ratio <= 0.50:
                is_pii, _ = _detect_pii_column(col_str, prof.clean_name, work_df[col_str])
                if not is_pii and col_str not in unresolved_columns:
                    unresolved_columns.append(col_str)

    llm_validated_roles: dict[str, dict[str, Any]] = {}
    llm_rejected_roles: dict[str, dict[str, Any]] = {}
    confirmation_required_columns: list[dict[str, Any]] = []

    if unresolved_columns:
        try:
            from backend.app.services.llm_service import (
                build_compact_column_metadata,
                classify_dataset_columns_llm,
            )
            compact_meta = build_compact_column_metadata(work_df, max_samples=3)
            batched_llm = classify_dataset_columns_llm(
                compact_meta,
                domain=domain_clean,
                unresolved_columns=unresolved_columns,
            )
        except Exception:
            batched_llm = {}

        for col_str, suggestion in batched_llm.items():
            if col_str not in work_df.columns or col_str not in profiles or not isinstance(suggestion, dict):
                continue
            prof = profiles[col_str]
            clean = prof.clean_name
            clean_no_sep = clean.replace("_", "")
            role = str(suggestion.get("role") or "").strip().lower()
            try:
                conf = float(suggestion.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            family = str(suggestion.get("semantic_family") or role).strip() or role
            reason = str(suggestion.get("reason") or f"Batched LLM classification as '{role}'").strip()

            if conf < 0.50:
                llm_rejected_roles[col_str] = {
                    "column": col_str,
                    "role": role,
                    "confidence": conf,
                    "validation_status": "rejected_low_confidence",
                    "reason": f"Rejected suggestion (confidence {conf:.2f} < 0.50 threshold).",
                }
                continue

            requires_conf = 0.50 <= conf < 0.70

            # Python PII guard always overrides LLM
            is_pii, pii_reason = _detect_pii_column(col_str, clean, work_df[col_str])
            if is_pii and role != "ignore_pii":
                llm_validated_roles[col_str] = {
                    "column": col_str,
                    "role": "ignore_pii",
                    "semantic_family": "pii_personal",
                    "confidence": 0.99,
                    "reason": pii_reason,
                    "validation_status": "overridden_by_python_pii_guard",
                    "requires_confirmation": False,
                }
                continue

            if role == "timestamp":
                if explicit_time_col:
                    continue
                is_personal_date = clean in PERSONAL_DATE_KEYWORDS or any(kw in clean for kw in PERSONAL_DATE_KEYWORDS)
                ts_sample = work_df[col_str].dropna().head(100)
                parsed_ratio = 0.0
                if not ts_sample.empty and (prof.inferred_type not in {"integer", "float"} or pd.api.types.is_datetime64_any_dtype(work_df[col_str])):
                    try:
                        parsed_ratio = float(fast_to_datetime(ts_sample, errors="coerce").notna().mean())
                    except Exception:
                        parsed_ratio = 0.0
                if is_personal_date or is_pii or parsed_ratio < 0.70:
                    llm_rejected_roles[col_str] = {
                        "column": col_str,
                        "role": role,
                        "confidence": conf,
                        "validation_status": "rejected_invalid_timestamp",
                        "reason": f"LLM suggested timestamp '{col_str}', failed Python datetime validation ({parsed_ratio*100:.0f}% valid).",
                    }
                    continue
                llm_validated_roles[col_str] = {
                    "column": col_str,
                    "role": "timestamp",
                    "semantic_family": family or "date_time",
                    "confidence": conf,
                    "reason": f"{reason} (verified {parsed_ratio*100:.0f}% valid dates)",
                    "validation_status": "requires_confirmation" if requires_conf else "validated",
                    "requires_confirmation": requires_conf,
                }
                if not selected_time or conf > time_conf:
                    prev_time = selected_time
                    selected_time = col_str
                    time_conf = max(time_conf, conf)
                    time_candidates = [(col_str, round(conf, 2), llm_validated_roles[col_str]["reason"])] + [
                        c for c in time_candidates if c[0] != col_str
                    ]
                    if prev_time != selected_time and not is_multiseries:
                        wide_geo_meta = detect_wide_geographic_series(work_df, profiles, selected_time, domain=domain_clean)
                        _apply_wide_geo(wide_geo_meta)
                if requires_conf:
                    confirmation_required_columns.append(dict(llm_validated_roles[col_str]))
                    validation_warnings.append(
                        f"Timestamp column '{col_str}' suggested with moderate confidence ({conf:.2f}); please confirm."
                    )
                else:
                    validation_warnings.append(
                        f"Timestamp column '{col_str}' mapped via semantic schema inference (verified {parsed_ratio*100:.0f}% valid dates)."
                    )
                continue

            if role == "target":
                is_entity_kw = any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in ENTITY_ID_KEYWORDS)
                if (
                    col_str == selected_time
                    or is_pii
                    or is_entity_kw
                    or not prof.is_numeric
                    or (n_rows > 1 and (prof.is_constant or prof.numeric_variance <= 1e-8))
                    or prof.missing_ratio > 0.50
                ):
                    llm_rejected_roles[col_str] = {
                        "column": col_str,
                        "role": role,
                        "confidence": conf,
                        "validation_status": "rejected_invalid_target",
                        "reason": f"LLM suggested target '{col_str}', failed numeric/variance/missingness/ID governance validation.",
                    }
                    continue

                llm_validated_roles[col_str] = {
                    "column": col_str,
                    "role": "target",
                    "semantic_family": family or canonical_target,
                    "confidence": conf,
                    "reason": reason,
                    "validation_status": "requires_confirmation" if requires_conf else "validated",
                    "requires_confirmation": requires_conf,
                }
                if not explicit_target and not is_multiseries:
                    existing_idx = next((idx for idx, item in enumerate(target_candidates) if item[0] == col_str), None)
                    cand_reason = f"Validated numeric candidate mapped semantically ({family}); {reason}"
                    cand_score = round(conf, 2)
                    if existing_idx is not None:
                        old_name, old_score, old_reason = target_candidates[existing_idx]
                        if cand_score > old_score:
                            target_candidates[existing_idx] = (old_name, cand_score, cand_reason)
                    else:
                        target_candidates.append((col_str, cand_score, cand_reason))
                    target_candidates.sort(key=lambda x: x[1], reverse=True)
                continue

            if role == "numeric_predictor" and not prof.is_numeric:
                llm_rejected_roles[col_str] = {
                    "column": col_str,
                    "role": role,
                    "confidence": conf,
                    "validation_status": "rejected_non_numeric_predictor",
                    "reason": f"LLM suggested numeric_predictor for non-numeric column '{col_str}'; using Python dtype fallback.",
                }
                continue

            llm_validated_roles[col_str] = {
                "column": col_str,
                "role": role,
                "semantic_family": family,
                "confidence": conf,
                "reason": reason,
                "validation_status": "requires_confirmation" if requires_conf else "validated",
                "requires_confirmation": requires_conf,
            }
            if requires_conf:
                confirmation_required_columns.append(dict(llm_validated_roles[col_str]))

    if not selected_time:
        # Check if a keyword-matched timestamp column existed but failed date parsing
        bad_ts_cols = []
        for c_str, c_prof in profiles.items():
            c_clean = c_prof.clean_name
            if any(c_clean == kw or c_clean.replace("_", "") == kw.replace("_", "") for kw in TIME_KEYWORDS if kw != "year"):
                bad_ts_cols.append(c_str)
        if bad_ts_cols:
            validation_issues.append(
                f"Timestamp column '{bad_ts_cols[0]}' contains invalid or unparseable date values. "
                "Provide valid chronological dates (e.g. YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)."
            )
        else:
            validation_issues.append(
                "No valid chronological date/time column detected in dataset. "
                "Forecasting requires a date/time index column (e.g. Datetime, Date, timestamp)."
            )

    aggregate_label = f"All {str(geographic_level or 'state').replace('_', ' ').title()}s (Aggregate)"

    if explicit_target and explicit_target in work_df.columns:
        # User explicit selection takes absolute precedence
        prof = profiles[explicit_target]
        if not prof.is_numeric:
            validation_issues.append(
                f"Selected target column '{explicit_target}' contains non-numeric data. "
                "Forecasting target must be numeric."
            )
        elif n_rows > 1 and (prof.is_constant or prof.numeric_variance <= 1e-8):
            validation_issues.append(
                f"Selected target column '{explicit_target}' has zero variance (constant value). "
                "Time-series forecasting requires a varying target."
            )
        elif prof.missing_ratio > 0.50:
            validation_issues.append(
                f"Selected target column '{explicit_target}' has {prof.missing_ratio*100:.1f}% missing values (exceeds 50% limit)."
            )
        else:
            selected_target = explicit_target
            target_conf = 1.0
            is_ambiguous = False
            unit, unit_source, unit_label = detect_target_unit(explicit_target, domain=domain_clean)
    elif (explicit_target in ("__aggregate__", "aggregate") or (explicit_target and str(explicit_target).strip().endswith("(Aggregate)"))) and is_multiseries:
        selected_target = aggregate_label
        target_conf = 0.95
        is_ambiguous = False
        if not allow_aggregate:
            validation_warnings.append(
                f"Geographic aggregation is unavailable: {aggregation_disabled_reason}. Please select an individual series."
            )
    else:
        # Automatic inference with strict ambiguity safety
        if not target_candidates:
            if is_multiseries:
                if allow_aggregate:
                    selected_target = aggregate_label
                    target_conf = 0.95
                else:
                    selected_target = detected_geographic_series[0] if detected_geographic_series else None
                    target_conf = 0.85
                    validation_warnings.append(
                        f"Geographic aggregation is unavailable: {aggregation_disabled_reason}. Selected individual series '{selected_target}'."
                    )
                    if selected_target:
                        unit, unit_source, unit_label = detect_target_unit(selected_target, domain=domain_clean)
                is_ambiguous = False
            else:
                # Check if all numeric columns were constant
                constant_nums = [c for c, p in profiles.items() if p.is_numeric and p.is_constant and c != selected_time] if n_rows > 1 else []
                if constant_nums:
                    validation_issues.append(
                        f"Target column candidate '{constant_nums[0]}' has zero variance (constant value). "
                        "Forecasting requires a varying numerical target."
                    )
                else:
                    validation_issues.append(
                        f"No valid numeric target column detected in dataset for {domain_clean.capitalize()} domain."
                    )
        elif len(target_candidates) == 1:
            selected_target, target_conf, _ = target_candidates[0]
            if 0.50 <= target_conf < 0.70:
                is_ambiguous = True
                ambiguous_targets = [selected_target]
                validation_warnings.append(
                    f"Target column '{selected_target}' suggested with moderate confidence ({target_conf:.2f}); please confirm target selection."
                )
            else:
                is_ambiguous = False
        else:
            # Check score gap between top two candidates
            top_name, top_score, _ = target_candidates[0]
            second_name, second_score, _ = target_candidates[1]

            # If top candidate is a decisive winner (score >= 0.70 and margin >= 0.20), resolve automatically
            if top_score >= 0.70 and (top_score - second_score) >= 0.20:
                selected_target = top_name
                target_conf = top_score
                is_ambiguous = False
            else:
                # Ambiguous: multiple competing plausible target variables
                selected_target = top_name  # Best guess default, but flagged
                target_conf = top_score
                is_ambiguous = True
                ambiguous_targets = [c[0] for c in target_candidates if c[1] >= 0.45]
                if not ambiguous_targets:
                    ambiguous_targets = [c[0] for c in target_candidates[:3]]
                validation_warnings.append(
                    f"Multiple plausible target columns detected: {ambiguous_targets}. "
                    f"Please confirm or select which variable to forecast."
                )

    if selected_target and not (is_multiseries and selected_target == aggregate_label):
        unit, unit_source, unit_label = detect_target_unit(selected_target, domain=domain_clean)

    # 4. Temporal Profile & Consistency
    temporal_info = analyze_temporal_consistency(work_df, selected_time)
    temporal_freq = temporal_info["frequency"]
    unique_ts = temporal_info["unique_timestamps"]
    dup_ts = temporal_info["duplicate_timestamps"]
    is_chronological = temporal_info["is_chronological"]
    actionable_hints: list[str] = []

    if temporal_info["invalid_timestamp_count"] > 0 and selected_time:
        inv_cnt = temporal_info["invalid_timestamp_count"]
        inv_pct = temporal_info["invalid_timestamp_ratio"] * 100.0
        if temporal_info["invalid_timestamp_ratio"] >= 0.50:
            validation_issues.append(
                f"Timestamp column '{selected_time}' has {inv_cnt} invalid/unparseable date values ({inv_pct:.1f}%)."
            )
            actionable_hints.append(f"Clean or standardize date formats in '{selected_time}' (e.g. YYYY-MM-DD).")
        else:
            validation_warnings.append(
                f"Timestamp column '{selected_time}' has {inv_cnt} invalid date row(s) ({inv_pct:.1f}%) that will be excluded during cleaning."
            )
            actionable_hints.append(f"Review malformed date entries in '{selected_time}' so historical rows are not dropped.")

    if dup_ts > 0 and n_rows > 0:
        validation_warnings.append(
            f"Dataset contains {dup_ts} duplicate timestamp observations. "
            "They will be aggregated deterministically to forecasting frequency."
        )

    if selected_time and unique_ts >= 3 and not is_chronological:
        validation_warnings.append(
            f"Observations in '{selected_time}' are not in ascending chronological order and will be sorted."
        )

    if temporal_info["is_irregular"]:
        validation_warnings.append(
            f"Inconsistent temporal frequency detected (regularity {temporal_info['regularity_ratio']*100:.0f}%, {temporal_info['gap_count']} gap(s)). "
            "Forecasting models sensitive to uniform spacing may be restricted."
        )
        actionable_hints.append("Resample or fill timestamp gaps before running ARIMA/SARIMA or seasonal sequence models.")
    elif unique_ts >= 5 and 0.60 <= temporal_info["regularity_ratio"] < 0.90 and temporal_info["gap_count"] > 0:
        validation_warnings.append(
            f"Detected '{temporal_freq}' cadence with {temporal_info['gap_count']} missing interval gap(s) ({temporal_info['regularity_ratio']*100:.0f}% regularity)."
        )

    if n_rows >= 30 and unique_ts > 0 and unique_ts < 5:
        validation_issues.append(
            "Timestamp column contains insufficient unique temporal observations (< 5 unique timestamps)."
        )
        actionable_hints.append("Upload at least 10+ distinct timestamps (30+ recommended) for forecasting.")

    # Normalized header collisions & exact duplicate row checks
    norm_header_groups: dict[str, list[str]] = {}
    for orig_col in original_cols:
        norm_k = _clean_name(orig_col) or "unnamed_column"
        norm_header_groups.setdefault(norm_k, []).append(orig_col)
    normalized_collisions = {k: v for k, v in norm_header_groups.items() if len(v) > 1}
    if normalized_collisions:
        validation_warnings.append(
            f"Columns collide after header normalization: {normalized_collisions}. Duplicate names are preserved with suffixes."
        )

    exact_duplicate_rows = 0
    if not work_df.empty:
        try:
            exact_duplicate_rows = int(work_df.duplicated().sum())
        except TypeError:
            exact_duplicate_rows = 0
        if exact_duplicate_rows > 0:
            validation_warnings.append(
                f"Dataset contains {exact_duplicate_rows} exact duplicate record(s) which will be deduplicated cleanly."
            )

    if 0 < n_rows < 10:
        validation_warnings.append(
            f"Dataset has only {n_rows} historical observation(s); full forecasting feature splits and deep/statistical models require at least 10 rows (30+ recommended)."
        )
        actionable_hints.append("Upload additional historical rows for full multi-model benchmarking.")
    elif 10 <= n_rows < 30:
        validation_warnings.append(
            f"Limited historical observations ({n_rows} rows); only lightweight forecasting models will be eligible."
        )

    # 5. Role Classification across all columns (supporting unified 9 roles)
    column_roles: dict[str, str] = {}
    canonical_mapping: dict[str, str] = {}
    reverse_mapping: dict[str, str] = {}
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    geographic_cols: list[str] = []
    entity_cols: list[str] = []
    excluded_cols: list[str] = []
    excluded_reasons: dict[str, str] = {}
    semantic_mappings: dict[str, dict[str, Any]] = {}

    def _record_role(
        col_name: str,
        role: str,
        semantic_family: str,
        confidence: float,
        reason: str,
        *,
        requires_confirmation: bool = False,
        validation_status: str = "validated",
        column_role_override: str | None = None,
    ) -> None:
        cr = column_role_override or role
        column_roles[col_name] = cr
        prof_obj = profiles[col_name]
        prof_obj.semantic_role = role
        prof_obj.confidence = round(float(confidence), 4)
        prof_obj.role_reason = reason
        semantic_mappings[col_name] = {
            "column": col_name,
            "role": role,
            "semantic_family": semantic_family,
            "confidence": round(float(confidence), 4),
            "reason": reason,
            "requires_confirmation": bool(requires_confirmation),
            "validation_status": validation_status,
        }

    for col_str, prof in profiles.items():
        clean = prof.clean_name
        clean_no_sep = clean.replace("_", "")
        clean_tokens = set(clean.split("_"))
        llm_info = llm_validated_roles.get(col_str)
        llm_role = llm_info["role"] if llm_info else None
        llm_conf = float(llm_info["confidence"]) if llm_info else 0.0
        llm_family = str(llm_info.get("semantic_family") or llm_role or "") if llm_info else ""
        llm_reason = str(llm_info.get("reason") or "") if llm_info else ""
        llm_req_conf = bool(llm_info.get("requires_confirmation", False)) if llm_info else False
        llm_val_status = str(llm_info.get("validation_status") or "validated") if llm_info else "validated"

        # 1. Primary Timestamp Role
        if col_str == selected_time:
            _record_role(
                col_str,
                "timestamp",
                llm_family or "date_time",
                time_conf,
                llm_reason or "Primary forecasting timestamp column",
                requires_confirmation=bool(llm_req_conf or (0.50 <= time_conf < 0.70 and col_str != explicit_time_col)),
                validation_status=llm_val_status if llm_role == "timestamp" else "validated",
            )
            canonical_mapping[col_str] = "timestamp"
            reverse_mapping["timestamp"] = col_str
            continue

        # 1b. Date/time components merged into synthesized timestamp
        if col_str in synth_parts:
            _record_role(
                col_str,
                "calendar",
                "timestamp_component",
                0.95,
                "Calendar part merged into synthesized forecasting timestamp",
                column_role_override="timestamp_component",
            )
            continue

        # 2. Primary Target Role
        if col_str == selected_target:
            _record_role(
                col_str,
                "target",
                llm_family or (f"{domain_clean}_target"),
                target_conf,
                llm_reason or f"Primary {domain_clean} forecasting target",
                requires_confirmation=bool(0.50 <= target_conf < 0.70 and col_str != explicit_target),
                validation_status=llm_val_status if llm_role == "target" else "validated",
            )
            canonical_mapping[col_str] = canonical_target
            reverse_mapping[canonical_target] = col_str
            continue

        # 2b. Wide multiseries parent / geographic component targets
        if is_multiseries and col_str in detected_parent_totals:
            _record_role(col_str, "target", "geographic_parent_total", 0.90, "Existing parent aggregate total column (kept separate to prevent double-counting)")
            continue
        if is_multiseries and col_str in detected_geographic_series:
            _record_role(col_str, "target", f"{domain_clean}_geographic_series", 0.90, f"Geographic {geographic_level or 'series'} target column")
            continue

        # 3. Leakage Exclusion (e.g. current-period revenue when forecasting unit sales)
        if clean in leakage_set:
            excluded_cols.append(col_str)
            reason = f"Potential target leakage variable ({clean}) excluded from predictors."
            excluded_reasons[col_str] = reason
            _record_role(col_str, "ignore_pii", "target_leakage", 0.95, reason, column_role_override="excluded_leakage")
            continue

        # 4. PII Governance Exclusion (deterministic OR LLM ignore_pii)
        is_pii, pii_reason = _detect_pii_column(col_str, clean, work_df[col_str])
        if is_pii or llm_role == "ignore_pii":
            excluded_cols.append(col_str)
            reason = pii_reason or llm_reason or "Sensitive personal attribute (PII) excluded from forecasting predictors."
            excluded_reasons[col_str] = reason
            _record_role(
                col_str,
                "ignore_pii",
                llm_family or "pii_personal",
                0.99 if is_pii else llm_conf,
                reason,
                requires_confirmation=False if is_pii else llm_req_conf,
                validation_status=llm_val_status if llm_role == "ignore_pii" else "validated",
            )
            continue

        # 4b. Row Index / Technical Identifier Exclusion (EXCLUDED_PERSONAL_OR_IDENTIFIER_KEYWORDS)
        if any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in EXCLUDED_PERSONAL_OR_IDENTIFIER_KEYWORDS):
            excluded_cols.append(col_str)
            reason = "Personal identifier or row index excluded from model predictors."
            excluded_reasons[col_str] = reason
            _record_role(col_str, "identifier", "technical_identifier", 0.95, reason)
            continue

        # 5. Constant Columns Exclusion
        if prof.is_constant:
            excluded_cols.append(col_str)
            reason = "Zero-variance constant column excluded from predictors."
            excluded_reasons[col_str] = reason
            _record_role(col_str, "numeric_predictor" if prof.is_numeric else "categorical_predictor", "constant", 0.95, reason, column_role_override="excluded_constant")
            continue

        # 5b. Unsupported Complex/Nested Type Exclusion
        if prof.is_unsupported_type:
            excluded_cols.append(col_str)
            reason = f"Unsupported nested/complex object dtype in column '{col_str}' excluded safely from forecasting features."
            excluded_reasons[col_str] = reason
            validation_warnings.append(reason)
            _record_role(col_str, "categorical_predictor", "unsupported_object", 0.90, reason, column_role_override="excluded_unsupported_type")
            continue

        # 6. Geographic Columns
        is_geo = (
            llm_role == "geographic"
            or any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in GEOGRAPHIC_KEYWORDS)
            or any(kw in clean for kw in ("country", "state", "city", "region", "district", "location", "zone"))
        )
        if is_geo:
            geographic_cols.append(col_str)
            _record_role(
                col_str,
                "geographic",
                llm_family or "geography",
                llm_conf if llm_role == "geographic" else 0.90,
                llm_reason or "Geographic location/region attribute",
                requires_confirmation=llm_req_conf if llm_role == "geographic" else False,
                validation_status=llm_val_status if llm_role == "geographic" else "validated",
            )
            if clean in {"city", "town", "city_name"} and "city" not in canonical_mapping.values():
                canonical_mapping[col_str] = "city"
                reverse_mapping["city"] = col_str
            elif clean in {"state", "province", "state_name"} and "state" not in canonical_mapping.values():
                canonical_mapping[col_str] = "state"
                reverse_mapping["state"] = col_str
            elif clean in {"region", "zone", "territory"} and "region" not in canonical_mapping.values():
                canonical_mapping[col_str] = "region"
                reverse_mapping["region"] = col_str
            continue

        # 7. Entity Identifiers (NEVER allowed into predictors or targets)
        is_entity = (
            llm_role == "identifier"
            or any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in ENTITY_ID_KEYWORDS)
            or any(clean.endswith(sfx) for sfx in ("_id", "_no", "_key", "_sku"))
        )
        if is_entity:
            entity_cols.append(col_str)
            excluded_reasons.setdefault(col_str, "Entity identifier excluded from model predictors.")
            _record_role(
                col_str,
                "identifier",
                llm_family or ("store_identifier" if any(k in clean for k in ("store", "outlet", "branch")) else "entity_identifier"),
                llm_conf if llm_role == "identifier" else 0.90,
                llm_reason or "Entity/grouping identifier column excluded from forecasting predictors",
                requires_confirmation=llm_req_conf if llm_role == "identifier" else False,
                validation_status=llm_val_status if llm_role == "identifier" else "validated",
            )
            if clean in {"store_id", "store", "store_code", "outlet_id", "outlet", "branch_id"} and "store_id" not in canonical_mapping.values():
                canonical_mapping[col_str] = "store_id"
                reverse_mapping["store_id"] = col_str
            elif clean in {"product_id", "item_id", "sku", "product"} and "product_id" not in canonical_mapping.values():
                canonical_mapping[col_str] = "product_id"
                reverse_mapping["product_id"] = col_str
            continue

        # 8a. Weather Exogenous Predictors (retained in numeric_columns/categorical_columns for ML)
        is_weather = (
            llm_role == "weather"
            or any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in WEATHER_KEYWORDS)
            or bool(clean_tokens & {"temp", "temperature", "humidity", "wind", "rain", "rainfall", "precip", "irradiance", "solar"})
        )
        if is_weather:
            if prof.is_numeric:
                numeric_cols.append(col_str)
            elif not (prof.unique_ratio > 0.85 and n_rows > 30):
                categorical_cols.append(col_str)
            _record_role(
                col_str,
                "weather",
                llm_family or "weather_climate",
                llm_conf if llm_role == "weather" else 0.90,
                llm_reason or "Weather/climate exogenous predictor",
                requires_confirmation=llm_req_conf if llm_role == "weather" else False,
                validation_status=llm_val_status if llm_role == "weather" else "validated",
            )
            continue

        # 8b. Calendar / Event Predictors (retained in numeric_columns/categorical_columns for ML)
        is_calendar = (
            llm_role == "calendar"
            or any(clean == kw or clean_no_sep == kw.replace("_", "") for kw in CALENDAR_KEYWORDS)
            or any(kw in clean for kw in ("holiday", "weekend", "weekday", "season", "payday"))
        )
        if is_calendar:
            if prof.is_numeric:
                numeric_cols.append(col_str)
            elif not (prof.unique_ratio > 0.85 and n_rows > 30):
                categorical_cols.append(col_str)
            _record_role(
                col_str,
                "calendar",
                llm_family or "calendar_holiday",
                llm_conf if llm_role == "calendar" else 0.90,
                llm_reason or "Calendar/holiday exogenous predictor",
                requires_confirmation=llm_req_conf if llm_role == "calendar" else False,
                validation_status=llm_val_status if llm_role == "calendar" else "validated",
            )
            continue

        # 8c. Numeric Predictors
        if prof.is_numeric:
            numeric_cols.append(col_str)
            _record_role(
                col_str,
                "numeric_predictor",
                llm_family or ("price_cost" if clean in PRICE_KEYWORDS else "generic_numeric"),
                llm_conf if llm_role == "numeric_predictor" else 0.85,
                llm_reason or "Numeric exogenous forecasting predictor",
                requires_confirmation=llm_req_conf if llm_role == "numeric_predictor" else False,
                validation_status=llm_val_status if llm_role == "numeric_predictor" else "validated",
            )
            if clean in {"price", "unit_price", "base_price", "selling_price", "base_price_inr"}:
                canonical_mapping[col_str] = "price"
                reverse_mapping["price"] = col_str
            continue

        # 9. Categorical Predictors (with high-uniqueness governance exclusion)
        if prof.unique_ratio > 0.85 and n_rows > 30 and col_str not in geographic_cols:
            excluded_cols.append(col_str)
            reason = "High uniqueness text/identifier excluded to prevent overfitting."
            excluded_reasons[col_str] = reason
            _record_role(col_str, "identifier", "high_cardinality_text", 0.85, reason, column_role_override="excluded_high_cardinality")
        else:
            categorical_cols.append(col_str)
            _record_role(
                col_str,
                "categorical_predictor",
                llm_family or "generic_categorical",
                llm_conf if llm_role == "categorical_predictor" else 0.80,
                llm_reason or "Categorical exogenous predictor",
                requires_confirmation=llm_req_conf if llm_role == "categorical_predictor" else False,
                validation_status=llm_val_status if llm_role == "categorical_predictor" else "validated",
            )
            if clean in {"category", "product_category"} and "category" not in canonical_mapping.values():
                canonical_mapping[col_str] = "category"
                reverse_mapping["category"] = col_str

    # Preserve rejected LLM mapping audit entries separately without letting them enter active pipeline roles
    for rej_col, rej_info in llm_rejected_roles.items():
        if rej_col in semantic_mappings:
            semantic_mappings[rej_col]["llm_suggestion_rejected"] = rej_info

    # 5c. Infinite, Outlier, and Mixed-Type Data Quality Warnings & Summary
    inf_counts = {c: p.inf_count for c, p in profiles.items() if p.inf_count > 0}
    outlier_counts = {c: p.outlier_count for c, p in profiles.items() if p.outlier_count > 0}
    mixed_type_cols = [c for c, p in profiles.items() if p.is_mixed_type]
    unsupported_type_cols = [c for c, p in profiles.items() if p.is_unsupported_type]

    if inf_counts:
        for col_inf, cnt_inf in inf_counts.items():
            validation_warnings.append(
                f"Column '{col_inf}' contains {cnt_inf} infinite (+/-inf) value(s); they will be treated as missing during cleaning."
            )
        actionable_hints.append("Inspect infinite (+/-inf) sensor or ratio readings before forecasting.")

    if selected_target and selected_target in outlier_counts:
        out_cnt = outlier_counts[selected_target]
        validation_warnings.append(
            f"Target column '{selected_target}' contains {out_cnt} statistical outlier(s) (IQR 1.5x rule); genuine peaks are preserved unless configured otherwise."
        )

    if mixed_type_cols:
        validation_warnings.append(
            f"Mixed numeric/string values detected in column(s): {', '.join(mixed_type_cols[:6])}. Non-numeric tokens will be handled safely."
        )
        actionable_hints.append(f"Standardize mixed numeric/text entries in: {', '.join(mixed_type_cols[:4])}.")

    data_quality_summary = {
        "raw_rows": n_rows,
        "raw_columns": n_cols,
        "exact_duplicate_rows": exact_duplicate_rows,
        "duplicate_column_actions": list(comp_meta.get("duplicate_column_actions", [])),
        "normalized_column_collisions": normalized_collisions,
        "invalid_timestamp_count": temporal_info["invalid_timestamp_count"],
        "invalid_timestamp_ratio": temporal_info["invalid_timestamp_ratio"],
        "duplicate_timestamp_count": dup_ts,
        "unique_timestamps": unique_ts,
        "is_chronological": is_chronological,
        "temporal_frequency": temporal_freq,
        "temporal_regularity_ratio": temporal_info["regularity_ratio"],
        "temporal_gap_count": temporal_info["gap_count"],
        "is_irregular_frequency": temporal_info["is_irregular"],
        "infinite_value_counts": inf_counts,
        "outlier_counts": outlier_counts,
        "mixed_type_columns": mixed_type_cols,
        "unsupported_type_columns": unsupported_type_cols,
        "missing_cells_by_column": {c: p.missing_count for c, p in profiles.items() if p.missing_count > 0},
    }

    # Apply explicit mapping overrides if provided
    if explicit_mapping and isinstance(explicit_mapping, dict):
        for orig, canon in explicit_mapping.items():
            if orig in original_cols:
                canonical_mapping[orig] = canon
                reverse_mapping[canon] = orig

    # 6. Panel vs Single Series Detection
    is_panel = False
    panel_entities: list[str] = []
    if entity_cols and dup_ts > 0:
        for ent in entity_cols:
            if profiles[ent].unique_count > 1:
                panel_entities.append(ent)
        if panel_entities:
            is_panel = True

    # 7. Final Validity Decision
    is_valid = len(validation_issues) == 0 and selected_time is not None and (selected_target is not None or is_multiseries)

    if not is_valid:
        explanation = f"Dataset validation failed for {domain_clean.capitalize()} forecasting: " + " ".join(validation_issues)
    elif is_multiseries and (selected_target == aggregate_label or not selected_target):
        explanation = (
            f"Dataset adaptive schema: Wide-format geographic dataset detected with {len(detected_geographic_series)} {geographic_level} series. "
            f"National/parent aggregate forecasting ({parent_level.title()}) and individual {geographic_level} forecasting enabled."
        )
    elif is_ambiguous:
        explanation = f"Ambiguous target selection: Dataset has multiple plausible target variables ({', '.join(ambiguous_targets)}). Please confirm target selection."
    elif validation_warnings:
        explanation = f"Dataset is suitable with warnings for {domain_clean.capitalize()} forecasting: " + " ".join(validation_warnings)
    else:
        explanation = f"Dataset schema resolved successfully for {domain_clean.capitalize()} forecasting (Target: '{selected_target}' → '{canonical_target}', Time: '{selected_time}' → 'timestamp')."

    # Compile candidate summaries for API/UI presentation
    target_cand_summary = [
        {
            "name": name,
            "confidence": score,
            "reason": reason,
            "variance": profiles[name].numeric_variance,
            "sample_values": profiles[name].sample_values,
        }
        for name, score, reason in target_candidates
    ]

    time_cand_summary = [
        {
            "name": name,
            "confidence": score,
            "reason": reason,
            "sample_values": profiles[name].sample_values,
        }
        for name, score, reason in time_candidates
    ]

    return ResolvedSchema(
        domain=domain_clean,
        original_columns=original_cols,
        time_column=selected_time,
        target_column=selected_target,
        canonical_target=canonical_target,
        time_confidence=time_conf,
        target_confidence=target_conf,
        is_valid=is_valid,
        is_ambiguous_target=is_ambiguous,
        ambiguous_targets=ambiguous_targets,
        target_candidates=target_cand_summary,
        time_candidates=time_cand_summary,
        column_roles=column_roles,
        canonical_mapping=canonical_mapping,
        reverse_mapping=reverse_mapping,
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        geographic_columns=geographic_cols,
        entity_columns=entity_cols,
        excluded_columns=excluded_cols,
        excluded_reasons=excluded_reasons,
        temporal_frequency=temporal_freq,
        unique_timestamps=unique_ts,
        duplicate_timestamps=dup_ts,
        is_panel=is_panel,
        panel_entities=panel_entities,
        validation_issues=validation_issues,
        validation_warnings=validation_warnings,
        explanation=explanation,
        column_profiles={c: asdict(p) for c, p in profiles.items()},
        is_multiseries=is_multiseries,
        dataset_format=dataset_format,
        detected_geographic_series=detected_geographic_series,
        geographic_level=geographic_level,
        parent_level=parent_level,
        detected_parent_totals=detected_parent_totals,
        excluded_series_info=excluded_series_info,
        aggregation_coverage=aggregation_coverage,
        unit=unit,
        unit_source=unit_source,
        unit_label=unit_label,
        allow_aggregate=allow_aggregate,
        aggregation_disabled_reason=aggregation_disabled_reason,
        synthetic_time_parts=synth_parts,
        semantic_mappings=semantic_mappings,
        confirmation_required_columns=confirmation_required_columns,
        data_quality_summary=data_quality_summary,
        actionable_hints=list(dict.fromkeys(actionable_hints)),
    )
