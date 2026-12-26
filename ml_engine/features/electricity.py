"""Frequency-aware electricity demand forecasting features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import add_history_features, canonicalize_time_target, irregular_hourly_gaps

_ELECTRICITY_FREQ_CONFIG: dict[str, tuple[tuple[int, ...], tuple[int, ...], pd.Timedelta]] = {
    "15min": ((1, 4, 96, 672), (4, 96), pd.Timedelta(minutes=15)),
    "30min": ((1, 2, 48, 336), (2, 48), pd.Timedelta(minutes=30)),
    "h": ((1, 24, 48, 168), (24, 168), pd.Timedelta(hours=1)),
    "D": ((1, 7, 14, 28), (7, 14, 28), pd.Timedelta(days=1)),
    "W": ((1, 4, 12, 52), (4, 12), pd.Timedelta(days=7)),
    "MS": ((1, 3, 6, 12), (3, 6, 12), pd.Timedelta(days=30)),
}


def infer_electricity_frequency(timestamps: pd.Series) -> str:
    """Infer canonical Pandas frequency string ('15min', '30min', 'h', 'D', 'W', 'MS') from timestamps."""
    valid = pd.to_datetime(timestamps, errors="coerce", utc=True).dropna().drop_duplicates().sort_values()
    if len(valid) < 3:
        return "h"
    diffs = valid.diff().dropna()
    if diffs.empty:
        return "h"
    mode_td = diffs.mode()
    td = mode_td.iloc[0] if not mode_td.empty else diffs.median()
    secs = float(td.total_seconds())
    if 800 <= secs <= 1000:
        return "15min"
    if 1700 <= secs <= 1900:
        return "30min"
    if 3500 <= secs <= 3700:
        return "h"
    if 86000 <= secs <= 87000:
        return "D"
    if 600000 <= secs <= 610000:
        return "W"
    if 2400000 <= secs <= 2700000:
        return "MS"
    return "h" if secs < 43200 else "D"


def _irregular_gaps_for_step(timestamps: pd.Series, expected_step: pd.Timedelta) -> list[dict[str, str]]:
    """Detect gaps strictly wider than 1.5x the expected observation cadence."""
    diffs = timestamps.diff()
    positions = np.flatnonzero((diffs > (expected_step * 1.5)).fillna(False).to_numpy())
    gaps: list[dict[str, str]] = []
    for pos in positions:
        if pos > 0:
            gaps.append({
                "start": timestamps.iloc[pos - 1].isoformat(),
                "end": timestamps.iloc[pos].isoformat(),
            })
    return gaps


def build_electricity_features(
    frame: pd.DataFrame,
    *,
    frequency: str | None = None,
) -> tuple[pd.DataFrame, list[str], dict]:
    """Build shifted frequency-aware target-history features without filling source gaps."""
    result = canonicalize_time_target(frame, "demand_mw")
    before = len(result)
    result = result.drop_duplicates(subset=["timestamp"], keep="first").sort_values("timestamp", kind="stable").reset_index(drop=True)

    freq_code = frequency if frequency in _ELECTRICITY_FREQ_CONFIG else infer_electricity_frequency(result["timestamp"])
    base_lags, base_windows, expected_step = _ELECTRICITY_FREQ_CONFIG[freq_code]

    n_obs = len(result)
    # Require strictly < n_obs so every lag and rolling window produces at least one non-NaN value.
    effective_lags = tuple(l for l in base_lags if l < n_obs) or ((1,) if n_obs >= 2 else ())
    effective_windows = tuple(w for w in base_windows if w < n_obs)
    if not effective_windows and n_obs >= 6:
        effective_windows = (max(2, min(7, n_obs // 4)),)

    gaps = (
        irregular_hourly_gaps(result["timestamp"])
        if freq_code == "h"
        else _irregular_gaps_for_step(result["timestamp"], expected_step)
    )
    result, names = add_history_features(
        result,
        target="demand_mw",
        lags=effective_lags,
        rolling_windows=effective_windows,
    )
    report = {
        "duplicate_timestamps_removed": before - len(result),
        "irregular_gaps": gaps,
        "rows_missing_history": int(result[names].isna().any(axis=1).sum()) if names else 0,
        "detected_frequency": freq_code,
        "lags": list(effective_lags),
        "rolling_windows": list(effective_windows),
    }
    return result, names, report
