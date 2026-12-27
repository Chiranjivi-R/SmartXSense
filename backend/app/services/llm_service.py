"""LLM Explanation Service for SmartXSense.

Routing Hierarchy:
1. Groq (Primary) - openai/gpt-oss-120b
2. Ollama (Secondary Fallback) - qwen3:8b
3. Local Deterministic Generator (Tertiary Fallback)

Guarantees:
- Server-side API keys only; never exposed to client.
- Forecasting pipeline never fails if LLM is unavailable.
- Explains calculated metrics strictly without metric invention.
- Strictly adheres to R² variance interpretation, MAPE scale context,
  transactional duplicate timestamp aggregation, feature governance (no PII),
  non-causal SHAP language, and dataset identity context.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any
import requests

logger = logging.getLogger(__name__)

# Excluded keywords for PII and identifier feature governance
FORBIDDEN_DRIVER_KEYWORDS = {
    "customer_id", "customer_name", "first_name", "last_name", "email", "phone",
    "mobile", "address", "postal_code", "zipcode", "zip_code", "pincode",
    "order_id", "invoice_no", "invoice_id", "product_id", "product_name",
    "sku_id", "user_id", "index", "unnamed_0", "date_of_birth", "dob"
}


def _get_config_var(key: str, default: str | None = None) -> str | None:
    """Retrieve config variable from Flask current_app or os.getenv."""
    try:
        from flask import current_app, has_app_context
        if has_app_context():
            val = current_app.config.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    val = os.getenv(key, default)
    return str(val).strip() if val is not None and str(val).strip() else default


def _build_system_prompt() -> str:
    return """You are SmartXSense AI, a professor and domain expert explaining time-series forecasting results in a viva exam setting.

Your explanation MUST follow this exact 5-section markdown structure:

### 🧠 AI Forecast Summary
A 2–3 sentence overall interpretation of the forecast trend and model quality.

### ⚠️ Situation
Describe what the calculated forecast indicates (e.g. demand increasing, demand decreasing, demand stable, demand highly variable, or peak periods) based strictly on actual prediction metrics.

### 🔎 Why / Possible Causes
Explain the key influencing factors driving the predictions using the provided SHAP features (e.g., recent weekly lag patterns, short-term rolling averages). Do NOT invent features or external causes not supported by the dataset.

### 💡 Recommended Actions / Remedies
Provide actionable domain guidance:
- For RETAIL: If demand is increasing, recommend inventory replenishment; if decreasing, advise avoiding excess stock accumulation.
- For ELECTRICITY: If peak demand is projected, recommend generation capacity preparation and reserve monitoring.
- For POOR/NEGATIVE R²: Recommend model review and retraining.

### 🛡️ Precautions
Advise monitoring actual incoming values against predictions and triggering model review if large deviations occur.

STRICT COMPLIANCE RULES:
1. NEVER use mechanical software jargon ("user selected model", "the API", "the service", "the application", "fallback", "lacks quantitative...").
2. R² INTERPRETATION:
   - Never call R² "accuracy".
   - If R² is positive (e.g., 0.84), state: "The model explains approximately 84% of the variation in the unseen test data."
   - If R² is negative, state: "The negative R² indicates that the model did not explain the variation in the unseen test data well enough. Therefore, the current forecast quality needs improvement."
3. DATA QUALITY COMPLIANCE:
   - ONLY mention duplicate timestamp aggregation if duplicate_timestamps_handled is TRUE.
   - ONLY mention duplicate row removal if duplicate_rows_removed > 0.
   - ONLY mention missing value handling if missing_values_handled > 0.
4. Keep the explanation under 300 words."""


def _build_user_prompt(context: dict[str, Any]) -> str:
    dataset_name = context.get("dataset_name") or context.get("dataset_id") or "Dataset"
    dataset_id = context.get("dataset_id", "unknown_dataset")
    domain = context.get("domain", "retail").lower()
    target = context.get("target", "target")
    selected_model = context.get("selected_model", "Random Forest")
    selection_reason = context.get("model_selection_reason") or "best validation performance"
    forecast_trend = context.get("forecast_trend", "stable")

    metrics = context.get("metrics", {})
    rmse = metrics.get("rmse")
    mae = metrics.get("mae")
    mape_raw = metrics.get("mape")
    r2 = metrics.get("r2")
    mape_formatted = None
    if isinstance(mape_raw, (int, float)):
        mape_val = mape_raw * 100 if mape_raw <= 1.0 else mape_raw
        mape_formatted = f"{mape_val:.2f}%"

    baseline = context.get("baseline_metrics", {})
    baseline_rmse = baseline.get("naive_rmse")
    improvement_pct = baseline.get("model_improvement_pct")

    data_quality = context.get("data_quality", {})
    shap_features = context.get("shap_features", [])

    return f"""Context for Dataset '{dataset_name}' (ID: {dataset_id}):

Domain: {domain.upper()} | Target Variable: {target}
Selected Model: {selected_model} (Reason: {selection_reason})
Calculated Forecast Trend: {forecast_trend}

Held-Out Test Set Metrics:
- RMSE: {rmse}
- MAE: {mae}
- MAPE: {mape_formatted or mape_raw}
- R²: {r2}

Baseline Benchmark:
- Naive Baseline RMSE: {baseline_rmse}
- Model Improvement: {improvement_pct}%

Actual Data Quality Metadata:
- Duplicate Rows Removed: {data_quality.get('duplicate_rows_removed', 0)}
- Duplicate Timestamps Aggregated: {data_quality.get('duplicate_timestamps_handled', False)}
- Missing Values Handled: {data_quality.get('missing_values_handled', 0)}

Top Verified SHAP Drivers: {shap_features[:5]}

Generate the structured 5-section viva explanation following all compliance guidelines."""


def _get_config_int(key: str, default: int, *, minimum: int = 1) -> int:
    """Retrieve a positive integer configuration setting from Flask config or env."""
    raw = _get_config_var(key)
    if raw is None:
        return default
    try:
        return max(minimum, int(raw))
    except (TypeError, ValueError):
        return default


def _parse_llm_json_object(raw_response: str | None) -> dict[str, Any] | None:
    """Parse an LLM response into a JSON object, tolerating markdown fences and trailing commas."""
    if not raw_response or not isinstance(raw_response, str):
        return None
    cleaned = re.sub(r"```(?:json)?", "", raw_response, flags=re.IGNORECASE).replace("```", "").strip()
    if not cleaned:
        return None

    # Extract balanced JSON object substring if surrounding prose exists.
    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    end = -1
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break

    candidate = cleaned[start:end] if end != -1 else cleaned[start:]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        parsed = json.loads(candidate, strict=False)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def check_ollama_model_available(base_url: str, model_name: str, *, timeout: int | None = None) -> bool:
    """Verify if the configured Ollama model is installed and accessible locally."""
    health_timeout = timeout if timeout is not None else _get_config_int("OLLAMA_HEALTH_TIMEOUT_SECONDS", 3)
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        resp = requests.get(url, timeout=health_timeout)
        if resp.status_code == 200:
            data = resp.json()
            models = data.get("models", [])
            installed_names = [m.get("name", "").lower() for m in models]
            target_clean = model_name.lower().strip()

            # Check exact match or tag match e.g. "qwen3:8b" in "qwen3:8b:latest"
            if any(target_clean == name or name.startswith(f"{target_clean}:") for name in installed_names):
                return True
        logger.warning(f"Ollama fallback model {model_name} is not available.")
        return False
    except Exception as err:
        logger.warning(f"Ollama fallback model {model_name} is not available. Connection error: {err}")
        return False


_GROQ_COOLDOWN_UNTIL = 0.0


def call_groq_api(
    api_key: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: int | None = None,
    max_tokens: int | None = None,
    json_mode: bool = False,
) -> str | None:
    """Call Groq Cloud Chat Completions API securely using configured GROQ_MODEL."""
    global _GROQ_COOLDOWN_UNTIL
    import time
    if time.monotonic() < _GROQ_COOLDOWN_UNTIL:
        logger.info("Groq provider skipped during active rate-limit cooldown.")
        return None
    req_timeout = timeout if timeout is not None else _get_config_int("GROQ_TIMEOUT_SECONDS", 12)
    req_tokens = max_tokens if max_tokens is not None else _get_config_int("LLM_EXPLANATION_MAX_TOKENS", 600, minimum=64)
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.2,
        "max_tokens": req_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
        if resp.status_code == 400 and json_mode and "response_format" in (resp.text or "").lower():
            logger.info("Groq model '%s' rejected response_format=json_object; retrying plain completion.", model_name)
            payload_no_rf = {k: v for k, v in payload.items() if k != "response_format"}
            resp = requests.post(url, headers=headers, json=payload_no_rf, timeout=req_timeout)
        if resp.status_code == 200:
            data = resp.json()
            choices = data.get("choices", [])
            if choices and "message" in choices[0] and "content" in choices[0]["message"]:
                text = choices[0]["message"]["content"].strip()
                if text:
                    logger.info("LLM provider succeeded: provider=groq model=%s json_mode=%s", model_name, json_mode)
                    return text
        elif resp.status_code == 429:
            cooldown_seconds = 120.0
            try:
                raw_retry_after = (getattr(resp, "headers", None) or {}).get("Retry-After")
                if raw_retry_after is None:
                    raw_retry_after = (getattr(resp, "headers", None) or {}).get("retry-after")
                if isinstance(raw_retry_after, (str, int, float)):
                    parsed_retry = float(str(raw_retry_after).strip())
                    if parsed_retry > 0:
                        cooldown_seconds = min(1800.0, max(120.0, parsed_retry))
            except (TypeError, ValueError):
                cooldown_seconds = 120.0
            _GROQ_COOLDOWN_UNTIL = time.monotonic() + cooldown_seconds
            logger.warning(
                "Groq API rate-limited (HTTP 429) for model '%s'; cooldown=%.0fs; falling back cleanly.",
                model_name,
                cooldown_seconds,
            )
        else:
            logger.warning(f"Groq API returned HTTP {resp.status_code} for model '{model_name}': {resp.text[:200]}")
    except Exception as err:
        logger.warning(f"Groq API request failed for model '{model_name}': {err}")
    return None


def call_ollama_api(
    base_url: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: int | None = None,
    num_predict: int | None = None,
    json_mode: bool = False,
    disable_think: bool = False,
) -> str | None:
    """Call local Ollama Chat API with configurable timeout and optional structured JSON output."""
    req_timeout = timeout if timeout is not None else _get_config_int("OLLAMA_TIMEOUT_SECONDS", 40)
    req_tokens = num_predict if num_predict is not None else _get_config_int("LLM_EXPLANATION_MAX_TOKENS", 600, minimum=64)
    url = f"{base_url.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0.2 if json_mode else 0.3,
            "num_predict": req_tokens,
        }
    }
    if json_mode:
        payload["format"] = "json"
    if (json_mode or disable_think) and "qwen3" in str(model_name or "").lower():
        # Prevent Qwen3 reasoning tokens from exhausting timeouts / returning empty content.
        payload["think"] = False
    try:
        resp = requests.post(url, json=payload, timeout=req_timeout)
        if resp.status_code == 400 and "think" in payload:
            payload_no_think = {k: v for k, v in payload.items() if k != "think"}
            resp = requests.post(url, json=payload_no_think, timeout=req_timeout)
        if resp.status_code == 200:
            data = resp.json()
            msg = data.get("message", {})
            content = msg.get("content", "").strip()
            if not content and not json_mode:
                content = msg.get("thinking", "").strip()
            if content:
                logger.info("LLM provider succeeded: provider=ollama model=%s json_mode=%s", model_name, json_mode)
                return content
        else:
            logger.warning(f"Ollama API returned HTTP {resp.status_code} for model '{model_name}'")
    except Exception as err:
        logger.warning(f"Ollama API request failed for model '{model_name}': {err}")
    return None


def generate_deterministic_explanation(context: dict[str, Any]) -> str:
    """Generate high-integrity, professor-friendly deterministic 5-section viva explanation."""
    domain = (context.get("domain") or "retail").lower()
    target = context.get("target") or "target"
    model = context.get("selected_model") or "Random Forest"
    reason = context.get("model_selection_reason") or "best validation performance"
    trend = context.get("forecast_trend") or "stable"

    metrics = context.get("metrics", {})
    rmse = metrics.get("rmse")
    mae = metrics.get("mae")
    mape = metrics.get("mape")
    r2 = metrics.get("r2")

    baseline = context.get("baseline_metrics", {})
    imp_pct = baseline.get("model_improvement_pct")

    # Section 1: Summary
    if r2 is not None and isinstance(r2, (int, float)) and r2 < 0:
        summary = f"Demand for {target} shows notable variability across the forecast horizon. While {model} was selected based on validation performance, test evaluation indicates that current forecast quality needs improvement."
    else:
        summary = f"Demand for {target} is projected to follow a {trend.replace('_', ' ')} trajectory over the forecast period. The {model} model captures primary historical demand patterns while maintaining stable error bounds."

    # Section 2: Situation
    situation_lines = []
    if trend == "increasing":
        situation_lines.append(f"The forecast indicates an upward trend in {target} demand over upcoming intervals.")
    elif trend == "decreasing":
        situation_lines.append(f"The forecast indicates a downward trend in {target} demand over upcoming intervals.")
    elif trend == "highly_variable":
        situation_lines.append(f"The forecast indicates high fluctuation in {target} demand with periodic peaks.")
    else:
        situation_lines.append(f"The forecast indicates stable {target} demand with moderate periodic fluctuations.")

    if rmse is not None and isinstance(rmse, (int, float)) and mae is not None and isinstance(mae, (int, float)):
        mape_part = ""
        if isinstance(mape, (int, float)):
            mape_pct = mape * 100 if mape <= 1.0 else mape
            mape_part = f" and a MAPE of {mape_pct:.2f}%"
        situation_lines.append(f"On the held-out test evaluation data, the model achieved an RMSE of {rmse:,.2f}, an MAE of {mae:,.2f}{mape_part}.")

    if r2 is not None and isinstance(r2, (int, float)):
        if r2 > 0:
            situation_lines.append(f"The model explains approximately {r2 * 100:.1f}% of the variation in the unseen test data.")
            if imp_pct is not None and isinstance(imp_pct, (int, float)) and imp_pct > 0:
                situation_lines.append(f"This reflects a {imp_pct:.1f}% improvement over the naive baseline prediction.")
        else:
            situation_lines.append(f"The negative R² ({r2:.2f}) indicates that the model did not explain the variation in the unseen test data well enough. Therefore, the current forecast quality needs improvement.")

    # Section 3: Why / Possible Causes
    shap_features = context.get("shap_features", [])
    drivers = []
    for sf in shap_features:
        f_name = sf.get("feature") if isinstance(sf, dict) else str(sf)
        if f_name and not any(k in str(f_name).lower() for k in FORBIDDEN_DRIVER_KEYWORDS):
            drivers.append(str(f_name))

    why_lines = []
    if drivers:
        why_lines.append(f"The forecast is primarily influenced by recent demand signals, including {', '.join(drivers[:3])}.")
        why_lines.append("These features capture short-term momentum and historical seasonal lag dependencies.")
    else:
        why_lines.append("The forecast relies on historical target lag values and rolling moving averages, which provide steady predictive baseline signals.")

    # Section 4: Recommended Actions
    remedies_lines = []
    if r2 is not None and isinstance(r2, (int, float)) and r2 < 0:
        remedies_lines.append("Given the negative R² evaluation, we recommend reviewing feature engineering specifications and retraining with additional historical depth before committing major operational resources.")
    elif domain == "electricity":
        if trend in ("increasing", "highly_variable"):
            remedies_lines.append("During predicted peak-demand periods, prepare additional generation capacity, maintain sufficient reserve capacity, and monitor grid load closely.")
        else:
            remedies_lines.append("Maintain standard generation schedules and monitor reserve capacity during expected load transitions.")
    else: # Retail
        if trend == "increasing":
            remedies_lines.append("Increase inventory for high-demand products and plan stock replenishment in advance to prevent stockouts.")
        elif trend == "decreasing":
            remedies_lines.append("Adjust procurement down to avoid excessive inventory accumulation and holding cost overheads.")
        else:
            remedies_lines.append("Maintain baseline safety stock levels and monitor weekly order replenishment signals.")

    # Section 5: Precautions
    precaution_lines = [
        "Forecasts should be continuously monitored against newly observed actual values.",
        "Large deviations or unexpected external market changes should trigger immediate model review and retraining."
    ]

    # Conditional Data Quality note
    dq = context.get("data_quality", {})
    dq_notes = []
    if dq.get("duplicate_timestamps_handled"):
        dq_notes.append("Multiple transaction records with identical timestamps were automatically aggregated into regular forecasting frequencies.")
    if dq.get("duplicate_rows_removed", 0) > 0:
        dq_notes.append(f"Cleaned {dq['duplicate_rows_removed']} duplicate rows during preparation.")
    if dq_notes:
        precaution_lines.append(" ".join(dq_notes))

    return f"""### 🧠 AI Forecast Summary
{summary}

### ⚠️ Situation
{" ".join(situation_lines)}

### 🔎 Why / Possible Causes
{" ".join(why_lines)}

### 💡 Recommended Actions / Remedies
{" ".join(remedies_lines)}

### 🛡️ Precautions
{" ".join(precaution_lines)}"""


def build_structured_summary(context: dict[str, Any]) -> dict[str, Any]:
    """Construct structured UI card components from context and metrics."""
    metrics = context.get("metrics", {})
    baseline = context.get("baseline_metrics", {})
    dq = context.get("data_quality", {})
    shap_features = context.get("shap_features", [])

    drivers = []
    for sf in shap_features:
        f_name = sf.get("feature") if isinstance(sf, dict) else str(sf)
        if f_name and not any(k in str(f_name).lower() for k in FORBIDDEN_DRIVER_KEYWORDS):
            drivers.append(str(f_name))

    r2_val = metrics.get("r2")
    r2_desc = "N/A"
    if isinstance(r2_val, (int, float)):
        if r2_val > 0:
            r2_desc = f"Explains {r2_val * 100:.1f}% of variance (R² = {r2_val:.4f})"
        elif abs(r2_val) < 0.05:
            r2_desc = f"Baseline level (R² = {r2_val:.4f})"
        else:
            r2_desc = f"Negative generalization (R² = {r2_val:.4f})"

    # Build conditional data quality list — NO FALSE STATEMENTS
    dq_warnings = []
    if dq.get("duplicate_timestamps_handled") and dq.get("duplicate_timestamps_count", 0) > 0:
        dq_warnings.append(f"Transaction-level duplicate timestamps ({dq['duplicate_timestamps_count']}) aggregated to forecast frequency")
    elif dq.get("duplicate_timestamps_handled"):
        dq_warnings.append("Transaction timestamps aggregated to regular forecast frequency")

    if dq.get("duplicate_rows_removed", 0) > 0:
        dq_warnings.append(f"{dq['duplicate_rows_removed']} exact duplicate rows cleaned")

    if dq.get("missing_values_handled", 0) > 0:
        dq_warnings.append(f"{dq['missing_values_handled']} missing values imputed")

    dq_warnings.append(f"Excluded identifiers/PII: {', '.join(dq.get('excluded_features', []))}")

    return {
        "selected_model": context.get("selected_model", "Random Forest"),
        "selection_reason": context.get("model_selection_reason", "Best validation performance"),
        "performance_summary": {
            "rmse": metrics.get("rmse"),
            "mae": metrics.get("mae"),
            "mape": metrics.get("mape"),
            "r2": r2_val,
            "r2_description": r2_desc,
            "baseline_improvement_pct": baseline.get("model_improvement_pct"),
            "naive_rmse": baseline.get("naive_rmse")
        },
        "important_drivers": drivers[:5],
        "data_quality_warnings": dq_warnings,
        "forecast_reliability": [
            "Held-out temporal test set validation",
            "Model predictions bound by historical feature distributions",
            "High MAPE sensitivity warning enabled" if context.get("target_scale_warning") else "Normal scale error tracking"
        ]
    }


def _strip_narrative_markdown(text: str) -> str:
    """Ensure AI Narrative output is clean plain text without Markdown, asterisks, or emojis."""
    import re
    if not text:
        return ""
    cleaned = str(text)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("*", "").replace("`", "")
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)
    # Remove emoji/pictograph ranges while preserving normal punctuation and letters
    cleaned = re.sub(
        r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\n{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _describe_feature_plain(name: str) -> str:
    """Translate recognizable technical feature names into concise plain English."""
    import re
    raw = str(name or "").strip()
    # Strip LIME inequality bounds if present
    base = re.sub(r"^-?\d+(?:\.\d+)?\s*(?:<=|>=|<|>|=)\s*", "", raw)
    base = re.sub(r"\s*(?:<=|>=|<|>|!=|=)\s*-?\d+(?:\.\d+)?\s*$", "", base).strip()
    lower = base.lower()

    lag_match = re.match(r"^lag[_\s]?(\d+)$", lower)
    if lag_match:
        n = lag_match.group(1)
        return f"the recorded value from {n} steps earlier"
    roll_mean = re.match(r"^rolling[_\s]?mean[_\s]?(\d+)$", lower)
    if roll_mean:
        n = roll_mean.group(1)
        return f"the moving average over the previous {n} steps"
    roll_std = re.match(r"^rolling[_\s]?std[_\s]?(\d+)$", lower)
    if roll_std:
        n = roll_std.group(1)
        return f"the recent variability over the previous {n} steps"
    if lower in ("hour", "hour_of_day"):
        return "the hour of the day"
    if lower in ("day_of_week", "dayofweek", "weekday"):
        return "the day of the week"
    if lower in ("is_weekend", "weekend"):
        return "whether the observation falls on a weekend"
    if lower in ("month",):
        return "the month of the year"
    if lower in ("quarter",):
        return "the quarter of the year"
    if lower in ("day", "day_of_month"):
        return "the day of the month"
    if lower in ("year",):
        return "the calendar year"
    if "holiday" in lower:
        return "holiday calendar timing"
    if any(k in lower for k in ("temp", "temperature")):
        return "temperature conditions"
    if "humidity" in lower:
        return "humidity levels"
    if "wind" in lower:
        return "wind speed conditions"
    if "solar" in lower or "irradiance" in lower:
        return "solar generation or irradiance levels"
    if lower == "baseline_trend":
        return "the long-term baseline trend"
    if lower == "residual_ar_correction":
        return "the short-term residual adjustment"
    return ""


def _build_xai_narrative_prompts(context: dict[str, Any]) -> tuple[str, str]:
    domain = str(context.get("domain") or "retail").lower()
    model_name = str(context.get("selected_model") or "model").replace("_", " ").strip()
    target = str(context.get("target") or "target")
    method = str(context.get("method") or "shap").upper()
    explanation_type = str(context.get("explanation_type") or "global").lower()
    view_mode = str(context.get("view_mode") or "individual").lower()
    is_groups = view_mode == "groups"
    is_local = explanation_type == "local"
    forecast_trend = context.get("forecast_trend")
    metrics = context.get("metrics") if isinstance(context.get("metrics"), dict) else {}
    timestamp = context.get("timestamp")
    actual_value = context.get("actual_value")
    prediction = context.get("prediction")
    base_value = context.get("base_value")
    intercept = context.get("intercept")
    features = context.get("shap_features") or []

    unit_label = "feature groups" if is_groups else "individual features"
    if is_local:
        mode_instruction = (
            f"This is a LOCAL {method} explanation for a single sample displayed as {unit_label}. "
            + (
                "Each entry is an aggregated group whose signed value is the sum of its member features' signed contributions. "
                "State clearly which feature groups push the prediction higher and which push it lower for this sample. "
                if is_groups
                else "Strictly follow each feature's actual signed contribution: positive values push the prediction higher, "
                     "negative values push the prediction lower, and near-zero values are neutral. "
            )
            + "Never infer direction from a feature's name or raw value."
        )
    else:
        mode_instruction = (
            f"This is a GLOBAL SHAP explanation displayed as {unit_label}, measuring overall influence magnitude across evaluated samples. "
            + (
                "Explain the strongest feature groups, their aggregated importance, and the relative role of each group (mentioning member features when provided). "
                if is_groups
                else "Explain the strongest individual features, their relative importance, and how the model relies on them overall. "
            )
            + "NEVER describe global importance as positive or negative, and NEVER claim any feature or group pushes predictions higher or lower."
        )

    sys_prompt = (
        "You are an explainable AI assistant writing for students and everyday users. "
        "Write a connected, natural plain-text explanation of 6 to 8 sentences in simple, clear English. "
        "Strict formatting rules: plain text only. Do NOT use Markdown headings, # symbols, bold markers, "
        "asterisks, bullet points, numbered lists, or emojis. Do NOT include recommendations, remedies, or precautions. "
        "Avoid repeating the same phrase or explanation across sentences, and avoid generic statements that fit any dataset. "
        "Follow this flow: "
        "1) Briefly introduce the selected forecasting model and its forecast behavior only if forecast context is given. "
        f"2) Explain the single most influential {'feature group' if is_groups else 'individual feature'} using its actual name and plain-language meaning when clear. "
        f"3) Describe the other key {unit_label} and how they relate to the data. "
        f"4) Explain how these {unit_label} work together in the model's predictions. "
        "5) End with a brief overall interpretation. "
        "Strict grounding rules: never invent forecast values, metrics, percentages, or causes. "
        + mode_instruction
    )

    lines = [
        f"Domain: {domain} | Target: {target}",
        f"Model: {model_name} | Attribution Method: {method} | Scope: {explanation_type} | Display Mode: {view_mode}",
    ]
    if forecast_trend:
        lines.append(f"Forecast behavior context: {forecast_trend}")
    if metrics:
        clean_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        if clean_metrics:
            lines.append(f"Provided forecast metrics: {clean_metrics}")
    if is_local:
        if timestamp is not None:
            lines.append(f"Selected sample timestamp: {timestamp}")
        if prediction is not None:
            lines.append(f"Model prediction for this sample: {prediction}")
        if actual_value is not None:
            lines.append(f"Actual target value for this sample: {actual_value}")
        if base_value is not None:
            lines.append(f"SHAP base value: {base_value}")
        if intercept is not None:
            lines.append(f"LIME intercept: {intercept}")

    lines.append(f"Verified displayed {unit_label} (use ONLY these values):")
    for idx, item in enumerate(features[:6], start=1):
        fname = str(item.get("feature") or "")
        members = item.get("member_features") or []
        member_part = f" [members: {', '.join(str(m) for m in members[:4])}]" if is_groups and members else ""
        desc = "" if is_groups else _describe_feature_plain(fname)
        meaning_part = f" (meaning: {desc})" if desc else ""
        share = item.get("share_pct")
        share_part = f", relative share {float(share):.1f}%" if isinstance(share, (int, float)) else ""
        if is_local:
            val = float(item.get("contribution", item.get("importance", 0.0)))
            direction = "pushes higher" if val > 1e-12 else ("pushes lower" if val < -1e-12 else "neutral")
            lines.append(f"{idx}. {fname}{member_part}{meaning_part}: signed contribution {val:+.4f} ({direction}){share_part}")
        else:
            mag = abs(float(item.get("importance", 0.0)))
            lines.append(f"{idx}. {fname}{member_part}{meaning_part}: mean |SHAP| {mag:.4f}{share_part}")

    lines.append("Write exactly 6 to 8 connected plain-text sentences.")
    return sys_prompt, "\n".join(lines)


def generate_deterministic_xai_narrative(context: dict[str, Any]) -> str:
    """Grounded 6-7 sentence plain-text fallback narrative for all 6 method/view combinations."""
    model_name = str(context.get("selected_model") or "model").replace("_", " ").strip()
    target = str(context.get("target") or "target")
    domain = str(context.get("domain") or "forecasting").strip()
    method = str(context.get("method") or "shap").upper()
    is_local = str(context.get("explanation_type") or "global").lower() == "local"
    is_groups = str(context.get("view_mode") or "individual").lower() == "groups"
    forecast_trend = context.get("forecast_trend")
    features = list(context.get("shap_features") or [])

    if not features:
        return f"No feature attribution values were provided for {model_name}."

    def _label_phrase(item: dict[str, Any]) -> str:
        name = str(item.get("feature") or "")
        if is_groups:
            members = [str(m) for m in (item.get("member_features") or [])[:3]]
            return f"the {name} group (including {', '.join(members)})" if members else f"the {name} group"
        desc = _describe_feature_plain(name)
        return f"{name} ({desc})" if desc else name

    sentences: list[str] = []

    if is_local and is_groups:
        ts = context.get("timestamp")
        pred = context.get("prediction")
        if ts and pred is not None:
            sentences.append(f"This local {method} feature-group summary explains why the {model_name} model predicted {float(pred):.2f} for {target} at {ts}.")
        elif ts:
            sentences.append(f"This local {method} feature-group summary breaks down the {model_name} prediction for {target} at {ts}.")
        else:
            sentences.append(f"This local {method} feature-group summary shows how grouped inputs combined to form a single {domain} prediction for {target} using {model_name}.")

        top = features[0]
        top_val = float(top.get("contribution", top.get("importance", 0.0)))
        top_dir = "higher" if top_val > 1e-12 else ("lower" if top_val < -1e-12 else "neutral")
        sentences.append(
            f"The strongest group effect comes from {_label_phrase(top)}, with an aggregated signed contribution of {top_val:+.4f} that pushes the prediction {top_dir}."
            if abs(top_val) >= 1e-12
            else f"The top-listed group is {_label_phrase(top)}, which sums to a near-zero net contribution of {top_val:+.4f}."
        )
        pos_groups = [f for f in features[1:] if float(f.get("contribution", f.get("importance", 0.0))) > 1e-12]
        neg_groups = [f for f in features[1:] if float(f.get("contribution", f.get("importance", 0.0))) < -1e-12]
        if pos_groups:
            names = ", ".join(f"{f['feature']} ({float(f.get('contribution', f.get('importance', 0.0))):+.4f})" for f in pos_groups[:2])
            sentences.append(f"Upward pressure also appears from {names}, adding to the sample estimate when member effects are summed.")
        if neg_groups:
            names = ", ".join(f"{f['feature']} ({float(f.get('contribution', f.get('importance', 0.0))):+.4f})" for f in neg_groups[:2])
            sentences.append(f"In contrast, {names} pulls the prediction downward relative to the baseline.")
        sentences.append(
            f"Because each group aggregates actual signed {method} values, opposing individual signals within a category partially offset one another before showing the net effect."
        )
        sentences.append(
            f"Overall, the {model_name} estimate reflects how these distinct categories balance each other for this specific timestamp."
        )
    elif is_local:
        ts = context.get("timestamp")
        pred = context.get("prediction")
        if ts and pred is not None:
            sentences.append(f"This local {method} explanation examines why the {model_name} model predicted {float(pred):.2f} for {target} at {ts}.")
        elif ts:
            sentences.append(f"This local {method} explanation breaks down the {model_name} prediction for {target} at {ts}.")
        else:
            sentences.append(f"This local {method} explanation breaks down how the {model_name} model formed a single {domain} prediction for {target}.")

        top = features[0]
        top_val = float(top.get("contribution", top.get("importance", 0.0)))
        top_dir = "higher" if top_val > 1e-12 else ("lower" if top_val < -1e-12 else "very little")
        if abs(top_val) < 1e-12:
            sentences.append(f"The top listed input is {_label_phrase(top)}, which has a near-zero contribution of {top_val:+.4f} for this sample.")
        else:
            sentences.append(f"The largest single effect comes from {_label_phrase(top)}, which pushes the prediction {top_dir} with a signed contribution of {top_val:+.4f}.")

        pos_others = [f for f in features[1:5] if float(f.get("contribution", f.get("importance", 0.0))) > 1e-12]
        neg_others = [f for f in features[1:5] if float(f.get("contribution", f.get("importance", 0.0))) < -1e-12]
        if pos_others:
            names = ", ".join(f"{f['feature']} ({float(f.get('contribution', f.get('importance', 0.0))):+.4f})" for f in pos_others[:2])
            sentences.append(f"Additional upward pressure comes from {names}, adding to the estimate for this observation.")
        if neg_others:
            names = ", ".join(f"{f['feature']} ({float(f.get('contribution', f.get('importance', 0.0))):+.4f})" for f in neg_others[:2])
            sentences.append(f"On the other side, {names} pulls the prediction downward relative to the baseline.")
        if not pos_others and not neg_others and len(features) > 1:
            others = ", ".join(str(f["feature"]) for f in features[1:3])
            sentences.append(f"The remaining listed features, including {others}, show smaller local adjustments on this sample.")

        sentences.append(
            f"Together, these signed {method} adjustments balance upward and downward forces around the model baseline rather than relying on one input alone."
        )
        sentences.append(
            f"Overall, the {model_name} estimate reflects the specific combination of conditions captured at this validation timestamp, and the signs indicate actual directional impact strictly for this sample."
        )
    elif is_groups:
        if forecast_trend:
            sentences.append(f"The {model_name} model generates {domain} forecasts for {target}, with recent predicted behavior described as {forecast_trend}.")
        else:
            sentences.append(f"The {model_name} model analyzes {domain} patterns to forecast {target}, and this global SHAP group view summarizes which feature categories matter most overall.")
        top = features[0]
        top_mag = abs(float(top.get("importance", 0.0)))
        top_share = top.get("share_pct")
        share_clause = f", representing {float(top_share):.1f}% of the displayed group attribution" if isinstance(top_share, (int, float)) else ""
        sentences.append(f"The leading category is {_label_phrase(top)}, with an aggregated importance of {top_mag:.4f}{share_clause}.")
        if len(features) >= 2:
            second = features[1]
            s_share = f" ({float(second['share_pct']):.1f}%)" if isinstance(second.get("share_pct"), (int, float)) else ""
            if len(features) >= 3:
                third = features[2]
                t_share = f" ({float(third['share_pct']):.1f}%)" if isinstance(third.get("share_pct"), (int, float)) else ""
                sentences.append(f"Next in relative importance are {_label_phrase(second)}{s_share} and {_label_phrase(third)}{t_share}.")
            else:
                sentences.append(f"The next most important category is {_label_phrase(second)}{s_share}.")
        if len(features) > 3:
            rest = ", ".join(str(f["feature"]) for f in features[3:6])
            sentences.append(f"Smaller categories such as {rest} provide additional supporting context in the aggregated ranking.")
        sentences.append(
            "Because global SHAP sums absolute magnitudes across evaluated samples, these group scores measure relative reliance only rather than positive or negative direction."
        )
        sentences.append(
            f"Overall, the grouped view shows which broad signal families {model_name} depends on most consistently across the evaluated {domain} records."
        )
    else:
        if forecast_trend:
            sentences.append(f"The {model_name} model generates {domain} forecasts for {target}, with recent predicted behavior described as {forecast_trend}.")
        else:
            sentences.append(f"The {model_name} model analyzes {domain} patterns to forecast {target}, and global SHAP summarizes which inputs matter most overall across evaluated samples.")
        top = features[0]
        top_mag = abs(float(top.get("importance", 0.0)))
        top_share = top.get("share_pct")
        share_clause = f", accounting for {float(top_share):.1f}% of total displayed attribution" if isinstance(top_share, (int, float)) else ""
        sentences.append(f"The most influential feature is {_label_phrase(top)}, which carries a mean absolute SHAP value of {top_mag:.4f}{share_clause}.")
        if len(features) >= 3:
            second = features[1]
            third = features[2]
            s_share = f" ({float(second['share_pct']):.1f}%)" if isinstance(second.get("share_pct"), (int, float)) else ""
            t_share = f" ({float(third['share_pct']):.1f}%)" if isinstance(third.get("share_pct"), (int, float)) else ""
            sentences.append(f"Following that primary driver, {_label_phrase(second)}{s_share} and {_label_phrase(third)}{t_share} rank next in overall influence.")
        elif len(features) == 2:
            second = features[1]
            s_share = f" ({float(second['share_pct']):.1f}%)" if isinstance(second.get("share_pct"), (int, float)) else ""
            sentences.append(f"The next most influential input is {_label_phrase(second)}{s_share}.")

        if len(features) > 3:
            rest = ", ".join(str(f["feature"]) for f in features[3:6])
            sentences.append(f"Secondary signals such as {rest} contribute smaller but measurable shares of overall feature influence.")
        sentences.append(
            "Global SHAP reports magnitude only, so these scores measure how strongly the model depends on each input without indicating whether it moves values up or down."
        )
        sentences.append(
            f"Collectively, the top features shape how {model_name} separates regular patterns from short-term variation across the validation period."
        )
        sentences.append(
            f"Overall, the ranking shows which signals drive {model_name} forecasts most consistently across the evaluated {domain} records."
        )

    return _strip_narrative_markdown(" ".join(sentences))


def generate_xai_narrative(context: dict[str, Any]) -> dict[str, Any]:
    """Generate a concise 6-8 sentence plain-text XAI narrative using Groq -> Ollama -> deterministic fallback."""
    dataset_id = context.get("dataset_id", "default_dataset")
    dataset_hash = context.get("dataset_hash", "default_hash")

    groq_key = _get_config_var("GROQ_API_KEY")
    groq_model = _get_config_var("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_timeout = _get_config_int("GROQ_TIMEOUT_SECONDS", 12)
    ollama_url = _get_config_var("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = _get_config_var("OLLAMA_MODEL", "qwen3:8b")
    ollama_timeout = _get_config_int("OLLAMA_TIMEOUT_SECONDS", 40)
    max_tokens = _get_config_int("LLM_EXPLANATION_MAX_TOKENS", 450, minimum=128)

    sys_prompt, user_prompt = _build_xai_narrative_prompts(context)
    fallback_reasons: list[str] = []

    if groq_key and groq_key.strip():
        groq_text = call_groq_api(
            groq_key.strip(),
            groq_model,
            sys_prompt,
            user_prompt,
            timeout=groq_timeout,
            max_tokens=max_tokens,
        )
        if groq_text:
            return {
                "provider": "groq",
                "model": groq_model,
                "fallback_used": False,
                "fallback_reason": None,
                "explanation": _strip_narrative_markdown(groq_text),
                "status": "success",
                "dataset_id": dataset_id,
                "dataset_hash": dataset_hash,
            }
        fallback_reasons.append("groq_unavailable_or_rate_limited")
    else:
        fallback_reasons.append("groq_api_key_missing")

    if check_ollama_model_available(ollama_url, ollama_model):
        ollama_text = call_ollama_api(
            ollama_url,
            ollama_model,
            sys_prompt,
            user_prompt,
            timeout=ollama_timeout,
            num_predict=max_tokens,
            disable_think=True,
        )
        if ollama_text:
            return {
                "provider": "ollama",
                "model": ollama_model,
                "fallback_used": True,
                "fallback_reason": "; ".join(fallback_reasons),
                "explanation": _strip_narrative_markdown(ollama_text),
                "status": "success",
                "dataset_id": dataset_id,
                "dataset_hash": dataset_hash,
            }
        fallback_reasons.append("ollama_failed_or_timed_out")
    else:
        fallback_reasons.append("ollama_unavailable")

    logger.info("Using deterministic XAI narrative fallback for dataset_id=%s (%s)", dataset_id, "; ".join(fallback_reasons))
    return {
        "provider": "deterministic",
        "model": None,
        "fallback_used": True,
        "fallback_reason": "; ".join(fallback_reasons),
        "explanation": generate_deterministic_xai_narrative(context),
        "status": "fallback",
        "dataset_id": dataset_id,
        "dataset_hash": dataset_hash,
    }


def generate_explanation(context: dict[str, Any]) -> dict[str, Any]:
    """Central routing function for LLM explanation generation.
    
    Order:
    1. Groq / openai/gpt-oss-120b
    2. Ollama / qwen3:8b
    3. Deterministic Local Generator
    """
    dataset_id = context.get("dataset_id", "default_dataset")
    dataset_hash = context.get("dataset_hash", "default_hash")
    
    groq_key = _get_config_var("GROQ_API_KEY")
    groq_model = _get_config_var("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_timeout = _get_config_int("GROQ_TIMEOUT_SECONDS", 12)
    ollama_url = _get_config_var("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = _get_config_var("OLLAMA_MODEL", "qwen3:8b")
    ollama_timeout = _get_config_int("OLLAMA_TIMEOUT_SECONDS", 40)
    max_tokens = _get_config_int("LLM_EXPLANATION_MAX_TOKENS", 600, minimum=64)

    sys_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(context)
    structured_summary = build_structured_summary(context)

    # Provider 1: Groq Primary
    if groq_key and groq_key.strip():
        groq_text = call_groq_api(
            groq_key.strip(),
            groq_model,
            sys_prompt,
            user_prompt,
            timeout=groq_timeout,
            max_tokens=max_tokens,
        )
        if groq_text:
            return {
                "provider": "groq",
                "model": groq_model,
                "fallback_used": False,
                "explanation": groq_text,
                "status": "success",
                "structured_summary": structured_summary,
                "dataset_id": dataset_id,
                "dataset_hash": dataset_hash,
            }

    # Provider 2: Ollama Fallback
    if check_ollama_model_available(ollama_url, ollama_model):
        ollama_text = call_ollama_api(
            ollama_url,
            ollama_model,
            sys_prompt,
            user_prompt,
            timeout=ollama_timeout,
            num_predict=max_tokens,
            disable_think=True,
        )
        if ollama_text:
            return {
                "provider": "ollama",
                "model": ollama_model,
                "fallback_used": True,
                "explanation": ollama_text,
                "status": "success",
                "structured_summary": structured_summary,
                "dataset_id": dataset_id,
                "dataset_hash": dataset_hash,
            }

    # Provider 3: Deterministic Fallback
    logger.info("Using deterministic fallback explanation for dataset_id=%s", dataset_id)
    det_text = generate_deterministic_explanation(context)
    return {
        "provider": "deterministic",
        "model": None,
        "fallback_used": True,
        "explanation": det_text,
        "status": "fallback",
        "structured_summary": structured_summary,
        "dataset_id": dataset_id,
        "dataset_hash": dataset_hash,
    }


_LLM_SCHEMA_CACHE_LOCK = None
_LLM_SCHEMA_CACHE: dict[tuple, dict[str, dict[str, Any]]] = {}
_MAX_LLM_SCHEMA_CACHE = 128


def _cache_lock():
    global _LLM_SCHEMA_CACHE_LOCK
    if _LLM_SCHEMA_CACHE_LOCK is None:
        import threading
        _LLM_SCHEMA_CACHE_LOCK = threading.Lock()
    return _LLM_SCHEMA_CACHE_LOCK


def _norm_schema_col(name: Any) -> str:
    s = str(name).strip()
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s).lower().strip("_")
    return re.sub(r"_+", "_", s)


def _schema_cache_col_key(
    columns: list[str],
    column_dtypes: dict[str, Any] | None = None,
) -> tuple[tuple[str, str], ...]:
    dtypes = column_dtypes or {}
    return tuple((str(c), str(dtypes.get(str(c), ""))) for c in columns)


def semantic_match_columns_llm(
    columns: list[str],
    concepts: list[str],
    sample_data: dict[str, list[Any]] | None = None,
    *,
    domain: str | None = None,
    column_dtypes: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Use LLM routing (Groq -> Ollama -> Empty/Deterministic fallback) to match dataset columns to concepts.

    Guarantees:
    - Never invents non-existent columns (strictly constrained to input `columns`).
    - Uses structured JSON parsing tolerant of markdown fences and trailing commas.
    - Never caches failed, empty, or malformed LLM responses.
    """
    valid_cols_set = set(columns)
    if not columns or not concepts:
        return {}

    norm_domain = str(domain or "generic").strip().lower() or "generic"
    cache_key = (
        "semantic",
        norm_domain,
        _schema_cache_col_key(columns, column_dtypes),
        tuple(str(x) for x in concepts),
    )
    with _cache_lock():
        cached = _LLM_SCHEMA_CACHE.get(cache_key)
        if cached is not None:
            logger.debug("LLM semantic schema cache hit (domain=%s, cols=%d)", norm_domain, len(columns))
            return {k: dict(v) for k, v in cached.items()}

    groq_key = _get_config_var("GROQ_API_KEY")
    groq_model = _get_config_var("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_timeout = _get_config_int("GROQ_SCHEMA_TIMEOUT_SECONDS", 10)
    ollama_url = _get_config_var("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = _get_config_var("OLLAMA_MODEL", "qwen3:8b")
    ollama_timeout = _get_config_int("OLLAMA_SCHEMA_TIMEOUT_SECONDS", 30)
    schema_tokens = _get_config_int("LLM_SCHEMA_MAX_TOKENS", 1400, minimum=128)

    sys_prompt = (
        "You are an expert data engineer for time-series forecasting. "
        "Your task is to map required semantic concepts to the EXACT column names provided in the dataset schema. "
        "RULES:\n"
        "1. You MUST only select column names that appear in the provided 'AVAILABLE COLUMNS' list.\n"
        "2. Do NOT invent, hallucinate, or alter column names.\n"
        "3. Output ONLY a valid JSON object mapping each concept to {\"column\": \"<exact_column_name>\", \"confidence\": <float_0_to_1>}.\n"
        "4. If a concept has no matching column in the dataset, set column to null and confidence to 0.0."
    )

    user_prompt = (
        f"DOMAIN: {norm_domain}\n"
        f"AVAILABLE COLUMNS IN DATASET:\n{json.dumps(columns)}\n\n"
        f"REQUIRED CONCEPTS TO MAP:\n{json.dumps(concepts)}\n\n"
    )
    if column_dtypes:
        user_prompt += f"COLUMN DATA TYPES:\n{json.dumps({str(c): str(column_dtypes[c]) for c in columns if c in column_dtypes})}\n\n"
    if sample_data:
        user_prompt += f"SAMPLE PREVIEW DATA (first few rows):\n{json.dumps(sample_data)}\n\n"
    user_prompt += "Return JSON mapping matching the concepts:"

    raw_response = None
    provider_used = None
    if groq_key and groq_key.strip():
        raw_response = call_groq_api(
            groq_key.strip(),
            groq_model,
            sys_prompt,
            user_prompt,
            timeout=groq_timeout,
            max_tokens=schema_tokens,
            json_mode=True,
        )
        if raw_response:
            provider_used = "groq"

    if not raw_response and check_ollama_model_available(ollama_url, ollama_model):
        raw_response = call_ollama_api(
            ollama_url,
            ollama_model,
            sys_prompt,
            user_prompt,
            timeout=ollama_timeout,
            num_predict=schema_tokens,
            json_mode=True,
        )
        if raw_response:
            provider_used = "ollama"

    results: dict[str, dict[str, Any]] = {}
    parsed_successfully = False
    if raw_response:
        parsed = _parse_llm_json_object(raw_response)
        if parsed is None:
            logger.warning("Failed to parse LLM semantic match JSON response (provider=%s).", provider_used)
        else:
            parsed_successfully = True
            for concept, mapping in parsed.items():
                if not isinstance(mapping, dict):
                    continue
                col = mapping.get("column")
                try:
                    conf = float(mapping.get("confidence", 0.0))
                except (TypeError, ValueError):
                    conf = 0.0
                if col in valid_cols_set and conf >= 0.5:
                    results[concept] = {
                        "column": col,
                        "confidence": min(1.0, conf),
                        "method": "llm_semantic",
                        "provider": provider_used,
                    }

    # Never cache failed, timed-out, or invalid-JSON attempts so subsequent requests can retry.
    if parsed_successfully and results:
        with _cache_lock():
            if len(_LLM_SCHEMA_CACHE) >= _MAX_LLM_SCHEMA_CACHE:
                _LLM_SCHEMA_CACHE.pop(next(iter(_LLM_SCHEMA_CACHE)))
            _LLM_SCHEMA_CACHE[cache_key] = {k: dict(v) for k, v in results.items()}
    elif not raw_response:
        logger.info("Semantic schema LLM unavailable; returning empty mapping without caching (cols=%d).", len(columns))

    return results


def classify_geographic_columns_llm(
    columns: list[str],
    sample_data: dict[str, list[Any]] | None = None,
    *,
    domain: str | None = None,
    column_dtypes: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Use LLM routing (Groq -> Ollama -> Deterministic fallback) to determine which columns
    represent geographic entities (states, provinces, regions, cities, countries, or parent aggregate totals)
    versus non-geographic parameters.

    Guarantees:
    - Strictly constrained to input column names.
    - Identifies geographic level (state, province, region, city, country, aggregate_total).
    - Explicitly tags non-geographic metrics with is_geographic=False instead of omitting them.
    - Never caches failed LLM calls that fell back without a valid parsed LLM response.
    """
    valid_cols_set = set(columns)
    if not columns:
        return {}

    norm_domain = str(domain or "generic").strip().lower() or "generic"
    cache_key = (
        "geo_classify",
        norm_domain,
        _schema_cache_col_key(columns, column_dtypes),
    )
    with _cache_lock():
        cached = _LLM_SCHEMA_CACHE.get(cache_key)
        if cached is not None:
            logger.debug("LLM geographic schema cache hit (domain=%s, cols=%d)", norm_domain, len(columns))
            return {k: dict(v) for k, v in cached.items()}

    TOTAL_KEYWORDS = {"total", "sum", "all", "overall", "aggregate", "national", "grand_total", "all_india", "us_total", "world_total"}
    EXCLUDED_METRIC_KEYWORDS = {
        "index", "id", "unnamed", "temp", "temperature", "humidity", "wind", "wind_speed", "pressure",
        "rainfall", "rain", "cloud", "solar", "irradiance", "ghi", "dni", "thermal", "hydro", "nuclear",
        "coal", "gas", "generation", "price", "cost", "rate", "mrp", "fee", "date", "time", "hour",
        "minute", "second", "day", "week", "month", "quarter", "year", "season", "season_code",
        "holiday", "day_before_holiday", "day_after_holiday", "weekday", "weekend", "is_weekend",
        "day_of_week", "dayofweek", "payday", "payday_week", "promo", "discount",
        "load_mw", "demand_mw", "sales", "revenue", "qty", "quantity", "units", "target",
        "demand", "load", "consumption", "usage", "energy", "power", "voltage", "current", "frequency",
        "pct", "code", "flag",
    }
    EXACT_UNIT_ONLY_NAMES = {"mw", "mwh", "kw", "kwh", "gw", "gwh"}

    results: dict[str, dict[str, Any]] = {}
    remaining_cols: list[str] = []

    for col in columns:
        clean = _norm_schema_col(col)
        if not clean or clean.startswith("unnamed") or clean in ("index", "id", "row_id", "level_0") or clean in EXACT_UNIT_ONLY_NAMES:
            results[col] = {"is_geographic": False, "geographic_level": "none", "confidence": 0.95, "method": "rule_index_exclusion"}
            continue
        is_metric = any(
            clean == k or clean.startswith(f"{k}_") or clean.endswith(f"_{k}")
            for k in EXCLUDED_METRIC_KEYWORDS
        )
        # Preserve "total_generation_mw" as non-geo metric while keeping true parent geo totals (e.g. "Total", "National_Total")
        is_total_kw = (clean in TOTAL_KEYWORDS or clean.startswith("total_") or clean.endswith("_total")) and not any(
            m in clean for m in ("generation", "solar", "wind", "hydro", "sales", "revenue", "mw", "kwh", "mwh", "temp")
        )
        if is_metric and not is_total_kw:
            results[col] = {"is_geographic": False, "geographic_level": "none", "confidence": 0.95, "method": "rule_metric_exclusion"}
            continue
        if is_total_kw:
            results[col] = {"is_geographic": True, "geographic_level": "aggregate_total", "confidence": 0.95, "method": "rule_heuristic"}
            continue
        # Explicit geographic/site/grid entity markers resolved deterministically (avoids latency & LLM refusal on synthetic regional series)
        if any(marker in clean for marker in ("state", "prov")):
            results[col] = {"is_geographic": True, "geographic_level": "state", "confidence": 0.90, "method": "rule_heuristic"}
            continue
        if any(marker in clean for marker in ("region", "zone", "territory", "sector")):
            results[col] = {"is_geographic": True, "geographic_level": "region", "confidence": 0.90, "method": "rule_heuristic"}
            continue
        if any(marker in clean for marker in ("city", "town", "metro", "substation", "station", "site", "facility", "depot", "hub", "terminal")):
            results[col] = {"is_geographic": True, "geographic_level": "city", "confidence": 0.88, "method": "rule_heuristic"}
            continue
        if any(marker in clean for marker in ("district", "county", "grid")):
            results[col] = {"is_geographic": True, "geographic_level": "district", "confidence": 0.88, "method": "rule_heuristic"}
            continue
        if any(marker in clean for marker in ("country", "nation")):
            results[col] = {"is_geographic": True, "geographic_level": "country", "confidence": 0.90, "method": "rule_heuristic"}
            continue
        if clean.startswith("series_") or clean.endswith("_series"):
            results[col] = {"is_geographic": True, "geographic_level": "region", "confidence": 0.85, "method": "rule_heuristic"}
            continue
        remaining_cols.append(col)

    should_cache = not remaining_cols
    if remaining_cols:
        groq_key = _get_config_var("GROQ_API_KEY")
        groq_model = _get_config_var("GROQ_MODEL", "openai/gpt-oss-120b")
        groq_timeout = _get_config_int("GROQ_SCHEMA_TIMEOUT_SECONDS", 10)
        ollama_url = _get_config_var("OLLAMA_BASE_URL", "http://localhost:11434")
        ollama_model = _get_config_var("OLLAMA_MODEL", "qwen3:8b")
        ollama_timeout = _get_config_int("OLLAMA_SCHEMA_TIMEOUT_SECONDS", 30)
        schema_tokens = _get_config_int("LLM_SCHEMA_MAX_TOKENS", 1400, minimum=128)

        sys_prompt = (
            "You are an expert geographical data engineer for time-series forecasting systems. "
            "Your task is to analyze dataset column names and determine which represent geographic entities "
            "(such as states, provinces, regions, districts, cities, countries, territories, or parent aggregate totals) "
            "versus non-geographic parameters (metrics, dates, indices, temperatures, sensor readings, identifiers). "
            "RULES:\n"
            "1. You MUST only analyze columns from the provided AVAILABLE COLUMNS list.\n"
            "2. Do NOT invent or alter column names.\n"
            "3. Output ONLY a valid JSON object mapping each column to:\n"
            "   {\"is_geographic\": true|false, \"geographic_level\": \"state\"|\"province\"|\"region\"|\"city\"|\"country\"|\"district\"|\"aggregate_total\"|\"none\", \"confidence\": <float_0_to_1>}.\n"
            "4. Columns representing a summary or sum total across areas (e.g., Total, All, National, Overall) should have geographic_level=\"aggregate_total\"."
        )

        user_prompt = f"DOMAIN: {norm_domain}\nAVAILABLE COLUMNS IN DATASET:\n{json.dumps(remaining_cols)}\n\n"
        if column_dtypes:
            user_prompt += f"COLUMN DATA TYPES:\n{json.dumps({str(c): str(column_dtypes[c]) for c in remaining_cols if c in column_dtypes})}\n\n"
        if sample_data:
            filtered_samples = {c: sample_data[c] for c in remaining_cols if c in sample_data}
            if filtered_samples:
                user_prompt += f"SAMPLE PREVIEW VALUES:\n{json.dumps(filtered_samples)}\n\n"
        user_prompt += "Return compact single-line JSON mapping of geographic classification:"

        raw_response = None
        provider_used = None
        if groq_key and groq_key.strip():
            raw_response = call_groq_api(
                groq_key.strip(),
                groq_model,
                sys_prompt,
                user_prompt,
                timeout=groq_timeout,
                max_tokens=schema_tokens,
                json_mode=True,
            )
            if raw_response:
                provider_used = "groq"

        if not raw_response and check_ollama_model_available(ollama_url, ollama_model):
            raw_response = call_ollama_api(
                ollama_url,
                ollama_model,
                sys_prompt,
                user_prompt,
                timeout=ollama_timeout,
                num_predict=schema_tokens,
                json_mode=True,
            )
            if raw_response:
                provider_used = "ollama"

        llm_parsed_cols: set[str] = set()
        if raw_response:
            parsed = _parse_llm_json_object(raw_response)
            if parsed is None:
                logger.warning("Failed to parse LLM geographic classification JSON response (provider=%s).", provider_used)
            else:
                for col_name, meta in parsed.items():
                    if col_name not in valid_cols_set or not isinstance(meta, dict):
                        continue
                    is_geo = bool(meta.get("is_geographic", False))
                    geo_lvl = str(meta.get("geographic_level", "none")).lower()
                    try:
                        conf = float(meta.get("confidence", 0.0))
                    except (TypeError, ValueError):
                        conf = 0.0
                    if conf >= 0.5:
                        results[col_name] = {
                            "is_geographic": is_geo,
                            "geographic_level": geo_lvl if is_geo else "none",
                            "confidence": min(1.0, conf),
                            "method": "llm_semantic",
                            "provider": provider_used,
                        }
                        llm_parsed_cols.add(col_name)
                should_cache = bool(llm_parsed_cols)

        # Deterministic fallback ONLY for columns still unclassified
        for col in remaining_cols:
            if col in llm_parsed_cols:
                continue
            clean = _norm_schema_col(col)
            if any(marker in clean for marker in ("state", "prov")):
                results[col] = {"is_geographic": True, "geographic_level": "state", "confidence": 0.90, "method": "rule_heuristic"}
            elif any(marker in clean for marker in ("region", "zone", "territory")):
                results[col] = {"is_geographic": True, "geographic_level": "region", "confidence": 0.88, "method": "rule_heuristic"}
            elif any(marker in clean for marker in ("city", "town", "metro", "area")):
                results[col] = {"is_geographic": True, "geographic_level": "city", "confidence": 0.88, "method": "rule_heuristic"}
            elif any(marker in clean for marker in ("district", "county")):
                results[col] = {"is_geographic": True, "geographic_level": "district", "confidence": 0.88, "method": "rule_heuristic"}
            elif any(marker in clean for marker in ("country", "nation")):
                results[col] = {"is_geographic": True, "geographic_level": "country", "confidence": 0.90, "method": "rule_heuristic"}
            else:
                geo_morphemes = ("land", "stan", "burg", "ville", "shire", "ton", "bad", "pur", "nagar", "garh", "wood", "field", "port", "bay", "ford", "berg")
                if any(clean.endswith(m) for m in geo_morphemes) or (len(str(col).strip()) >= 2 and str(col).strip()[0].isupper() and not any(char.isdigit() for char in str(col))):
                    results[col] = {
                        "is_geographic": True,
                        "geographic_level": "state",
                        "confidence": 0.75,
                        "method": "linguistic_heuristic",
                    }
                else:
                    results[col] = {
                        "is_geographic": False,
                        "geographic_level": "none",
                        "confidence": 0.70,
                        "method": "rule_fallback",
                    }

    if should_cache:
        with _cache_lock():
            if len(_LLM_SCHEMA_CACHE) >= _MAX_LLM_SCHEMA_CACHE:
                _LLM_SCHEMA_CACHE.pop(next(iter(_LLM_SCHEMA_CACHE)))
            _LLM_SCHEMA_CACHE[cache_key] = {k: dict(v) for k, v in results.items()}

    return results


ALLOWED_SEMANTIC_ROLES = frozenset({
    "timestamp",
    "target",
    "numeric_predictor",
    "categorical_predictor",
    "identifier",
    "geographic",
    "weather",
    "calendar",
    "ignore_pii",
})

_PII_NAME_MARKERS = (
    "email", "e_mail", "phone", "mobile", "tel", "cell", "ssn", "sin",
    "passport", "license", "credit_card", "card_no", "card_num", "account",
    "address", "street", "postal", "zip", "pincode", "dob", "birth",
    "first_name", "last_name", "full_name", "customer_name", "user_name",
    "username", "person", "password", "secret", "token", "ip_address",
)
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SSN_RE = re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b")
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_LONG_DIGITS_RE = re.compile(r"(?:\+?\d[\d\s\-().]{5,}\d)")


def mask_sample_value(column_name: str, value: Any) -> str:
    """Mask potential PII before sending compact sample values to an LLM."""
    text = str(value).strip()
    if not text:
        return ""

    norm_col = _norm_schema_col(column_name)
    is_pii_col = any(marker in norm_col for marker in _PII_NAME_MARKERS)

    if _EMAIL_RE.search(text):
        text = _EMAIL_RE.sub(lambda m: f"{m.group(1)}***@{m.group(3)}", text)
        return text[:48]
    if _SSN_RE.search(text):
        return "<REDACTED_SSN>"
    if _IP_RE.search(text):
        return "<REDACTED_IP>"

    if is_pii_col:
        return "<REDACTED_PII>"

    digits_only = re.sub(r"\D", "", text)
    if len(digits_only) >= 7 and _LONG_DIGITS_RE.search(text) and "." not in text:
        return f"***{digits_only[-2:]}"

    return text[:48]


def build_compact_column_metadata(
    df: Any,
    columns: list[str] | None = None,
    *,
    max_samples: int = 3,
) -> list[dict[str, Any]]:
    """Build compact, PII-masked column metadata summaries without sending full data."""
    if df is None or getattr(df, "columns", None) is None:
        return []

    target_cols = [str(c) for c in (columns if columns is not None else list(df.columns))]
    n_rows = int(len(df))
    metadata: list[dict[str, Any]] = []

    for col in target_cols[:50]:
        if col not in df.columns:
            continue
        series = df[col]
        if isinstance(series, type(df)):
            series = series.iloc[:, 0]
        non_null = series.dropna()
        missing_count = max(0, n_rows - int(len(non_null)))
        missing_pct = round((missing_count / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
        unique_count = int(non_null.nunique()) if not non_null.empty else 0

        masked_samples: list[str] = []
        seen_samples: set[str] = set()
        for val in non_null.head(25).tolist():
            masked = mask_sample_value(col, val)
            if masked and masked not in seen_samples:
                seen_samples.add(masked)
                masked_samples.append(masked)
            if len(masked_samples) >= max_samples:
                break

        metadata.append({
            "column": col,
            "dtype": str(series.dtype),
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "samples": masked_samples,
        })

    return metadata


def classify_dataset_columns_llm(
    column_metadata: list[dict[str, Any]],
    *,
    domain: str | None = None,
    unresolved_columns: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Classify unresolved dataset columns in ONE batched LLM call with PII-safe metadata.

    Reuses Phase A Groq -> Ollama -> empty deterministic fallback and _LLM_SCHEMA_CACHE.
    """
    if not column_metadata:
        return {}

    sanitized_meta: list[dict[str, Any]] = []
    valid_cols_set: set[str] = set()
    col_dtypes: dict[str, str] = {}
    for entry in column_metadata[:50]:
        if not isinstance(entry, dict):
            continue
        col = str(entry.get("column") or "").strip()
        if not col:
            continue
        valid_cols_set.add(col)
        dtype_str = str(entry.get("dtype") or "object")
        col_dtypes[col] = dtype_str
        raw_samples = entry.get("samples") or []
        masked_samples = [
            mask_sample_value(col, s)
            for s in (list(raw_samples)[:3] if isinstance(raw_samples, (list, tuple)) else [])
            if str(s).strip()
        ]
        try:
            missing_pct = round(float(entry.get("missing_pct", 0.0)), 2)
        except (TypeError, ValueError):
            missing_pct = 0.0
        try:
            unique_count = int(entry.get("unique_count", 0))
        except (TypeError, ValueError):
            unique_count = 0

        sanitized_meta.append({
            "column": col,
            "dtype": dtype_str,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "samples": masked_samples[:3],
        })

    if not sanitized_meta:
        return {}

    all_cols = [m["column"] for m in sanitized_meta]
    target_unresolved = [str(c) for c in (unresolved_columns or all_cols) if str(c) in valid_cols_set]
    if not target_unresolved:
        return {}

    norm_domain = str(domain or "generic").strip().lower() or "generic"
    cache_key = (
        "batched_column_roles",
        norm_domain,
        _schema_cache_col_key(all_cols, col_dtypes),
        tuple(sorted(target_unresolved)),
    )
    with _cache_lock():
        cached = _LLM_SCHEMA_CACHE.get(cache_key)
        if cached is not None:
            logger.debug("LLM batched column role cache hit (domain=%s, unresolved=%d)", norm_domain, len(target_unresolved))
            return {k: dict(v) for k, v in cached.items()}

    groq_key = _get_config_var("GROQ_API_KEY")
    groq_model = _get_config_var("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_timeout = _get_config_int("GROQ_SCHEMA_TIMEOUT_SECONDS", 10)
    ollama_url = _get_config_var("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = _get_config_var("OLLAMA_MODEL", "qwen3:8b")
    ollama_timeout = _get_config_int("OLLAMA_SCHEMA_TIMEOUT_SECONDS", 30)
    schema_tokens = _get_config_int("LLM_SCHEMA_MAX_TOKENS", 1400, minimum=256)

    sys_prompt = (
        "You are an expert time-series data engineer classifying unfamiliar dataset columns. "
        "Classify each requested unresolved column into ONE role from this exact allowed list: "
        f"{sorted(ALLOWED_SEMANTIC_ROLES)}.\n"
        "RULES:\n"
        "1. ONLY output columns that appear verbatim in UNRESOLVED_COLUMNS.\n"
        "2. Never invent column names.\n"
        "3. Mark PII columns (names, emails, phones, SSNs, addresses, DOB) as 'ignore_pii' and IDs/keys as 'identifier'.\n"
        "4. Mark demand/load/sales/revenue/consumption metrics appropriately as 'target' for the specified domain.\n"
        "5. Output ONLY a JSON object: "
        '{"mappings": [{"column": "<exact_name>", "role": "<allowed_role>", '
        '"semantic_family": "<short_family>", "confidence": 0.0, "reason": "<brief_reason>"}]}.'
    )
    user_prompt = (
        f"DOMAIN: {norm_domain}\n"
        f"UNRESOLVED_COLUMNS: {json.dumps(target_unresolved)}\n"
        f"COMPACT_COLUMN_METADATA:\n{json.dumps(sanitized_meta)}\n\n"
        "Return strict JSON matching the schema above:"
    )

    raw_response = None
    provider_used = None
    if groq_key and groq_key.strip():
        raw_response = call_groq_api(
            groq_key.strip(),
            groq_model,
            sys_prompt,
            user_prompt,
            timeout=groq_timeout,
            max_tokens=schema_tokens,
            json_mode=True,
        )
        if raw_response:
            provider_used = "groq"

    if not raw_response and check_ollama_model_available(ollama_url, ollama_model):
        raw_response = call_ollama_api(
            ollama_url,
            ollama_model,
            sys_prompt,
            user_prompt,
            timeout=ollama_timeout,
            num_predict=schema_tokens,
            json_mode=True,
        )
        if raw_response:
            provider_used = "ollama"

    results: dict[str, dict[str, Any]] = {}
    parsed_successfully = False
    unresolved_set = set(target_unresolved)

    if raw_response:
        parsed = _parse_llm_json_object(raw_response)
        if parsed is None:
            logger.warning("Failed to parse LLM batched column role JSON (provider=%s).", provider_used)
        else:
            parsed_successfully = True
            raw_items: list[dict[str, Any]] = []
            if isinstance(parsed.get("mappings"), list):
                raw_items = [x for x in parsed["mappings"] if isinstance(x, dict)]
            elif isinstance(parsed.get("columns"), list):
                raw_items = [x for x in parsed["columns"] if isinstance(x, dict)]
            else:
                for key, val in parsed.items():
                    if isinstance(val, dict):
                        item = dict(val)
                        item.setdefault("column", key)
                        raw_items.append(item)

            for item in raw_items:
                col = str(item.get("column") or "").strip()
                role = str(item.get("role") or "").strip().lower()
                if col not in valid_cols_set or col not in unresolved_set:
                    continue
                if role not in ALLOWED_SEMANTIC_ROLES:
                    continue
                try:
                    conf = float(item.get("confidence", 0.0))
                except (TypeError, ValueError):
                    conf = 0.0
                conf = max(0.0, min(1.0, conf))
                if conf < 0.50:
                    continue
                semantic_family = str(item.get("semantic_family") or role).strip() or role
                reason = str(item.get("reason") or f"Batched LLM semantic classification as '{role}'").strip()
                results[col] = {
                    "column": col,
                    "role": role,
                    "semantic_family": semantic_family,
                    "confidence": round(conf, 4),
                    "reason": reason[:200],
                    "method": "llm_batched_semantic",
                    "provider": provider_used,
                }

    if parsed_successfully:
        with _cache_lock():
            if len(_LLM_SCHEMA_CACHE) >= _MAX_LLM_SCHEMA_CACHE:
                _LLM_SCHEMA_CACHE.pop(next(iter(_LLM_SCHEMA_CACHE)))
            _LLM_SCHEMA_CACHE[cache_key] = {k: dict(v) for k, v in results.items()}
    elif not raw_response:
        logger.info("Batched schema LLM unavailable; using deterministic fallback (unresolved=%d).", len(target_unresolved))

    return results


