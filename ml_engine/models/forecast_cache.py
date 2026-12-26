"""Forecast response caching and instant retrieval for SmartXSense.

Persists complete forecast response payloads and lightweight dataset pointer indexes
under the controlled ML artifacts root.  Enables sub-25ms response retrieval for
previously executed forecasts on existing datasets, bypassing model training, prediction,
model comparison, and SHAP explainability.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any

logger = logging.getLogger(__name__)

FORECAST_CACHE_VERSION = 1
POINTER_VERSION = 1
DEFAULT_ARTIFACTS_ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "models"
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FORECAST_CACHE_LOCK = threading.RLock()
SUPPORTED_DEMO_DATASETS: set[str] = {"demo_retail", "demo_electricity"}


def is_demo_dataset(dataset_id: str | None) -> bool:
    """Return True if dataset_id represents an explicitly supported demo dataset."""
    if not dataset_id:
        return False
    cleaned = str(dataset_id).strip()
    return cleaned in SUPPORTED_DEMO_DATASETS or cleaned.startswith("demo_")


def default_artifacts_root() -> Path:
    return DEFAULT_ARTIFACTS_ROOT.resolve()


def _safe_segment(value: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(value).strip())
    if not cleaned or ".." in cleaned:
        raise ValueError(f"Unsafe artifact path segment: {value!r}")
    return cleaned


def _assert_within_root(path: Path, root: Path) -> None:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    if resolved_root not in resolved_path.parents and resolved_path != resolved_root:
        raise ValueError(f"Path '{path}' escaped controlled root '{root}'")


def _config_fingerprint(configuration: dict[str, Any] | None) -> str:
    if not configuration:
        return "default"
    payload = json.dumps(configuration, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _serialize_safe_json(obj: Any) -> Any:
    """Recursively convert numpy, pandas, and datetime types to standard JSON-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        # Numpy scalar -> Python scalar
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(obj.tolist):
        # Numpy array / pandas Series -> list
        try:
            return [_serialize_safe_json(x) for x in obj.tolist()]
        except Exception:
            pass
    if hasattr(obj, "isoformat") and callable(obj.isoformat):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _serialize_safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_serialize_safe_json(x) for x in obj]
    return str(obj)


def compute_forecast_cache_key(
    *,
    domain: str,
    dataset_id: str,
    features_id: str,
    dataset_fingerprint: str,
    model_name: str,
    configuration: dict[str, Any] | None = None,
    prediction_limit: int = 100,
    target: str | None = None,
    location: str | None = None,
    geo_filters: dict[str, Any] | None = None,
    user_id: str | None = None,
    forecast_type: str = "test",
    horizon: int | None = None,
    frequency: str | None = None,
    dataset_content_hash: str | None = None,
) -> str:
    """Compute a deterministic 24-char SHA-256 hash identifying an exact forecast computation."""
    canonical = {
        "domain": str(domain).lower().strip(),
        "dataset_id": str(dataset_id).strip(),
        "features_id": str(features_id).strip(),
        "dataset_fingerprint": str(dataset_fingerprint).strip(),
        "model": str(model_name).lower().strip(),
        "config_hash": _config_fingerprint(configuration),
        "prediction_limit": int(prediction_limit),
        "target": str(target).strip() if target else "",
        "location": str(location).strip() if location else "",
        "geo_filters": json.loads(json.dumps(geo_filters, sort_keys=True, default=str)) if geo_filters else {},
        "user_id": str(user_id).strip() if user_id else "_public_",
        "forecast_type": str(forecast_type).lower().strip(),
        "horizon": int(horizon) if horizon is not None else 0,
        "frequency": str(frequency).strip() if frequency else "",
        "dataset_content_hash": str(dataset_content_hash).strip() if dataset_content_hash else "",
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def forecast_cache_path(
    *,
    domain: str,
    key: str,
    artifacts_root: Path | str | None = None,
) -> Path:
    """Resolve the destination path for a complete cached forecast payload."""
    root = Path(artifacts_root).resolve() if artifacts_root is not None else default_artifacts_root()
    dom = _safe_segment(domain)
    safe_key = _safe_segment(key)
    forecast_dir = root / dom / "forecasts"
    path = (forecast_dir / f"forecast_{safe_key}.json").resolve()
    _assert_within_root(path, root)
    return path


def forecast_pointer_path(
    *,
    domain: str,
    dataset_id: str,
    location: str | None = None,
    model: str | None = None,
    user_id: str | None = None,
    forecast_type: str = "test",
    horizon: int | None = None,
    artifacts_root: Path | str | None = None,
) -> Path:
    """Resolve destination path for a lightweight dataset-to-forecast pointer file."""
    root = Path(artifacts_root).resolve() if artifacts_root is not None else default_artifacts_root()
    dom = _safe_segment(domain)
    safe_user = _safe_segment(user_id) if user_id else "_public_"
    safe_ds = _safe_segment(dataset_id)
    safe_loc = _safe_segment(location) if location else "_all_"
    safe_model = _safe_segment(model) if model else "_latest_"
    pointer_dir = root / dom / "forecasts" / "pointers"
    if str(forecast_type).lower().strip() == "test" and horizon is None:
        filename = f"{safe_user}__{safe_ds}__{safe_loc}__{safe_model}.json"
    else:
        safe_ftype = _safe_segment(forecast_type)
        safe_h = f"h{horizon}" if horizon is not None else "_noh_"
        filename = f"{safe_user}__{safe_ds}__{safe_loc}__{safe_model}__{safe_ftype}__{safe_h}.json"
    path = (pointer_dir / filename).resolve()
    _assert_within_root(path, root)
    return path


def save_forecast_cache(
    *,
    forecast_result: dict[str, Any],
    domain: str,
    dataset_id: str,
    features_id: str,
    dataset_fingerprint: str,
    model_name: str,
    configuration: dict[str, Any] | None = None,
    prediction_limit: int = 100,
    target: str | None = None,
    location: str | None = None,
    geo_filters: dict[str, Any] | None = None,
    user_id: str | None = None,
    dataset_content_hash: str | None = None,
    forecast_type: str = "test",
    horizon: int | None = None,
    frequency: str | None = None,
    explanation: dict[str, Any] | None = None,
    artifacts_root: Path | str | None = None,
) -> dict[str, Any] | None:
    """Atomically persist a completed forecast result and update dataset pointers.

    Returns the written cache envelope, or None if the result is invalid or cannot be saved.
    """
    if not isinstance(forecast_result, dict):
        return None
    predictions = forecast_result.get("predictions")
    if not isinstance(predictions, list) or len(predictions) == 0:
        logger.warning("save_forecast_cache skipped: predictions list missing or empty")
        return None

    is_demo = is_demo_dataset(dataset_id)
    effective_user_id = None if is_demo else (str(user_id).strip() if user_id else None)

    # SEC-02 & SEC-03: Private datasets require an authenticated user_id;
    # never save private user forecasts under the public scope.
    if not is_demo and not effective_user_id:
        logger.warning(
            "save_forecast_cache rejected: private dataset '%s' requires a valid user_id",
            dataset_id,
        )
        return None

    try:
        key = compute_forecast_cache_key(
            domain=domain,
            dataset_id=dataset_id,
            features_id=features_id,
            dataset_fingerprint=dataset_fingerprint,
            model_name=model_name,
            configuration=configuration,
            prediction_limit=prediction_limit,
            target=target,
            location=location,
            geo_filters=geo_filters,
            user_id=effective_user_id,
            forecast_type=forecast_type,
            horizon=horizon,
            frequency=frequency,
            dataset_content_hash=dataset_content_hash,
        )

        clean_forecast = _serialize_safe_json(forecast_result)
        # Mark storage flag inside execution metadata
        if "execution" not in clean_forecast or not isinstance(clean_forecast["execution"], dict):
            clean_forecast["execution"] = {}
        clean_forecast["execution"]["retrieved_from_storage"] = True
        clean_forecast["execution"]["artifact_reused"] = True
        clean_forecast["execution"]["training_performed"] = False

        # Fallback native explanation if none supplied but model importances are present
        clean_explanation = _serialize_safe_json(explanation) if explanation else None
        if clean_explanation is None and clean_forecast.get("feature_importances"):
            clean_explanation = {
                "status": "success",
                "model": model_name,
                "domain": domain,
                "method": "native",
                "feature_importance": clean_forecast.get("feature_importances"),
                "dataset_context": clean_forecast.get("dataset_context"),
                "natural_language_explanation": "Model-native feature importances retrieved from storage.",
                "is_native": True,
            }

        now_iso = datetime.now(timezone.utc).isoformat()
        envelope = {
            "cache_schema_version": FORECAST_CACHE_VERSION,
            "cached_at": now_iso,
            "cache_key": key,
            "domain": domain.lower().strip(),
            "dataset_id": str(dataset_id),
            "user_id": effective_user_id,
            "forecast_type": str(forecast_type).lower().strip(),
            "horizon": int(horizon) if horizon is not None else None,
            "frequency": str(frequency).strip() if frequency else None,
            "dataset_fingerprint": str(dataset_fingerprint),
            "dataset_content_hash": str(dataset_content_hash) if dataset_content_hash else None,
            "features_id": str(features_id),
            "model": model_name.lower().strip(),
            "configuration": _serialize_safe_json(configuration) if configuration else {},
            "config_hash": _config_fingerprint(configuration),
            "target": str(target) if target else None,
            "location": str(location) if location else None,
            "geo_filters": _serialize_safe_json(geo_filters) if geo_filters else {},
            "prediction_limit": int(prediction_limit),
            "forecast": clean_forecast,
            "explanation": clean_explanation,
        }

        with _FORECAST_CACHE_LOCK:
            f_path = forecast_cache_path(domain=domain, key=key, artifacts_root=artifacts_root)
            f_path.parent.mkdir(parents=True, exist_ok=True)

            # Atomic write of forecast payload (.tmp + os.replace)
            tmp_f = f_path.parent / f"{f_path.name}.tmp"
            tmp_f.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
            os.replace(tmp_f, f_path)

            # Build lightweight pointer record
            pointer = {
                "pointer_version": POINTER_VERSION,
                "cache_key": key,
                "domain": domain.lower().strip(),
                "dataset_id": str(dataset_id),
                "user_id": effective_user_id,
                "forecast_type": str(forecast_type).lower().strip(),
                "horizon": int(horizon) if horizon is not None else None,
                "dataset_fingerprint": str(dataset_fingerprint),
                "dataset_content_hash": str(dataset_content_hash) if dataset_content_hash else None,
                "features_id": str(features_id),
                "model": model_name.lower().strip(),
                "location": str(location) if location else None,
                "target": str(target) if target else None,
                "cached_at": now_iso,
            }

            pointer_dir = f_path.parent / "pointers"
            pointer_dir.mkdir(parents=True, exist_ok=True)

            # 1. Update pointer for specific model and location
            p_model = forecast_pointer_path(
                domain=domain, dataset_id=dataset_id, location=location,
                model=model_name, user_id=effective_user_id,
                forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root
            )
            tmp_p_model = p_model.parent / f"{p_model.name}.tmp"
            tmp_p_model.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
            os.replace(tmp_p_model, p_model)

            # 2. Update latest pointer for this location
            p_latest = forecast_pointer_path(
                domain=domain, dataset_id=dataset_id, location=location,
                model=None, user_id=effective_user_id,
                forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root
            )
            tmp_p_latest = p_latest.parent / f"{p_latest.name}.tmp"
            tmp_p_latest.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
            os.replace(tmp_p_latest, p_latest)

            # 3. If location-specific, also update general dataset latest pointer as fallback
            if location:
                p_gen = forecast_pointer_path(
                    domain=domain, dataset_id=dataset_id, location=None,
                    model=None, user_id=effective_user_id,
                    forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root
                )
                tmp_p_gen = p_gen.parent / f"{p_gen.name}.tmp"
                tmp_p_gen.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
                os.replace(tmp_p_gen, p_gen)

        logger.info(
            f"[FORECAST CACHE SAVED] dataset_id={dataset_id} | model={model_name} | "
            f"key={key} | location={location or 'all'}"
        )
        return envelope

    except Exception as exc:
        logger.warning("Failed to save forecast cache for dataset %s: %s", dataset_id, exc, exc_info=True)
        return None


def try_load_forecast_cache(
    *,
    domain: str,
    key: str,
    artifacts_root: Path | str | None = None,
    expected_fingerprint: str | None = None,
    expected_features_id: str | None = None,
    expected_model: str | None = None,
    expected_user_id: str | None = None,
    expected_forecast_type: str | None = None,
    expected_horizon: int | None = None,
    validate_user: bool = False,
) -> dict[str, Any] | None:
    """Attempt to load and validate a cached forecast envelope. Returns None on any mismatch or corruption."""
    try:
        path = forecast_cache_path(domain=domain, key=key, artifacts_root=artifacts_root)
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        if not isinstance(data, dict):
            return None
        if int(data.get("cache_schema_version", -1)) != FORECAST_CACHE_VERSION:
            return None
        if str(data.get("domain", "")).lower().strip() != domain.lower().strip():
            return None
        if expected_fingerprint and str(data.get("dataset_fingerprint")) != str(expected_fingerprint):
            return None
        if expected_features_id and str(data.get("features_id")) != str(expected_features_id):
            return None
        if expected_model and str(data.get("model", "")).lower().strip() != str(expected_model).lower().strip():
            return None
        if expected_forecast_type and str(data.get("forecast_type", "test")).lower().strip() != str(expected_forecast_type).lower().strip():
            return None
        if expected_horizon is not None and data.get("horizon") != expected_horizon:
            return None
        if validate_user:
            cached_user = data.get("user_id")
            if expected_user_id is None:
                if cached_user is not None and str(cached_user).strip() != "":
                    return None
            else:
                if str(cached_user or "").strip() != str(expected_user_id).strip():
                    return None
        if "forecast" not in data or not isinstance(data["forecast"], dict):
            return None
        return data
    except Exception as exc:
        logger.debug("try_load_forecast_cache missed for key %s: %s", key, exc)
        return None


def get_latest_forecast_for_dataset(
    *,
    domain: str,
    dataset_id: str,
    user_id: str | None = None,
    model: str | None = None,
    location: str | None = None,
    forecast_type: str = "test",
    horizon: int | None = None,
    expected_dataset_fingerprint: str | None = None,
    expected_dataset_content_hash: str | None = None,
    artifacts_root: Path | str | None = None,
) -> dict[str, Any] | None:
    """Resolve the latest valid forecast for a dataset by consulting pointer records and validating integrity.

    Returns the cached envelope dict if valid, or None if no valid forecast exists or is stale.
    """
    is_demo = is_demo_dataset(dataset_id)
    clean_user_id = str(user_id).strip() if user_id and str(user_id).strip() else None

    # SEC-03: Restrict public pointer fallback.
    # Public pointers (_public_) are ONLY accessible for explicitly supported demo datasets.
    # Private datasets require an authenticated user_id and must NEVER consult public pointers.
    if not is_demo and not clean_user_id:
        return None

    if is_demo:
        # Demo datasets are public; pointers are always stored under _public_ (user_id=None)
        candidate_pointers = [
            forecast_pointer_path(domain=domain, dataset_id=dataset_id, location=location, model=model, user_id=None, forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root),
            forecast_pointer_path(domain=domain, dataset_id=dataset_id, location=location, model=None, user_id=None, forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root),
            forecast_pointer_path(domain=domain, dataset_id=dataset_id, location=None, model=None, user_id=None, forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root),
        ]
    else:
        # Private user datasets: only search pointers specifically registered to this user_id
        candidate_pointers = [
            forecast_pointer_path(domain=domain, dataset_id=dataset_id, location=location, model=model, user_id=clean_user_id, forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root),
            forecast_pointer_path(domain=domain, dataset_id=dataset_id, location=location, model=None, user_id=clean_user_id, forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root),
            forecast_pointer_path(domain=domain, dataset_id=dataset_id, location=None, model=None, user_id=clean_user_id, forecast_type=forecast_type, horizon=horizon, artifacts_root=artifacts_root),
        ]

    seen_paths: set[Path] = set()
    for ptr_path in candidate_pointers:
        if ptr_path in seen_paths or not ptr_path.is_file():
            continue
        seen_paths.add(ptr_path)

        try:
            ptr_data = json.loads(ptr_path.read_text(encoding="utf-8"))
            if not isinstance(ptr_data, dict) or ptr_data.get("pointer_version") != POINTER_VERSION:
                continue

            # Model filter if caller explicitly requested a specific model
            if model and str(ptr_data.get("model", "")).lower().strip() != str(model).lower().strip():
                continue

            # Pointer ownership verification
            ptr_user = ptr_data.get("user_id")
            if is_demo:
                if ptr_user is not None and str(ptr_user).strip() != "":
                    continue
            else:
                if str(ptr_user or "").strip() != clean_user_id:
                    continue

            # Invalidation Check 1: Dataset content hash mismatch
            if expected_dataset_content_hash and ptr_data.get("dataset_content_hash"):
                if str(ptr_data["dataset_content_hash"]).strip() != str(expected_dataset_content_hash).strip():
                    logger.info(
                        f"[CACHE INVALIDATED] Dataset content hash mismatch for {dataset_id}: "
                        f"cached={ptr_data.get('dataset_content_hash')} != current={expected_dataset_content_hash}"
                    )
                    continue

            # Invalidation Check 2: Dataset fingerprint mismatch
            if expected_dataset_fingerprint and ptr_data.get("dataset_fingerprint"):
                if str(ptr_data["dataset_fingerprint"]).strip() != str(expected_dataset_fingerprint).strip():
                    logger.info(
                        f"[CACHE INVALIDATED] Dataset fingerprint mismatch for {dataset_id}: "
                        f"cached={ptr_data.get('dataset_fingerprint')} != current={expected_dataset_fingerprint}"
                    )
                    continue

            cache_key = ptr_data.get("cache_key")
            if not cache_key:
                continue

            loaded = try_load_forecast_cache(
                domain=domain,
                key=cache_key,
                artifacts_root=artifacts_root,
                expected_fingerprint=expected_dataset_fingerprint,
                expected_model=model,
                expected_user_id=None if is_demo else clean_user_id,
                expected_forecast_type=forecast_type,
                expected_horizon=horizon,
                validate_user=True,
            )
            if loaded is not None:
                return loaded

        except Exception as exc:
            logger.debug("Pointer evaluation failed for %s: %s", ptr_path, exc)
            continue

    return None


def update_forecast_cache_explanation(
    *,
    domain: str,
    dataset_id: str,
    explanation: dict[str, Any],
    location: str | None = None,
    model: str | None = None,
    user_id: str | None = None,
    artifacts_root: Path | str | None = None,
) -> bool:
    """Supplement an existing cached forecast envelope with detailed SHAP/LIME explanation data."""
    if not isinstance(explanation, dict):
        return False

    is_demo = is_demo_dataset(dataset_id)
    effective_user_id = None if is_demo else (str(user_id).strip() if user_id else None)
    if not is_demo and not effective_user_id:
        logger.warning(
            "update_forecast_cache_explanation rejected: private dataset '%s' requires a valid user_id",
            dataset_id,
        )
        return False

    try:
        latest = get_latest_forecast_for_dataset(
            domain=domain,
            dataset_id=dataset_id,
            user_id=effective_user_id,
            model=model,
            location=location,
            artifacts_root=artifacts_root,
        )
        if latest is None:
            return False

        cache_key = latest.get("cache_key")
        if not cache_key:
            return False

        path = forecast_cache_path(domain=domain, key=cache_key, artifacts_root=artifacts_root)
        if not path.is_file():
            return False

        with _FORECAST_CACHE_LOCK:
            latest["explanation"] = _serialize_safe_json(explanation)
            tmp_f = path.parent / f"{path.name}.tmp"
            tmp_f.write_text(json.dumps(latest, indent=2), encoding="utf-8")
            os.replace(tmp_f, path)

        logger.info(f"[FORECAST CACHE EXPLANATION UPDATED] dataset_id={dataset_id} | key={cache_key}")
        return True

    except Exception as exc:
        logger.warning("Failed to update forecast cache explanation for %s: %s", dataset_id, exc)
        return False
