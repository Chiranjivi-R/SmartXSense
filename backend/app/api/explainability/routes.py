"""Explainability API routes for feature importance and local attribution explanations."""

from flask import jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required

from ...services.auth_service import AuthError, current_user
from ...services.dataset_service import DatasetError
from ...services.ml_service import MLError, explain_service, generate_xai_narrative_service
from . import explainability_bp


def _error_response(err: MLError):
    return jsonify({"status": "error", "code": err.code, "message": err.message}), err.code


def _attach_optional_user(payload: dict) -> dict:
    user_id = None
    identity = get_jwt_identity()
    if identity:
        try:
            user_id = current_user(identity).user_id
        except AuthError:
            pass
    enriched = dict(payload)
    enriched["user_id"] = user_id
    return enriched


@explainability_bp.get("")
def module_status():
    return jsonify({"status": "success", "code": 200, "message": "Explainability module initialized"})


@explainability_bp.post("/explain")
@jwt_required(optional=True)
def explain_route():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            raise MLError("Invalid or missing JSON payload")

        result = explain_service(_attach_optional_user(payload))
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except DatasetError as err:
        return jsonify({"status": "error", "code": err.code, "message": err.message}), err.code
    except MLError as err:
        return _error_response(err)
    except Exception as err:
        return jsonify({"status": "error", "code": 500, "message": "Internal server error"}), 500


@explainability_bp.post("/narrative")
@jwt_required(optional=True)
def narrative_route():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            raise MLError("Invalid or missing JSON payload")

        result = generate_xai_narrative_service(_attach_optional_user(payload))
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except DatasetError as err:
        return jsonify({"status": "error", "code": err.code, "message": err.message}), err.code
    except MLError as err:
        return _error_response(err)
    except Exception:
        return jsonify({"status": "error", "code": 500, "message": "Internal server error"}), 500


@explainability_bp.post("/llm-explanation")
@jwt_required(optional=True)
def llm_explanation_route():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            raise MLError("Invalid or missing JSON payload")

        enriched = _attach_optional_user(payload)
        has_attributions = any(
            enriched.get(k)
            for k in ("features", "shap_contributions", "feature_importance", "feature_attributions")
        )
        if has_attributions and (enriched.get("skip_forecast") or enriched.get("source") == "xai"):
            llm_data = generate_xai_narrative_service(enriched)
            return jsonify({"status": "success", "code": 200, "data": llm_data}), 200

        from ...services.ml_service import forecast_service
        fc = forecast_service(enriched)
        llm_data = fc.get("llm_explanation", {})
        return jsonify({"status": "success", "code": 200, "data": llm_data}), 200
    except DatasetError as err:
        return jsonify({"status": "error", "code": err.code, "message": err.message}), err.code
    except MLError as err:
        return _error_response(err)
    except Exception:
        return jsonify({"status": "error", "code": 500, "message": "Internal server error"}), 500
