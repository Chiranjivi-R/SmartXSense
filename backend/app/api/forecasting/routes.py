"""Forecasting API routes for training, prediction, and validation-based model comparison."""

from flask import jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required

from ...services.auth_service import AuthError, current_user
from ...services.dataset_service import DatasetError
from ...services.ml_service import (
    MLError,
    compare_service,
    delete_history_run_service,
    forecast_service,
    future_forecast_service,
    get_history_run_service,
    get_latest_forecast_service,
    list_history_service,
)
from . import forecasting_bp


def _error_response(err: MLError):
    resp = {"status": "error", "code": err.code, "message": err.message}
    if getattr(err, "data", None) is not None:
        resp["data"] = err.data
    return jsonify(resp), err.code


def _internal_error():
    return jsonify({"status": "error", "code": 500, "message": "Internal server error"}), 500


@forecasting_bp.get("")
def module_status():
    return jsonify({"status": "success", "code": 200, "message": "Forecasting module initialized"})


@forecasting_bp.post("/train")
@forecasting_bp.post("/forecast")
@jwt_required(optional=True)
def forecast_route():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            raise MLError("Invalid or missing JSON payload")

        user_id = None
        identity = get_jwt_identity()
        if identity:
            try:
                user_id = current_user(identity).user_id
            except AuthError:
                pass
        payload["user_id"] = user_id

        result = forecast_service(payload)
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except DatasetError as err:
        return jsonify({"status": "error", "code": err.code, "message": err.message}), err.code
    except MLError as err:
        return _error_response(err)
    except Exception as e:
        import logging
        logging.getLogger(__name__).exception("Forecast route error: %s", e)
        return _internal_error()


@forecasting_bp.post("/future")
@jwt_required(optional=True)
def future_forecast_route():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            raise MLError("Invalid or missing JSON payload")

        user_id = None
        identity = get_jwt_identity()
        if identity:
            try:
                user_id = current_user(identity).user_id
            except AuthError:
                pass
        payload["user_id"] = user_id

        result = future_forecast_service(payload)
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except DatasetError as err:
        return jsonify({"status": "error", "code": err.code, "message": err.message}), err.code
    except MLError as err:
        return _error_response(err)
    except Exception as e:
        import logging
        logging.getLogger(__name__).exception("Future forecast route error: %s", e)
        return _internal_error()


@forecasting_bp.post("/compare")
@jwt_required(optional=True)
def compare_route():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            raise MLError("Invalid or missing JSON payload")

        user_id = None
        identity = get_jwt_identity()
        if identity:
            try:
                user_id = current_user(identity).user_id
            except AuthError:
                pass
        payload["user_id"] = user_id

        result = compare_service(payload)
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except DatasetError as err:
        return jsonify({"status": "error", "code": err.code, "message": err.message}), err.code
    except MLError as err:
        return _error_response(err)
    except Exception as e:
        import logging
        logging.getLogger(__name__).exception("Compare route error: %s", e)
        return _internal_error()


@forecasting_bp.get("/history")
def history_list_route():
    try:
        result = list_history_service(
            domain=request.args.get("domain"),
            model=request.args.get("model"),
            limit=request.args.get("limit", 20),
        )
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except MLError as err:
        return _error_response(err)
    except Exception:
        return _internal_error()


@forecasting_bp.get("/history/<run_id>")
def history_get_route(run_id: str):
    try:
        result = get_history_run_service(run_id)
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except MLError as err:
        return _error_response(err)
    except Exception:
        return _internal_error()


@forecasting_bp.delete("/history/<run_id>")
def history_delete_route(run_id: str):
    try:
        result = delete_history_run_service(run_id)
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except MLError as err:
        return _error_response(err)
    except Exception:
        return _internal_error()


@forecasting_bp.get("/datasets/<dataset_id>/latest")
@jwt_required(optional=True)
def get_latest_forecast_route(dataset_id: str):
    """Return the latest cached forecast response for a dataset without re-running ML pipelines."""
    try:
        user_id = None
        identity = get_jwt_identity()
        if identity:
            try:
                user_id = current_user(identity).user_id
            except AuthError:
                pass

        model = request.args.get("model")
        location = request.args.get("location")
        domain = request.args.get("domain")

        result = get_latest_forecast_service(
            dataset_id=dataset_id,
            user_id=user_id,
            model=model,
            location=location,
            domain=domain,
        )
        return jsonify({"status": "success", "code": 200, "data": result}), 200
    except DatasetError as err:
        return jsonify({"status": "error", "code": err.code, "message": err.message}), err.code
    except MLError as err:
        return _error_response(err)
    except Exception as e:
        import logging
        logging.getLogger(__name__).exception("Latest forecast route error: %s", e)
        return _internal_error()
