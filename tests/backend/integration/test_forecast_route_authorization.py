"""Automated integration tests for SmartXSense Forecast Route Authorization & Cache Hardening.

Verifies:
1. Unauthenticated requests to private datasets on POST /api/v1/forecasting/forecast are rejected (404/401).
2. Unauthenticated requests to private datasets on POST /api/v1/forecasting/future are rejected (404/401).
3. Cross-user requests (Bob accessing Alice's private dataset) are rejected (404/403).
4. Authenticated dataset owner (Alice) can successfully run forecasts and future forecasts.
5. Demo datasets remain freely accessible without authentication.
6. Feature cache (_RESOLVED_FEATURES_CACHE) isolates cache keys by user_id.
7. Deleting a dataset safely evicts its feature cache entries without touching unrelated datasets.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app import create_app
from app.extensions import db
from app.models import Dataset, User
from flask_jwt_extended import create_access_token
from app.services.dataset_service import delete_dataset
from app.services.ml_service import (
    _RESOLVED_FEATURES_CACHE,
    _FEATURES_CACHE_LOCK,
    clear_resolved_features_cache,
    resolve_dynamic_features_and_context,
)


class TestConfig:
    TESTING = True
    SECRET_KEY = "test-secret-key-security-audit-12345"
    JWT_SECRET_KEY = "test-jwt-secret-key-that-is-at-least-32-bytes"
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=1)
    JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=1)
    SQLALCHEMY_DATABASE_URI = "sqlite://"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    CORS_ORIGINS = ["http://localhost:5173"]


@pytest.fixture()
def app_and_client(tmp_path):
    class CustomConfig(TestConfig):
        ML_ARTIFACTS_ROOT = str(tmp_path / "artifacts")
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        PROCESSED_DATA_FOLDER = str(tmp_path / "processed")
        FEATURES_DATA_FOLDER = str(tmp_path / "features")

    app = create_app(CustomConfig)
    with app.app_context():
        db.create_all()

        # Users
        alice = User(
            user_id="user_alice_001",
            email="alice@corp.local",
            password_hash="hashed_pw_alice",
            full_name="Alice Owner",
            role="analyst",
        )
        bob = User(
            user_id="user_bob_002",
            email="bob@corp.local",
            password_hash="hashed_pw_bob",
            full_name="Bob Unauthorized",
            role="viewer",
        )
        db.session.add_all([alice, bob])

        # Generate realistic dataset with sufficient history for Alice (40 days)
        dates = pd.date_range("2024-01-01", periods=45, freq="D")
        sales = np.linspace(100.0, 200.0, 45) + np.random.normal(0, 2.0, 45)
        df_alice = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Sales": sales})

        alice_file = tmp_path / "uploads" / "alice_retail.csv"
        alice_file.parent.mkdir(parents=True, exist_ok=True)
        df_alice.to_csv(alice_file, index=False)

        ds_alice = Dataset(
            dataset_id="ds_alice_secure",
            user_id="user_alice_001",
            filename="alice_retail.csv",
            file_path=str(alice_file),
            domain="retail",
            row_count=len(df_alice),
            file_size_bytes=alice_file.stat().st_size,
            content_hash="hash_alice_secure_123",
            status="uploaded",
        )

        # Generate dataset for Bob
        bob_file = tmp_path / "uploads" / "bob_retail.csv"
        df_alice.to_csv(bob_file, index=False)
        ds_bob = Dataset(
            dataset_id="ds_bob_secure",
            user_id="user_bob_002",
            filename="bob_retail.csv",
            file_path=str(bob_file),
            domain="retail",
            row_count=len(df_alice),
            file_size_bytes=bob_file.stat().st_size,
            content_hash="hash_bob_secure_456",
            status="uploaded",
        )

        db.session.add_all([ds_alice, ds_bob])
        db.session.commit()

        client = app.test_client()
        yield app, client, tmp_path

        # Cleanup in-memory cache and DB
        clear_resolved_features_cache(None)
        db.session.remove()
        db.drop_all()


def test_unauthenticated_forecast_on_private_dataset_rejected(app_and_client):
    """Unauthenticated request to POST /api/v1/forecasting/forecast on private dataset must return 404."""
    _, client, _ = app_and_client
    resp = client.post("/api/v1/forecasting/forecast", json={
        "dataset_id": "ds_alice_secure",
        "domain": "retail",
        "model": "naive",
    })
    assert resp.status_code == 404
    data = resp.get_json()
    assert data["status"] == "error"
    assert "not found" in data["message"].lower()


def test_unauthenticated_future_forecast_on_private_dataset_rejected(app_and_client):
    """Unauthenticated request to POST /api/v1/forecasting/future on private dataset must return 404."""
    _, client, _ = app_and_client
    resp = client.post("/api/v1/forecasting/future", json={
        "dataset_id": "ds_alice_secure",
        "domain": "retail",
        "model": "random_forest",
        "horizon": 7,
    })
    assert resp.status_code == 404
    data = resp.get_json()
    assert data["status"] == "error"
    assert "not found" in data["message"].lower()


def test_cross_user_forecast_on_private_dataset_rejected(app_and_client):
    """Bob cannot forecast Alice's dataset; must return 404 (not leaking existence)."""
    app, client, _ = app_and_client
    with app.app_context():
        bob_token = create_access_token(identity="user_bob_002")

    headers = {"Authorization": f"Bearer {bob_token}"}
    resp = client.post("/api/v1/forecasting/forecast", headers=headers, json={
        "dataset_id": "ds_alice_secure",
        "domain": "retail",
        "model": "naive",
    })
    assert resp.status_code == 404
    data = resp.get_json()
    assert data["status"] == "error"
    assert "not found" in data["message"].lower()


def test_cross_user_future_forecast_on_private_dataset_rejected(app_and_client):
    """Bob cannot run future forecast on Alice's dataset; must return 404."""
    app, client, _ = app_and_client
    with app.app_context():
        bob_token = create_access_token(identity="user_bob_002")

    headers = {"Authorization": f"Bearer {bob_token}"}
    resp = client.post("/api/v1/forecasting/future", headers=headers, json={
        "dataset_id": "ds_alice_secure",
        "domain": "retail",
        "model": "random_forest",
        "horizon": 7,
    })
    assert resp.status_code == 404
    data = resp.get_json()
    assert data["status"] == "error"
    assert "not found" in data["message"].lower()


def test_owner_forecast_on_private_dataset_succeeds(app_and_client):
    """Alice can successfully forecast her own dataset."""
    app, client, _ = app_and_client
    with app.app_context():
        alice_token = create_access_token(identity="user_alice_001")

    headers = {"Authorization": f"Bearer {alice_token}"}
    resp = client.post("/api/v1/forecasting/forecast", headers=headers, json={
        "dataset_id": "ds_alice_secure",
        "domain": "retail",
        "model": "naive",
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["data"]["model"] == "naive"
    assert len(data["data"]["predictions"]) > 0


def test_owner_future_forecast_on_private_dataset_succeeds(app_and_client):
    """Alice can successfully run future forecast on her own dataset."""
    app, client, _ = app_and_client
    with app.app_context():
        alice_token = create_access_token(identity="user_alice_001")

    headers = {"Authorization": f"Bearer {alice_token}"}
    resp = client.post("/api/v1/forecasting/future", headers=headers, json={
        "dataset_id": "ds_alice_secure",
        "domain": "retail",
        "model": "random_forest",
        "horizon": 7,
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["data"]["model"] == "random_forest"
    assert data["data"]["horizon"] == 7
    assert len(data["data"]["predictions"]) == 7


def test_demo_dataset_forecast_allowed_unauthenticated(app_and_client):
    """Public demo datasets remain freely accessible without authentication."""
    _, client, _ = app_and_client
    resp = client.post("/api/v1/forecasting/forecast", json={
        "dataset_id": "demo_retail",
        "domain": "retail",
        "model": "naive",
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["data"]["model"] == "naive"


def test_demo_dataset_future_forecast_allowed_unauthenticated(app_and_client):
    """Public demo datasets allow future forecasting without authentication."""
    _, client, _ = app_and_client
    resp = client.post("/api/v1/forecasting/future", json={
        "dataset_id": "demo_retail",
        "domain": "retail",
        "model": "random_forest",
        "horizon": 7,
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["data"]["horizon"] == 7


def test_feature_cache_user_isolation(app_and_client):
    """Ensure _RESOLVED_FEATURES_CACHE isolates cache entries by user identity."""
    app, _, _ = app_and_client
    with app.app_context():
        clear_resolved_features_cache(None)

        # Alice resolves her dataset
        r_dir_alice, ctx_alice = resolve_dynamic_features_and_context({
            "dataset_id": "ds_alice_secure",
            "domain": "retail",
            "user_id": "user_alice_001",
        })
        assert r_dir_alice.exists()

        with _FEATURES_CACHE_LOCK:
            keys = list(_RESOLVED_FEATURES_CACHE.keys())
            # Key format: (user_id, cache_lookup_key, domain, target, clean_loc, geo_filters)
            assert any(k[0] == "user_alice_001" and k[1] == "ds_alice_secure" for k in keys)
            # Ensure no public or other user entry for this dataset
            assert not any(k[0] == "_public_" and k[1] == "ds_alice_secure" for k in keys)
            assert not any(k[0] == "user_bob_002" and k[1] == "ds_alice_secure" for k in keys)


def test_feature_cache_eviction_on_dataset_deletion(app_and_client):
    """Deleting a dataset must evict its entries from _RESOLVED_FEATURES_CACHE."""
    app, _, _ = app_and_client
    with app.app_context():
        clear_resolved_features_cache(None)

        # Populate features cache for Alice and Bob
        resolve_dynamic_features_and_context({
            "dataset_id": "ds_alice_secure",
            "domain": "retail",
            "user_id": "user_alice_001",
        })
        resolve_dynamic_features_and_context({
            "dataset_id": "ds_bob_secure",
            "domain": "retail",
            "user_id": "user_bob_002",
        })

        with _FEATURES_CACHE_LOCK:
            assert any(k[1] == "ds_alice_secure" for k in _RESOLVED_FEATURES_CACHE.keys())
            assert any(k[1] == "ds_bob_secure" for k in _RESOLVED_FEATURES_CACHE.keys())

        # Delete Alice's dataset via dataset_service
        ds_alice = db.session.get(Dataset, "ds_alice_secure")
        delete_dataset(ds_alice)

        # Verify Alice's feature cache entry was evicted, but Bob's entry remains
        with _FEATURES_CACHE_LOCK:
            alice_keys = [k for k in _RESOLVED_FEATURES_CACHE.keys() if k[1] == "ds_alice_secure"]
            bob_keys = [k for k in _RESOLVED_FEATURES_CACHE.keys() if k[1] == "ds_bob_secure"]
            assert len(alice_keys) == 0, f"Expected Alice's cache evicted, found: {alice_keys}"
            assert len(bob_keys) > 0, "Bob's cache must remain intact"

        # Explicit total clear
        evicted = clear_resolved_features_cache(None)
        assert evicted >= 1
        with _FEATURES_CACHE_LOCK:
            assert len(_RESOLVED_FEATURES_CACHE) == 0
