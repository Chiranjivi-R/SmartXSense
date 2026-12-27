"""Regression tests for Electricity benchmark target-column & domain-mismatch HTTP 400 fix."""

from __future__ import annotations

import pytest

from backend.app.services.ml_service import (
    DEMO_FEATURE_DIRS,
    MLError,
    compare_service,
    resolve_dynamic_features_and_context,
)


def test_demo_retail_with_electricity_domain_rejected_before_training():
    """Reproduces the exact race condition: domain='electricity' with dataset_id='demo_retail'."""
    with pytest.raises(MLError) as exc_info:
        resolve_dynamic_features_and_context(
            {"domain": "electricity", "dataset_id": "demo_retail"}
        )
    assert exc_info.value.code == 400
    assert "retail" in str(exc_info.value).lower()
    assert "electricity" in str(exc_info.value).lower()

    with pytest.raises(MLError) as cmp_exc:
        compare_service({"domain": "electricity", "dataset_id": "demo_retail"})
    assert cmp_exc.value.code == 400
    assert "missing from train split" not in str(cmp_exc.value).lower()


def test_demo_electricity_with_retail_domain_rejected_before_training():
    """Symmetric guard: domain='retail' with dataset_id='demo_electricity'."""
    with pytest.raises(MLError) as exc_info:
        resolve_dynamic_features_and_context(
            {"domain": "retail", "dataset_id": "demo_electricity"}
        )
    assert exc_info.value.code == 400
    assert "electricity" in str(exc_info.value).lower()
    assert "retail" in str(exc_info.value).lower()


def test_mismatched_features_dir_caught_in_compare_service():
    """Direct retail features_dir passed with domain='electricity' fails cleanly in schema check."""
    with pytest.raises(MLError) as exc_info:
        compare_service(
            {
                "domain": "electricity",
                "features_dir": DEMO_FEATURE_DIRS["demo_retail"],
            }
        )
    assert exc_info.value.code == 400
    assert "demand_mw" in str(exc_info.value)
    assert "missing from train split" in str(exc_info.value).lower()
    assert "all candidate models failed evaluation" not in str(exc_info.value).lower()


def test_electricity_demo_repeated_benchmark_refreshes_succeed():
    """Repeated compare_service calls on demo_electricity succeed with aligned demand_mw splits."""
    for _ in range(3):
        res = compare_service(
            {"domain": "electricity", "dataset_id": "demo_electricity"}
        )
        assert res["domain"] == "electricity"
        assert res["dataset_context"]["target"] == "demand_mw"
        assert res["failed_models"] == []
        ranking = res["ranking"]
        assert isinstance(ranking, list) and len(ranking) >= 2
        models = {r["model"] for r in ranking}
        assert {"random_forest", "xgboost", "hybrid"}.issubset(models)
        assert all(r["validation_metrics"]["rmse"] >= 0 for r in ranking)


def test_retail_demo_benchmark_remains_unaffected():
    """Retail Sales Demo benchmark continues returning valid multi-model comparison."""
    res = compare_service({"domain": "retail", "dataset_id": "demo_retail"})
    assert res["domain"] == "retail"
    assert res["dataset_context"]["target"] == "sales"
    assert res["failed_models"] == []
    ranking = res["ranking"]
    assert isinstance(ranking, list) and len(ranking) >= 2
    models = {r["model"] for r in ranking}
    assert {"random_forest", "xgboost", "hybrid"}.issubset(models)
