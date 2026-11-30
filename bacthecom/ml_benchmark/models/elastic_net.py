"""Elastic Net regression model spec."""

from __future__ import annotations

from sklearn.linear_model import ElasticNet

from ..types import ModelSpec


def build_elastic_net_regression(random_state: int = 42, n_jobs: int = 1, **kwargs):
    return ElasticNet(
        alpha=kwargs.get("alpha", 1.0),
        l1_ratio=kwargs.get("l1_ratio", 0.5),
        max_iter=kwargs.get("max_iter", 10000),
        tol=kwargs.get("tol", 1e-4),
    )


def suggest_elastic_net_params(trial, task_type: str):
    return {
        "alpha": trial.suggest_float("alpha", 1e-4, 100.0, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95),
        "max_iter": 10000,
    }


def get_elastic_net_spec() -> ModelSpec:
    return ModelSpec(
        name="elastic_net_regression",
        supports_binary=False,
        supports_multiclass=False,
        supports_multilabel=False,
        build_estimator=build_elastic_net_regression,
        suggest_params=suggest_elastic_net_params,
    )
