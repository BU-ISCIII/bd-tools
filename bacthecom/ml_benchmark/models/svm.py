"""Support-vector classifier benchmark model."""

from __future__ import annotations

from sklearn.svm import SVC

from ..types import ModelSpec


def build_svm(task_type: str, random_state: int = 42, n_jobs: int = 1, **kwargs):
    if task_type == "continuous":
        raise ValueError("svm is configured for classification targets only")
    return SVC(
        C=kwargs.get("C", 1.0),
        kernel=kwargs.get("kernel", "rbf"),
        gamma=kwargs.get("gamma", "scale"),
        class_weight=kwargs.get("class_weight", "balanced"),
        probability=True,
        random_state=random_state,
    )


def suggest_svm_params(trial, task_type: str):
    return {
        "C": trial.suggest_float("C", 1e-2, 100.0, log=True),
        "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
    }


def get_svm_spec() -> ModelSpec:
    return ModelSpec(
        name="svm",
        supports_binary=True,
        supports_multiclass=True,
        supports_multilabel=False,
        build_estimator=build_svm,
        suggest_params=suggest_svm_params,
    )
