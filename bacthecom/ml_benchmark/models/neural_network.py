"""Multilayer perceptron classification and regression model spec."""

from __future__ import annotations

from sklearn.neural_network import MLPClassifier, MLPRegressor

from ..types import ModelSpec


def build_neural_network(task_type: str, random_state: int = 42, **kwargs):
    estimator = MLPRegressor if task_type == "continuous" else MLPClassifier
    return estimator(
        hidden_layer_sizes=tuple(kwargs.get("hidden_layer_sizes", (100, 50))),
        activation=kwargs.get("activation", "relu"),
        alpha=kwargs.get("alpha", 1e-4),
        learning_rate_init=kwargs.get("learning_rate_init", 1e-3),
        max_iter=kwargs.get("max_iter", 500),
        early_stopping=kwargs.get("early_stopping", False),
        random_state=random_state,
    )


def suggest_neural_network_params(trial, task_type: str):
    # Use a stable scalar token for Optuna. Older studies stored this
    # parameter as lists, while the current search space uses tuples; Optuna
    # treats those representations as different categorical choices.
    hidden_layer_token = trial.suggest_categorical(
        "hidden_layer_sizes_token", ["64", "100x50", "128x64"]
    )
    hidden_layer_sizes = tuple(int(value) for value in hidden_layer_token.split("x"))
    return {
        "hidden_layer_sizes": hidden_layer_sizes,
        "alpha": trial.suggest_float("alpha", 1e-5, 1.0, log=True),
        "learning_rate_init": trial.suggest_float(
            "learning_rate_init", 1e-4, 1e-2, log=True
        ),
        "max_iter": 500,
        "early_stopping": False,
    }


def get_neural_network_spec() -> ModelSpec:
    return ModelSpec(
        name="neural_network",
        supports_binary=True,
        supports_multiclass=True,
        supports_multilabel=False,
        build_estimator=build_neural_network,
        suggest_params=suggest_neural_network_params,
    )
