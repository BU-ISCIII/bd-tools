"""Fold-fitted autoencoder representations for the BACTHECOM benchmark.

This module intentionally uses scikit-learn's MLPRegressor so the encoder is
available in the existing modelling environment without adding a second deep
learning stack. It is a representation transformer: all parameters are fit by
the surrounding benchmark pipeline on the current training partition only.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neural_network import MLPRegressor


class AutoencoderTransformer(BaseEstimator, TransformerMixin):
    """Learn a standard/denoising/masked latent representation.

    The upstream benchmark preprocessor supplies numeric values and, when
    requested, ``missing__<feature>`` observation-mask columns. Observed values
    are retained for the imputation and hybrid strategies; only originally
    missing values may be replaced by reconstruction.
    """

    def __init__(
        self,
        architecture: str = "none",
        strategy: str = "imputation",
        latent_dimension: int | None = None,
        hidden_dimensions: Sequence[int] = (128, 64),
        corruption_rate: float = 0.0,
        dropout: float = 0.0,
        learning_rate: float = 0.001,
        batch_size: int | str = 128,
        max_epochs: int = 150,
        early_stopping_patience: int = 20,
        random_state: int = 42,
        mortality_loss_weight: float = 0.0,
        preserve_observed_values: bool = True,
    ):
        self.architecture = architecture
        self.strategy = strategy
        self.latent_dimension = latent_dimension
        self.hidden_dimensions = hidden_dimensions
        self.corruption_rate = corruption_rate
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.random_state = random_state
        self.mortality_loss_weight = mortality_loss_weight
        self.preserve_observed_values = preserve_observed_values

    def fit(self, X, y=None):
        self.architecture_ = str(self.architecture).lower()
        self.strategy_ = str(self.strategy).lower()
        if self.architecture_ == "none":
            self.feature_names_in_ = _feature_names(X)
            self.feature_names_out_ = list(self.feature_names_in_)
            self.n_iter_ = 0
            return self
        _validate_options(self.architecture_, self.strategy_, self.latent_dimension, self.corruption_rate)
        frame = _as_frame(X)
        self.feature_names_in_ = list(frame.columns)
        self.mask_columns_ = [column for column in frame if str(column).startswith("missing__")]
        self.data_columns_ = [column for column in frame if column not in self.mask_columns_]
        self.mask_indices_ = [self.feature_names_in_.index(column) for column in self.mask_columns_]
        self.data_indices_ = [self.feature_names_in_.index(column) for column in self.data_columns_]
        self.mask_to_data_indices_ = {}
        for mask_column in self.mask_columns_:
            source = str(mask_column)[len("missing__"):]
            self.mask_to_data_indices_[mask_column] = [
                index for index, column in enumerate(self.feature_names_in_)
                if column not in self.mask_columns_
                and (column == source or str(column).startswith(f"{source}_"))
            ]
        matrix = frame.to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("Autoencoder input contains non-finite values after preprocessing")

        latent = int(self.latent_dimension)
        hidden = tuple(int(value) for value in self.hidden_dimensions)
        if not hidden or any(value < 1 for value in hidden):
            raise ValueError("autoencoder.hidden_dimensions must contain positive integers")
        if latent >= matrix.shape[1]:
            raise ValueError("Autoencoder latent_dimension must be smaller than input width")
        self.latent_dimension_ = latent
        # Symmetric decoder around the bottleneck. MLPRegressor provides the
        # train-fitted estimator and deterministic CPU execution used by HPC.
        hidden_layers = tuple([*hidden, latent, *reversed(hidden)])
        training_input = matrix.copy()
        if self.dropout:
            if not 0 <= float(self.dropout) < 1:
                raise ValueError("autoencoder.dropout must be in [0, 1)")
            rng = np.random.default_rng(self.random_state + 17)
            eligible = np.ones(matrix.shape, dtype=bool)
            if self.mask_indices_:
                eligible[:, self.mask_indices_] = False
            training_input[(rng.random(matrix.shape) < float(self.dropout)) & eligible] = 0.0
        if self.architecture_ in {"denoising", "masked", "miwae"} and self.corruption_rate:
            rng = np.random.default_rng(self.random_state)
            eligible = np.ones(matrix.shape, dtype=bool)
            if self.mask_indices_:
                eligible[:, self.mask_indices_] = False
            corruption = (rng.random(matrix.shape) < float(self.corruption_rate)) & eligible
            training_input[corruption] = 0.0

        targets = matrix
        if self.architecture_ == "supervised":
            if y is None:
                raise ValueError("supervised autoencoder requires the benchmark target")
            target_matrix = _target_matrix(y)
            weight = float(self.mortality_loss_weight)
            if weight <= 0:
                raise ValueError("supervised autoencoder mortality_loss_weight must be positive")
            targets = np.column_stack([matrix, target_matrix * np.sqrt(weight)])

        self.model_ = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            activation="relu",
            solver="adam",
            learning_rate_init=float(self.learning_rate),
            batch_size=self.batch_size,
            max_iter=int(self.max_epochs),
            early_stopping=len(frame) >= 30,
            validation_fraction=0.15,
            n_iter_no_change=int(self.early_stopping_patience),
            random_state=int(self.random_state),
        )
        self.model_.fit(training_input, targets)
        self.n_iter_ = int(self.model_.n_iter_)
        self.training_loss_ = float(self.model_.loss_)

        if self.strategy_ == "latent":
            self.feature_names_out_ = [f"AE_latent_{index + 1}" for index in range(latent)]
        elif self.strategy_ == "hybrid":
            self.feature_names_out_ = [*self.feature_names_in_, *[f"AE_latent_{index + 1}" for index in range(latent)]]
        else:
            self.feature_names_out_ = list(self.feature_names_in_)
        return self

    def transform(self, X):
        frame = _as_frame(X, self.feature_names_in_)
        if self.architecture_ == "none":
            return frame
        matrix = frame.to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("Autoencoder transform input contains non-finite values")
        reconstructed = self.model_.predict(matrix)[:, : len(self.feature_names_in_)]
        latent = _hidden_activation(matrix, self.model_, self.latent_dimension_)

        if self.strategy_ == "latent":
            output = latent
        elif self.strategy_ == "hybrid":
            output = np.column_stack([matrix, latent])
        else:
            output = matrix.copy()
            if self.mask_indices_:
                # missing__feature is 1 when observed and 0 when missing.
                for mask_column, mask_index in zip(self.mask_columns_, self.mask_indices_):
                    missing = matrix[:, mask_index] < 0.5
                    data_indices = self.mask_to_data_indices_.get(mask_column, [])
                    for data_index in data_indices:
                        output[missing, data_index] = reconstructed[missing, data_index]
            elif not self.preserve_observed_values:
                output = reconstructed
        return pd.DataFrame(output, columns=self.feature_names_out_, index=frame.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_)


def _validate_options(architecture, strategy, latent_dimension, corruption_rate):
    if architecture not in {"standard", "denoising", "masked", "supervised", "miwae"}:
        raise ValueError(f"Unsupported autoencoder architecture: {architecture}")
    if strategy not in {"imputation", "latent", "hybrid"}:
        raise ValueError(f"Unsupported autoencoder strategy: {strategy}")
    if latent_dimension is None or int(latent_dimension) < 1:
        raise ValueError("Autoencoder latent_dimension must be positive")
    if not 0 <= float(corruption_rate) < 1:
        raise ValueError("Autoencoder corruption_rate must be in [0, 1)")


def _feature_names(X, fallback=None):
    if isinstance(X, pd.DataFrame):
        return list(X.columns)
    if fallback is not None:
        return list(fallback)
    return [f"feature_{index}" for index in range(np.asarray(X).shape[1])]


def _as_frame(X, columns=None):
    if isinstance(X, pd.DataFrame):
        return X.copy()
    names = _feature_names(X, columns)
    return pd.DataFrame(X, columns=names)


def _target_matrix(y):
    series = pd.Series(y).reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=float).reshape(-1, 1)
    categories = {value: index for index, value in enumerate(sorted(series.dropna().unique(), key=str))}
    encoded = np.zeros((len(series), len(categories)), dtype=float)
    for row, value in enumerate(series):
        if value in categories:
            encoded[row, categories[value]] = 1.0
    return encoded


def _hidden_activation(X, model, latent_dimension):
    activation = np.asarray(X, dtype=float)
    # With hidden layers [h1, h2, latent, h2, h1], the latent activation is
    # produced by the third weight matrix (index 2).
    latent_layer = (len(model.coefs_) - 2) // 2
    for layer, (weights, bias) in enumerate(zip(model.coefs_, model.intercepts_)):
        activation = activation @ weights + bias
        if layer < len(model.coefs_) - 1:
            activation = np.maximum(activation, 0.0)
        if layer == latent_layer:
            break
    return activation[:, :latent_dimension]
