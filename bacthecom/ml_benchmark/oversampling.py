"""Training-fold-only SMOTENC support for mixed numeric/categorical inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


class MixedTypeImputer(BaseEstimator, TransformerMixin):
    """Impute mixed columns while retaining a DataFrame for SMOTENC."""

    def __init__(
        self,
        numeric_columns,
        categorical_columns,
        numeric_strategy="median",
        max_feature_missing_fraction=None,
    ):
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.numeric_strategy = numeric_strategy
        self.max_feature_missing_fraction = max_feature_missing_fraction

    def fit(self, X, y=None):
        available = list(X.columns) if isinstance(X, pd.DataFrame) else list(
            self.numeric_columns
        ) + list(self.categorical_columns)
        if self.max_feature_missing_fraction is not None:
            threshold = float(self.max_feature_missing_fraction)
            if not 0 <= threshold <= 1:
                raise ValueError("max_feature_missing_fraction must be between 0 and 1.")
            missing = pd.DataFrame(X, columns=available).isna().mean()
            self.dropped_missing_features_ = [
                column for column in available if missing[column] > threshold
            ]
        else:
            self.dropped_missing_features_ = []
        dropped = set(self.dropped_missing_features_)
        self.feature_columns_ = [
            column for column in available if column not in dropped
        ]
        self.numeric_columns_ = [
            column for column in self.numeric_columns
            if column in self.feature_columns_
        ]
        self.categorical_columns_ = [
            column for column in self.categorical_columns
            if column in self.feature_columns_
        ]
        self.numeric_fill_ = {}
        self.numeric_imputer_ = None
        if self.numeric_strategy in {"mice", "missforest"} and self.numeric_columns_:
            estimator = None
            if self.numeric_strategy == "missforest":
                estimator = RandomForestRegressor(
                    n_estimators=100, max_features="sqrt", min_samples_leaf=2,
                    n_jobs=1, random_state=42,
                )
            self.numeric_imputer_ = IterativeImputer(
                estimator=estimator,
                initial_strategy="median",
                max_iter=10,
                random_state=42,
                skip_complete=self.numeric_strategy == "missforest",
                keep_empty_features=True,
            )
            self.numeric_imputer_.fit(X[self.numeric_columns_].apply(pd.to_numeric, errors="coerce"))
        elif self.numeric_strategy not in {"mean", "median"}:
            raise ValueError(f"Unsupported SMOTENC numeric imputation: {self.numeric_strategy}")
        self.categorical_fill_ = {}
        for column in self.numeric_columns_:
            values = pd.to_numeric(X[column], errors="coerce")
            fill = values.mean() if self.numeric_strategy == "mean" else values.median()
            self.numeric_fill_[column] = 0.0 if pd.isna(fill) else fill
        for column in self.categorical_columns_:
            values = X[column].dropna()
            self.categorical_fill_[column] = values.mode().iloc[0] if not values.empty else "__missing__"
        return self

    def transform(self, X):
        result = X.loc[:, self.feature_columns_].copy()
        if self.numeric_imputer_ is not None:
            numeric = self.numeric_imputer_.transform(
                result[self.numeric_columns_].apply(pd.to_numeric, errors="coerce")
            )
            result.loc[:, self.numeric_columns_] = numeric
        else:
            for column, value in self.numeric_fill_.items():
                result[column] = pd.to_numeric(result[column], errors="coerce").fillna(value)
        for column, value in self.categorical_fill_.items():
            result[column] = result[column].where(result[column].notna(), value).astype(object)
        return result


class AdaptiveSMOTENC(BaseEstimator):
    """Choose a valid neighbor count from each fit partition's minority size."""

    def __init__(self, categorical_columns, sampling_strategy="auto", k_neighbors=5, random_state=42):
        self.categorical_columns = categorical_columns
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit_resample(self, X, y):
        from imblearn.over_sampling import SMOTENC

        categorical_columns = [
            column for column in self.categorical_columns if column in X.columns
        ]
        if not categorical_columns:
            raise ValueError(
                "SMOTENC requires at least one categorical predictor after "
                "missingness filtering."
            )
        counts = pd.Series(y).value_counts()
        if len(counts) < 2 or int(counts.min()) < 2:
            raise ValueError("SMOTENC needs at least two samples in every target class in each training fold")
        neighbors = min(int(self.k_neighbors), int(counts.min()) - 1)
        original_index = list(X.index) if isinstance(X, pd.DataFrame) else list(range(len(X)))
        origin_positions = {
            label: np.flatnonzero(np.asarray(y) == label)
            for label in pd.unique(y)
        }

        class TrackingSMOTENC(SMOTENC):
            def _make_samples(inner_self, X_class, y_dtype, y_type, nn_data, nn_num,
                              n_samples, step_size=1.0, y=None):
                random_state = check_random_state(inner_self.random_state)
                state = random_state.get_state()
                X_new, y_new = super(TrackingSMOTENC, inner_self)._make_samples(
                    X_class, y_dtype, y_type, nn_data, nn_num, n_samples,
                    step_size=step_size, y=y,
                )
                replay = np.random.RandomState()
                replay.set_state(state)
                sample_indices = replay.randint(low=0, high=nn_num.size, size=n_samples)
                steps = step_size * replay.uniform(size=n_samples)[:, np.newaxis]
                rows = np.floor_divide(sample_indices, nn_num.shape[1])
                cols = np.mod(sample_indices, nn_num.shape[1])
                class_positions = origin_positions[y_type]
                if not hasattr(inner_self, "lineage_"):
                    inner_self.lineage_ = []
                for row, col, step in zip(rows, cols, steps[:, 0]):
                    inner_self.lineage_.append({
                        "source_position_a": int(class_positions[row]),
                        "source_position_b": int(class_positions[nn_num[row, col]]),
                        "interpolation_fraction": float(step),
                        "target": y_type,
                    })
                return X_new, y_new

        sampler = TrackingSMOTENC(
            categorical_features=categorical_columns,
            sampling_strategy=self.sampling_strategy,
            k_neighbors=neighbors,
            random_state=self.random_state,
        )
        resampled_X, resampled_y = sampler.fit_resample(X, y)
        if isinstance(resampled_X, pd.DataFrame):
            generated = resampled_X.iloc[len(X):].reset_index(drop=True)
        else:
            generated = pd.DataFrame(resampled_X[len(X):], columns=X.columns)
        lineage = getattr(sampler, "lineage_", [])
        if len(generated) != len(lineage):
            raise RuntimeError("SMOTENC generated rows do not match captured source lineage")
        y_array = np.asarray(resampled_y)[len(X):]
        rows = []
        for number, (sample, source) in enumerate(zip(generated.to_dict("records"), lineage), start=1):
            pos_a, pos_b = source["source_position_a"], source["source_position_b"]
            rows.append({
                "synthetic_episode_id": f"synthetic_{number:06d}",
                "synthetic_target": y_array[number - 1],
                "source_row_index_a": original_index[pos_a],
                "source_row_index_b": original_index[pos_b],
                "source_target": source["target"],
                "interpolation_fraction": source["interpolation_fraction"],
                **{f"feature::{name}": value for name, value in sample.items()},
            })
        ledger_columns = [
            "synthetic_episode_id", "synthetic_target", "source_row_index_a",
            "source_row_index_b", "source_target", "interpolation_fraction",
            *[f"feature::{column}" for column in X.columns],
        ]
        self.synthetic_episodes_ = pd.DataFrame(rows, columns=ledger_columns)
        if isinstance(X, pd.DataFrame):
            synthetic_index = [f"SMOTENC_{i:06d}" for i in range(1, len(generated) + 1)]
            resampled_index = [*X.index, *synthetic_index]
            # Reassigning a DataFrame's index through its constructor aligns
            # on the old index and fills the new synthetic labels with NaNs.
            # Set labels positionally after SMOTENC has preserved row order.
            if isinstance(resampled_X, pd.DataFrame):
                resampled_X = resampled_X.copy()
                resampled_X.columns = X.columns
                resampled_X.index = [*X.index, *synthetic_index]
            else:
                resampled_X = pd.DataFrame(
                    resampled_X,
                    columns=X.columns,
                    index=resampled_index,
                )
            if isinstance(resampled_y, pd.Series):
                # Resamplers may retain the old target index even though the
                # synthetic feature rows now carry new labels. Align by row
                # position so downstream pandas operations cannot introduce
                # missing targets for synthetic examples.
                resampled_y = pd.Series(
                    resampled_y.to_numpy(),
                    index=resampled_index,
                    name=resampled_y.name,
                )
        return resampled_X, resampled_y
