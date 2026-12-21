"""Portable prediction wrappers for saved benchmark pipelines and cascades."""
from dataclasses import dataclass
from pathlib import Path
import json
import joblib
import numpy as np


@dataclass
class EndpointModel:
    pipeline: object
    input_features: list
    classes: list
    training_classes: list
    threshold: float | None

    def predict_proba(self, X):
        local = self.pipeline.predict_proba(X.loc[:, self.input_features])
        probabilities = np.zeros((len(X), len(self.classes)))
        for i, label in enumerate(self.training_classes):
            probabilities[:, self.classes.index(label)] = local[:, i]
        return probabilities

    def predict(self, X):
        proba = self.predict_proba(X)
        indexes = ((proba[:, 1] >= self.threshold).astype(int) if self.threshold is not None
                   else proba.argmax(axis=1))
        return np.asarray(self.classes)[indexes]


@dataclass
class CascadeModel:
    gate: EndpointModel
    endpoint: EndpointModel
    negative_label: str

    def predict_proba(self, X):
        passed = self.gate.predict_proba(X)[:, 1] >= self.gate.threshold
        probabilities = np.zeros((len(X), len(self.endpoint.classes)))
        probabilities[:, self.endpoint.classes.index(self.negative_label)] = 1
        if passed.any():
            probabilities[passed] = self.endpoint.predict_proba(X.loc[passed])
        return probabilities

    def predict(self, X):
        passed = self.gate.predict_proba(X)[:, 1] >= self.gate.threshold
        predicted = np.full(len(X), self.negative_label, dtype=object)
        if passed.any():
            predicted[passed] = self.endpoint.predict(X.loc[passed])
        return predicted


def export_prediction_model(folder, pipeline=None):
    folder = Path(folder)
    summary = json.loads((folder / 'summary.json').read_text())
    provenance = json.loads((folder / 'benchmark_provenance.json').read_text())
    classes = summary.get('classes', [summary.get('negative_label', '0'), summary.get('positive_label', '1')])
    classes = [str(c) for c in classes]
    model = EndpointModel(pipeline if pipeline is not None else joblib.load(folder / 'pipeline.joblib'),
                          provenance['input_features'], classes,
                          provenance.get('training_classes', classes), summary.get('threshold'))
    joblib.dump(model, folder / 'model.joblib')
    (folder / 'model_metadata.json').write_text(json.dumps({
        'model_file': 'model.joblib', 'pipeline_file': 'pipeline.joblib',
        'input_kind': 'raw_predictor_dataframe', 'input_features': model.input_features,
        'classes': classes, 'training_classes': model.training_classes, 'threshold': model.threshold,
        'usage': "model = joblib.load(path); model.predict(X); model.predict_proba(X)",
        'note': 'Requires compatible mepram/sklearn/estimator packages. Uses fitted preprocessing; do not fit again.'}, indent=2))
    return model
