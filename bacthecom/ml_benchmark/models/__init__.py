"""Model registry for the benchmark package."""

from __future__ import annotations

from dataclasses import replace

from .dummy import get_dummy_specs
from .logistic import get_logistic_spec
from .random_forest import get_random_forest_spec
from .catboost_model import get_catboost_spec
from .lightgbm_model import get_lightgbm_spec
from .xgboost_model import get_xgboost_spec
from .elastic_net import get_elastic_net_spec
from .neural_network import get_neural_network_spec
from .svm import get_svm_spec


def get_model_registry():
    specs = []
    specs.extend(get_dummy_specs())
    logistic = get_logistic_spec()
    catboost = get_catboost_spec()
    lightgbm = get_lightgbm_spec()
    specs.append(logistic)
    specs.append(replace(logistic, name="logistic_calibrated"))
    specs.append(replace(logistic, name="logistic_qcut_only"))
    random_forest = get_random_forest_spec()
    specs.append(random_forest)
    specs.append(replace(random_forest, name="random_forest_calibrated"))
    specs.append(catboost)
    specs.append(replace(catboost, name="catboost_calibrated"))
    specs.append(lightgbm)
    specs.append(replace(lightgbm, name="lightgbm_calibrated"))
    specs.append(replace(lightgbm, name="lightgbm_qcut_only"))
    xgboost = get_xgboost_spec()
    specs.append(xgboost)
    specs.append(replace(xgboost, name="xgboost_calibrated"))
    specs.append(get_elastic_net_spec())
    neural_network = get_neural_network_spec()
    specs.append(neural_network)
    specs.append(replace(neural_network, name="neural_network_calibrated"))
    svm = get_svm_spec()
    specs.append(svm)
    specs.append(replace(svm, name="svm_calibrated"))
    return {spec.name: spec for spec in specs}
