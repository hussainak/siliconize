# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""scikit-learn estimator -> ModelGraph, by reading the fitted attributes (``coef_``, ``coefs_``, ...).

Dispatch is on the estimator type (``_IMPORTERS``); add a type there to support another family.

Supported:

* ``MLPClassifier`` / ``MLPRegressor`` with ``activation`` "relu" or "identity" (Dense + ReLU).
* Linear classifiers ``LogisticRegression``, ``LinearSVC``, ``RidgeClassifier``, ``SGDClassifier``,
  ``Perceptron``: ``coef_`` / ``intercept_`` -> Dense -> Argmax. For every one of them ``predict`` is the argmax
  of ``decision_function`` (one-vs-rest and multinomial alike).
* Linear regressors ``LinearRegression``, ``Ridge``, ``Lasso``, ``ElasticNet``, ``SGDRegressor``: one Dense.
* ``Pipeline([StandardScaler | MinMaxScaler, estimator])``: the scaler is folded into the first Dense.

**Binary classifiers** have one score ``z`` (decision function, or the MLP's single logistic output, whose class is 1
iff ``z > 0``). It becomes two logits ``[-z/2, +z/2]``: the first-maximum argmax gives class 1 iff ``z > 0``,
exactly like ``predict`` (ties go to class 0). The logit scale is half the score scale.

The hardware returns the class *index*; the labels (``estimator.classes_``) are recorded on the graph and written
to the generated module as ``CLASS_NAMES`` (``CLASS_NAMES[index]`` is the label).
"""

from __future__ import annotations

import numpy as np

from .graph import Argmax, Dense, ModelGraph, ReLU, UnsupportedLayer

_LINEAR_CLASSIFIERS = ("LogisticRegression", "LinearSVC", "RidgeClassifier", "SGDClassifier", "Perceptron")
_LINEAR_REGRESSORS = ("LinearRegression", "Ridge", "Lasso", "ElasticNet", "SGDRegressor")


def _classifier_head(est, weight, bias):
    """Last Dense of a classifier (``weight`` is (scores, in)) and the class labels."""
    weight = np.atleast_2d(np.asarray(weight, np.float64))
    bias = np.reshape(np.asarray(bias, np.float64), -1)
    classes = np.asarray(est.classes_).tolist()
    if weight.shape[0] == 1:
        if len(classes) != 2:
            raise UnsupportedLayer(f"{type(est).__name__}: one score row for {len(classes)} classes is not supported")
        weight, bias = np.vstack([-weight[0] / 2, weight[0] / 2]), np.array([-bias[0] / 2, bias[0] / 2])
    elif weight.shape[0] != len(classes):
        raise UnsupportedLayer(f"{type(est).__name__}: {weight.shape[0]} score rows for {len(classes)} classes "
                               "(multilabel models are not supported)")
    return Dense(weight, bias), classes


def _graph(layers, n_in, name, classes=None):
    if classes is not None:
        layers = layers + [Argmax()]
    return ModelGraph(layers, n_in, f"scikit-learn {name}", class_names=classes)


def _linear_classifier(est):
    dense, classes = _classifier_head(est, est.coef_, est.intercept_)
    return _graph([dense], dense.in_features, type(est).__name__, classes)


def _linear_regressor(est):
    coef = np.atleast_2d(np.asarray(est.coef_, np.float64))
    bias = np.broadcast_to(np.asarray(est.intercept_, np.float64).reshape(-1), (coef.shape[0],))
    return _graph([Dense(coef, bias)], coef.shape[1], type(est).__name__)


def _mlp(est):
    name = type(est).__name__
    if est.activation not in ("relu", "identity"):
        raise UnsupportedLayer(f"{name}: activation {est.activation!r} is not supported (use 'relu' or 'identity')")
    classifier = hasattr(est, "classes_")
    if classifier and est.out_activation_ == "logistic" and est.coefs_[-1].shape[1] != 1:
        raise UnsupportedLayer(f"{name}: multilabel classification is not supported")
    layers, classes, last = [], None, len(est.coefs_) - 1
    for i, (w, b) in enumerate(zip(est.coefs_, est.intercepts_)):
        if i == last and classifier:
            dense, classes = _classifier_head(est, w.T, b)
        else:
            dense = Dense(w.T, b)
        layers.append(dense)
        if i < last and est.activation == "relu":
            layers.append(ReLU())
    return _graph(layers, est.coefs_[0].shape[0], name, classes)


def _scaler_as_normalization(step):
    """(mean, std) with ``(x - mean) / std`` equal to the fitted scaler."""
    name = type(step).__name__
    if name == "StandardScaler":
        n = step.n_features_in_
        mean = step.mean_ if step.with_mean else np.zeros(n)
        std = step.scale_ if step.with_std else np.ones(n)
        return np.asarray(mean, np.float64), np.asarray(std, np.float64)
    if name == "MinMaxScaler":               # x' = x * scale_ + min_  ==  (x - (-min_/scale_)) / (1/scale_)
        return -step.min_ / step.scale_, 1.0 / step.scale_
    raise UnsupportedLayer(f"Pipeline step {name!r} is not supported (only a StandardScaler or MinMaxScaler "
                           "before the estimator)")


def _pipeline(est):
    *pre, final = [s for _, s in est.steps]
    if len(pre) > 1:
        raise UnsupportedLayer(f"a Pipeline may hold one scaler followed by the estimator ({len(pre)} steps before it)")
    graph = _import(final)
    if pre:
        graph = graph.fold_input_normalization(*_scaler_as_normalization(pre[0]))
    return graph


_IMPORTERS = {
    **dict.fromkeys(_LINEAR_CLASSIFIERS, _linear_classifier),
    **dict.fromkeys(_LINEAR_REGRESSORS, _linear_regressor),
    "MLPClassifier": _mlp,
    "MLPRegressor": _mlp,
    "Pipeline": _pipeline,
}


def _import(est):
    name = type(est).__name__
    importer = _IMPORTERS.get(name)
    if importer is None:
        raise UnsupportedLayer(f"scikit-learn estimator {name} is not supported yet; supported: "
                               + ", ".join(sorted(_IMPORTERS)))
    return importer(est)


def graph_from_sklearn(estimator) -> ModelGraph:
    """Fitted estimator (or ``Pipeline`` of a scaler and an estimator) -> :class:`ModelGraph`."""
    return _import(estimator)
