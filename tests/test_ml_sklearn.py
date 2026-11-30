# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""scikit-learn front end (siliconize.ml.from_sklearn): imported float graph == estimator, int model ~ predict."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import siliconize.ml as ml
from siliconize.ml.datasets import iris_split
from siliconize.ml.sklearn_frontend import graph_from_sklearn

sk = pytest.importorskip("sklearn")
from sklearn import linear_model, svm  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.neural_network import MLPClassifier, MLPRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CLASSIFIERS = {
    "logreg": lambda: linear_model.LogisticRegression(max_iter=1000),
    "linearsvc": lambda: svm.LinearSVC(max_iter=20000),
    "ridgeclf": lambda: linear_model.RidgeClassifier(),
    "sgdclf": lambda: linear_model.SGDClassifier(random_state=0, max_iter=2000),
    "perceptron": lambda: linear_model.Perceptron(random_state=0),
    "mlp_relu": lambda: MLPClassifier((8,), max_iter=2000, random_state=0),
    "mlp_identity": lambda: MLPClassifier((6,), activation="identity", max_iter=2000, random_state=0),
}
REGRESSORS = {
    "linreg": linear_model.LinearRegression,
    "ridge": lambda: linear_model.Ridge(alpha=0.1),
    "lasso": lambda: linear_model.Lasso(alpha=0.001),
    "elasticnet": lambda: linear_model.ElasticNet(alpha=0.001),
    "sgdreg": lambda: linear_model.SGDRegressor(random_state=0, max_iter=5000, tol=None),
    "mlpreg": lambda: MLPRegressor(hidden_layer_sizes=(8,), max_iter=3000, random_state=0),
}


def _classifier_data(binary=False):
    x_train, y_train, x_test, y_test = iris_split()
    x, y = np.vstack([x_train, x_test]), np.concatenate([y_train, y_test])
    if binary:
        keep = y != 0
        x, y = x[keep], y[keep]
    return x, y


@pytest.mark.parametrize("name", CLASSIFIERS)
@pytest.mark.parametrize("binary", [False, True])
def test_classifier(name, binary):
    x, y = _classifier_data(binary)
    est = CLASSIFIERS[name]().fit(x, y)
    qm = ml.from_sklearn(est, x)
    labels = np.asarray(est.classes_)
    assert np.array_equal(labels[qm.float_graph.predict(x)], est.predict(x))     # the float import is exact
    assert qm.float_graph.class_names == labels.tolist() and qm.float_graph.ends_with_argmax
    assert np.mean(labels[qm.predict_int(x)] == est.predict(x)) >= 0.95
    out = qm.float_graph.forward(x)
    assert out.shape == (len(x), 2 if binary else 3)
    if hasattr(est, "decision_function"):
        z = est.decision_function(x)
        if binary:
            assert np.allclose(out[:, 1] - out[:, 0], z) and np.allclose(out[:, 0], -out[:, 1])
        else:
            assert np.allclose(out, z)


@pytest.mark.parametrize("binary", [False, True])
def test_mlp_classifier_logits(binary):
    x, y = _classifier_data(binary)
    est = MLPClassifier((8,), max_iter=2000, random_state=0).fit(x, y)
    out = graph_from_sklearn(est).forward(x)
    z = np.maximum(x @ est.coefs_[0] + est.intercepts_[0], 0) @ est.coefs_[1] + est.intercepts_[1]
    if binary:                                    # one logistic output: class 1 iff the logit is > 0
        assert np.allclose(out[:, 1] - out[:, 0], z[:, 0])
        assert np.array_equal(out.argmax(1) == 1, z[:, 0] > 0)
    else:
        assert np.allclose(out, z)


def test_binary_tie_goes_to_class_zero():
    est = linear_model.LogisticRegression().fit(*_classifier_data(True))
    est.coef_ = np.zeros_like(est.coef_)
    est.intercept_ = np.zeros_like(est.intercept_)
    graph = graph_from_sklearn(est)
    x = np.zeros((1, 4))
    assert est.classes_[graph.predict(x)[0]] == est.predict(x)[0] == 1     # index 0 = the first label
    assert graph.class_names == [1, 2]


@pytest.mark.parametrize("name", REGRESSORS)
@pytest.mark.parametrize("multi", [False, True])
def test_regressor(name, multi):
    if multi and name == "sgdreg":
        pytest.skip("SGDRegressor is single-output")
    rng = np.random.RandomState(0)
    x = rng.uniform(-3, 3, size=(300, 4))
    y = x @ rng.randn(4, 2) + [1.0, -2.0] + 0.01 * rng.randn(300, 2)
    y = y if multi else y[:, 0]
    if name == "mlpreg":
        y = y / 5
    est = REGRESSORS[name]().fit(x, y)
    qm = ml.from_sklearn(est, x)
    ref = est.predict(x).reshape(len(x), -1)
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-8)
    assert qm.float_graph.class_names is None and not qm.float_graph.ends_with_argmax
    err = np.abs(qm.logits_float(x) - ref).max()
    assert err < 0.05 * max(np.abs(ref).max(), 1.0), err


@pytest.mark.parametrize("scaler", [StandardScaler, MinMaxScaler])
def test_pipeline_folds_scaler(scaler):
    x_train, y_train, x_test, _ = iris_split()
    pipe = make_pipeline(scaler(), MLPClassifier((8,), max_iter=2000, random_state=0)).fit(x_train, y_train)
    qm = ml.from_sklearn(pipe, x_train)
    assert any("folded" in n for n in qm.float_graph.notes)
    assert np.array_equal(qm.float_graph.predict(x_test), pipe.predict(x_test))     # raw features in
    assert np.mean(qm.predict_int(x_test) == pipe.predict(x_test)) >= 0.95
    reg = make_pipeline(scaler(), linear_model.Ridge()).fit(x_train, x_train[:, 0] * 2)
    assert np.allclose(ml.from_sklearn(reg, x_train).float_graph.forward(x_test)[:, 0], reg.predict(x_test))


def test_string_labels_are_recorded(tmp_path):
    x, y = _classifier_data()
    est = linear_model.LogisticRegression(max_iter=1000).fit(x, np.array(["a", "b", "c"])[y])
    qm = ml.from_sklearn(est, x)
    path = tmp_path / "m.py"
    qm.write(path, "m")
    assert "CLASS_NAMES = ['a', 'b', 'c']" in path.read_text()
    assert np.mean(est.classes_[qm.predict_int(x)] == est.predict(x)) >= 0.95


def test_errors():
    x, y = _classifier_data()
    cases = [
        (MLPClassifier((4,), activation="tanh", max_iter=300, random_state=0).fit(x, y), "tanh"),
        (MLPClassifier((4,), activation="logistic", max_iter=300, random_state=0).fit(x, y), "logistic"),
        (make_pipeline(StandardScaler(), StandardScaler(), linear_model.Ridge()).fit(x, y), "one scaler"),
        (make_pipeline(PCA(2), linear_model.Ridge()).fit(x, y), "PCA"),
        (KNeighborsClassifier().fit(x, y), "not supported yet"),
    ]
    for est, message in cases:
        with pytest.raises(ml.UnsupportedLayer, match=message):
            ml.from_sklearn(est, x)
    pipe = make_pipeline(StandardScaler(), linear_model.Ridge()).fit(x, y)
    with pytest.raises(ml.UnsupportedLayer, match="normalize"):
        ml.from_sklearn(pipe, x, normalize=(x.mean(0), x.std(0)))
    with pytest.raises(ml.UnsupportedLayer, match="raw features"):
        ml.from_sklearn(DecisionTreeClassifier(max_depth=3).fit(x, y), x, normalize=(x.mean(0), x.std(0)))


def test_tree_models_go_to_from_trees():
    x, y = _classifier_data()
    est = DecisionTreeClassifier(max_depth=3, random_state=0).fit(x, y)
    qt = ml.from_sklearn(est, x)
    assert isinstance(qt, ml.QuantizedTrees)
    assert np.array_equal(qt.predict_int(x), ml.from_trees(est, x).predict_int(x))
