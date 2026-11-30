# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml.from_trees: decision trees and ensembles (scikit-learn, XGBoost, LightGBM) -> integer model -> hardware.

Chain under test: framework model -> TreeEnsemble (float reference in the framework's comparison arithmetic) ->
QuantizedTrees (integer thresholds and leaves, NumPy reference) -> generated module (Python) -> RTL (Verilator).
XGBoost and LightGBM tests are skipped when the library is not installed.
"""

import importlib.util
from pathlib import Path

import pytest

from siliconize.frontend import compile_file
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.tools import find_verilator, lint, simulate
from siliconize.verilog import emit_verilog

np = pytest.importorskip("numpy")
sk = pytest.importorskip("sklearn")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import datasets, trees  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
LEAF_EXACT = 24          # leaf_bits at which the leaf rounding cannot change a class: isolates the comparisons


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"_trees_test_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _data(n=300, classes=3, seed=0, integer=False, task="classifier"):
    rng = np.random.RandomState(seed)
    x = rng.randn(n, 5) * 3 + np.arange(5)
    if integer:
        x = np.rint(x * 2)
    score = x[:, 0] - x[:, 1] + 0.7 * x[:, 2] * (x[:, 3] > x[:, 3].mean())
    if task == "regressor":
        return x, score + 0.1 * rng.randn(n)
    cuts = np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1])
    return x, np.searchsorted(cuts, score)


def _models():
    """name -> (factory(), task)"""
    from sklearn import ensemble, tree
    out = {
        "dt_clf": (lambda: tree.DecisionTreeClassifier(max_depth=4, random_state=0), "classifier"),
        "dt_reg": (lambda: tree.DecisionTreeRegressor(max_depth=4, random_state=0), "regressor"),
        "rf_clf": (lambda: ensemble.RandomForestClassifier(6, max_depth=4, random_state=0), "classifier"),
        "rf_reg": (lambda: ensemble.RandomForestRegressor(6, max_depth=4, random_state=0), "regressor"),
        "et_clf": (lambda: ensemble.ExtraTreesClassifier(6, max_depth=4, random_state=0), "classifier"),
        "gb_clf": (lambda: ensemble.GradientBoostingClassifier(n_estimators=6, max_depth=2, random_state=0), "classifier"),
        "gb_reg": (lambda: ensemble.GradientBoostingRegressor(n_estimators=6, max_depth=2, random_state=0), "regressor"),
    }
    if importlib.util.find_spec("xgboost"):
        import xgboost
        out["xgb_clf"] = (lambda: xgboost.XGBClassifier(n_estimators=5, max_depth=3, random_state=0), "classifier")
        out["xgb_reg"] = (lambda: xgboost.XGBRegressor(n_estimators=5, max_depth=3, random_state=0), "regressor")
    if importlib.util.find_spec("lightgbm"):
        import lightgbm
        kw = dict(n_estimators=5, num_leaves=6, min_child_samples=5, random_state=0, verbose=-1)
        out["lgbm_clf"] = (lambda: lightgbm.LGBMClassifier(**kw), "classifier")
        out["lgbm_reg"] = (lambda: lightgbm.LGBMRegressor(**kw), "regressor")
    return out


MODELS = _models()
CLASS_COUNTS = [2, 3]


def _fit(name, classes=3, seed=0, integer=False):
    factory, task = MODELS[name]
    x, y = _data(classes=classes, seed=seed, integer=integer, task=task)
    return factory().fit(x, y), x, y, task


def _framework_scores(model, x):
    """The framework's own raw scores (before argmax / link), for comparison with TreeEnsemble.scores."""
    name = type(model).__name__
    if name.startswith("XGB"):
        return np.asarray(model.get_booster().predict(__import__("xgboost").DMatrix(x), output_margin=True))
    if name.startswith("LGBM"):
        return np.asarray(model.booster_.predict(x, raw_score=True))
    if hasattr(model, "decision_function") and "Boosting" in name:
        return np.asarray(model.decision_function(x))
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x))
    return np.asarray(model.predict(x))


# -- the float reference reproduces the framework ------------------------------------------------------------------
@pytest.mark.parametrize("classes", CLASS_COUNTS)
@pytest.mark.parametrize("name", sorted(MODELS))
def test_float_reference_matches_framework(name, classes):
    model, x, y, task = _fit(name, classes)
    if task == "regressor" and classes != CLASS_COUNTS[0]:
        pytest.skip("regression has no classes")
    ens = ml.trees.ensemble_from_model(model, x)
    s = ens.scores(x)
    ref = _framework_scores(model, x).reshape(len(x), -1)
    if name.startswith("XGB") and task == "classifier" and classes > 2:
        s = s - s.min(axis=1, keepdims=True)                      # constant per-class offsets are dropped
        ref = ref - ref.min(axis=1, keepdims=True)
    np.testing.assert_allclose(s, ref, atol=1e-5)
    pred = ens.predict(x)
    if task == "classifier":
        labels = np.array(ens.class_labels)
        assert (labels[pred] == model.predict(x)).all()
    else:
        np.testing.assert_allclose(pred, model.predict(x), atol=1e-5)


# -- integer model: the comparisons are exact, the leaves are fixed point ---------------------------------------
@pytest.mark.parametrize("name", sorted(MODELS))
def test_integer_model_equals_framework_on_dequantized_inputs(name):
    """With enough leaf bits the integer model is the framework's prediction on the dequantized inputs, everywhere."""
    model, x, y, task = _fit(name, 3)
    qt = ml.from_trees(model, x, leaf_bits=LEAF_EXACT)
    rng = np.random.RandomState(1)
    lo, hi = x.min(axis=0), x.max(axis=0)
    probe = np.vstack([x, rng.uniform(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo), size=(400, x.shape[1]))])
    deq = qt.dequantize_input(qt.quantize_input(probe))
    got = qt.predict_int(probe)
    if task == "classifier":
        labels = np.array(qt.ensemble.class_labels)
        assert (labels[got] == model.predict(deq)).all()
    else:
        np.testing.assert_allclose(got, model.predict(deq), atol=2 * qt.leaf_scale * len(qt.trees) + 1e-9)


@pytest.mark.parametrize("name", [n for n in sorted(MODELS) if MODELS[n][1] == "classifier"])
def test_every_threshold_boundary(name):
    """Dequantized inputs straddling every threshold of the model: q <= T is exactly the framework's comparison."""
    model, x, y, _ = _fit(name, 3)
    qt = ml.from_trees(model, x, leaf_bits=LEAF_EXACT)
    ens = qt.ensemble
    rng = np.random.RandomState(2)
    rows = []
    for t in ens.trees:
        for f, th, left in zip(t.feature, t.threshold, t.left):
            if left < 0:
                continue
            g = qt.offsets[f] + np.arange(256) * qt.scales[f]
            near = np.argsort(np.abs(g - th))[:3]
            for q in near:
                row = x[rng.randint(len(x))].copy()
                row[f] = g[q]
                rows.append(row)
    rows = np.array(rows)
    labels = np.array(ens.class_labels)
    assert (labels[qt.predict_int(rows)] == model.predict(qt.dequantize_input(qt.quantize_input(rows)))).all()


@pytest.mark.parametrize("name", sorted(n for n in MODELS if n.startswith(("dt", "xgb", "lgbm", "rf"))))
def test_integer_features_at_thresholds_exact(name):
    """Integer-valued inputs are kept exactly (scale 1): inputs equal to a threshold and far outside the training
    range give the framework's own prediction on the raw values (<= for scikit-learn / LightGBM, < for XGBoost)."""
    model, x, y, task = _fit(name, 3, integer=True)
    qt = ml.from_trees(model, x, leaf_bits=LEAF_EXACT)
    assert (qt.scales == 1).all() and (qt.offsets == np.rint(qt.offsets)).all()
    ens = qt.ensemble
    grid = np.arange(x.min() - 8, x.max() + 9)                      # every integer value, also beyond the training range
    rows = np.array([np.full(x.shape[1], v) for v in grid], dtype=np.float64)
    rng = np.random.RandomState(3)
    rows = np.vstack([rows] + [np.where(rng.rand(*x.shape) < 0.5, np.rint(x), rng.choice(grid, size=x.shape))
                               for _ in range(2)])
    got = qt.predict_int(rows)
    if task == "classifier":
        assert (np.array(ens.class_labels)[got] == model.predict(rows)).all()
    else:
        np.testing.assert_allclose(got, model.predict(rows), atol=2 * qt.leaf_scale * len(qt.trees) + 1e-9)
    # a real threshold of the model sits on the integer grid (xgboost: x < 3; scikit-learn: x <= 2.5) and is hit
    thr = {(f, t) for tr in ens.trees for f, t, l in zip(tr.feature, tr.threshold, tr.left) if l >= 0}
    assert thr and any(float(t) == np.rint(t) or abs(t * 2 - np.rint(t * 2)) < 1e-6 for _, t in thr)


def test_strict_vs_nonstrict_comparison_differs_at_the_threshold():
    """The rule is real: a tree 'x < 3' and a tree 'x <= 3' put the input 3 on different sides."""
    from siliconize.ml.trees import QuantizedTrees, Tree, TreeEnsemble

    value = np.array([[0.0], [1.0], [2.0]])
    for strict, expected in ((False, 1.0), (True, 2.0)):
        t = Tree([0, -2, -2], [3.0, 0, 0], [1, -1, -1], [2, -1, -1], value)
        ens = TreeEnsemble([t], 1, 1, np.zeros(1), "regressor", "test", strict=strict)
        qt = trees.quantize_trees(ens, np.array([[0.0], [8.0]]), leaf_bits=8)
        assert float(ens.predict([[3.0]])[0]) == expected
        assert qt.predict_int([[3.0]])[0] == pytest.approx(expected, abs=qt.leaf_scale)
        assert isinstance(qt, QuantizedTrees)


def test_float32_inputs_scikit_learn_compares_in_float32():
    """scikit-learn casts inputs to float32: the integer threshold follows that arithmetic, not float64."""
    from sklearn.tree import DecisionTreeClassifier

    x = np.array([[0.1], [0.2], [0.3], [0.4]])
    model = DecisionTreeClassifier(max_depth=1).fit(x, [0, 0, 1, 1])
    t = model.tree_.threshold[0]
    ens = ml.trees.ensemble_from_model(model, x)
    probe = np.array([[np.float64(np.float32(t))], [np.nextafter(np.float64(np.float32(t)), 1)]])
    assert (ens.predict(probe) == model.predict(probe)).all()


def test_input_range_covers_thresholds_so_far_outside_inputs_are_right():
    from sklearn.tree import DecisionTreeClassifier

    x = np.arange(10.0).reshape(-1, 1)
    model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(x, [0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    qt = ml.from_trees(model, x[:5], leaf_bits=12)               # calibration data covers only part of the thresholds
    far = np.array([[-100.0], [100.0], [4.0], [7.0]])
    assert (qt.predict_int(far) == model.predict(far)).all()


# -- agreement on raw (not dequantized) inputs -----------------------------------------------------------------------
@pytest.mark.parametrize("name", ["rf", "gb", "xgb", "lgbm"])
def test_iris_agreement_on_raw_inputs(name):
    """Iris is measured on a 0.1 cm grid: the inputs are quantized exactly, so the integer model agrees with the framework
    on the raw features (not just the dequantized ones), including inputs that sit on a threshold."""
    from sklearn import ensemble

    x_train, y_train, x_test, y_test = datasets.iris_split()
    if name == "rf":
        model = ensemble.RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0)
    elif name == "gb":
        model = ensemble.GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=0)
    elif name == "xgb":
        xgboost = pytest.importorskip("xgboost")
        model = xgboost.XGBClassifier(n_estimators=5, max_depth=2, random_state=0)
    else:
        lightgbm = pytest.importorskip("lightgbm")
        model = lightgbm.LGBMClassifier(n_estimators=5, max_depth=2, num_leaves=4, min_child_samples=3, verbose=-1)
    model.fit(x_train, y_train)
    qt = ml.from_trees(model, x_train)
    assert np.allclose(qt.scales, 0.1)
    for x in (x_train, x_test):
        r = trees.evaluate(qt, x, np.zeros(len(x), int), model.predict)
        assert r["agreement"] == 1.0 and r["leaf_only_agreement"] == 1.0


@pytest.mark.parametrize("leaf_bits", [4, 6, 10])
def test_leaf_rounding_error_is_bounded(leaf_bits):
    model, x, y, _ = _fit("gb_reg")
    qt = ml.from_trees(model, x, leaf_bits=leaf_bits)
    deq = qt.dequantize_input(qt.quantize_input(x))
    err = np.abs(qt.predict_int(x) - model.predict(deq))
    assert err.max() <= (len(qt.ensemble.trees) + 1) * qt.leaf_scale / 2 + 1e-9


# -- errors ------------------------------------------------------------------------------------------------------------
def test_nan_input_is_rejected():
    model, x, _, _ = _fit("rf_clf")
    qt = ml.from_trees(model, x)
    bad = x[:2].copy()
    bad[0, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        qt.quantize_input(bad)
    with pytest.raises(ValueError, match="NaN"):
        ml.from_trees(model, np.vstack([x, bad]))


def test_generated_module_rejects_nan(tmp_path):
    model, x, _, _ = _fit("rf_clf")
    mod = _load(ml.from_trees(model, x).write(tmp_path / "forest.py", "forest"))
    with pytest.raises(ValueError, match="NaN"):
        mod.quantize_input([float("nan")] * x.shape[1])


def test_unsupported_models():
    from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier

    x, y = _data()
    with pytest.raises(trees.UnsupportedModel, match="HistGradientBoosting"):
        ml.from_trees(HistGradientBoostingClassifier(max_iter=3).fit(x, y), x)
    with pytest.raises(trees.UnsupportedModel, match="AdaBoost"):
        ml.from_trees(AdaBoostClassifier(n_estimators=3).fit(x, y), x)
    with pytest.raises(trees.UnsupportedModel, match="multi-output"):
        ml.from_trees(DecisionTreeClassifier(max_depth=2).fit(x, np.c_[y, y]), x)
    with pytest.raises(trees.UnsupportedModel, match="not a scikit-learn"):
        ml.from_trees(object(), x)
    with pytest.raises(ValueError, match="input_bits"):
        ml.from_trees(DecisionTreeClassifier(max_depth=2).fit(x, y), x, input_bits=20)
    assert issubclass(trees.UnsupportedModel, ml.UnsupportedLayer)


def test_gradient_boosting_with_custom_init_is_rejected():
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    x, y = _data(classes=2)
    model = GradientBoostingClassifier(n_estimators=3, init=LogisticRegression(), random_state=0).fit(x, y)
    with pytest.raises(trees.UnsupportedModel, match="init"):
        ml.from_trees(model, x)


@pytest.mark.skipif(not importlib.util.find_spec("xgboost"), reason="xgboost not installed")
def test_xgboost_unsupported_options():
    import xgboost

    x, y = _data(classes=2)
    with pytest.raises(trees.UnsupportedModel, match="objective"):
        ml.from_trees(xgboost.XGBRegressor(n_estimators=2, objective="count:poisson").fit(x, np.abs(y)), x)
    with pytest.raises(trees.UnsupportedModel, match="gbtree only"):
        ml.from_trees(xgboost.XGBClassifier(n_estimators=2, booster="dart", rate_drop=0.5).fit(x, y).get_booster(), x)
    with pytest.raises(trees.UnsupportedModel, match="num_parallel_tree"):
        ml.from_trees(xgboost.XGBClassifier(n_estimators=2, num_parallel_tree=2).fit(x, y), x)
    with pytest.raises(trees.UnsupportedModel, match="categorical"):
        ml.from_trees(xgboost.XGBClassifier(n_estimators=2, enable_categorical=True, tree_method="hist",
                                            feature_types=["c"] + ["q"] * 4).fit(np.abs(np.rint(x)), y), np.abs(np.rint(x)))


@pytest.mark.skipif(not importlib.util.find_spec("xgboost"), reason="xgboost not installed")
def test_xgboost_nan_trained_model_is_converted_but_nan_input_rejected():
    """Missing-value defaults are never used: the hardware has no NaN, the host helper refuses it."""
    import xgboost

    x, y = _data(classes=2)
    x = x.copy()
    x[::7, 2] = np.nan
    model = xgboost.XGBClassifier(n_estimators=3, max_depth=3).fit(x, y)
    with pytest.raises(ValueError, match="NaN"):
        ml.from_trees(model, x)                                    # the calibration data must be complete
    qt = ml.from_trees(model, np.nan_to_num(x))
    with pytest.raises(ValueError, match="NaN"):
        qt.quantize_input(x)


@pytest.mark.skipif(not importlib.util.find_spec("lightgbm"), reason="lightgbm not installed")
def test_lightgbm_unsupported_options():
    import lightgbm

    x, y = _data(classes=2)
    xi = np.abs(np.rint(x)).astype(int)
    cat = lightgbm.LGBMClassifier(n_estimators=2, min_child_samples=3, verbose=-1, min_data_per_group=3,
                                  cat_smooth=1, max_cat_to_onehot=1).fit(xi, y, categorical_feature=[0, 1])
    with pytest.raises(trees.UnsupportedModel, match="categorical"):
        ml.from_trees(cat, xi.astype(float))
    zero = lightgbm.LGBMClassifier(n_estimators=2, min_child_samples=3, verbose=-1, zero_as_missing=True).fit(xi, y)
    with pytest.raises(trees.UnsupportedModel, match="zero_as_missing"):
        ml.from_trees(zero, xi.astype(float))
    with pytest.raises(trees.UnsupportedModel, match="objective"):
        ml.from_trees(lightgbm.LGBMRegressor(n_estimators=2, objective="poisson", verbose=-1).fit(x, np.abs(y)), x)


# -- the generated module -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["rf_clf", "gb_clf", "rf_reg", "xgb_clf", "lgbm_clf", "lgbm_reg"])
@pytest.mark.parametrize("classes", CLASS_COUNTS)
def test_generated_module_equals_integer_model(tmp_path, name, classes):
    if name not in MODELS:
        pytest.skip(f"{name}: library not installed")
    if MODELS[name][1] == "regressor" and classes != 2:
        pytest.skip("regression has no classes")
    model, x, y, task = _fit(name, classes)
    qt = ml.from_trees(model, x)
    mod = _load(qt.write(tmp_path / "net.py", "net"))
    rng = np.random.RandomState(5)
    q = np.vstack([rng.randint(0, 256, size=(300, x.shape[1])), np.zeros(x.shape[1], int),
                   np.full(x.shape[1], 255), qt.quantize_input(x)])
    scores = qt.scores_int(q)
    for row, s in zip(q, scores):
        out = mod.net([int(v) for v in row])
        if task == "regressor":
            assert out == s[0]
        elif qt.ensemble.n_outputs == 1:
            assert out == (s[0], int(s[0] > 0))
        else:
            assert out == ([int(v) for v in s], int(np.argmax(s)))
    # host helpers: predict() == predict_int() on raw features
    pred = [mod.predict(list(map(float, r))) for r in x[:40]]
    np.testing.assert_allclose(pred, qt.predict_int(x[:40]))


def test_output_modes_and_names(tmp_path):
    model, x, _, _ = _fit("rf_clf")
    qt = ml.from_trees(model, x)
    cls = _load(qt.write(tmp_path / "a.py", "a", outputs="class"))
    sc = _load(qt.write(tmp_path / "b.py", "b", outputs="scores"))
    row = [int(v) for v in qt.quantize_input(x[:1])[0]]
    assert cls.a(row) == int(np.argmax(qt.scores_int([row])[0]))
    assert sc.b(row) == [int(v) for v in qt.scores_int([row])[0]]
    with pytest.raises(ValueError, match="outputs"):
        qt.write(tmp_path / "c.py", "c", outputs="logits")
    with pytest.raises(ValueError, match="public function"):
        qt.write(tmp_path / "d.py", "_d")


def _simulate(tmp_path, path, vectors=400):
    hw, compiler = compile_file(path)
    assert hw.warnings == []
    inputs, _ = generate_inputs(hw, vectors, seed=11)
    outputs = golden_outputs(getattr(compiler.module, hw.name), hw, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(hw))
    (tmp_path / "v.hex").write_text(vector_file(hw, inputs, outputs))
    (tmp_path / "tb.v").write_text(emit_testbench(hw, len(inputs), "v.hex"))
    assert lint(tmp_path, "d.v", hw.name).ok
    result = simulate(tmp_path, "d.v", "tb.v", hw.name, "verilator")
    assert result.ok, result.output[-2000:]
    return hw


@needs_sim
@pytest.mark.parametrize("name", ["rf_clf", "gb_clf", "xgb_clf", "lgbm_reg"])
def test_generated_forest_rtl_simulation(tmp_path, name):
    """A small forest from the framework: Python = IR = Verilator RTL (lint clean)."""
    if name not in MODELS:
        pytest.skip(f"{name}: library not installed")
    model, x, _, _ = _fit(name, 3 if "gb" not in name else 2)
    path = ml.from_trees(model, x).write(tmp_path / "forest.py", "forest")
    hw = _simulate(tmp_path, path)
    assert [str(n.attrs["type"]) for n in hw.inputs] == ["UInt[8]"] * x.shape[1]


def test_committed_example_runs_and_matches_its_integer_model():
    mod = _load(ROOT / "examples" / "ml" / "iris_forest_fpga.py")
    correct = sum(mod.predict(f) == label for f, label in mod.EXAMPLES)
    assert correct / len(mod.EXAMPLES) > 0.85
    for f, _ in mod.EXAMPLES:
        scores, cls = mod.iris_forest(mod.quantize_input(f))
        assert cls == max(range(3), key=lambda j: (scores[j], -j))


@needs_sim
def test_committed_example_hardware_simulation(tmp_path):
    hw = _simulate(tmp_path, ROOT / "examples" / "ml" / "iris_forest_fpga.py")
    assert [str(n.attrs["type"]) for n in hw.inputs] == ["UInt[8]"] * 4
