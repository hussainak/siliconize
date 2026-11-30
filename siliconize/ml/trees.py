# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Decision trees and tree ensembles -> integer-only siliconize Python -> hardware (``siliconize.ml.from_trees``).

    qt = siliconize.ml.from_trees(model, calib_x)        # sklearn tree / forest / gradient boosting, XGBoost, LightGBM
    qt.predict_int(x_test)                           # integer model, NumPy reference
    qt.write("iris_forest_fpga.py", top_name="iris_forest")

A tree is a set of comparators (``x[f] <= t``) and a leaf select, which maps well to an FPGA. The model is
turned into an *integer* model in two steps (docs/ML.md, "Decision trees and ensembles"):

* inputs: per feature ``q = clamp(floor((x - offset) / scale + 1/2), 0, 2**input_bits - 1)``, with the range
  covering the calibration data and every threshold of the feature (so inputs beyond the calibration range still
  fall on the right side of each threshold). Features measured on a decimal grid (integers, 0.1 cm, ...) keep that grid as the scale (exact);
* thresholds: the integer ``T`` such that ``q <= T`` is *exactly* the framework's comparison on the dequantized
  input (``<=`` for scikit-learn / LightGBM, ``<`` for XGBoost, in the framework's own float32 or float64
  arithmetic). Comparisons that are decided by the integer range are removed from the tree.

Leaf values become integers of one common scale (``leaf_bits``); the scores are exact integer sums, and the
class is the first argmax (or ``score > 0`` for a single-score binary model).
"""

from __future__ import annotations

import json
import keyword
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..types import HWType, type_for_range
from .codegen import _ARGMAX, _fmt_list, _type_name
from .graph import UnsupportedLayer

__all__ = ["Tree", "TreeEnsemble", "QuantizedTrees", "UnsupportedModel", "from_trees", "quantize_trees",
           "ensemble_from_model", "evaluate", "finish"]


OUTPUT_MODES = ("both", "scores", "class")


class UnsupportedModel(UnsupportedLayer):
    """A tree model (or one of its options) the hardware flow cannot represent exactly."""


# -- float model --------------------------------------------------------------------------------------------------
@dataclass
class Tree:
    """One binary tree in sklearn's array layout. ``left[i] == -1`` marks a leaf; ``value[i]`` is its output vector."""

    feature: list
    threshold: list
    left: list
    right: list
    value: np.ndarray            # (nodes, n_outputs), used on leaves

    def leaves(self, x, goes_left):
        """Leaf node of every row of ``x`` (rows, features); ``goes_left(values, thresholds)`` is the comparison."""
        feature, thr = np.asarray(self.feature), np.asarray(self.threshold, dtype=np.float64)
        left, right = np.asarray(self.left), np.asarray(self.right)
        node = np.zeros(len(x), dtype=np.int64)
        while True:
            active = left[node] >= 0
            if not active.any():
                return node
            n = node[active]
            v = x[active, feature[n]]
            node[active] = np.where(goes_left(v, thr[n]), left[n], right[n])


@dataclass
class TreeEnsemble:
    """A trained ensemble: the scores are ``base + sum of the trees' leaf vectors`` (for a forest the leaves already
    hold the average's share, ``value / n_trees``).

    ``kind``: ``"classifier"`` (``n_outputs`` class scores, class = first argmax; ``n_outputs == 1``: a binary model
    whose class is ``score > 0``) or ``"regressor"`` (one output). ``strict``: the split is ``x < t`` (XGBoost) instead
    of ``x <= t``. ``x_dtype`` / ``t_dtype``: the float type the framework compares in (scikit-learn and XGBoost use
    float32 inputs; scikit-learn thresholds are float64, XGBoost's float32).
    """

    trees: list
    n_features: int
    n_outputs: int
    base: np.ndarray
    kind: str
    source: str
    strict: bool = False
    x_dtype: type = np.float64
    t_dtype: type = np.float64
    class_labels: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def goes_left(self, v, t):
        """The framework's comparison of feature values ``v`` with thresholds ``t`` (both float64 arrays)."""
        v = np.asarray(v, dtype=np.float64).astype(self.x_dtype).astype(np.float64)
        t = np.asarray(t, dtype=np.float64).astype(self.t_dtype).astype(np.float64)
        return v < t if self.strict else v <= t

    def scores(self, x) -> np.ndarray:
        """Float reference: ``(rows, n_outputs)`` scores of the framework's own arithmetic on ``x``."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        out = np.tile(self.base.astype(np.float64), (len(x), 1))
        for tree in self.trees:
            out += tree.value[tree.leaves(x, self.goes_left)]
        return out

    def classes(self, scores) -> np.ndarray:
        """Class index from the scores (first argmax, or ``score > 0`` for a single-score model)."""
        if self.n_outputs == 1:
            return (scores[:, 0] > 0).astype(np.int64)
        return np.argmax(scores, axis=1)

    def predict(self, x) -> np.ndarray:
        """Class index (classifier) or value (regressor) of the float model."""
        s = self.scores(x)
        return self.classes(s) if self.kind == "classifier" else s[:, 0]


# -- importers ----------------------------------------------------------------------------------------------------
def _sk_tree(est, scale: float = 1.0, column: int | None = None, n_columns: int = 1) -> Tree:
    t = est.tree_
    if t.value.shape[1] != 1:
        raise UnsupportedModel("multi-output trees are not supported (one target per model)")
    v = np.asarray(t.value[:, 0, :], dtype=np.float64)
    if getattr(est, "n_classes_", None) is not None and est.__class__.__name__.endswith("Classifier"):
        v = v / v.sum(axis=1, keepdims=True)                        # counts (older scikit-learn) or fractions
    if column is not None:                                          # gradient boosting: one tree feeds one score
        full = np.zeros((len(v), n_columns))
        full[:, column] = v[:, 0]
        v = full
    return Tree(list(t.feature), list(t.threshold), list(t.children_left), list(t.children_right), v * scale)


def _from_sklearn(model, calib_x) -> TreeEnsemble:
    from sklearn import tree
    from sklearn.ensemble import _forest, _gb

    name = type(model).__name__
    classifier = hasattr(model, "classes_")
    if getattr(model, "n_outputs_", 1) != 1:
        raise UnsupportedModel("multi-output models are not supported (one target per model)")
    n_features = int(model.n_features_in_)
    common = dict(n_features=n_features, x_dtype=np.float32, t_dtype=np.float64, source=f"scikit-learn {name}")
    labels = [c.item() if hasattr(c, "item") else c for c in model.classes_] if classifier else []
    if isinstance(model, tree.BaseDecisionTree):
        n_out = len(labels) if classifier else 1
        return TreeEnsemble([_sk_tree(model)], n_outputs=n_out, base=np.zeros(n_out),
                            kind="classifier" if classifier else "regressor", class_labels=labels, **common)
    if isinstance(model, _forest.BaseForest):
        n = len(model.estimators_)
        n_out = len(labels) if classifier else 1
        return TreeEnsemble([_sk_tree(e, 1.0 / n) for e in model.estimators_], n_outputs=n_out,
                            base=np.zeros(n_out), kind="classifier" if classifier else "regressor",
                            class_labels=labels, notes=[f"average of {n} trees (the sum is used: same argmax)"],
                            **common)
    if isinstance(model, _gb.BaseGradientBoosting):
        est = np.asarray(model.estimators_)                          # (stages, K)
        k = est.shape[1]
        trees = [_sk_tree(e, model.learning_rate, c, k) for row in est for c, e in enumerate(row)]
        ens = TreeEnsemble(trees, n_outputs=k, base=np.zeros(k), kind="classifier" if classifier else "regressor",
                           class_labels=labels, **common)
        ens.base = _boosting_base(model, ens, calib_x, classifier)
        return ens
    raise UnsupportedModel(f"scikit-learn {name} is not a supported tree model (decision trees, random forests, "
                           "extra trees and gradient boosting are; HistGradientBoosting, AdaBoost, Bagging are not)")


def _boosting_base(model, ens: TreeEnsemble, calib_x, classifier: bool) -> np.ndarray:
    """The initial raw score of scikit-learn gradient boosting: what the model returns minus the trees' sum."""
    init = getattr(model, "init_", None)
    if isinstance(init, str) and init == "zero":
        return np.zeros(ens.n_outputs)
    if init is not None and not type(init).__name__.startswith("Dummy"):
        raise UnsupportedModel(f"gradient boosting with init={type(init).__name__} is not supported (only the default)")
    rows = np.atleast_2d(np.asarray(calib_x, dtype=np.float64))[:8]
    raw = np.asarray(model.decision_function(rows) if classifier else model.predict(rows), dtype=np.float64)
    raw = raw.reshape(len(rows), -1) - ens.scores(rows)
    if not np.allclose(raw, raw[0], atol=1e-6):
        raise UnsupportedModel("gradient boosting init score is not constant")
    return raw[0]


def _xgb_trees(dump: str, index_of, out_col: int, n_columns: int) -> Tree:
    node = json.loads(dump)
    feature, thr, left, right, value = [], [], [], [], []

    def add(n) -> int:
        i = len(feature)
        feature.append(-2), thr.append(0.0), left.append(-1), right.append(-1), value.append(np.zeros(n_columns))
        if "leaf" in n:
            value[i][out_col] = n["leaf"]
        else:
            feature[i], thr[i] = index_of(n["split"]), float(n["split_condition"])
            kids = {c["nodeid"]: c for c in n["children"]}
            left[i] = add(kids[n["yes"]])
            right[i] = add(kids[n["no"]])
        return i

    add(node)
    return Tree(feature, thr, left, right, np.array(value))


def _from_xgboost(model) -> TreeEnsemble:
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    cfg = json.loads(booster.save_config())["learner"]
    gb = cfg["gradient_booster"]
    if gb.get("name") != "gbtree":
        raise UnsupportedModel(f"XGBoost booster {gb.get('name')!r} is not supported (gbtree only)")
    dart = gb.get("dart_train_param", {})
    if float(dart.get("rate_drop", 0)) > 0 or int(dart.get("one_drop", 0)):
        raise UnsupportedModel("XGBoost dart with dropout (weighted trees) is not supported (gbtree only)")
    if int(gb["gbtree_model_param"].get("num_parallel_tree", 1)) != 1:
        raise UnsupportedModel("XGBoost num_parallel_tree > 1 is not supported")
    types = booster.feature_types or []
    if any(t == "c" for t in types):
        raise UnsupportedModel("XGBoost categorical features are not supported")
    objective = cfg["objective"]["name"]
    param = cfg["learner_model_param"]
    n_features = int(param["num_feature"])
    num_class = max(int(param.get("num_class", 0)), 1)
    base = [float(v) for v in str(param["base_score"]).strip("[]").split(",")]   # XGBoost 3: one per class
    names = booster.feature_names

    def index_of(name: str) -> int:
        if names and name in names:
            return names.index(name)
        return int(name[1:])                                         # "f3" of a model without feature names

    if objective in ("reg:squarederror", "reg:linear"):
        kind, n_out, base_vec = "regressor", 1, np.array(base[:1])
    elif objective == "binary:logistic":
        kind, n_out, base_vec = "classifier", 1, np.array([np.log(base[0] / (1.0 - base[0]))])
    elif objective in ("multi:softprob", "multi:softmax"):
        kind, n_out, base_vec = "classifier", num_class, np.array(base * num_class if len(base) == 1 else base)
        base_vec = base_vec - base_vec.min()                         # a constant for every class: same argmax, dropped
    else:
        raise UnsupportedModel(f"XGBoost objective {objective!r} is not supported (reg:squarederror, binary:logistic, "
                               "multi:softprob / multi:softmax are)")
    try:
        best = model.best_iteration                                  # early stopping: predict() stops there
        booster = booster[: best + 1]
    except (AttributeError, ValueError):
        pass
    trees = [_xgb_trees(d, index_of, i % n_out if n_out > 1 else 0, n_out)
             for i, d in enumerate(booster.get_dump(dump_format="json"))]
    labels = [c.item() if hasattr(c, "item") else c for c in model.classes_] if hasattr(model, "classes_") else \
        (list(range(max(n_out, 2))) if kind == "classifier" else [])
    return TreeEnsemble(trees, n_features, n_out, base_vec, kind, "XGBoost " + objective, strict=True,
                        x_dtype=np.float32, t_dtype=np.float32, class_labels=labels)


def _lgb_tree(info: dict, n_columns: int, out_col: int) -> Tree:
    feature, thr, left, right, value = [], [], [], [], []

    def add(n) -> int:
        i = len(feature)
        feature.append(-2), thr.append(0.0), left.append(-1), right.append(-1), value.append(np.zeros(n_columns))
        if "leaf_value" in n:
            if "leaf_coeff" in n or "leaf_features" in n:
                raise UnsupportedModel("LightGBM linear trees are not supported")
            value[i][out_col] = n["leaf_value"]
        else:
            if n["decision_type"] != "<=":
                raise UnsupportedModel(f"LightGBM categorical split (decision_type {n['decision_type']!r}) is not supported")
            if n.get("missing_type") == "Zero":
                raise UnsupportedModel("LightGBM zero_as_missing is not supported (a 0 input would take the default branch)")
            feature[i], thr[i] = int(n["split_feature"]), float(n["threshold"])
            left[i] = add(n["left_child"])
            right[i] = add(n["right_child"])
        return i

    add(info["tree_structure"])
    return Tree(feature, thr, left, right, np.array(value))


def _from_lightgbm(model) -> TreeEnsemble:
    booster = model.booster_ if hasattr(model, "booster_") else model
    d = booster.dump_model()
    objective = str(d["objective"]).split()[0]
    k = int(d["num_tree_per_iteration"])
    if objective == "binary":
        kind, n_out = "classifier", 1
    elif objective in ("multiclass", "multiclassova"):
        kind, n_out = "classifier", k
    elif objective in ("regression", "regression_l2", "regression_l1", "huber", "fair", "quantile", "mape") \
            and "sqrt" not in str(d["objective"]):
        kind, n_out = "regressor", 1
    else:
        raise UnsupportedModel(f"LightGBM objective {d['objective']!r} is not supported (regression, binary, multiclass)")
    trees = [_lgb_tree(t, n_out, i % n_out if n_out > 1 else 0) for i, t in enumerate(d["tree_info"])]
    labels = [c.item() if hasattr(c, "item") else c for c in model.classes_] if hasattr(model, "classes_") else \
        (list(range(max(n_out, 2))) if kind == "classifier" else [])
    return TreeEnsemble(trees, int(d["max_feature_idx"]) + 1, n_out, np.zeros(n_out), kind, "LightGBM " + d["objective"],
                        class_labels=labels)


def is_tree_model(model) -> bool:
    """A model `ensemble_from_model` takes (a scikit-learn tree, forest or gradient boosting, XGBoost, LightGBM)."""
    root = type(model).__module__.split(".")[0]
    if root in ("xgboost", "lightgbm"):
        return True
    if root != "sklearn":
        return False
    from sklearn import tree
    from sklearn.ensemble import _forest, _gb

    return isinstance(model, (tree.BaseDecisionTree, _forest.BaseForest, _gb.BaseGradientBoosting))


def ensemble_from_model(model, calib_x=None) -> TreeEnsemble:
    """Float :class:`TreeEnsemble` of a scikit-learn, XGBoost or LightGBM tree model."""
    root = type(model).__module__.split(".")[0]
    if root == "sklearn":
        return _from_sklearn(model, calib_x)
    if root == "xgboost":
        return _from_xgboost(model)
    if root == "lightgbm":
        return _from_lightgbm(model)
    raise UnsupportedModel(f"{type(model).__name__} is not a scikit-learn, XGBoost or LightGBM model")


# -- integer model ------------------------------------------------------------------------------------------------
@dataclass
class QuantizedTrees:
    """The integer model: input quantization, integer trees and leaf scale, plus the float reference it came from."""

    ensemble: TreeEnsemble
    input_bits: int
    offsets: np.ndarray
    scales: np.ndarray
    leaf_bits: int
    leaf_scale: float
    base: list                     # integer base score per output
    trees: list                    # ("leaf", [ints per output]) | ("if", feature, T, left, right): left iff q[feature] <= T
    ranges: list = field(default_factory=list)   # (lo, hi) of every score, from the integer trees

    @property
    def qmax(self) -> int:
        return (1 << self.input_bits) - 1

    # -- inputs
    def quantize_input(self, x) -> np.ndarray:
        """Float features (rows, n) -> the unsigned integers the hardware takes (NaN is rejected: no missing values)."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if np.isnan(x).any():
            raise ValueError("NaN input: missing values are not supported (the hardware has no default branch)")
        v = np.clip((x - self.offsets) / self.scales + 0.5, 0.0, float(self.qmax))
        return np.floor(v).astype(np.int64)

    def dequantize_input(self, q) -> np.ndarray:
        return self.offsets + np.asarray(q, dtype=np.float64) * self.scales

    # -- integer evaluation (an independent NumPy walk of the integer trees; the generated module must equal it)
    def scores_int(self, q) -> np.ndarray:
        q = np.atleast_2d(np.asarray(q, dtype=np.int64))
        out = np.tile(np.asarray(self.base, dtype=np.int64), (len(q), 1))
        for row, r in zip(q, out):
            for node in self.trees:
                while node[0] == "if":
                    node = node[3] if row[node[1]] <= node[2] else node[4]
                r += node[1]
        return out

    def predict_int(self, x) -> np.ndarray:
        """Class index (classifier) or real value (regressor: ``leaf_scale * score``) of the integer model on raw features."""
        s = self.scores_int(self.quantize_input(x))
        return self.ensemble.classes(s) if self.ensemble.kind == "classifier" else s[:, 0] * self.leaf_scale

    def n_comparators(self) -> int:
        def count(n):
            return 0 if n[0] == "leaf" else 1 + count(n[3]) + count(n[4])
        return sum(count(t) for t in self.trees)

    def write(self, path, top_name: str | None = None, outputs: str = "both", **kwargs):
        path = Path(path)
        top = top_name or path.stem.replace("-", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(generate_source(self, top, outputs=outputs, **kwargs))
        return path


def _input_ranges(ens: TreeEnsemble, calib_x, bits: int):
    """Per-feature (offset, scale): the range of the calibration data and the thresholds, one step of margin on each
    side (features whose calibration values all lie on a decimal grid 1, 0.1, ..., 1e-4, when the range fits: that grid is the
    scale, so the quantization is exact)."""
    x = np.atleast_2d(np.asarray(calib_x, dtype=np.float64))
    if x.shape[1] != ens.n_features:
        raise ValueError(f"calibration data has {x.shape[1]} features, the model expects {ens.n_features}")
    if np.isnan(x).any():
        raise ValueError("NaN in the calibration data: missing values are not supported")
    lo, hi = x.min(axis=0), x.max(axis=0)
    for t in ens.trees:
        f, th = np.asarray(t.feature), np.asarray(t.threshold, dtype=np.float64)
        inner = np.asarray(t.left) >= 0
        for j in np.unique(f[inner]):
            sel = th[inner & (f == j)]
            lo[j], hi[j] = min(lo[j], sel.min()), max(hi[j], sel.max())
    qmax = (1 << bits) - 1
    offsets, scales = np.zeros(ens.n_features), np.ones(ens.n_features)
    for j in range(ens.n_features):
        for k in range(5):                                           # data on a decimal grid (1, 0.1, ...): exact steps
            d = 10.0 ** -k
            on_grid = np.abs(x[:, j] / d - np.rint(x[:, j] / d)).max() < 1e-6
            if on_grid and np.ceil(hi[j] / d) + 1 - np.floor(lo[j] / d) <= qmax:
                scales[j], offsets[j] = d, np.floor(lo[j] / d) * d
                break
        else:
            if hi[j] > lo[j]:
                scales[j] = (hi[j] - lo[j]) / (qmax - 2)
                offsets[j] = lo[j] - scales[j]
            else:
                offsets[j] = lo[j] - 1.0
    return offsets, scales


def quantize_trees(ens: TreeEnsemble, calib_x, input_bits: int = 8, leaf_bits: int = 10) -> QuantizedTrees:
    """Integer model of ``ens``: inputs of ``input_bits`` bits, leaf values of ``leaf_bits`` bits (signed)."""
    if not 1 <= input_bits <= 16:
        raise ValueError("input_bits must be 1..16")
    if leaf_bits < 2:
        raise ValueError("leaf_bits must be at least 2")
    offsets, scales = _input_ranges(ens, calib_x, input_bits)
    qmax = (1 << input_bits) - 1
    grid = {}                                                        # feature -> dequantized value of every q

    def left_count(feature: int, t: float) -> int:
        """Number of q in 0..qmax that go left (the comparison is monotone in q)."""
        if feature not in grid:
            grid[feature] = offsets[feature] + np.arange(qmax + 1, dtype=np.float64) * scales[feature]
        return int(np.count_nonzero(ens.goes_left(grid[feature], np.full(qmax + 1, t))))

    bound = max([float(np.abs(ens.base).max())] + [float(np.abs(t.value).max()) for t in ens.trees] + [0.0])
    leaf_scale = bound / ((1 << (leaf_bits - 1)) - 1) if bound > 0 else 1.0
    base = [int(v) for v in np.rint(ens.base / leaf_scale)]

    def build(tree: Tree, i: int, lo: list, hi: list):
        if tree.left[i] < 0:
            return ("leaf", [int(v) for v in np.rint(tree.value[i] / leaf_scale)])
        f = tree.feature[i]
        T = left_count(f, tree.threshold[i]) - 1                     # left iff q <= T
        if T >= hi[f]:
            return build(tree, tree.left[i], lo, hi)                 # decided by the path above or the input range
        if T < lo[f]:
            return build(tree, tree.right[i], lo, hi)
        a, b = list(hi), list(lo)
        a[f], b[f] = T, T + 1
        left, right = build(tree, tree.left[i], lo, a), build(tree, tree.right[i], b, hi)
        return left if left == right else ("if", f, T, left, right)

    trees = []
    for t in ens.trees:
        node = build(t, 0, [0] * ens.n_features, [qmax] * ens.n_features)
        if node[0] == "leaf":                                        # a tree decided by the integer range: a constant
            base = [b + v for b, v in zip(base, node[1])]
        else:
            trees.append(node)
    qt = QuantizedTrees(ens, input_bits, offsets, scales, leaf_bits, leaf_scale, base, trees)
    qt.ranges = _score_ranges(qt)
    return qt


def _score_ranges(qt: QuantizedTrees) -> list:
    def span(n, c):
        if n[0] == "leaf":
            return n[1][c], n[1][c]
        a, b = span(n[3], c), span(n[4], c)
        return min(a[0], b[0]), max(a[1], b[1])

    out = []
    for c in range(qt.ensemble.n_outputs):
        s = [span(t, c) for t in qt.trees]
        out.append((qt.base[c] + sum(lo for lo, _ in s), qt.base[c] + sum(hi for _, hi in s)))
    return out


def from_trees(model, calib_x, input_bits: int = 8, leaf_bits: int = 10) -> QuantizedTrees:
    """Trained scikit-learn tree model, XGBoost or LightGBM model (or booster) -> :class:`QuantizedTrees`.

    ``calib_x`` (rows, features) fixes each input's range (with the thresholds' range); inputs beyond it are
    clamped, which keeps every comparison correct. Raises :class:`UnsupportedModel` for anything that cannot be
    represented exactly.
    """
    ens = ensemble_from_model(model, calib_x)
    return quantize_trees(ens, calib_x, input_bits, leaf_bits)


# -- code generation ----------------------------------------------------------------------------------------------
def _emit_tree(node, n_out: int, columns: list, indent: int, lines: list) -> None:
    pad = "    " * indent
    if node[0] == "leaf":
        for c in columns:
            lines.append(f"{pad}a{c} = {node[1][c]}")
        return
    _, f, T, left, right = node
    lines.append(f"{pad}if x[{f}] <= {T}:")
    _emit_tree(left, n_out, columns, indent + 1, lines)
    lines.append(f"{pad}else:")
    _emit_tree(right, n_out, columns, indent + 1, lines)


def _used_columns(node, n_out: int) -> list:
    leaves, stack = [], [node]
    while stack:
        n = stack.pop()
        if n[0] == "leaf":
            leaves.append(n[1])
        else:
            stack += [n[3], n[4]]
    return [c for c in range(n_out) if any(v[c] for v in leaves)]


def generate_source(qt: QuantizedTrees, top_name: str, outputs: str = "both", **kwargs) -> str:
    """Module text; the score types are the exact ones siliconize computes (rendered once, compiled, rendered again)."""
    import tempfile

    from ..frontend import compile_file

    src = _render(qt, top_name, outputs, None, **kwargs)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{top_name}.py"
        path.write_text(src)
        graph, _ = compile_file(path, top_name)
    exact = [node.type for _, node, _ in graph.outputs]
    return _render(qt, top_name, outputs, exact, **kwargs)


def _render(qt: QuantizedTrees, top_name: str, outputs: str, out_types, title: str | None = None,
            report: str | None = None, examples=None, class_names=None) -> str:
    ens = qt.ensemble
    clf = ens.kind == "classifier"
    if outputs not in OUTPUT_MODES:
        raise ValueError(f"outputs must be one of {OUTPUT_MODES}")
    if not clf:
        outputs = "scores"                                           # a regressor returns its value only
    if not top_name.isidentifier() or keyword.iskeyword(top_name) or top_name.startswith("_"):
        raise ValueError(f"{top_name!r} is not a valid public function name")
    n, k = ens.n_features, ens.n_outputs
    scalar = k == 1
    title = title or (f"{n}-input tree {'classifier' if clf else 'regressor'}")
    n_trees, n_cmp = len(qt.trees), qt.n_comparators()
    doc = [
        f"{title}: generated by siliconize.ml from a {ens.source} model. Do not edit by hand.",
        "",
        f"Model     : {len(ens.trees)} trees, {n_cmp} comparators after the integer rewrite ({n_trees} non-constant trees), "
        f"{n} features, {k} score{'s' if k != 1 else ''}",
    ]
    doc += [f"            ({note})" for note in ens.notes]
    doc += [
        f"Inputs    : x, {n} unsigned {qt.input_bits}-bit values (ports x_0..x_{n - 1}); "
        "x[i] = clamp(floor((feature_i - INPUT_OFFSETS[i]) / INPUT_SCALES[i] + 1/2), 0, "
        f"{qt.qmax})",
        "            Every threshold is an integer compare `x[i] <= T`, exactly the framework's comparison on the dequantized input.",
        f"Outputs   : the integer {'score' if scalar else 'scores'}{', then the class index' if clf and outputs == 'both' else ''}"
        "; a score's real value is LEAF_SCALE * score (a forest: the sum of the trees, not the average).",
        "            " + ("the class is the index of the first largest score." if clf and not scalar else
                          "the class is 1 when the score is positive." if clf else "the value is the score."),
        f"Arithmetic: {qt.leaf_bits}-bit leaf values of one scale, exact integer sums; no multipliers.",
        "",
        "The top function below is the hardware *and* its golden model:",
        "    python -m siliconize <this file> --lint --sim --synth spartan6",
    ]
    if report:
        doc += [""] + report.rstrip().splitlines()
    lines = ['"""' + "\n".join(doc).replace('"""', "'''") + '\n"""', "", "from siliconize import Array, SInt, UInt", ""]
    lines.append(f"INPUT_OFFSETS = {[float(v) for v in qt.offsets]!r}   # host side only")
    lines.append(f"INPUT_SCALES = {[float(v) for v in qt.scales]!r}")
    lines.append(f"LEAF_SCALE = {qt.leaf_scale!r}   # real value of one score step")
    if class_names is not None:
        lines.append("CLASS_NAMES = " + repr(list(class_names)))
    lines.append(_fmt_list("BASE", qt.base) + "   # initial score of every output")
    lines += ["", ""]

    # -- the top function ---------------------------------------------------------------------------------------
    score_types = out_types[:k] if out_types is not None and outputs != "class" else \
        [type_for_range(lo, hi) for lo, hi in qt.ranges]
    score_type = HWType(max(t.width for t in score_types), any(t.signed for t in score_types))
    rets, types = [], []
    if outputs in ("both", "scores"):
        rets.append("s0" if scalar else "[" + ", ".join(f"s{c}" for c in range(k)) + "]")
        types.append(_type_name(score_type) if scalar else f"Array[{_type_name(score_type)}, {k}]")
    if outputs in ("both", "class"):
        rets.append("c")
        types.append(_type_name(type_for_range(0, 1 if scalar else k - 1)))
    ret_ann = types[0] if len(types) == 1 else "tuple[" + ", ".join(types) + "]"
    body = [f"def {top_name}(x: Array[UInt[{qt.input_bits}], {n}]) -> {ret_ann}:"]
    body += [f"    s{c} = BASE[{c}]" for c in range(k)]
    for i, tree in enumerate(qt.trees):
        cols = _used_columns(tree, k)
        if not cols:
            continue
        body.append(f"    # tree {i}")
        _emit_tree(tree, k, cols, 1, body)
        body += [f"    s{c} = s{c} + a{c}" for c in cols]
    if clf and outputs != "scores":
        if scalar:
            body += ["    c = 0", "    if s0 > 0:", "        c = 1"]
        else:
            body += ["    c = _argmax([" + ", ".join(f"s{c}" for c in range(k)) + "])"]
    body.append("    return " + ", ".join(rets))
    if clf and outputs != "scores" and not scalar:
        lines += [_ARGMAX, "", ""]
    lines += body

    # -- host-side helpers (plain Python, never hardware) ---------------------------------------------------------
    pick = {"both": "out[1]", "class": "out", "scores": "out"}[outputs]
    lines += [
        "",
        "",
        "def quantize_input(features):",
        '    """Host side: float features -> the unsigned integers the hardware takes (NaN is rejected)."""',
        "    out = []",
        "    for f, offset, scale in zip(features, INPUT_OFFSETS, INPUT_SCALES):",
        "        if f != f:",
        '            raise ValueError("NaN input: missing values are not supported")',
        f"        out.append(int(min(max((f - offset) / scale + 0.5, 0.0), {float(qt.qmax)}) // 1))",
        "    return out",
        "",
        "",
        "def predict(features):",
        f'    """Host side: float features -> {"class index" if clf else "value"}, through the integer model above."""',
        f"    out = {top_name}(quantize_input(features))",
        ("    return " + pick) if clf else ("    return LEAF_SCALE * out" if scalar else "    return LEAF_SCALE * out[0]"),
    ]
    if examples is not None:
        xs, ys = examples
        xs = np.asarray(xs, dtype=np.float64)
        ys = [int(v) if clf else float(v) for v in np.asarray(ys).reshape(-1)]
        lines += ["", "", "# Held-out examples (float features, label) for the demo below; not hardware."]
        lines.append("EXAMPLES = [\n" + "\n".join(
            "    ([" + ", ".join(repr(float(v)) for v in row) + f"], {y!r})," for row, y in zip(xs, ys)) + "\n]")
    lines += ["", "", 'if __name__ == "__main__":']
    if examples is not None:
        show = "CLASS_NAMES[p]" if class_names is not None else "p"
        if clf:
            lines += [
                "    correct = 0",
                "    for i, (features, label) in enumerate(EXAMPLES):",
                f"        out = {top_name}(quantize_input(features))",
                "        p = predict(features)",
                "        correct += p == label",
                "        if i < 5:",
                f"            print(f\"{{features}} -> {{out}} -> {{{show}}} (label {{label}})\")",
                "    print(f\"integer model accuracy on {len(EXAMPLES)} held-out examples: {correct / len(EXAMPLES):.3f}\")",
            ]
        else:
            lines += [
                "    err = max(abs(predict(f) - y) for f, y in EXAMPLES)",
                "    print(f\"largest |error| on {len(EXAMPLES)} held-out examples: {err:.4g}\")",
            ]
    else:
        lines += [f"    print({top_name}([0] * {n}))"]
    return "\n".join(lines) + "\n"


# -- verification against the framework ---------------------------------------------------------------------------
def evaluate(qt: QuantizedTrees, x, y, framework_predict) -> dict:
    """Compare the integer model with the framework on held-out ``x`` (raw features).

    ``framework_predict(x)``: the framework's own prediction (class labels or values). Reports accuracy / error,
    the agreement on raw inputs, and the ``leaf_only_agreement`` on the dequantized inputs, which isolates the
    effect of the fixed-point leaf values (the comparisons are exact there).
    """
    ens = qt.ensemble
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    y = np.asarray(y).reshape(-1)
    ref = np.asarray(framework_predict(x))
    deq = qt.dequantize_input(qt.quantize_input(x))
    ref_deq = np.asarray(framework_predict(deq))
    int_pred = qt.predict_int(x)
    if ens.kind == "classifier":
        index = {lab: i for i, lab in enumerate(ens.class_labels)}
        ref_i, ref_deq_i, y_i = (np.array([index[v.item() if hasattr(v, "item") else v] for v in a])
                                 for a in (ref, ref_deq, y))
        return {"n": int(len(y)), "float_accuracy": float(np.mean(ref_i == y_i)),
                "int_accuracy": float(np.mean(int_pred == y_i)), "agreement": float(np.mean(ref_i == int_pred)),
                "leaf_only_agreement": float(np.mean(ref_deq_i == int_pred))}
    return {"n": int(len(y)), "float_rmse": float(np.sqrt(np.mean((ref - y) ** 2))),
            "int_rmse": float(np.sqrt(np.mean((int_pred - y) ** 2))),
            "max_abs_diff": float(np.max(np.abs(ref - int_pred))),
            "leaf_only_max_abs_diff": float(np.max(np.abs(ref_deq - int_pred)))}


def agreement_report(results: dict, title: str, classifier: bool = True) -> str:
    lines = [f"Accuracy ({title}):"]
    if classifier:
        lines.append(f"    {'split':<8} {'n':>4} {'float':>7} {'int':>7} {'agree':>7} {'leaf-only':>9}")
        for name, r in results.items():
            lines.append(f"    {name:<8} {r['n']:>4} {r['float_accuracy']:>7.3f} {r['int_accuracy']:>7.3f} "
                         f"{r['agreement']:>7.3f} {r['leaf_only_agreement']:>9.3f}")
    else:
        lines.append(f"    {'split':<8} {'n':>4} {'float RMSE':>11} {'int RMSE':>10} {'max |diff|':>11} {'leaf-only':>10}")
        for name, r in results.items():
            lines.append(f"    {name:<8} {r['n']:>4} {r['float_rmse']:>11.4g} {r['int_rmse']:>10.4g} "
                         f"{r['max_abs_diff']:>11.3g} {r['leaf_only_max_abs_diff']:>10.3g}")
    return "\n".join(lines)


def finish(qt: QuantizedTrees, framework_predict, split, out_path, top_name: str, what: str, title: str,
           class_names=None) -> dict:
    """Evaluate on ``split`` = (x_train, y_train, x_test, y_test), write the generated module with its table, print both."""
    x_train, y_train, x_test, y_test = split
    results = {"train": evaluate(qt, x_train, y_train, framework_predict),
               "test": evaluate(qt, x_test, y_test, framework_predict)}
    clf = qt.ensemble.kind == "classifier"
    table = agreement_report(results, f"{what} vs generated integer model", clf)
    table += (f"\n    'leaf-only': agreement on the dequantized inputs (the comparisons are exact there; "
              f"the rest is the {qt.leaf_bits}-bit leaf rounding)")
    path = qt.write(out_path, top_name, title=title, report=table, examples=(x_test, y_test), class_names=class_names)
    try:
        path = Path(path).resolve().relative_to(Path.cwd())
    except ValueError:
        pass
    print(table)
    print(f"wrote {path}")
    print(f"next: python -m siliconize {path} --board <your-board> --sim")
    return results
