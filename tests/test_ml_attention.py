# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml multi-head attention (M13.4): Softmax over any axis of a mid-graph tensor (with a mask), LayerNorm on
every row of a sequence, scaled dot-product attention recognised in ONNX and PyTorch exports, and the tiny transformer.

The chain under test, as in tests/test_ml_graph_ops.py: the framework's float model (its own runtime) -> imported
ModelGraph (float, must agree with the framework) -> QuantizedModel (int8, must agree with the float model in
accuracy-report terms) -> generated module (Python) = siliconize IR = RTL simulation (bit-exact, the shared
helpers of tests/test_ml.py).
"""

import numpy as np
import pytest

import siliconize.ml as ml
from siliconize.frontend import compile_file
from siliconize.ml.quantize import SOFTMAX_OUT
from siliconize.ml.report import evaluate
from siliconize.testbench import generate_inputs, golden_outputs

from .test_ml import _check_module_matches, _generate, _simulate_module

T, D, HEADS, CLASSES = 4, 8, 2, 3                 # a small configuration: the RTL simulation stays short


def _weights(seed=0):
    r = np.random.RandomState(seed)
    w = lambda *s: (1.5 * r.randn(*s) / np.sqrt(s[-1])).round(4)               # noqa: E731
    return dict(w_in=w(3 * D, D), b_in=0.2 * r.randn(3 * D), w_out=w(D, D), b_out=0.2 * r.randn(D),
                gamma=0.5 + r.rand(D), beta=0.2 * r.randn(D), w_head=w(CLASSES, T * D), b_head=0.2 * r.randn(CLASSES))


def _data(n=300, seed=3):
    return np.random.RandomState(seed).randn(n, T * D)


def _agree(qm, run, x, agree=0.9):
    """The imported float graph equals the framework, the int8 model is close to it (accuracy-report terms)."""
    framework = run(x)
    assert np.allclose(qm.float_graph.forward(x), framework, atol=1e-4), "the imported float graph differs"
    result = evaluate(qm, x, np.argmax(framework, axis=-1), framework)
    assert result["agreement"] >= agree, result
    assert np.abs(qm.logits_float(x) - framework).max() / np.abs(framework).max() < 0.15
    return result


def _rtl(qm, tmp_path, rtl=True, n=200):
    """Generated module (Python) = integer reference = IR (= RTL simulation)."""
    path, mod = _generate(tmp_path, qm, outputs="both")
    _check_module_matches(qm, mod, "net", n=n)
    hw, _ = compile_file(path)
    assert hw.warnings == [] and hw.name == "net"
    inputs, _ = generate_inputs(hw, 100, seed=5)
    for args, exp in zip(inputs, golden_outputs(mod.net, hw, inputs)):
        got = hw.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == exp
    if rtl:
        _simulate_module(tmp_path, path, vectors=100)


# -- no framework: Softmax over any axis, the mask, the scale, LayerNorm on rows ---------------------------------
def _softmax_graph(axis, mask):
    rng = np.random.RandomState(1)
    return ml.ModelGraph([ml.Reshape((T, D)), ml.Softmax(axis, mask), ml.Flatten(),
                          ml.Dense(rng.randn(CLASSES, T * D), rng.randn(CLASSES))], T * D)


@pytest.mark.parametrize("axis", [-1, 1, 0, -2])
def test_softmax_over_any_axis_with_a_mask(axis):
    """Mid-graph Softmax of a (T, D) tensor: within one uint8 step of the float function, masked entries exactly 0."""
    mask = np.zeros((T, D), dtype=bool)
    mask[:, ::3] = True
    mask[0, :] = mask[:, 0] = False                  # no row or column is wholly masked
    graph = _softmax_graph(axis, mask)
    x = np.random.RandomState(2).randn(100, T * D) * 3
    qm = ml.from_graph(graph, x)
    q = np.random.RandomState(4).randint(-128, 128, size=(50, T * D))
    vals = {0: q}
    for stage in qm.stages:
        vals[stage.out] = stage.forward(*[vals[v] for v in stage.src])
    probs = vals[qm.stages[-1].src[0]]               # the Softmax output, in the model's own layout
    ref = 255 * graph.layers[1].forward(q * qm.input_scale)
    assert np.abs(probs - ref).max() <= 1.0
    assert np.all(probs.reshape(len(q), T, D)[:, mask] == 0)
    assert np.mean(qm.predict_int(x) == graph.predict(x)) > 0.8


def test_layernorm_on_every_row_of_a_sequence():
    """LayerNorm / RMSNorm of a (rows, features) tensor: each row on its own, within one output step of the float."""
    from siliconize.ml.quantize import _quantize_norm

    rng = np.random.RandomState(0)
    q = rng.randint(-128, 128, size=(100, T * D))
    for layer in (ml.LayerNorm(0.5 + rng.rand(D), rng.randn(D) * 0.2, 1e-5), ml.RMSNorm(0.5 + rng.rand(D), 1e-6)):
        exact = layer.forward(q * 0.05)
        out_scale = np.abs(exact).max() / 127
        stage = _quantize_norm(layer, 0.05, [(-128, 127)] * (T * D), out_scale)
        assert np.abs(stage.forward(q) - exact / out_scale).max() <= 1.0
        assert len(stage.out_ranges) == T * D


def test_scale_and_mask_fold_into_the_matmul_and_softmax():
    """``Q K^T * c + mask -> Softmax``: no layer remains for the scale or the mask (requantization / the Softmax)."""
    r = np.random.RandomState(0)
    causal = np.where(np.triu(np.ones((T, T)), 1) > 0, -1e9, 0.0)
    layers = [ml.Reshape((T, D)), ml.Dense(r.randn(D, D), r.randn(D)), ml.Dense(r.randn(D, D), r.randn(D)),
              ml.Transpose((1, 0)), ml.MatMul(), ml.Mul(np.float64(0.25)), ml.Add(causal), ml.Softmax(), ml.Flatten(),
              ml.Dense(r.randn(CLASSES, T * T), r.randn(CLASSES))]
    layers[2].src, layers[4].src = (1,), (2, 4)                    # K reads the input too: (T, D) @ (D, T)
    graph = ml.ModelGraph(layers, T * D)
    assert [l.kind for l in graph.layers] == ["Reshape", "Dense", "Dense", "Transpose", "MatMul", "Softmax", "Flatten", "Dense"]
    matmul, softmax = graph.layers[4], graph.layers[5]
    assert matmul.alpha == 0.25 and softmax.mask.shape == (T, T) and softmax.mask.sum() == T * (T - 1) // 2
    x = _data()
    qm = ml.from_graph(graph, x)
    probs = next(s for s in qm.stages if type(s).__name__ == "QSoftmax")
    assert probs.mask == [int(m) for m in np.triu(np.ones((T, T)), 1).reshape(-1)] and probs.width == T
    assert np.mean(qm.predict_int(x) == graph.predict(x)) > 0.8


def test_a_bias_that_is_not_a_mask_is_not_folded_into_the_softmax():
    graph = ml.ModelGraph([ml.Reshape((T, D)), ml.Add(np.random.RandomState(0).randn(T, D)), ml.Softmax(), ml.Flatten(),
                           ml.Dense(np.ones((2, T * D)))], T * D)
    assert [l.kind for l in graph.layers] == ["Reshape", "Add", "Softmax", "Flatten", "Dense"]


# -- PyTorch: nn.MultiheadAttention and scaled_dot_product_attention ------------------------------------------------
def _torch_model(kind):
    import torch
    from torch import nn
    from torch.nn import functional as F

    w = {k: torch.tensor(v, dtype=torch.float32) for k, v in _weights().items()}

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "sdpa":
                self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)
                self.qkv.weight.data, self.qkv.bias.data = w["w_in"], w["b_in"]
                self.out.weight.data, self.out.bias.data = w["w_out"], w["b_out"]
            else:
                self.mha = nn.MultiheadAttention(D, HEADS, batch_first=True)
                self.mha.in_proj_weight.data, self.mha.in_proj_bias.data = w["w_in"], w["b_in"]
                self.mha.out_proj.weight.data, self.mha.out_proj.bias.data = w["w_out"], w["b_out"]
            self.norm = nn.LayerNorm(D)
            self.norm.weight.data, self.norm.bias.data = w["gamma"], w["beta"]
            self.head = nn.Linear(T * D, CLASSES)
            self.head.weight.data, self.head.bias.data = w["w_head"], w["b_head"]

        def forward(self, x):
            x = x.view(1, T, D)
            if kind == "sdpa":
                q, k, v = (t.view(1, T, HEADS, D // HEADS).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
                a = self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, T, D))
            else:
                mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
                a = self.mha(x, x, x, attn_mask=mask, need_weights=kind == "mha_weights")[0]
            return self.head(self.norm(x + a).reshape(1, -1))

    return Block().eval()


def _torch_run(model):
    import torch

    def run(x):
        with torch.no_grad():
            return np.concatenate([model(torch.tensor(row[None], dtype=torch.float32)).double().numpy() for row in x])
    return run


@pytest.mark.parametrize("kind", ["mha", "mha_weights", "sdpa"])
def test_torch_attention(kind, tmp_path):
    pytest.importorskip("torch")
    model, x = _torch_model(kind), _data()
    qm = ml.from_torch(model, x)
    soft = next(l for l in qm.float_graph.layers if type(l).__name__ == "Softmax")
    assert soft.mask is not None and np.broadcast_to(soft.mask, (HEADS, T, T)).sum() == HEADS * T * (T - 1) // 2
    assert sum(type(l).__name__ == "MatMul" for l in qm.float_graph.layers) == 2           # Q K^T and probabilities V
    _agree(qm, _torch_run(model), x)
    _rtl(qm, tmp_path, rtl=kind == "mha")


# -- ONNX: the exporter's MatMul / Transpose / Softmax pattern, and the Attention operator ---------------------------
def _onnx_runner(model):
    ort = pytest.importorskip("onnxruntime")
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return lambda x: np.concatenate([sess.run(None, {"x": row[None].astype(np.float32)})[0] for row in x])


@pytest.mark.parametrize("kind", ["mha", "mha_weights"])
def test_onnx_export_of_torch_multihead_attention(kind, tmp_path):
    """torch.onnx.export of nn.MultiheadAttention: reshape / transpose / gather around the attention, with shape
    arithmetic (Shape, Slice, Mod, Sqrt, ...) folded by the importer."""
    torch, onnx = pytest.importorskip("torch"), pytest.importorskip("onnx")
    model, x = _torch_model(kind), _data()
    path = tmp_path / "attn.onnx"
    torch.onnx.export(model, (torch.zeros(1, T * D),), str(path), input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, dynamo=False, opset_version=17)
    qm = ml.from_onnx(path, x)
    _agree(qm, _onnx_runner(onnx.load(str(path))), x)
    _rtl(qm, tmp_path, rtl=False)


def _attention_op_model(causal, masked):
    """x (1, T, D) -> Q, K, V projections -> the opset-23 Attention operator -> output projection -> head."""
    from onnx import TensorProto as TP
    from onnx import helper as h
    from onnx import numpy_helper as nh

    p, inits = _weights(), []

    def const(name, value, dtype=np.float32):
        inits.append(nh.from_array(np.asarray(value).astype(dtype), name))
        return name

    nodes = [h.make_node("Reshape", ["x", const("shape", [1, T, D], np.int64)], ["xr"])]
    for i, name in enumerate("qkv"):
        nodes += [h.make_node("MatMul", ["xr", const(f"w{name}", p["w_in"][i * D:(i + 1) * D].T)], [f"{name}_m"]),
                  h.make_node("Add", [f"{name}_m", const(f"b{name}", p["b_in"][i * D:(i + 1) * D])], [name])]
    attrs = dict(q_num_heads=HEADS, kv_num_heads=HEADS, is_causal=int(causal))
    ins = ["q", "k", "v"] + ([const("mask", np.where(np.arange(T)[None] > np.arange(T)[:, None] + 1, -np.inf, 0.0))]
                             if masked else [])
    nodes += [h.make_node("Attention", ins, ["att"], **attrs),
              h.make_node("MatMul", ["att", const("wo", p["w_out"].T)], ["o_m"]),
              h.make_node("Add", ["o_m", const("bo", p["b_out"])], ["o"]), h.make_node("Add", ["xr", "o"], ["res"]),
              h.make_node("LayerNormalization", ["res", const("g", p["gamma"]), const("b", p["beta"])], ["ln"], axis=-1),
              h.make_node("Reshape", ["ln", const("flat", [1, -1], np.int64)], ["f"]),
              h.make_node("Gemm", ["f", const("wh", p["w_head"]), const("bh", p["b_head"])], ["y"], transB=1)]
    graph = h.make_graph(nodes, "attention", [h.make_tensor_value_info("x", TP.FLOAT, [1, T * D])],
                         [h.make_tensor_value_info("y", TP.FLOAT, [1, CLASSES])], inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 23)])
    model.ir_version = 10
    return model


@pytest.mark.parametrize("causal, masked", [(True, False), (False, True)])
def test_onnx_attention_operator(causal, masked, tmp_path):
    """The opset-23 ``Attention`` operator (heads packed in the last axis), with is_causal or an additive mask."""
    pytest.importorskip("onnx")
    model, x = _attention_op_model(causal, masked), _data()
    qm = ml.from_onnx(model, x)
    soft = next(l for l in qm.float_graph.layers if type(l).__name__ == "Softmax")
    assert soft.mask is not None and soft.mask.shape == (HEADS, T, T)
    _agree(qm, _onnx_runner(model), x)
    _rtl(qm, tmp_path, rtl=causal)


# -- Keras MultiHeadAttention, its TFLite export, and JAX / Flax-style attention -------------------------------------
def _keras_model(heads, causal=True, cross=False):
    """x -> MultiHeadAttention (random weights and biases) -> residual (-> LayerNorm) -> head, as a functional model."""
    keras = pytest.importorskip("keras")
    keras.utils.set_random_seed(0)
    inp = keras.Input(shape=(T * D,))
    x = keras.layers.Reshape((T, D))(inp)
    mha = keras.layers.MultiHeadAttention(num_heads=heads, key_dim=D // heads)
    if cross:
        other = keras.layers.Dense(D)(x)
        a = mha(x, other, key=keras.layers.Dense(D)(x))
    else:
        a = mha(x, x, use_causal_mask=causal)
    for i, w in enumerate(mha.weights):
        w.assign(np.random.RandomState(i).randn(*w.shape) * 0.5)
    y = keras.layers.Add()([x, a])
    y = keras.layers.LayerNormalization()(y)
    return keras.Model(inp, keras.layers.Dense(CLASSES)(keras.layers.Flatten()(y)))


@pytest.mark.parametrize("heads, causal, cross", [(2, True, False), (1, False, False), (2, False, True)])
def test_keras_multi_head_attention(heads, causal, cross, tmp_path):
    """Keras ``MultiHeadAttention`` (self attention with the causal mask, one head, cross attention with a key): the same
    Q K^T / Softmax / V layers as the PyTorch layer; float import = Keras, int8 close, Python = IR (= RTL)."""
    model, x = _keras_model(heads, causal, cross), _data()
    qm = ml.from_keras(model, x)
    soft = next(l for l in qm.float_graph.layers if type(l).__name__ == "Softmax")
    assert (soft.mask is not None and np.broadcast_to(soft.mask, (heads, T, T)).sum() > 0) == causal
    assert sum(type(l).__name__ == "MatMul" for l in qm.float_graph.layers) == 2
    _agree(qm, lambda v: model.predict(v, verbose=0).astype(np.float64), x)
    _rtl(qm, tmp_path, rtl=causal and heads == 2)


def test_keras_attention_mask_tensor_is_refused():
    keras = pytest.importorskip("keras")
    inp = keras.Input(shape=(T * D,))
    x = keras.layers.Reshape((T, D))(inp)
    mask = keras.layers.Reshape((T, T))(keras.layers.Dense(T * T)(inp))
    a = keras.layers.MultiHeadAttention(num_heads=2, key_dim=D // 2)(x, x, attention_mask=mask)
    model = keras.Model(inp, keras.layers.Dense(CLASSES)(keras.layers.Flatten()(a)))
    with pytest.raises(ml.UnsupportedLayer, match="MultiHeadAttention"):
        ml.from_keras(model, _data())


@pytest.mark.parametrize("causal", [True, False])
def test_tflite_export_of_keras_multi_head_attention(causal, tmp_path):
    """The converter's BATCH_MATMUL / SOFTMAX / FULLY_CONNECTED pattern, with the causal mask as FILL, LOGICAL_AND and
    SELECT_V2 of constants (an additive mask for the Softmax), and the LayerNormalization chain (MEAN, SQUARED_DIFFERENCE,
    RSQRT ...) read as a LayerNorm layer."""
    tf = pytest.importorskip("tensorflow")
    model, x = _keras_model(2, causal), _data()
    blob = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    qm = ml.from_tflite(blob, x)
    soft = next(l for l in qm.float_graph.layers if type(l).__name__ == "Softmax")
    assert (soft.mask is not None and np.broadcast_to(soft.mask, (2, T, T)).sum() > 0) == causal
    assert not any(type(l).__name__ in ("Mul", "Add") and getattr(l, "const", None) is not None
                   for l in qm.float_graph.layers)                          # biases, scale and mask are folded
    assert sum(type(l).__name__ == "LayerNorm" for l in qm.float_graph.layers) == 1
    _agree(qm, lambda v: model.predict(v, verbose=0).astype(np.float64), x)
    _rtl(qm, tmp_path, rtl=causal)


def _tflite_runner(blob):
    """The TFLite interpreter as a function of a batch of float rows."""
    tf = pytest.importorskip("tensorflow")
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    shape = tuple(it.get_input_details()[0]["shape"][1:])

    def run(rows):
        out = []
        for row in rows:
            it.set_tensor(i, row.reshape((1,) + shape).astype("float32"))
            it.invoke()
            out.append(it.get_tensor(o)[0].ravel())
        return np.array(out, dtype=np.float64)
    return run


@pytest.mark.parametrize("kwargs", [{}, dict(epsilon=1e-3), dict(scale=False), dict(center=False, scale=False)])
def test_tflite_keras_layer_normalization(kwargs, tmp_path):
    """Keras ``LayerNormalization`` as the TFLite converter writes it (a chain of MEAN, NEG, SQUARED_DIFFERENCE, ADD epsilon,
    RSQRT, MUL gamma, MUL, ADD beta) is one LayerNorm layer: float import = the TFLite interpreter, int8 close, Python = IR = RTL."""
    keras = pytest.importorskip("keras")
    tf = pytest.importorskip("tensorflow")
    keras.utils.set_random_seed(1)
    inp = keras.Input(shape=(T * D,))
    norm = keras.layers.LayerNormalization(**kwargs)
    y = norm(keras.layers.Reshape((T, D))(inp))
    model = keras.Model(inp, keras.layers.Dense(CLASSES)(keras.layers.Flatten()(y)))
    for i, w in enumerate(norm.weights):
        w.assign(0.5 + np.random.RandomState(i).rand(*w.shape))
    blob = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    x = _data()
    qm = ml.from_tflite(blob, x)
    norms = [l for l in qm.float_graph.layers if type(l).__name__ == "LayerNorm"]
    assert len(norms) == 1 and norms[0].eps == pytest.approx(kwargs.get("epsilon", 1e-3))
    _agree(qm, _tflite_runner(blob), x)
    _rtl(qm, tmp_path, rtl=not kwargs)


def _tf_function_blob(body):
    """The TFLite file of ``body(tf, x)`` for x of shape (1, T, D) (the model input is the flat row): a plain TensorFlow function."""
    tf = pytest.importorskip("tensorflow")
    head = tf.constant(_weights()["w_head"].T, tf.float32)                 # the model needs a Dense layer
    fn = tf.function(lambda v: tf.matmul(tf.reshape(body(tf, tf.reshape(v, [1, T, D])), [1, T * D]), head),
                     input_signature=[tf.TensorSpec([1, T * D], tf.float32)])
    return tf.lite.TFLiteConverter.from_concrete_functions([fn.get_concrete_function()]).convert()


def test_tflite_layer_normalization_written_with_sub_and_mul():
    """``(x - mean) * rsqrt(var + eps) * gamma + beta`` from SUB, MUL, MEAN and RSQRT (a function, not a Keras layer)."""
    gamma, beta = 0.5 + np.random.RandomState(0).rand(D), np.random.RandomState(1).randn(D)

    def body(tf, v):
        d = v - tf.reduce_mean(v, axis=-1, keepdims=True)
        var = tf.reduce_mean(d * d, axis=-1, keepdims=True)
        return d * tf.math.rsqrt(var + 1e-5) * tf.constant(gamma, tf.float32) + tf.constant(beta, tf.float32)
    blob = _tf_function_blob(body)
    graph = ml.from_tflite(blob, _data()).float_graph
    assert sum(type(l).__name__ == "LayerNorm" for l in graph.layers) == 1
    x = _data(50)
    assert np.allclose(graph.forward(x), _tflite_runner(blob)(x), atol=1e-4)


@pytest.mark.parametrize("body", [
    lambda tf, v: v * tf.math.rsqrt(tf.reduce_mean(v * v, axis=-1, keepdims=True) + 1e-5),           # RMS, not centred
    lambda tf, v: (v - tf.reduce_mean(v, axis=1, keepdims=True)) * tf.math.rsqrt(
        tf.reduce_mean(tf.math.squared_difference(v, tf.reduce_mean(v, axis=1, keepdims=True)), axis=1, keepdims=True) + 1e-5),
    lambda tf, v: (v - tf.reduce_mean(v, axis=-1, keepdims=True)) * tf.math.rsqrt(
        tf.reduce_mean(v * v, axis=-1, keepdims=True) + 1e-5),                                       # variance of x, not of x - mean
], ids=["rms", "other_axis", "wrong_variance"])
def test_tflite_chain_that_is_not_a_layer_norm_is_refused(body):
    with pytest.raises(ml.UnsupportedLayer, match="not supported"):
        ml.from_tflite(_tf_function_blob(body), _data())


def _jax_attention(kind):
    """x (N, T * D) -> attention (``kind``: "einsum" with the heads transposed in front, or the Flax
    ``MultiHeadDotProductAttention`` einsums with DenseGeneral kernels (D, H, d) and the heads kept in place) -> head."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    p = {k: jnp.asarray(v, jnp.float32) for k, v in _weights().items()}
    dk = D // HEADS
    causal = jnp.tril(jnp.ones((T, T), bool))

    def attn(p, x):
        x = x.reshape(-1, T, D)
        wq, wk, wv = (p["w_in"][i * D:(i + 1) * D].T for i in range(3))
        bq, bk, bv = (p["b_in"][i * D:(i + 1) * D] for i in range(3))
        if kind == "einsum":
            heads = lambda t: t.reshape(-1, T, HEADS, dk).transpose(0, 2, 1, 3)           # noqa: E731
            q, k, v = heads(x @ wq + bq), heads(x @ wk + bk), heads(x @ wv + bv)
            s = jnp.where(causal, jnp.einsum("nhtd,nhsd->nhts", q, k) / jnp.sqrt(dk), -1e9)
            o = jnp.einsum("nhts,nhsd->nhtd", jax.nn.softmax(s, axis=-1), v).transpose(0, 2, 1, 3).reshape(-1, T, D)
            return o @ p["w_out"].T + p["b_out"]
        proj = lambda w, b: jnp.einsum("btd,dhk->bthk", x, w.reshape(D, HEADS, dk)) + b.reshape(HEADS, dk)   # noqa: E731
        q, k, v = proj(wq, bq) / jnp.sqrt(dk), proj(wk, bk), proj(wv, bv)
        w = jnp.where(causal[None, None], jnp.einsum("bqhd,bkhd->bhqk", q, k), jnp.finfo(jnp.float32).min)
        o = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(w, axis=-1), v)
        return jnp.einsum("bqhd,hdD->bqD", o, p["w_out"].T.reshape(HEADS, dk, D)) + p["b_out"]

    def model(p, x):
        x3 = x.reshape(-1, T, D)
        return (x3 + attn(p, x)).reshape(-1, T * D) @ p["w_head"].T + p["b_head"]
    return model, p


@pytest.mark.parametrize("kind", ["einsum", "flax"])
def test_jax_attention(kind, tmp_path):
    """Attention written with ``jnp.einsum`` (batched dot_general with the heads on any axis, DenseGeneral kernels,
    ``jnp.where`` mask, ``jax.nn.softmax``, scale of the scores or of the queries): the same layers as the other front ends."""
    fn, p = _jax_attention(kind)
    x = _data().astype(np.float32)
    qm = ml.from_jax(fn, p, x)
    soft = next(l for l in qm.float_graph.layers if type(l).__name__ == "Softmax")
    assert soft.mask is not None and np.broadcast_to(soft.mask, (HEADS, T, T)).sum() == HEADS * T * (T - 1) // 2
    assert sum(type(l).__name__ == "MatMul" for l in qm.float_graph.layers) == 2
    assert not any(type(l).__name__ == "Activation" for l in qm.float_graph.layers)     # no table for the scale
    _agree(qm, lambda v: np.asarray(fn(p, v.astype(np.float32)), dtype=np.float64), x)
    _rtl(qm, tmp_path, rtl=kind == "flax")


def test_jax_dot_product_attention_primitive_is_refused():
    """``jax.nn.dot_product_attention`` (grouped heads with unit axes in a 5-D dot_general) is named, not guessed."""
    jax = pytest.importorskip("jax")

    def fn(p, x):
        q = x.reshape(-1, T, HEADS, D // HEADS)
        return jax.nn.dot_product_attention(q, q, q).reshape(-1, T * D)

    with pytest.raises(ml.UnsupportedLayer, match="dot_general of two activations"):
        ml.from_jax(fn, {}, _data().astype(np.float32))


def test_unsupported_attention_forms_are_refused():
    torch = pytest.importorskip("torch")

    class Bias(torch.nn.Module):
        def forward(self, x):
            q = x.view(1, 1, T, D)
            return torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=torch.randn(T, T)).reshape(1, -1)

    with pytest.raises(ml.UnsupportedLayer, match="additive attention mask"):
        ml.from_torch(Bias(), _data())


# -- the tiny transformer example ------------------------------------------------------------------------------
@pytest.mark.slow
def test_tiny_transformer_example(tmp_path):
    """Train, export to ONNX, import and quantize: accuracy of the int8 model against the float model."""
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("train_tiny_transformer",
                                                  Path(__file__).resolve().parents[1] / "examples/ml/train_tiny_transformer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    results = mod.main(str(tmp_path / "tiny_transformer_fpga.py"))
    assert results["test"]["float_accuracy"] > 0.95 and results["test"]["agreement"] > 0.97
    assert results["importer_max_abs_diff"] < 1e-3
    assert (tmp_path / "tiny_transformer_fpga.py").exists()


def test_committed_tiny_transformer_runs_as_python():
    """The committed module (examples/ml/tiny_transformer_fpga.py) runs with no framework and is accurate."""
    from pathlib import Path

    from .test_ml import _load

    mod = _load(Path(__file__).resolve().parents[1] / "examples/ml/tiny_transformer_fpga.py")
    hits = [mod.predict(f) == y for f, y in mod.EXAMPLES]
    assert len(hits) >= 100 and np.mean(hits) > 0.95


@pytest.mark.slow
def test_committed_tiny_transformer_is_the_loop_layout_and_matches_in_rtl(tmp_path):
    """The full-size example (M13.9a, M13.10): generated for the ECP5-25F, the layout decision put the Dense (weights in block
    RAM, the output layer too since the measured RAM costs of M16.27), MatMul, norm, Softmax, table and Add stages in loops over
    RAM tensors (one Add and the embedding stay unrolled: the model fits), and Python = IR = Verilator RTL, bit for bit, on
    random token sequences."""
    from pathlib import Path

    from .test_ml import _load, _simulate_module

    path = Path(__file__).resolve().parents[1] / "examples/ml/tiny_transformer_fpga.py"
    src = path.read_text()
    assert src.count("= _dense_rom(") == 5 and src.count("= _matmul_rom(") == 2
    assert src.count("= _softmax_apply(") == 1 and src.count("= _norm_apply(") == 2
    assert src.count("= _add_loop(") == 2 and src.count("= _lut_loop(") == 1
    assert "_matmul(" not in src.replace("_matmul_rom(", "")        # no unrolled MatMul left
    mod = _load(path)
    hw = _simulate_module(tmp_path, path, vectors=12)             # RTL against the Python function (golden outputs)
    inputs = generate_inputs(hw, 2, seed=5)[0][:2]                 # (the IR interpreter takes minutes per sequence)
    for args, exp in zip(inputs, golden_outputs(mod.tiny_transformer, hw, inputs)):
        got = hw.interpret(*args)                                  # the IR
        assert (got if isinstance(got, tuple) else (got,)) == exp


# -- the same transformer laid out for the smallest device of the catalog's ISE boards (M13.10b) ------------------------
def _ise_board():
    """The catalog board whose tested build flow is ISE (Spartan-6): the device the transformer has to fit."""
    from siliconize import boards
    from siliconize.vendors import flows

    return next(n for n in boards.names() if flows.tested_flow(boards.get(n)) == "ise")


@pytest.fixture(scope="module")
def board_transformer(tmp_path_factory):
    """The example generated for the ISE board's device (`--board`), as the training script's own command line does."""
    import importlib.util
    from pathlib import Path

    board = _ise_board()
    spec = importlib.util.spec_from_file_location("train_tiny_transformer",
                                                  Path(__file__).resolve().parents[1] / "examples/ml/train_tiny_transformer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    path = tmp_path_factory.mktemp("board_transformer") / "tiny_transformer_fpga.py"
    mod.main(str(path), board=board)
    return board, path


@pytest.mark.slow
def test_board_transformer_is_the_loop_layout_and_matches_in_rtl(tmp_path, board_transformer):
    """Generated for the ISE board's device, every stage of the model is a loop over RAM tensors, and with the board's
    own compile options (clock, device: shared multipliers, RAM lists) Python = IR = Verilator RTL, bit for bit."""
    from siliconize.board_design import board_defaults

    from .test_ml import _load, _simulate_module

    board, path = board_transformer
    src = path.read_text()
    assert src.count("= _dense_rom(") == 5 and src.count("= _matmul_rom(") == 2 and src.count("= _embed_loop(") == 1
    assert src.count("= _softmax_apply(") == 1 and src.count("= _norm_apply(") == 2
    assert src.count("= _add_loop(") == 2 and src.count("= _lut_loop(") == 1 and "does not fit on chip" not in src
    mod = _load(path)
    hw = _simulate_module(tmp_path, path, vectors=6, options=board_defaults(board))
    inputs = generate_inputs(hw, 2, seed=5)[0][:2]
    for args, exp in zip(inputs, golden_outputs(mod.tiny_transformer, hw, inputs)):
        got = hw.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == exp


@pytest.mark.slow
def test_board_transformer_passes_the_board_level_uart_simulation(tmp_path, board_transformer, capsys):
    """`--board B --sim`: the fit estimate accepts it (the ROM tables are credited, siliconize.fit) and the board-level UART
    testbench (the bridge around the design) passes."""
    import re

    from siliconize.cli import main

    board, path = board_transformer
    assert main([str(path), "--board", board, "--sim", "--quick", "-o", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert re.search(r"fit: .+?: about [\d,]+ of [\d,]+ LUTs", out) and "does not fit" not in out
    assert re.search(r"board simulation \((verilator|iverilog), UART at \d+ baud\): PASS", out), out[-1500:]
