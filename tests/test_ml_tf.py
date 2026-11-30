# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml TensorFlow files: Keras ``.keras`` / ``.h5`` models and TensorFlow Lite ``.tflite`` models.

Golden models: the live Keras model (files must give the byte-identical module) and the TFLite interpreter (float
models must agree to rounding; int8 models are re-quantized by siliconize, so only the argmax is compared).
"""

import pytest

np = pytest.importorskip("numpy")
tf = pytest.importorskip("tensorflow")

import keras  # noqa: E402

import siliconize.ml as ml  # noqa: E402


def _dense(seed=0):
    keras.utils.set_random_seed(seed)
    return keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(8, activation="relu"),
                             keras.layers.Dense(3)])


def _conv(seed=0):
    keras.utils.set_random_seed(seed)
    return keras.Sequential([keras.Input(shape=(8, 8, 1)), keras.layers.Conv2D(3, 3, activation="relu"),
                             keras.layers.MaxPooling2D(2), keras.layers.Conv2D(2, 3, padding="same"),
                             keras.layers.ReLU(), keras.layers.AveragePooling2D(1), keras.layers.Flatten(),
                             keras.layers.Dense(4)])


MODELS = {"dense": (_dense, (4,)), "conv": (_conv, (8, 8, 1))}


def _data(shape, n=64, seed=1):
    return np.random.RandomState(seed).randn(n, int(np.prod(shape)))


def _module(qm, tmp_path, name):
    path = tmp_path / f"{name}.py"
    qm.write(str(path), top_name="net")
    return path.read_text()


@pytest.mark.parametrize("ext", ["keras", "h5"])
@pytest.mark.parametrize("kind", sorted(MODELS))
def test_keras_files_equal_live_model(kind, ext, tmp_path):
    build, shape = MODELS[kind]
    model, x = build(), _data(shape)
    path = tmp_path / f"m.{ext}"
    model.save(str(path))
    live, from_file = ml.from_keras(model, x), ml.from_keras(path, x)
    assert _module(from_file, tmp_path, "file") == _module(live, tmp_path, "live")
    assert np.array_equal(from_file.predict_int(x), live.predict_int(x))
    assert np.allclose(from_file.float_graph.forward(x), model.predict(x.reshape(-1, *shape), verbose=0), atol=1e-5)
    assert _module(ml.from_keras(str(path), x), tmp_path, "str") == _module(live, tmp_path, "live")   # a str path too


def test_keras_file_refuses_lambda_layers(tmp_path):
    model = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Lambda(lambda t: t * 2), keras.layers.Dense(2)])
    model.save(str(tmp_path / "m.keras"))
    with pytest.raises(Exception, match="(?i)lambda|safe"):          # safe_mode stays on
        ml.from_keras(tmp_path / "m.keras", _data((4,)))


def _convert(model, shape, int8=False):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if int8:
        rep = _data(shape, 32, seed=7).reshape(-1, 1, *shape).astype("float32")
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([r] for r in rep)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    return conv.convert()


def _run(blob, x, shape):
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    out = []
    for row in x:
        it.set_tensor(i, row.reshape(1, *shape).astype("float32"))
        it.invoke()
        out.append(it.get_tensor(o)[0])
    return np.array(out)


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_tflite_float_matches_interpreter(kind, tmp_path):
    build, shape = MODELS[kind]
    blob, x = _convert(build(), shape), _data(shape)
    qm = ml.from_tflite(blob, x)
    assert np.allclose(qm.float_graph.forward(x), _run(blob, x, shape), atol=1e-4)
    path = tmp_path / "m.tflite"
    path.write_bytes(blob)
    assert _module(ml.from_tflite(path, x), tmp_path, "a") == _module(qm, tmp_path, "b")      # path == bytes
    live = ml.from_keras(build(), x)                                      # TFLite float == Keras import
    assert np.allclose(qm.float_graph.forward(x), live.float_graph.forward(x), atol=1e-4)
    assert (qm.predict_int(x) == qm.float_graph.predict(x)).mean() > 0.9


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_tflite_int8_model_argmax_agrees(kind):
    build, shape = MODELS[kind]
    blob, x = _convert(build(), shape, int8=True), _data(shape, 128)
    qm = ml.from_tflite(blob, x)
    ref = _run(blob, x, shape).argmax(1)
    assert (qm.float_graph.forward(x).argmax(1) == ref).mean() >= 0.94         # dequantized weights, float activations (measured 0.945 conv, 0.992 dense)
    assert (qm.predict_int(x) == ref).mean() >= 0.93                  # and siliconize's integer model (measured 0.938, 0.992)


def test_tflite_normalize_and_input_shape():
    build, shape = MODELS["conv"]
    blob, x = _convert(build(), shape), _data(shape)
    mean, std = 0.0, 1.5                                           # a conv input is normalized per channel
    qm = ml.from_tflite(blob, x, normalize=(mean, std), input_shape=shape)
    assert np.allclose(qm.float_graph.forward(x), _run(blob, (x - mean) / std, shape), atol=1e-4)


def test_tflite_errors():
    x = _data((4,))
    keras.utils.set_random_seed(0)
    tanh = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(4, activation="tanh")])
    with pytest.raises(ml.UnsupportedLayer, match="TANH"):
        ml.from_tflite(_convert(tanh, (4,)), x)
    softmax = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(3), keras.layers.Softmax()])
    with pytest.raises(ml.UnsupportedLayer, match="SOFTMAX"):
        ml.from_tflite(_convert(softmax, (4,)), x)
    depthwise = keras.Sequential([keras.Input(shape=(6, 6, 1)), keras.layers.DepthwiseConv2D(3), keras.layers.Flatten(),
                                  keras.layers.Dense(2)])
    with pytest.raises(ml.UnsupportedLayer, match="DEPTHWISE_CONV_2D"):
        ml.from_tflite(_convert(depthwise, (6, 6, 1)), _data((6, 6, 1)))
    two_channels = keras.Sequential([keras.Input(shape=(6, 6, 2)), keras.layers.Conv2D(1, 3), keras.layers.Flatten(),
                                     keras.layers.Dense(2)])
    with pytest.raises(ml.UnsupportedLayer, match="channels"):
        ml.from_tflite(_convert(two_channels, (6, 6, 2)), _data((6, 6, 2)))
    strided = keras.Sequential([keras.Input(shape=(6, 6, 1)), keras.layers.Conv2D(1, 3, strides=2, padding="same"),
                                keras.layers.Flatten(), keras.layers.Dense(2)])
    with pytest.raises(ml.UnsupportedLayer, match="same"):
        ml.from_tflite(_convert(strided, (6, 6, 1)), _data((6, 6, 1)))
