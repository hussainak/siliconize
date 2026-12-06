# Turning a trained model file into FPGA hardware

This guide is for someone who trains models in PyTorch, TensorFlow/Keras, JAX, scikit-learn, XGBoost or LightGBM, or
who receives a trained `.onnx`, `.tflite`, `.pt2` or `.keras` file, and wants to run the model on an FPGA without
learning an FPGA toolchain first. You need no hardware knowledge to follow it. A few FPGA terms are explained where they
first appear. The [README](../README.md) has the five-minute version of the same flow; this page covers every input
format and what to do when something does not fit.

The code blocks and compiler commands in the guide were run, and the outputs shown are from those runs. The two kinds of
step that need extra equipment, building a bitstream with Xilinx ISE and running on a physical board, are shown as usage;
numbers that were measured on a physical board are labelled as such.

Contents: [1. What you get](#1-what-you-get) | [2. Supported inputs](#2-supported-inputs) |
[3. Supported layers](#3-supported-layers-and-what-is-refused) | [4. Quantization](#4-quantization) |
[5. From Python to hardware](#5-from-the-generated-python-to-hardware) | [6. Worked examples](#6-worked-examples) |
[7. Troubleshooting](#7-troubleshooting-and-faq)

---

## 1. What you get

You give `siliconize.ml` a trained model and a sample of input rows. You get back:

1. **A readable Python module** (for example `iris_torch_fpga.py`) in which the whole network is written out as plain
   integer arithmetic: `int8` weights as constant tables, `int32` accumulators, and a multiply-and-shift step after each
   layer. The module has no dependency on the framework that trained the model, and you can run, read and test it like
   any other Python file. Its top function is the **golden model** of the hardware: the exact function the FPGA
   computes.
2. **Verilog** for that function, from `python -m siliconize`, together with a self-checking testbench, a wrapper for a
   board's USB serial port, and the files for the vendor build.

An FPGA computes with integers of a chosen width, which is cheap in hardware, and not with 32-bit floats. That is why the
import quantizes the model to `int8` first. The quantization is the only place where the hardware can differ from your
float model, and the import measures that difference for you.

### What "verified" means here

There are three checks, each against a different reference.

| Check | Compares | Result you can expect |
|---|---|---|
| **Importer check** | the framework's own float outputs with the float model siliconize re-built from the file | equal up to float rounding (about 1e-6 on logits) |
| **Quantization check** | the framework's float predictions with the `int8` model, on held-out data | a printed table: float accuracy, `int8` accuracy, and *agreement* (the share of rows where both pick the same class) |
| **Hardware chain** | the generated Python module, the compiler's intermediate representation, the Verilog in RTL simulation, the vendor's synthesized netlist in simulation, and the real FPGA | bit-for-bit equal on every test vector: Python = IR = RTL = netlist = board |

The generated Python function is the reference for the whole hardware chain. `python -m siliconize ... --sim` runs RTL
simulation against it, `--netlist` simulates a vendor or Yosys netlist against it, and `python -m siliconize.host` runs the
same test vectors on the board. The first two checks tell you how close the `int8` model is to *your* model. The last
tells you the hardware is exactly the `int8` model. Both kinds are needed.

### The pipeline

```mermaid
flowchart LR
    A["model file or object<br/>.onnx .tflite .pt2 .keras<br/>nn.Module, JAX fn, sklearn"] --> B["front end<br/>(per framework)"]
    B --> C["ModelGraph<br/>float layers"]
    D["calibration data<br/>(sample input rows)"] --> E
    C --> E["quantize<br/>int8 weights,<br/>int32 accumulators"]
    E --> F["generated Python<br/>*_fpga.py<br/>(golden model)"]
    F --> G["siliconize compiler<br/>python -m siliconize"]
    G --> H["Verilog"]
    H --> I["simulation<br/>RTL / netlist"]
    H --> J["FPGA board"]
    F -. "same test vectors" .-> I
    F -. "same test vectors" .-> J
```

`ModelGraph` is a small framework-neutral list of layers (dense, convolution, pooling, ReLU, argmax). Every front end
produces one, so quantization, code generation and the compiler are shared by all the inputs below.

---

## 2. Supported inputs

Install the framework you use plus siliconize's extras. From a checkout of the repository:

```console
$ pip install -e '.[ml]'     # everything below; each framework is imported only when its front end is called
$ pip install -e '.[tools]'  # Verilator and Yosys, for lint, simulation and synthesis
```

`siliconize.ml` itself needs only NumPy, and the generated modules import only `siliconize`.

All examples use the Iris data set (4 features, 3 classes) from scikit-learn, so they run in seconds. They share this
preamble, which each example repeats so that it can be pasted on its own:

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
mean, std = x_train.mean(0), x_train.std(0)
```

Run the examples from a directory that has a `build/guide/` folder (`mkdir -p build/guide`).

The arguments that matter, which every `from_*` function shares:

| Argument | Meaning |
|---|---|
| `calib_x` (second positional argument; `params` comes first for JAX) | Sample input rows used to choose the quantization scales. Raw rows, in the domain the hardware will receive. See [section 4](#4-quantization). |
| `normalize=(mean, std)` | The model was trained on `(x - mean) / std`. siliconize folds that into the first layer, so the hardware and `calib_x` take **raw** features. |
| `input_shape=` | How the model sees one input row, when the file does not say: `(channels, height, width)` for PyTorch and ONNX, channels-last `(height, width, 1)` for TFLite. |
| `weights=` | PyTorch only: a weights file for an `nn.Module` you build. |
| `input_bits=`, `leaf_bits=` | Trees only: the width of each input feature and of each leaf value. |

Each call returns a `QuantizedModel` (or `QuantizedTrees`) `qm`. The useful methods are `qm.predict_int(x)` (class indices
from the integer model), `qm.write(path, top_name=...)` (the generated module), and `ml.evaluate(...)` with
`ml.agreement_report(...)` for the quantization check.

### PyTorch

Install: `pip install torch` (CPU is enough), plus `safetensors` for `.safetensors` weights.

**A live `nn.Module`.** The model is exported with `torch.export`, so it must be made of the layers in
[section 3](#3-supported-layers-and-what-is-refused).

```python
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

import siliconize.ml as ml

X, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
mean, std = x_train.mean(0), x_train.std(0)

# 1. Train an ordinary PyTorch model on standardized features.
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
xs = torch.tensor((x_train - mean) / std, dtype=torch.float32)
for _ in range(300):
    opt.zero_grad()
    torch.nn.functional.cross_entropy(model(xs), torch.tensor(y_train)).backward()
    opt.step()
model.eval()

# 2. Quantize. calib_x holds raw features; normalize= folds (x - mean) / std into the first layer.
qm = ml.from_torch(model, x_train, normalize=(mean, std))


# 3. Compare the integer model with the framework's own float model on held-out data.
def float_logits(x):
    with torch.no_grad():
        return model(torch.tensor((x - mean) / std, dtype=torch.float32)).double().numpy()


result = ml.evaluate(qm, x_test, y_test, float_logits(x_test))
table = ml.agreement_report({"test": result}, "PyTorch vs int8")
print(table)

# 4. Write the generated module.
qm.write("build/guide/iris_torch_fpga.py", top_name="iris_torch", title="Iris classifier",
         report=table, examples=(x_test, y_test), class_names=["setosa", "versicolor", "virginica"])
```

Output:

```text
Accuracy (PyTorch vs int8):
    split       n   float    int8   agree
    test       30   1.000   1.000   1.000
```

The generated file starts with a docstring that records the model, the input and output contract, the arithmetic and the
accuracy table. Then come the constants and the top function (abridged):

```python
from siliconize import Array, SInt, UInt

INPUT_SCALE = 0.062204724409448825   # real feature value of one input step (host side only)
LOGIT_SCALE = 0.00122520372947701   # real logit value of one output step
CLASS_NAMES = ['setosa', 'versicolor', 'virginica']

# Layer 0: Dense(4 -> 8) + ReLU, requantized to int8 (one step = 0.0460216)
L0_WEIGHTS = [
    [ -51,  127,  -40,  -91],
    ...
]
L0_BIASES = [2957, -1097, 3566, 6584, -17602, -5188, 1399, 12867]
L0_MULTIPLIERS = [22439, 22463, 19203, 19146, 29462, 18132, 26413, 18010]
L0_SHIFTS = [20, 20, 20, 19, 22, 20, 21, 20]
...

def iris_torch(x: Array[SInt[8], 4]) -> tuple[Array[SInt[17], 3], UInt[2]]:
    h0 = _requantize(_dense(x, L0_WEIGHTS, L0_BIASES), L0_MULTIPLIERS, L0_SHIFTS, 0, 127)   # ReLU + clamp to int8
    logits = _dense(h0, L1_WEIGHTS, L1_BIASES)
    return logits, _argmax(logits)
```

The hardware input `x` is four `int8` values, and the output is the three integer logits plus the class index. The
module also has host-side helpers, `quantize_input(features)` (float features to `int8`) and `predict(features)`, and
runs on its own:

```console
$ python build/guide/iris_torch_fpga.py
[5.5, 3.5, 1.3, 0.2] -> int8 [88, 56, 21, 3] -> ([8626, -1759, -12528], 0) -> class setosa (label 0)
[5.7, 2.8, 4.5, 1.3] -> int8 [92, 45, 72, 21] -> ([-3354, 5652, -3110], 1) -> class versicolor (label 1)
...
integer model accuracy on 30 held-out examples: 1.000
```

**An exported program or `.pt2` file** holds the graph and the weights and needs no Python class. **Weights alone**
(`.safetensors`, or a `state_dict` saved with `torch.save`) go into an `nn.Module` that you construct. This continues the
previous example:

```python
import numpy as np
import torch
from safetensors.torch import save_file

# (a) A torch.export program: the graph and the weights, no Python class needed.
#     x is ONE flat row, shape (1, features), in the domain the module expects.
x_row = torch.tensor(((x_train[:1] - mean) / std), dtype=torch.float32)
torch.export.save(torch.export.export(model, (x_row,)), "build/guide/iris.pt2")
qm_pt2 = ml.from_torch("build/guide/iris.pt2", x_train, normalize=(mean, std))   # or pass the ExportedProgram itself

# (b) Weights only: build the nn.Module yourself, then name the weights file.
torch.save(model.state_dict(), "build/guide/iris_state.pt")                  # state_dict, loaded with weights_only=True
save_file(model.state_dict(), "build/guide/iris.safetensors")                # safetensors: tensors only, no code
fresh = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
qm_pt = ml.from_torch(fresh, x_train, normalize=(mean, std), weights="build/guide/iris_state.pt")
fresh = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
qm_st = ml.from_torch(fresh, x_train, normalize=(mean, std), weights="build/guide/iris.safetensors")

# All three give the same integer model as the live module.
for other in (qm_pt2, qm_pt, qm_st):
    assert (other.predict_int(x_test) == qm.predict_int(x_test)).all()
    assert other.to_siliconize_source("iris_torch") == qm.to_siliconize_source("iris_torch")
print("pt2, state_dict and safetensors imports are identical to the live module")
```

```text
pt2, state_dict and safetensors imports are identical to the live module
```

Keys in a weights file must match the module's `state_dict` keys exactly.

**Why a pickled whole model is refused.** `torch.save(model, path)` stores a Python pickle, and loading a pickle can run
arbitrary code. siliconize therefore never loads one. `.pt2` and `.safetensors` files contain only a graph and tensors, and
a `state_dict` is read with `weights_only=True`:

```python
# (c) A whole pickled model (torch.save(model, path)) is refused.
torch.save(model, "build/guide/iris_whole.pt")
fresh = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
try:
    ml.from_torch(fresh, x_train, normalize=(mean, std), weights="build/guide/iris_whole.pt")
except ValueError as e:
    print("refused:", str(e)[:120], "...")
```

```text
refused: build/guide/iris_whole.pt is not a plain state_dict (Weights only load failed. This file can still be loaded, to do so y ...
```

If you trust the file, load it yourself with `torch.load(path, weights_only=False)` and pass the module to `from_torch`.
The simplest fix is to re-save with `torch.save(model.state_dict(), path)` where the model was trained.

**Images.** For a convolutional model, the input row is the flat (channels, height, width) vector. Give
`input_shape=(C, H, W)` (or `(C, L)` for a 1-D signal), or start the module with `nn.Unflatten` or a `view`, which the
import recognizes. A `.pt2` export of an image model should use an example input of shape `(1, C, H, W)`. Section 6 has a
complete convolutional example.

### ONNX

Install: `pip install onnx` (and `onnxruntime` if you want to run the original file or create a QDQ file).

`ml.from_onnx(path_or_ModelProto, calib_x, normalize=None, input_shape=None)` reads a float graph, or a *QDQ* graph (the
quantized format written by `onnxruntime.quantization`). This example exports the PyTorch model above to ONNX (any
exporter works) and imports the file. It continues the PyTorch example:

```python
import numpy as np
import onnxruntime as ort
import torch

torch.onnx.export(model, torch.zeros(1, 4), "build/guide/iris.onnx", input_names=["features"],
                  output_names=["logits"], dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
                  dynamo=False, opset_version=13)

qm_onnx = ml.from_onnx("build/guide/iris.onnx", x_train, normalize=(mean, std))


def onnx_logits(x):
    sess = ort.InferenceSession("build/guide/iris.onnx", providers=["CPUExecutionProvider"])
    return sess.run(None, {"features": ((x - mean) / std).astype("float32")})[0].astype("float64")


table = ml.agreement_report({"test": ml.evaluate(qm_onnx, x_test, y_test, onnx_logits(x_test))}, "ONNX vs int8")
print(table)
qm_onnx.write("build/guide/iris_onnx_fpga.py", top_name="iris_onnx", title="Iris classifier (ONNX)", report=table,
              examples=(x_test, y_test), class_names=["setosa", "versicolor", "virginica"])
```

```text
Accuracy (ONNX vs int8):
    split       n   float    int8   agree
    test       30   1.000   1.000   1.000
```

If the standardization is part of the ONNX graph (a leading `Sub` and `Div` by constants), the importer folds it into
the first layer on its own and you pass no `normalize=`.

**QDQ models.** A graph quantized with `onnxruntime.quantization.quantize_static(..., quant_format=QuantFormat.QDQ)` is
imported too:

```python
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static


class Rows(CalibrationDataReader):
    def __init__(self, x):
        self.rows = iter([{"features": ((r[None] - mean) / std).astype("float32")} for r in x])

    def get_next(self):
        return next(self.rows, None)


quantize_static("build/guide/iris.onnx", "build/guide/iris_qdq.onnx", Rows(x_train), quant_format=QuantFormat.QDQ,
                weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)
qm_qdq = ml.from_onnx("build/guide/iris_qdq.onnx", x_train, normalize=(mean, std))
print("QDQ model: int8 test accuracy", (qm_qdq.predict_int(x_test) == y_test).mean())
```

```text
QDQ model: int8 test accuracy 0.9333333333333333
```

A QDQ file stores quantized weights. The importer turns each stored weight back into its float value, drops the
activation quantize/dequantize pairs, and siliconize quantizes the resulting float function itself. The integer model is
therefore *siliconize's* quantization, with siliconize's scales, not onnxruntime's integer kernels, and it agrees with the QDQ
model on the predicted class, not bit for bit. Weights that were already rounded to 8 bits once carry that rounding
error into the result, which is why this example scores a little below the float file. The same policy applies to
TFLite.

### Keras

Install: `pip install tensorflow-cpu` (Keras 3 is included).

`ml.from_keras(model_or_path, calib_x, normalize=None)` takes a `keras.Sequential`, or the path of a `.keras` or `.h5`
file. A file is loaded with `keras.models.load_model(path, compile=False)` and Keras's safe mode, so a file that contains
a `Lambda` layer (arbitrary code) is refused.

```python
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

import siliconize.ml as ml

X, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
mean, std = x_train.mean(0), x_train.std(0)

# A Sequential model of Dense layers (channels-last Conv2D / pooling work too).
keras.utils.set_random_seed(0)
model = keras.Sequential([keras.Input(shape=(4,)),
                          keras.layers.Dense(8, activation="relu"),
                          keras.layers.Dense(3)])
model.compile(optimizer=keras.optimizers.Adam(0.01),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
model.fit((x_train - mean) / std, y_train, batch_size=len(x_train), epochs=300, shuffle=False, verbose=0)

qm = ml.from_keras(model, x_train, normalize=(mean, std))
table = ml.agreement_report({"test": ml.evaluate(qm, x_test, y_test, model.predict((x_test - mean) / std, verbose=0))},
                            "Keras vs int8")
print(table)
qm.write("build/guide/iris_keras_fpga.py", top_name="iris_keras", report=table, examples=(x_test, y_test),
         class_names=["setosa", "versicolor", "virginica"])

# The same from a saved file. .keras and .h5 both work; Lambda layers are refused.
model.save("build/guide/iris.keras")
model.save("build/guide/iris.h5")
for path in ("build/guide/iris.keras", "build/guide/iris.h5"):
    from_file = ml.from_keras(path, x_train, normalize=(mean, std))
    assert from_file.to_siliconize_source("iris_keras") == qm.to_siliconize_source("iris_keras")
print("the .keras and .h5 imports are identical to the live model")
```

```text
Accuracy (Keras vs int8):
    split       n   float    int8   agree
    test       30   1.000   1.000   1.000
the .keras and .h5 imports are identical to the live model
```

`keras.Sequential` and functional `keras.Model` models with one input and one output are supported (a subclassed model
has code the importer cannot read; a layer used twice is refused). Keras is channels-last: the importer transposes the kernels and reorders the columns of the dense layer after a
`Flatten`, and a Keras image input must have one channel.

### TensorFlow Lite

Install: `pip install tensorflow-cpu` (the importer reads the flatbuffer with the schema that ships in TensorFlow).

`ml.from_tflite(path_or_bytes, calib_x, normalize=None, input_shape=None)` reads float and `int8`/`uint8`/`int16`
`.tflite` files. This continues the Keras example, converting its model to an `int8` file:

```python
import tensorflow as tf

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([((r[None] - mean) / std).astype("float32")] for r in x_train)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
with open("build/guide/iris.tflite", "wb") as f:
    f.write(conv.convert())

qm_tfl = ml.from_tflite("build/guide/iris.tflite", x_train, normalize=(mean, std))
agree = (qm_tfl.predict_int(x_test) == qm.predict_int(x_test)).mean()
print("TFLite import: int8 test accuracy", (qm_tfl.predict_int(x_test) == y_test).mean(),
      "| agreement with the Keras import", agree)
qm_tfl.write("build/guide/iris_tflite_fpga.py", top_name="iris_tflite", class_names=["setosa", "versicolor", "virginica"])
```

```text
TFLite import: int8 test accuracy 1.0 | agreement with the Keras import 1.0
```

As with QDQ, the stored weights are turned back into floats (per tensor or per channel scale and zero point), the
`QUANTIZE`/`DEQUANTIZE` operators on activations are dropped, and siliconize quantizes the float function. The result matches
the TFLite interpreter on the class, not bit for bit. `input_shape` is channels-last, `(H, W, 1)` or `(features,)`, and
defaults to the model's own input.

### JAX

Install: `pip install "jax[cpu]"`.

`ml.from_jax(fn, params, calib_x, normalize=None, example_x=None)` takes a pure function `fn(params, x)` and its
parameters, and traces it with `jax.make_jaxpr`. Calls to `jax.jit` functions and to `jax.nn` are traced through.

```python
import jax
import jax.numpy as jnp
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

import siliconize.ml as ml

X, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
mean, std = x_train.mean(0), x_train.std(0)


# A pure function of (params, x) built from @, + and jax.nn.relu.
def mlp(params, x):
    h = jax.nn.relu(x @ params["w1"] + params["b1"])
    return h @ params["w2"] + params["b2"]


k1, k2 = jax.random.split(jax.random.PRNGKey(0))
params = {"w1": jax.random.normal(k1, (4, 8)) * 0.5, "b1": jnp.zeros(8),
          "w2": jax.random.normal(k2, (8, 3)) * 0.5, "b2": jnp.zeros(3)}


def loss(p, x, labels):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(mlp(p, x)), labels[:, None], axis=1))


xs, ys = jnp.asarray((x_train - mean) / std, dtype=jnp.float32), jnp.asarray(y_train)
grad = jax.jit(jax.grad(loss))
for _ in range(500):                                   # plain gradient descent
    g = grad(params, xs, ys)
    params = jax.tree_util.tree_map(lambda p, d: p - 0.1 * d, params, g)

qm = ml.from_jax(mlp, params, x_train, normalize=(mean, std))
float_logits = np.asarray(mlp(params, jnp.asarray((x_test - mean) / std, dtype=jnp.float32)), dtype=np.float64)
table = ml.agreement_report({"test": ml.evaluate(qm, x_test, y_test, float_logits)}, "JAX vs int8")
print(table)
qm.write("build/guide/iris_jax_fpga.py", top_name="iris_jax", report=table, examples=(x_test, y_test),
         class_names=["setosa", "versicolor", "virginica"])
```

```text
Accuracy (JAX vs int8):
    split       n   float    int8   agree
    test       30   0.967   1.000   0.967
```

Here the float model misclassifies one test row that the integer model happens to get right, so *agreement* is 0.967
and not 1.0. Agreement below 1.0 is not an error: a row near a decision boundary can fall on either side after rounding.
The thing to watch is the accuracy columns.

**Convolutional layouts.** `lax.conv_general_dilated` is accepted in any layout: its `dimension_numbers` name each axis,
so channels-first (`NCHW`/`OIHW`), flax's channels-last (`NHWC`/`HWIO`) and 1-D forms all work, with stride and symmetric
padding, groups and dilation. The model reshapes the flat input row itself. This example uses random weights to
show the layout handling only (the digit classifier in section 6 is trained):

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import siliconize.ml as ml

rng = np.random.default_rng(0)
params = {"k": rng.normal(size=(3, 3, 1, 4)) * 0.3,        # HWIO kernel (flax layout)
          "b": rng.normal(size=4) * 0.1,
          "w": rng.normal(size=(36, 10)) * 0.2}            # 6x6 map -> 3x3 after pooling -> 4 * 3 * 3 = 36


def cnn(p, x):                                             # x: one flat row of 64 pixels per example
    h = x.reshape(-1, 8, 8, 1)                             # NHWC, as flax uses it
    h = lax.conv_general_dilated(h, p["k"], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")) + p["b"]
    h = jax.nn.relu(h)
    h = lax.reduce_window(h, -jnp.inf, lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")   # 2x2 max pooling
    return h.reshape(h.shape[0], -1) @ p["w"]


calib = rng.uniform(0, 16, size=(200, 64))
qm = ml.from_jax(cnn, params, calib, normalize=(0.0, 16.0))
print("layers:", [layer.describe() for layer in qm.float_graph.layers])
ref = np.asarray(cnn(params, jnp.asarray(calib / 16, dtype=jnp.float32)), dtype=np.float64)
print("max |JAX logit - imported float graph logit| =", float(np.max(np.abs(qm.float_graph.forward(calib) - ref))))
```

```text
layers: ['Conv2D(1 -> 4, 3x3)', 'ReLU', 'MaxPool(2x2)', 'Flatten', 'Dense(36 -> 10)']
max |JAX logit - imported float graph logit| = 3.5199569414778864e-07
```

The channels-last feature map is flattened in (H, W, C) order in JAX but in (C, H, W) order in the hardware; the importer
reorders the columns of the dense layer after the flatten, as it does for Keras. The *input row itself* is the hardware
input and must be channels-first (one channel, or NCHW/NCW).

### scikit-learn (linear models, MLPs, pipelines)

Install: `pip install scikit-learn`.

`ml.from_sklearn(estimator, calib_x)` reads a *fitted* estimator. A `Pipeline` may start with a `StandardScaler` or
`MinMaxScaler`, which is folded into the first layer so the hardware takes raw features. You do not pass `normalize=`
together with a scaler.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import siliconize.ml as ml

X, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

est = make_pipeline(StandardScaler(), MLPClassifier((8,), max_iter=2000, random_state=0)).fit(x_train, y_train)
qm_sk = ml.from_sklearn(est, x_train)            # the scaler is folded into the first layer: raw features in
print("scikit-learn: float test accuracy", est.score(x_test, y_test),
      "| int8", (qm_sk.predict_int(x_test) == y_test).mean(),
      "| agreement", (qm_sk.predict_int(x_test) == est.predict(x_test)).mean())
qm_sk.write("build/guide/iris_sklearn_fpga.py", top_name="iris_sklearn")   # CLASS_NAMES come from est.classes_
```

```text
scikit-learn: float test accuracy 1.0 | int8 1.0 | agreement 1.0
```

| Estimator | Imported as |
|---|---|
| `MLPClassifier`, `MLPRegressor` (`activation="relu"` or `"identity"`) | dense + ReLU chain; a classifier ends in argmax |
| `LogisticRegression`, `LinearSVC`, `RidgeClassifier`, `SGDClassifier`, `Perceptron` | one dense layer + argmax |
| `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor` | one dense layer, no argmax (the prediction is `qm.logits_float(x)`) |
| `Pipeline([StandardScaler or MinMaxScaler, estimator])` | the scaler folded into the first layer |

For a classifier, the hardware returns the class **index** into `estimator.classes_`, and the labels are written to the
module as `CLASS_NAMES`. Binary classifiers become two logits, so the class is still an argmax. `tanh` or `logistic`
MLPs, multilabel models and other pipeline steps are refused.

### Decision trees and ensembles (scikit-learn, XGBoost, LightGBM)

Install: `pip install scikit-learn` (and `xgboost`, `lightgbm` if you use them).

Trees map well to FPGAs: each tree is a set of comparators and a leaf select, with no multipliers. `ml.from_trees(model,
calib_x, input_bits=8, leaf_bits=10)` converts `DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*`, and
XGBoost and LightGBM models (the sklearn wrappers or the boosters). `ml.from_sklearn` calls it for scikit-learn trees. Trees
compare raw features, so `normalize=` is refused for them.

```python
import siliconize.ml as ml
from siliconize.ml import trees
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

forest = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0).fit(x_train, y_train)
qt = ml.from_trees(forest, x_train, input_bits=8, leaf_bits=10)     # ml.from_sklearn(forest, x_train) is the same

result = trees.evaluate(qt, x_test, y_test, forest.predict)
print(trees.agreement_report({"test": result}, "forest vs integer model"))
qt.write("build/guide/iris_forest_fpga.py", top_name="iris_forest", class_names=["setosa", "versicolor", "virginica"])

# XGBoost and LightGBM go through the same call.
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

xgb = XGBClassifier(n_estimators=5, max_depth=2, random_state=0).fit(x_train, y_train)
lgb = LGBMClassifier(n_estimators=5, max_depth=2, num_leaves=4, min_child_samples=3, random_state=0,
                     verbose=-1).fit(x_train, y_train)
for name, m in (("xgboost", xgb), ("lightgbm", lgb)):
    q = ml.from_trees(m, x_train)
    print(name, "integer test accuracy", (q.predict_int(x_test) == y_test).mean(),
          "| agreement with the framework", (q.predict_int(x_test) == m.predict(x_test)).mean())
    q.write(f"build/guide/iris_{name}_fpga.py", top_name=f"iris_{name}")
```

```text
Accuracy (forest vs integer model):
    split       n   float     int   agree leaf-only
    test       30   0.933   0.933   1.000     1.000
xgboost integer test accuracy 0.9333333333333333 | agreement with the framework 1.0
lightgbm integer test accuracy 0.9 | agreement with the framework 1.0
```

The generated module is nested `if`/`else` per tree on unsigned 8-bit inputs (abridged):

```python
INPUT_OFFSETS = [4.2, 2.0, 1.0, 0.1]   # host side only
INPUT_SCALES = [0.1, 0.1, 0.1, 0.1]
LEAF_SCALE = 0.0003913894324853229   # real value of one score step

def iris_forest(x: Array[UInt[8], 4]) -> tuple[Array[UInt[12], 3], UInt[2]]:
    s0 = BASE[0]
    ...
    # tree 0
    if x[3] <= 7:
        a0 = 511
        a1 = 0
        a2 = 0
    else:
        if x[2] <= 39:
        ...
```

Two settings control the fixed-point representation. See [section 4](#tree-thresholds-and-leaf-values).

* `input_bits` (default 8, up to 16): bits per input feature. Features that sit on a decimal grid (integers, Iris's
  0.1 cm, ...) and fit in 8 bits are quantized *exactly*, so a comparison is exact. Other features get an affine grid;
  that is the only place the integer model can differ from the framework on raw inputs, and more bits trade LUTs for
  resolution.
* `leaf_bits` (default 10): bits of each leaf value. Rounding the leaves is the only other approximation. The
  `leaf-only` column of the report isolates it.

A NaN in the calibration data or in `quantize_input` raises `ValueError`: the hardware has no default branch for
missing values.

---

## 3. Supported layers and what is refused

The supported models are graphs of layers on a flat feature vector, an image `(channels, height, width)` or integer
token ids: a tensor may feed several layers (a residual connection) and the transformer ops below are supported too.

| Layer | PyTorch (`torch.export`) | Keras (`Sequential`) | JAX (`make_jaxpr`) | ONNX | TFLite |
|---|---|---|---|---|---|
| Dense (+ bias) | `nn.Linear`, `x @ W.T + b`, `addmm`/`mm` | `Dense` | `x @ W + b`, `W @ x + b` | `Gemm`, `MatMul` + `Add` | `FULLY_CONNECTED` (+ fused `RELU`) |
| Conv1D / Conv2D | `nn.Conv1d/2d` (stride, padding, `groups=` also depthwise, `dilation=`) | `Conv1D/2D` (`valid`, or `same` with stride 1 and an odd kernel; `groups=`, `dilation_rate=`), `DepthwiseConv2D` | `lax.conv_general_dilated` in any layout (stride, symmetric padding, `feature_group_count`, `rhs_dilation`) | `Conv` (symmetric pads, `SAME_*` as for Keras; `group`, `dilations`) | `CONV_2D`, `DEPTHWISE_CONV_2D` (`VALID`, or `SAME` as for Keras) |
| MaxPool / AvgPool | `nn.MaxPool1d/2d`, `nn.AvgPool1d/2d` (no padding, no `ceil_mode`) | `MaxPooling/AveragePooling 1D/2D` (`valid`) | `lax.reduce_window` with `lax.max`, or `lax.add` then `/ window size` (no padding) | `MaxPool`, `AveragePool` | `MAX_POOL_2D`, `AVERAGE_POOL_2D` (`VALID`) |
| ReLU | `nn.ReLU`, `torch.relu`, `F.relu` | `activation="relu"`, `ReLU()` | `jax.nn.relu`, `jnp.maximum(x, 0)` | `Relu` | `RELU`, fused `RELU` |
| Nonlinearities (lookup table, see below) | `nn.Sigmoid`, `Tanh`, `GELU` (both forms), `SiLU`, `Hardsigmoid`, `Hardswish`, `LeakyReLU`, `ELU`, `ReLU6` / `Hardtanh`, `torch.clamp`, `torch.exp` | `Activation("sigmoid" / "tanh" / "gelu" / "silu" / "swish" / "hard_sigmoid" / "hard_silu" / "elu" / "leaky_relu" / "relu6" / "exponential")` (also as a `Dense` activation), `LeakyReLU`, `ELU`, `ReLU(max_value=6)`, `gelu(approximate=True)` | any elementwise function of the primitives `tanh`, `logistic`, `exp`, `erf`, `+ - * /`, `max`, `min`, `select`, ... : `jnp.tanh`, `jax.nn.sigmoid` / `gelu` / `silu` / `elu` / `leaky_relu` / `relu6` / `hard_swish`, `jnp.clip`, `jnp.exp`, or your own formula | `Sigmoid`, `Tanh`, `Gelu` (both), `HardSigmoid`, `HardSwish`, `LeakyRelu`, `Elu`, `Clip`, `Exp` (no SiLU operator: `Mul(x, Sigmoid(x))` is refused) | `LOGISTIC`, `TANH`, `GELU`, `HARD_SWISH`, `LEAKY_RELU`, `ELU`, `EXP`, `RELU6`, `RELU_N1_TO_1`, and the fused `RELU6` / `RELU_N1_TO_1` / `TANH` |
| Flatten, Dropout, Identity | yes; a leading `view`/`Unflatten` gives the input its image shape | yes | no-ops; reshapes of the input row to an image and of a feature map to a vector | `Flatten`, `Reshape`, `Dropout`, `Identity` | `RESHAPE` to (batch, features), or of the input to an image |
| Argmax (last layer only) | `torch.argmax(x, -1)` | (use the class output) | `jnp.argmax(x, axis=-1)` | `ArgMax` | `ARG_MAX` |
| Softmax (any axis of any tensor, with a mask; see below) | `nn.Softmax(dim=-1)`, `F.softmax` | `Softmax()`, `activation="softmax"` | `jax.nn.softmax(x)` | `Softmax` | `SOFTMAX` |
| LayerNorm / RMSNorm (every row of a vector or a sequence) | `nn.LayerNorm`, `nn.RMSNorm` | `LayerNormalization`, `RMSNormalization` | (not recognized) | `LayerNormalization`, `RMSNormalization` | `LayerNormalization` as the converter writes it (`MEAN`, `SQUARED_DIFFERENCE` or `SUB` + `MUL`, `ADD` epsilon, `RSQRT`, `MUL` gamma, `ADD` beta over the last axis, read as one LayerNorm); other uses of those operators are refused |
| GroupNorm / InstanceNorm (channels first, feature map or vector) | `nn.GroupNorm` (also `groups=channels`) | `GroupNormalization` (channels last) | (not recognized) | `GroupNormalization`, `InstanceNormalization`, and PyTorch's exported `Reshape` / `InstanceNormalization` / `Reshape` / `Mul` / `Add` chain | (no builtin) |
| BatchNorm (folded, no hardware) | `nn.BatchNorm1d/2d` after a Linear/Conv | `BatchNormalization` after a Dense/Conv | (not recognized) | `BatchNormalization` | (the converter folds it) |
| LSTM / GRU (one layer or a stack, batch 1) | `nn.LSTM`, `nn.GRU` (`bidirectional=True`; `h_n`, `out[:, -1]` or `out`) | `LSTM`, `GRU` (`return_sequences`, `reset_after=True`), `Bidirectional(merge_mode="concat")` | (not recognized) | `LSTM`, `GRU` (forward or `direction="bidirectional"`, `linear_before_reset=1`; `Y` or `Y_h`) | (no builtin) |
| ConvTranspose1D / 2D | `nn.ConvTranspose1d/2d` | `Conv1DTranspose`, `Conv2DTranspose` (`valid`, `same`) | (not recognized) | `ConvTranspose` | (not yet) |
| Upsample (nearest, bilinear) | `nn.Upsample`, `F.interpolate` | `UpSampling1D/2D` | (not recognized) | `Resize` | (not yet) |

An image is flat in (channels, height, width) order; a 1-D signal is a Conv2D of height 1.

**Graph ops** (residual blocks, attention and embeddings; docs/ML.md, "Graph ops"). Every tensor is a flat list with a
shape, the batch axis (of 1) is dropped, and the ops are integer-only: `Add` / `Mul` requantize to a common scale
(a constant operand is quantized to int8 and broadcast), `MatMul` of two activations accumulates int8 x int8 into int32
and requantizes, `Transpose` / `Reshape` / `Concat` / `Slice` / `Split` are wiring, and a `Gather` on a constant table
is an int8 ROM indexed by the integer model input (the model then takes token ids). A `Dense` / `Linear` on a
`(rows, features)` tensor is applied to every row.

| Op | PyTorch | Keras (functional) | JAX | ONNX | TFLite |
|---|---|---|---|---|---|
| Residual (a tensor used twice) | any | any | any | any | any |
| Add / Mul of two activations | `a + b`, `a * b` | `Add`, `Multiply` | `a + b`, `a * b` | `Add`, `Mul` | `ADD`, `MUL` |
| Add / Mul of a constant (broadcast) | `a + c`, `a * c` | `Rescaling` (scale, offset) | `a + c`, `a * c`, `a / c` | `Add`, `Mul`, `Sub` | `ADD`, `MUL` |
| MatMul of two activations | `torch.matmul`, `@`, `bmm` | `Dot(axes=(2, 1) or (2, 2))` | `a @ b`, `a @ b.T`, `einsum` forms of `dot_general` | `MatMul` | `BATCH_MATMUL` (`adj_y`) |
| Transpose | `permute`, `transpose` | `Permute` | `jnp.transpose` | `Transpose` | `TRANSPOSE` |
| Reshape | `view`, `reshape`, `flatten` | `Reshape`, `Flatten` | `reshape` | `Reshape`, `Flatten` | `RESHAPE` |
| Concat | `torch.cat` | `Concatenate` | `jnp.concatenate` | `Concat` | `CONCATENATION` |
| Split / Slice | `torch.split`, `x[:, a:b]` | `Cropping1D` | `jnp.split`, `x[:, a:b]` | `Split`, `Slice` | `SPLIT`, `SPLIT_V`, `SLICE`, `STRIDED_SLICE` |
| Gather (embedding) | `nn.Embedding` | `Embedding` | `table[ids]`, `jnp.take` | `Gather` | `GATHER` |

The batch axis stays first and untouched (a transpose that moves it, a concatenation or slice along it, a reshape that
changes it are refused). Not supported: `Sub` of two activations, broadcasting between two activations of different shapes, `Gather` of anything
but the model input (or one element along an axis). A size-1 axis (the batch axis of 1 that a transformer moves with a
transpose) is not tracked, so a transpose or reshape that only moves it is a no-op.

**Attention** (docs/ML.md, "Attention and a tiny transformer"): `nn.MultiheadAttention`, `F.scaled_dot_product_attention` and
hand-written attention in PyTorch, the same modules exported to ONNX, the opset-23 `Attention` operator, Keras `MultiHeadAttention`
(functional models), its TFLite export and JAX / Flax attention written with `jnp.einsum` are read as
Q/K/V `Dense` layers, `Transpose` / `Reshape` to heads, `MatMul`, `Softmax` over the keys and `MatMul`: the `1 / sqrt(d)` scale is
folded into the requantization of the score `MatMul`, a causal or padding mask (`is_causal`, `attn_mask`, a constant
additive mask of 0 and `-inf` / `-1e9`) into the `Softmax` (excluded entries get probability exactly 0). A `Softmax` over
any axis of any tensor works in the middle of a model; `LayerNorm` / `RMSNorm` work on every row of a `(rows, features)` tensor.
Not supported: `jax.nn.dot_product_attention` (write the einsums), Keras `MultiHeadAttention` with an `attention_mask` tensor or in a
`Sequential` model, grouped-query attention, attention dropout, a key/value cache, `softcap`, and an additive attention bias other than a mask. Export GELU at ONNX opset 20 or newer (the `Gelu` operator).

```python
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(16, 2, batch_first=True)
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(8 * 16, 3)

    def forward(self, x):                                   # x: one flat row of 8 * 16 features
        x = x.view(1, 8, 16)
        mask = torch.triu(torch.ones(8, 8, dtype=torch.bool), 1)       # causal
        return self.head(self.norm(x + self.attn(x, x, x, attn_mask=mask, need_weights=False)[0]).reshape(1, -1))

qm = ml.from_torch(Block().eval(), calib_x)        # or export to ONNX (opset_version=17 or 20) and ml.from_onnx(path, calib_x)
```

A complete model, trained and compared against the float one: `examples/ml/train_tiny_transformer.py` (token embedding,
attention, LayerNorm, GELU MLP, residuals; test accuracy 0.997 float = int8). Generated for the target
board (`--board`), it fits a small FPGA: every stage becomes a loop over tensors in RAM, and on a Spartan-6 XC6SLX9 the
board design takes 4,900 of 5,720 LUTs, meets 50 MHz and matches Python on the board (docs/ML.md, "Transformer capacity").

**Nonlinearities** (sigmoid, tanh, GELU in both forms, SiLU/Swish, HardSigmoid, HardSwish, LeakyReLU, ELU, Clip/ReLU6, Exp)
are one lookup-table layer: 256 int8 entries computed exactly from the float function, in the generated module a constant
list indexed by the activation (`A0_TABLE[x + 128]`), compiled to a ROM. A table may follow any Dense layer, also the
last one (`Dense -> Sigmoid`: the module then returns int8 values on the sigmoid's scale), and a Softmax may follow a table.
Details and limits: [ML.md](ML.md), *Nonlinearities*.

**Sequence models and decoders** (LSTM, GRU, transposed convolution, upsampling; arithmetic in [ML.md](ML.md)). A recurrent layer
takes the flat (time, feature) input with a fixed number of steps (read from the model's input shape: PyTorch `x.view(1, T, F)` or a
`(1, T, F)` input with `input_shape=(T, F)`, Keras `Input((T, F))`, ONNX input `(T, 1, F)` or, with `layout=1`, `(1, T, F)`),
starts from a zero state and returns its last hidden state or every step. The generated module has one hardware loop over the
steps whose gate matrices are the same multipliers every step. A bidirectional layer (PyTorch `bidirectional=True`, Keras `Bidirectional`, ONNX `direction="bidirectional"`) is two of these loops, one on the reversed sequence. Not supported: initial or cell state,
`linear_before_reset=0` / `reset_after=False` GRUs, non-default gate activations (all refused with a message).

```python
class Net(nn.Module):                                   # LSTM(1 -> 4) -> Linear(4 -> 3), 16 time steps
    def __init__(self):
        super().__init__(); self.rnn = nn.LSTM(1, 4, batch_first=True); self.fc = nn.Linear(4, 3)
    def forward(self, x):
        _, (h, _) = self.rnn(x.reshape(-1, 16, 1)); return self.fc(h[0])
qm = ml.from_torch(Net().eval(), calib_x)               # hidden size 8 as in examples/ml/train_seq_lstm.py: test 0.834 float, 0.836 int8, agreement 0.992
```

**Anything else raises `siliconize.ml.UnsupportedLayer`**, and the message names the layer or operation. These were run:

| Model contains | Message (shortened) |
|---|---|
| PyTorch `Mish`, `Softplus` | `PyTorch operation aten.softplus.default is not supported (supported: Linear, Conv, pooling, ReLU, sigmoid, tanh, GELU, SiLU, ..., BatchNorm, LayerNorm, RMSNorm, Softmax, ...)` |
| PyTorch `BatchNorm1d` after a ReLU | `BatchNorm can only be folded into the Dense/Conv layer right before it (it follows ReLU: put it before the activation)` |
| An additive attention bias that is not a mask (alibi, relative positions) | `an additive attention mask must hold 0 (kept) or a large negative number (excluded), not other biases` |
| Keras `Dense(activation="softplus")` (also `selu`) | `Keras layer 'dense': activation 'softplus' is not supported (use 'relu', 'softmax', 'linear' or one of elu, exponential, ...)` |
| Keras `GlobalAveragePooling2D` | `Keras layer 'global_average_pooling2d' (GlobalAveragePooling2D) is not supported` |
| JAX `jnp.sort`, `lax.reduce_max` on the activation | `JAX primitive 'reduce_max' is not supported on the activation (supported: x @ W, + b, jax.nn.relu / max(x, 0) and other elementwise functions (tanh, sigmoid, gelu, ...), argmax, ...)` |
| scikit-learn `MLPClassifier(activation="tanh")` | `MLPClassifier: activation 'tanh' is not supported (use 'relu' or 'identity')` |

Also refused: padded pooling, several inputs or outputs,
TFLite `SUB` outside a LayerNorm chain, ONNX `QLinearConv` and `Softplus`, `Sub` of two activations. Trees: multi-output trees, `HistGradientBoosting`, AdaBoost, bagging,
categorical splits, linear trees and XGBoost `dart` / `gblinear` raise `UnsupportedModel` (a subclass of
`UnsupportedLayer`).

**Softmax, LayerNorm, RMSNorm and BatchNorm** (docs/ML.md has the arithmetic). A `Softmax` that is the last layer (optionally
followed by `Argmax`) makes the module return uint8 probabilities (scale 1/255) and the class, which is the argmax of the int8 values going
into the softmax, so it always equals the argmax of the logits; in the middle of a model (attention scores, any axis) its uint8 probabilities feed the next layer. `LayerNorm` / `RMSNorm` work on every row of the last axis with their learned scale and bias quantized like weights. `BatchNorm` (inference mode) is folded into the
Dense/Conv layer right before it at import and costs no hardware; put it before the activation (`Linear -> BatchNorm -> ReLU`),
after a ReLU or pooling layer it is refused. All four work in PyTorch, Keras and ONNX; LayerNorm (the converter's operator chain, M16.17) and Softmax also in TFLite, Softmax in JAX
(`jax.nn.softmax`). The torch, Keras and ONNX importers reproduce the framework's float output to 3e-6 and the int8 models agree with it
on 0.98 to 1.00 of the inputs (`tests/test_ml_norm.py`):

```python
model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.LayerNorm(8), nn.ReLU(), nn.Linear(8, 3), nn.Softmax(dim=-1)).eval()
qm = ml.from_torch(model, x)           # BatchNorm folded; LayerNorm and Softmax become integer helpers
qm.write("net_fpga.py", "net")         # outputs: 3 uint8 probabilities, then the class
```

---

## 4. Quantization

Quantization stores each real number `r` as an integer `q` times a scale `s`, so `r ≈ s·q`. siliconize uses symmetric
quantization (zero point 0), the scheme of TFLite `int8` and of most FPGA inference engines.

| Step | Integer form | Where the numbers come from |
|---|---|---|
| Input | `q_x = clamp(floor(x / s_in + 1/2), -128, 127)` | `s_in = max abs(x_calib) / 127`. This is the only float step and it runs on the host, before the FPGA. |
| Weights | `int8`, `q_w = round(w / s_w)` in [-127, 127] | Hidden layers: one scale per output channel. Output layer: one scale for the whole tensor. |
| Bias | `int32`, `q_b = round(b / (s_in · s_w))` | Already on the accumulator's scale. |
| Accumulate | `acc[j] = q_b[j] + sum_i q_w[j,i] · q_x[i]` | Exact: the compiler sizes every adder from the value ranges, so nothing overflows. |
| Requantize | `y = (acc · M0 + (1 << (n-1))) >> n` | `M = s_in · s_w[j] / s_out = M0 · 2^-n`, with a 15-bit integer `M0`. |
| ReLU and clamp | `min(max(y, lo), hi)` | `[0, 127]` after a ReLU (the ReLU is the lower clamp), otherwise `[-128, 127]`. |
| Output | logits = the output layer's accumulators; class = first index of the maximum | Every logit has the same scale (`LOGIT_SCALE`), so the argmax compares like with like. |

"Multiply and shift" is how a hardware multiplier does `acc × (a real number less than 1)` without a divider: multiply
by the integer `M0`, add half, and shift right by `n`. Rounding is round-half-up, also for negative values, and the
hardware implements Python's `>>` exactly, so the Python model and the FPGA agree on negative numbers too.

### 4-bit weights

`weight_bits=4` on any import function (`ml.from_onnx(model, calib_x, weight_bits=4)`, and the same for the other front
ends) quantizes Dense and Conv weights to signed int4 in [-7, 7], per output channel, with the clipping point chosen to
minimize the weight rounding error. Activations stay int8 and the accumulator exact, so only the weights shrink: the
products are 4 x 8 bits and the weight tables and multipliers get smaller. The default is 8 and its output is unchanged;
int4 is never chosen for you, because it costs accuracy that depends on the model (docs/ML.md has the figures: the digits
CNN goes from 0.933 to 0.900, Iris from 0.967 to 0.900 on the held-out sets). The example scripts' report then adds a table
of float / int8 / int4 accuracy and agreement. A QDQ ONNX file whose weights are stored as int4 is read as float weights,
like any QDQ model, and quantized again with the `weight_bits` you give.

### Float weights and activations

`weight_format="float16"` (or `"bfloat16"`, `"float32"`) on any import function keeps the model in that IEEE format end
to end instead of quantizing to int8: `ml.from_onnx(model, calib_x, weight_format="float16")`. The result is a
`FloatModel` (not a `QuantizedModel`) whose `.write(path, "name")` produces an ordinary siliconize program over
`Float16` ports (one port per input and per logit, plus the class index). It is opt-in, never chosen for you (int8
stays the default), and exclusive with `weight_bits=`; the compiler never changes the format to make a model fit. Only
Dense, Conv, MaxPool, AvgPool, ReLU, Flatten/Reshape and Add are supported; any other layer is refused with its name. The
arithmetic (accumulation order, rounding) and the costs are in [ML.md, "Float inference"](ML.md#float-inference-weight_format).

### Calibration data

`calib_x` is a sample of input rows, in the same raw domain that the hardware will receive (before any `normalize=`
standardization, which the import applies for you). Two scales come from it:

* the **input scale** `s_in`, the largest absolute input value divided by 127;
* the scale of each **hidden layer's output**, the largest absolute value the layer produced on the sample, divided by 127.

Inputs or activations larger than anything in the sample are clamped to the `int8` range, not wrapped. So the sample
should cover the range of the data the model will see, including the largest values, and an unrepresentative sample
(one class only, or a narrow slice of time) can clip real inputs. A few hundred rows is plenty. The training set itself is
a good default, and it is what all the examples above use.

How much it matters depends on the model. On the 8x8 digits network from [section 6](#6-worked-examples), changing only
the calibration sample gave (360 held-out images):

| Calibration sample | int8 accuracy | agreement with float |
|---|---|---|
| all 1,437 training images | 0.947 | 0.997 |
| 64 random training images | 0.944 | 0.994 |
| 8 random training images | 0.947 | 0.992 |
| 64 images of the digit 0 only | 0.942 | 0.992 |

This small network barely noticed even a poor sample. A deeper network, or one whose inputs have a wide dynamic range,
will be less forgiving, so check the agreement report after changing the sample.

One input scale is shared by all features. A feature with a much smaller range than the others gets few `int8` levels.
Standardizing the features (`normalize=(mean, std)`) gives every feature a similar range, and it costs the hardware
nothing: the standardization is folded into the first layer's weights (`W' = W / std`, `b' = b - W' @ mean`), and the
board takes raw measurements.

### Reading the accuracy report

```text
Accuracy (digits CNN vs int8):
    split       n   float    int8   agree
    test      360   0.947   0.947   0.997
```

* `float` is your framework's accuracy on that data.
* `int8` is the accuracy of the integer model, which is exactly what the FPGA computes.
* `agree` is the share of rows where the two models predict the same class. If `int8` matches `float` but `agree` is
  below 1, a few rows near a decision boundary moved in opposite directions. That is rounding and not a bug.

Judge the model by the `int8` column and use `agree` to tell whether a difference comes from quantization. If `float` is
itself low, the model is the problem. The generated module's docstring records the table, so the file carries its own
evidence. The importer check line (printed by the example scripts in the repository) shows the largest difference between the
framework's logits and the imported float model, which should be about 1e-6 (float32 rounding).

### Tree thresholds and leaf values

A tree needs no weights, so its quantization is different:

* **Inputs** are unsigned 8-bit (`input_bits`) values: `q = clamp(floor((x - offset) / scale + 1/2), 0, 255)`, per
  feature. The range covers the calibration data and every threshold of that feature, with one step of margin, so an
  input beyond the calibration range clamps to a code that is still on the right side of every threshold.
* **Thresholds** become integers `T` so that the integer comparison `x[f] <= T` gives *exactly* the framework's decision
  on the dequantized input (`<=` for scikit-learn and LightGBM, `<` for XGBoost, with float32 inputs for scikit-learn and
  XGBoost). The tests check this at, below and above every threshold.
* **Leaves** are fixed-point integers with one scale for the model: `round(v / LEAF_SCALE)`, with
  `LEAF_SCALE = max abs(leaf) / (2^(leaf_bits-1) - 1)`. Scores are exact integer sums. A forest's average is replaced by
  its sum (same argmax). The class is the first largest score.

---

## 5. From the generated Python to hardware

### Compile

```console
$ python -m siliconize --list-boards
icebreaker   1BitSquared iCEBreaker - iCE40UP5K-SG48, 12 MHz, 115200 baud via FTDI FT2232H (channel B); flows: icestorm, radiant (untested); not run on real hardware yet
ulx3s_12f    Radiona ULX3S (12F) - LFE5U-12F-6BG381C, 25 MHz, 115200 baud via FTDI FT231X; flows: trellis, diamond (untested); not run on real hardware yet
tangnano9k   Sipeed Tang Nano 9K - GW1NR-LV9QN88PC6/I5, 27 MHz, 115200 baud via BL702 (USB-JTAG/UART); flows: apicula, gowin (untested); not run on real hardware yet
arty_a7_35   Digilent Arty A7-35T - xc7a35ticsg324-1L, 100 MHz, 115200 baud via FTDI FT2232HQ; flows: vivado; not run on real hardware yet
...
```

The output of a real run for the committed PyTorch Iris module `examples/ml/iris_torch_fpga.py` on the iCEBreaker (the long first
line is shortened). Any other board prints the same kinds of lines for its own clock, UART and flows:

```console
$ python -m siliconize examples/ml/iris_torch_fpga.py --board icebreaker --lint --sim -o build/guide/out_iris
siliconize: compiled examples/ml/iris_torch_fpga.py:iris_torch(x_0: SInt[8], ..., x_3: SInt[8]) -> result_0_0: SInt[16], result_0_1: SInt[16], result_0_2: SInt[16], result_1: UInt[2]  [262 operations]
  build/guide/out_iris/iris_torch.v  design (`iris_torch` top level, `iris_torch_pipe` pipelined datapath)
  build/guide/out_iris/tb_iris_torch.v self-checking testbench
  build/guide/out_iris/iris_torch_vectors.hex 1512 golden vectors from Python (1512 corner + random)
  timing: pipelined for 12 MHz (ice40): latency 2 cycle(s), 2 stage(s), +96 register bits, estimated Fmax 13.4 MHz
    stage delays (ns): 73.4, 40.7  (budget 73.5 ns per stage)
  build/guide/out_iris/iris_torch_icebreaker.v 1BitSquared iCEBreaker top level `siliconize_top` (UART bridge, 115200 baud)
  build/guide/out_iris/build_icestorm.sh icestorm build (icebreaker.pcf)
  build/guide/out_iris/build_radiant.tcl radiant build (icebreaker_radiant.pdc)  [UNTESTED: generated, never run]
  build/guide/out_iris/tb_iris_torch_icebreaker.v board-level UART testbench
  build/guide/out_iris/iris_torch_board.json host layout (design hash fd3bd7bfb19b6b0f)
  note: siliconize has not been run on a real 1BitSquared iCEBreaker yet (pins from the board's public constraints file)
lint: clean (verilator -Wall)
simulation (verilator): PASS: all 1512 vectors matched the Python model
board simulation (verilator, UART at 115200 baud): PASS: all 256 UART transactions matched the Python model (248 pipelined, up to 8 in flight)
```

What the lines mean:

* **`compiled ... [262 operations]`**: the model became a dataflow graph of 262 operations. The port list shows the
  hardware interface: every input element and every output element is a port.
* **`.v` files**: the Verilog design, a self-checking testbench, and 1,512 *golden vectors* (inputs and the outputs the
  Python function produced).
* **`timing: ... latency 2 cycle(s)`**: the design is pipelined to the board's clock (12 MHz here, taken from the board;
  you do not choose it). A result comes out 2 clock cycles after its input, and a new input can enter every cycle. The
  stage delays are estimates; the vendor tool's timing report is the final check.
* **`lint: clean`**: Verilator lint with all warnings on.
* **`simulation: PASS`**: the generated Verilog, simulated, matched Python on all 1,512 vectors.
* **`board simulation`**: the same, through the board's USB-serial bridge.
* **`fit: ...`**: an estimate of the area, printed for every board's device: enforced for Spartan-6, ECP5, Artix-7 and MAX 10, reported only for iCE40; discussed next.

Run `python -m siliconize --help` for `--netlist` (simulate the vendor's or Yosys's synthesized netlist against Python),
`--synth` (Yosys resource counts) and `--build` (run the board's tested bitstream flow). Which flow `--build` runs depends on the board: Yosys + nextpnr for iCE40, ECP5 and Gowin; a vendor tool where the family needs one
(Xilinx Spartan-6 needs ISE 14.7, which its `build_ise.sh` runs, in a Docker image if ISE is not installed).

### Resources: LUTs, DSPs, latency, fit

An FPGA is a grid of small lookup tables (**LUTs**, which implement any small logic function), **flip-flops** (one bit of
state each), **block RAMs**, and **DSP blocks** (hard multiplier-accumulators). A small device such as the Spartan-6 XC6SLX9 has 5,720 LUTs and 16
DSP48A1 blocks; `--list-boards` and [BOARDS.md](BOARDS.md) name the device of every board.

* **LUTs** pay for adders, comparators and multiplications by small constants (a constant weight is turned into
  shifts and adds).
* **DSPs** do the multiplications that are too long to be done that way.
* **Latency** is the cycles from input to result. A fully unrolled network (the Iris examples) produces one result per cycle
  after the pipeline fills. A convolutional model uses one hardware loop per layer, so its latency is thousands of cycles
  per image, and it handles one image at a time.
* **`fit`** is the compiler's area estimate for the whole design, including the board's USB-serial bridge. With `--board`
  the compiler checks it against the device and **refuses a design that does not fit**:

  ```console
  $ python -m siliconize build/guide/bigforest_fpga.py --board <spartan6-board> -o build/guide/out_forest
  error: bigforest does not fit <spartan6-board> (xc6slx9-2-tqg144): needs about 6,626 of 5,720 LUTs (116%), ... The Verilog is written; the vendor map would overmap it. Share more, shrink the design or choose a bigger device.
  ```

  (This is a 20-tree, depth-6 random forest on the 64-pixel digits, 10 classes. The fit check is calibrated against vendor
  builds, and enforced, for Spartan-6 (ISE map), ECP5 (nextpnr), Artix-7 (Vivado) and MAX 10 (Quartus); for iCE40 the estimate is reported but not enforced.)

The estimate is deliberately conservative. For the Iris module on a Spartan-6 board it said 2,103 LUTs; the vendor tool's full build of the
equivalent module measured 1,576 (section 6). For a convolutional model the compiler also **shares multipliers** on its own
to fit the device's DSP blocks (the digits CNN below needs 40 multipliers and uses 13 shared units: "xc6slx9: 40 DSP blocks
needed, 16 available: sharing 13 multipliers"), trading cycles for area.

### When a model does not fit

Make the model smaller. There is deliberately no per-design tuning switch to flip. The compiler derives the clock from the
board, the multiplier sharing from the device, and the bit widths from the value ranges. What you control is the model:

1. **Fewer channels or units.** A convolution's cost grows with its output channels and a dense layer's with
   inputs times outputs. The digits network below with 3 conv channels uses 2,931 LUTs on the board, and with 4 channels it
   fits but uses 3,885 (section 6).
2. **A shallower or smaller ensemble.** A tree's cost grows with its comparators, and a forest's with classes times
   trees. Fewer trees or less depth cuts it directly (the 20-tree, depth-6 forest above does not fit; 10 trees at depth 5
   needs about 3,100 LUTs by the estimate).
3. **Fewer input features, narrower input rows, or a pooling layer early** to shrink the feature maps.
4. **A bigger device**, by naming another board in `--board`.

### Run on a board

`--board <your-board>` wraps the design in a UART bridge to the board's USB-serial port. The board identifies the design it holds,
and every frame carries a CRC-16, so a wrong bitstream or a damaged byte is detected instead of being silently accepted.

1. **Build the bitstream** with the board's flow: `--build` runs it for the open-source flows (iCE40, ECP5, Gowin); for the vendor
   flows run the generated build script in the output directory (`build/guide/out_iris`), for example `build_ise.sh`,
   `build_vivado.tcl` or `build_quartus.tcl`.
2. **Load it** with the board's own programmer (`iceprog`, `openFPGALoader`, the vendor tool). Only one board has a built-in loader
   (`--load BIN`, see [BOARDS.md](BOARDS.md)).
3. **Check it against Python on the chip.** The host runs the golden vectors over the serial port:

   ```console
   $ python -m siliconize.host build/guide/out_iris/iris_torch_board.json --port <port>
   ```

4. **Send your own input:** the arguments are the `int8` values that `quantize_input` produces, one per input port
   (`x_0..x_3`):

   ```console
   $ python -m siliconize.host build/guide/out_iris/iris_torch_board.json --port <port> --call 88 56 21 3
   ```

   The result is the logits followed by the class index.

The summary ends with a count of *link retries*. Zero means every frame arrived intact; a non-zero count means the link had
to resend frames. The protocol is described in [docs/BOARDS.md](BOARDS.md). Other boards, such as the iCEBreaker
(iCE40), ULX3S (ECP5), Tang Nano 9K, Arty A7, Basys 3 and MAX1000, are listed by `--list-boards`. Of those, the project's hardware regression has so far run on one Spartan-6 board (see [HW_RESULTS.md](HW_RESULTS.md)); the build flows of the others are generated but
mostly untested (see [BOARDS.md](BOARDS.md)).

---

## 6. Worked examples

Numbers in this section come from two places and are labelled. **"Measured on the board"** values are from a regression
run on the project's reference board (Xilinx Spartan-6 XC6SLX9, 50 MHz) with an ISE 14.7 build: LUTs and slices from the vendor map,
the timing report, and results read back over USB and compared with Python. They are recorded in
[HW_RESULTS.md](HW_RESULTS.md), for the committed example modules in `examples/ml/`, which were trained with a
different random split from the code in this guide, so the weights (and the LUT counts) are close to, but not the same
as, the modules you generate here. **"Compiler estimate"** values come from running the commands above.

### Example 1: Iris, 4 → 8 (ReLU) → 3

The module is `iris_torch_fpga.py` from section 2. The same network from each front end is in the repository's
`examples/ml/`.

| | Result |
|---|---|
| Quantization check (this guide's run, 30 held-out rows) | float 1.000, `int8` 1.000, agreement 1.000 |
| Python = RTL simulation (Verilator) | all 1,512 test vectors match |
| Compiler estimate (Spartan-6, 50 MHz) | 5 cycles latency, a new result every cycle, about 2,103 of 5,720 LUTs |
| **Measured on the reference board (Spartan-6 XC6SLX9)** (`examples/ml/iris_torch_fpga.py`) | **1,586 LUTs**, **8 DSP48A1** of 16, timing met at 50 MHz, **1512/1512** results from the FPGA matched Python, 0 link retries, about 2,150 calls per second over USB |

The other Iris front ends measured on the same board, all 1512/1512 and all with timing met (numbers from the latest
hardware regression, [HW_RESULTS.md](HW_RESULTS.md), which has the current figures):

| Front end | LUTs | DSP48A1 |
|---|---|---|
| ONNX | 1,582 | 8 |
| Keras | 1,913 | 5 |
| JAX | 1,694 | 6 |
| scikit-learn MLP | 1,782 | 6 |
| TFLite | 1,747 | 6 |
| Random forest (5 trees, depth 3) | 573 | 0 |

### Example 2: handwritten digits (8x8) with a CNN

scikit-learn's `load_digits` has 1,797 images of 8x8 pixels (0 to 16), included with scikit-learn. The network is
`Conv2d(1 → 3, 3x3) → ReLU → MaxPool(2) → Linear(27 → 10)`:

```python
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

import siliconize.ml as ml

X, y = load_digits(return_X_y=True)                     # 8x8 images, pixels 0..16, one flat row of 64 per image
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=360, random_state=0)

torch.manual_seed(0)
model = torch.nn.Sequential(
    torch.nn.Unflatten(1, (1, 8, 8)),                   # the module sees (channels, height, width)
    torch.nn.Conv2d(1, 3, 3), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
    torch.nn.Flatten(), torch.nn.Linear(27, 10))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
xs, ys = torch.tensor(x_train / 16, dtype=torch.float32), torch.tensor(y_train)
for epoch in range(60):
    for idx in torch.randperm(len(xs)).split(64):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(xs[idx]), ys[idx]).backward()
        opt.step()
model.eval()

# The network was trained on pixel / 16; normalize=(0, 16) folds that into the conv weights,
# so the hardware takes the raw 0..16 pixels.
qm = ml.from_torch(model, x_train, normalize=(0.0, 16.0))


def float_logits(x):
    with torch.no_grad():
        return model(torch.tensor(x / 16, dtype=torch.float32)).double().numpy()


result = ml.evaluate(qm, x_test, y_test, float_logits(x_test))
table = ml.agreement_report({"test": result}, "digits CNN vs int8")
print(table)
qm.write("build/guide/ocr8_fpga.py", top_name="ocr8", title="8x8 digit classifier", report=table,
         examples=(x_test, y_test), class_names=[str(d) for d in range(10)])
```

```text
Accuracy (digits CNN vs int8):
    split       n   float    int8   agree
    test      360   0.947   0.947   0.997
```

The generated top function has one call per layer (the convolution and pooling are written as loops over a rotating
feature map, not unrolled):

```python
def ocr8(x: Array[SInt[8], 64]) -> tuple[Array[SInt[19], 10], UInt[4]]:
    h0 = _conv(x, L0_WEIGHTS, L0_BIASES, L0_MULTIPLIERS, 24, 1, 3, 8, 8, 3, 3, 1, 1, 0, 127)
    h1 = _pool(h0, 3, 6, 6, 2, 2, 2, 2, True)
    h2 = _conv(h1, L2_WEIGHTS, L2_BIASES, [0], 0, 27, 10, 1, 1, 1, 1, 1, 1, 0, 0)
    return h2, _argmax(h2)
```

Compile it for a board. The compiler schedules the loops, shares multipliers to fit the device's DSP blocks, and
reports (the port list and per-phase timing lines are omitted). The output below is from a Spartan-6 board (50 MHz, 16 DSP blocks);
the clock, the sharing and the fit check adapt to the board you name:

```console
$ python -m siliconize build/guide/ocr8_fpga.py --board <spartan6-board> --lint -o build/guide/out_ocr8
siliconize: compiled build/guide/ocr8_fpga.py:ocr8(x_0: SInt[8], ..., x_63: SInt[8]) -> result_0_0: SInt[19], ..., result_1: UInt[4]  [1326 operations]
  build/guide/out_ocr8/ocr8.v        design (`ocr8`: FSM with 5 hardware loop(s))
  latency 25429..25429 cycles (mean 25429.0 over 66 vectors), proven bound 25657
  throughput: one result per 25429.00 cycles with back-to-back inputs (initiation interval, mean over 66 vectors)
  schedule: clock 50 MHz (20.00 ns, spartan6), shared 13 mul, multi-cycle units for operations longer than one cycle
    14 shared multiplier unit(s) for 37 operation(s) (was 37 multipliers)
    RAM x: 64 x SInt[8], double-buffered; 64 read(s) and 65 write(s) per pass, one port each
    RAM out: 108 x UInt[7], double-buffered; 109 read(s) and 109 write(s) per pass, one port each
    RAM x_1: 108 x UInt[7], double-buffered; 108 read(s) and 109 write(s) per pass, one port each
    note: xc6slx9: 40 DSP blocks needed, 16 available: sharing 13 multipliers
  ...
lint: clean (verilator -Wall)
fit: <spartan6-board> (xc6slx9-2-tqg144): about 3,670 of 5,720 LUTs (64%; Yosys counts 3,417 in the full board design)
```

Reading it: the image takes **25,429 cycles**, about 0.5 ms at 50 MHz, and the design handles one image at a time.
The compiler found 37 multiplications and 40 DSP blocks' worth of work and shared them over fewer units because the chip has
16, so it needs no flag from you. The feature maps are held in block RAM.

| | Result |
|---|---|
| Quantization check (this guide's run, 360 held-out images) | float 0.947, `int8` 0.947, agreement 0.997 |
| Compiler estimate (this guide's run) | 25,429 cycles per image, about 3,670 LUTs (the estimate is conservative) |
| **Measured on the reference board (Spartan-6 XC6SLX9)** (`examples/ml/ocr8_cnn_fpga.py`, 3 channels, the same architecture) | **2,931 LUTs** (1,051 slices of 1,430), **14 DSP48A1** of 16, timing met at 50 MHz, **1512/1512** results from the FPGA matched Python, 0 link retries, about 325 calls per second |
| **Measured on the reference board (Spartan-6 XC6SLX9)** (`examples/ml/ocr8_cnn4_fpga.py`, 4 channels) | **3,885 LUTs** (1,279 slices), **16 DSP48A1**, timing met, **1512/1512**, 0 link retries |

For the committed 3-channel example, the repository's own training run reported test accuracy 0.933 (float and `int8`,
agreement 0.989). Your numbers differ slightly with the split and the random seed.

---

## 7. Troubleshooting and FAQ

**The `int8` accuracy is lower than the float accuracy.**
Read the report. If `agree` is close to 1.0 and the gap is a row or two, it is rounding. If the gap is large, in order of
likelihood:

1. The calibration sample is unrepresentative (one class, a narrow time window, or without the extreme values). Use more
   rows that cover the range of the real data, and compare the result against the full training set.
2. `normalize=` is missing or wrong: the model was trained on standardized inputs, but `calib_x` is raw and no
   `normalize=` was given. The importer check line in the repository's examples (framework logits against the imported
   float graph) should be about 1e-6; a large value means the float graph does not reproduce your model.
3. One feature has a much larger range than the rest, so the shared input scale leaves the small features with few levels.
   Standardize the inputs (`normalize=`).

**I get `UnsupportedLayer`.**
The message names the layer or operation (section 3). Replace it with a supported one and retrain or fine-tune: use ReLU
instead of tanh, sigmoid or GELU; put BatchNorm right after the Dense/Conv it normalizes (before the activation). Residual connections, attention pieces (MatMul of two activations, Transpose, Concat, Slice) and embeddings are
supported (section 3); Softmax and LayerNorm of every row of a sequence are supported too.

**The import works but the output file is wrong or the shapes do not match.**
For image models, check `input_shape` (channels first for PyTorch and ONNX, channels-last for TFLite) and that
`calib_x` rows have exactly `C * H * W` values. A Keras or TFLite image input must have one channel.

**`error: ... does not fit`.**
See [section 5](#when-a-model-does-not-fit). Reduce channels, units, trees or depth. Do not look for a tuning flag.

**Timing is not met.**
The compiler pipelines a design for the board's clock and estimates the delay, but only the vendor tool's place-and-route
report is authoritative. `python -m siliconize ... --timing ise` runs it (ISE 14.7 for Spartan-6) and states whether the clock is
met; the committed examples all meet 50 MHz on the reference board V3. If a new model misses its clock, that is a compiler problem
worth reporting along with the generated Python module: the fix belongs in the compiler's rules, not in a per-design
setting.

**The board check reports link retries.**
A non-zero count means the host had to resend frames (a damaged or lost byte). Results are still checked, so a pass is
real, but look at the USB cable and port before trusting a long run.

**Can I check that the hardware equals my framework model?**
Not bit for bit: the hardware is the `int8` model, and your framework runs floats. The two checks of section 1 together
give you the chain: framework to `int8` model (report, to the stated accuracy and agreement), and `int8` model to
hardware (exact, on every test vector).

**Can I use the generated Python without an FPGA?**
Yes. `qm.predict_int(x)` and the generated module's `predict(features)` are plain NumPy/Python implementations of the
integer model, useful as a reference for any other integer inference code.

**What about floating-point or 16-bit models?**
Yes. The default is `int8` weights and activations with `int32` accumulators. Pass `weight_bits=4` for `int4` weights, or
`weight_format="float16"`, `"bfloat16"` or `"float32"` for float models. The `multiplier_bits=` argument (default 15) sets
the width of the requantization multiplier, and `per_channel=False` uses one weight scale for the whole tensor in hidden
layers; both apply to the `int8` path.
