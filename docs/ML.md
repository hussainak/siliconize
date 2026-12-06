# Models from PyTorch, Keras/TensorFlow and JAX (`siliconize.ml`)

`siliconize.ml` takes a **trained** model, quantizes it to integer-only arithmetic and
**generates an ordinary siliconize Python module**, with the weights written as constants. The
generated module runs as Python, and `python -m siliconize` compiles it to Verilog. Its own top
function is the golden model of the hardware, like any other siliconize design.

```
framework model ──front end──▶ ModelGraph ──quantize(calib_x)──▶ QuantizedModel ──codegen──▶ iris_torch_fpga.py
 (float weights)               (float layers)                    (int8/int32)                 (plain siliconize Python)
                                                                                                    │ python -m siliconize
                                                                                                    ▼
                                                                                         Verilog ─▶ FPGA
```

```python
import siliconize.ml as ml

qm = ml.from_torch(model, calib_x, normalize=(mean, std))   # nn.Module of Linear, ReLU, sigmoid/tanh/GELU/...
qm = ml.from_keras(model, calib_x, normalize=(mean, std))   # keras.Sequential of Dense
qm = ml.from_jax(mlp, params, calib_x, normalize=(mean, std))   # pure fn(params, x)
qm = ml.from_sklearn(est, calib_x)                          # MLP, linear models, scaler Pipeline
qm = ml.from_onnx("model.onnx", calib_x)                    # Gemm/MatMul, Conv, pooling, ReLU, sigmoid/tanh/GELU/..., ArgMax; QDQ graphs too
qm = ml.from_keras("model.keras", calib_x)                  # a .keras or .h5 file (the same Keras front end)
qm = ml.from_tflite("model.tflite", calib_x)                # path or bytes; float or int8 TensorFlow Lite

qm.predict_int(x_test)              # class indices from the integer model (NumPy reference)
qm.forward_int(qm.quantize_input(x_test))   # integer logits
qm.write("examples/ml/iris_torch_fpga.py", top_name="iris_torch")
```

```console
$ pip install -e '.[ml]'            # torch / tensorflow-cpu / jax[cpu]; each one is optional
$ python examples/ml/train_torch.py # train, quantize, generate, print the accuracy table
$ python -m siliconize examples/ml/iris_torch_fpga.py --lint --sim --synth spartan6
$ python -m siliconize examples/ml/iris_torch_fpga.py --board <your-board> --sim   # board build files
```

`siliconize.ml` itself needs only NumPy. Each front end imports its framework only when it is
called. The generated modules import only `siliconize`, so they are committed and work
without any ML framework installed.

For a step-by-step guide from a trained model file to hardware, see [MODEL_IMPORT.md](MODEL_IMPORT.md).

## Supported models

The supported models are graphs of layers on a flat feature vector, an image (channels, height, width) or token ids: layers in sequence, plus the graph ops (residual connections, attention pieces, embeddings) of the section below:

| Layer | PyTorch (`torch.export`) | Keras (`Sequential`) | JAX (`make_jaxpr`) | ONNX | TFLite |
|---|---|---|---|---|---|
| Dense (+ bias) | `nn.Linear`, `x @ W.T + b`, `addmm`/`mm` | `Dense` | `x @ W + b`, `W @ x + b` | `Gemm`, `MatMul` + `Add` | `FULLY_CONNECTED` (+ fused `RELU`) |
| Conv1D / Conv2D | `nn.Conv1d/2d` (stride, padding, `groups=` also depthwise, `dilation=`) | `Conv1D/2D` (`valid`, or `same` with stride 1 and an odd kernel; `groups=`, `dilation_rate=`), `DepthwiseConv2D` | `lax.conv_general_dilated` in any layout (NCHW/OIHW, flax's NHWC/HWIO, 1-D NCW/NWC; stride, symmetric padding, `feature_group_count`, `rhs_dilation`) | `Conv` (symmetric pads, `SAME_*` as above; `group`, `dilations`) | `CONV_2D`, `DEPTHWISE_CONV_2D` (`VALID`, or `SAME` as for Keras) |
| MaxPool / AvgPool | `nn.MaxPool1d/2d`, `nn.AvgPool1d/2d` (no padding, no `ceil_mode`) | `MaxPooling/AveragePooling 1D/2D` (`valid`) | `lax.reduce_window` with `lax.max` (init `-inf`), or `lax.add` then `/ window size` (flax `max_pool`/`avg_pool`; no padding) | `MaxPool`, `AveragePool` | `MAX_POOL_2D`, `AVERAGE_POOL_2D` (`VALID`) |
| ReLU | `nn.ReLU`, `torch.relu`, `F.relu` | `activation="relu"`, `ReLU()` | `jax.nn.relu`, `jnp.maximum(x, 0)` | `Relu` | `RELU`, fused `RELU` |
| Nonlinearities (lookup table, see below) | `nn.Sigmoid`, `Tanh`, `GELU` (both forms), `SiLU`, `Hardsigmoid`, `Hardswish`, `LeakyReLU`, `ELU`, `ReLU6` / `Hardtanh`, `torch.clamp`, `torch.exp` | `Activation("sigmoid" / "tanh" / "gelu" / "silu" / "swish" / "hard_sigmoid" / "hard_silu" / "elu" / "leaky_relu" / "relu6" / "exponential")` (also as a `Dense` activation), `LeakyReLU`, `ELU`, `ReLU(max_value=6)`, `gelu(approximate=True)` | any elementwise function of the primitives `tanh`, `logistic`, `exp`, `erf`, `+ - * /`, `max`, `min`, `select`, ... : `jnp.tanh`, `jax.nn.sigmoid` / `gelu` / `silu` / `elu` / `leaky_relu` / `relu6` / `hard_swish`, `jnp.clip`, `jnp.exp`, or your own formula | `Sigmoid`, `Tanh`, `Gelu` (both), `HardSigmoid`, `HardSwish`, `LeakyRelu`, `Elu`, `Clip`, `Exp` (no SiLU operator: `Mul(x, Sigmoid(x))` is refused) | `LOGISTIC`, `TANH`, `GELU`, `HARD_SWISH`, `LEAKY_RELU`, `ELU`, `EXP`, `RELU6`, `RELU_N1_TO_1`, and the fused `RELU6` / `RELU_N1_TO_1` / `TANH` |
| Flatten, Dropout, Identity | yes; a leading `view`/`Unflatten` gives the input its image shape | yes | no-ops; `x.reshape(N, C, H, W)` of the input row gives its image shape, `y.reshape(N, -1)` flattens | `Flatten`, `Reshape`, `Dropout`, `Identity` | `RESHAPE` to (batch, features), or of the input to an image |
| Argmax (last layer only) | `torch.argmax(x, -1)` | (use the class output) | `jnp.argmax(x, axis=-1)` | `ArgMax` | `ARG_MAX` |
| Softmax (last layer, vector) | `nn.Softmax(dim=-1)`, `F.softmax` | `Softmax()`, `activation="softmax"` | `jax.nn.softmax(x)` | `Softmax` | `SOFTMAX` |
| LayerNorm / RMSNorm (vector) | `nn.LayerNorm`, `nn.RMSNorm` | `LayerNormalization`, `RMSNormalization` | (not recognized) | `LayerNormalization`, `RMSNormalization` | (no builtin) |
| GroupNorm / InstanceNorm (channels first, feature map or vector) | `nn.GroupNorm` (also `groups=channels`) | `GroupNormalization` (channels last) | (not recognized) | `GroupNormalization`, `InstanceNormalization`, and PyTorch's exported `Reshape` / `InstanceNormalization` / `Reshape` / `Mul` / `Add` chain | (no builtin) |
| BatchNorm (folded, no hardware) | `nn.BatchNorm1d/2d` after a Linear/Conv | `BatchNormalization` after a Dense/Conv | (not recognized) | `BatchNormalization` | (the converter folds it) |
| LSTM / GRU (one layer, batch 1) | `nn.LSTM`, `nn.GRU` (`batch_first` or not, any number of layers, `bidirectional=True`, zero initial state; `h_n`, `out[:, -1]` or the whole `out`) | `LSTM`, `GRU` (`return_sequences`, `reset_after=True`), `Bidirectional(merge_mode="concat")` | (not recognized) | `LSTM`, `GRU` (forward or `direction="bidirectional"`, `linear_before_reset=1`, `layout` 0 or 1; `Y` or `Y_h`) | (no builtin) |
| ConvTranspose1D / 2D | `nn.ConvTranspose1d/2d` (stride, padding, `output_padding`) | `Conv1DTranspose`, `Conv2DTranspose` (`valid`, `same`) | (not recognized) | `ConvTranspose` (symmetric `pads`, `output_padding`) | (not yet) |
| Upsample (nearest, bilinear) | `nn.Upsample`, `F.interpolate` (`nearest`, `bilinear`, `align_corners`) | `UpSampling1D/2D` (`nearest`, `bilinear`) | (not recognized) | `Resize` (`nearest`, `linear`) | (not yet) |

An image is flat in (channels, height, width) order; a 1-D signal is a Conv2D of height 1. Keras is channels-last, so its
kernels are transposed and the Dense layer after a `Flatten` gets its columns reordered; a Keras image input must have one
channel. `from_torch(model, x, input_shape=(C, H, W))` says how the module sees a row (not needed when it starts with a
view/Unflatten).

**Model files (PyTorch).** `from_torch` also takes a model without its Python code: a `torch.export.ExportedProgram`, or the
path of a `.pt2` file written by `torch.export.save(torch.export.export(model.eval(), (x,)), "m.pt2")`, with `x` one flat row
of shape (1, features) (or (1, C, H, W) / (1, C, L) for an image or signal; the import then needs no `input_shape`). Weights
alone go into an `nn.Module` you construct: `from_torch(model, x, weights="w.safetensors")` or `weights="w.pt"` (a
`state_dict` saved with `torch.save`, read with `weights_only=True`); keys must match exactly. `.pt2` and `.safetensors`
hold no code. A whole pickled model (`torch.save(model, ...)`) is not loaded by siliconize, because unpickling runs arbitrary
code: if you trust the file, load it yourself with `torch.load(path, weights_only=False)` and pass the module.

**ONNX.** `ml.from_onnx(path_or_ModelProto, calib_x)` reads a float graph, or a QDQ graph from `onnxruntime.quantization`
(a `DequantizeLinear` of a stored weight becomes the float weight, activation Quantize/Dequantize pairs are dropped). The
integer model is *siliconize's* quantization of the graph's float function, not onnxruntime's integer kernels. A leading
`Sub`/`Div` by constants (input standardization) is folded into the first layer. `QLinearConv` etc.
raise `UnsupportedLayer`. `examples/ml/train_onnx.py` trains Iris in PyTorch, exports `examples/ml/iris.onnx`, imports it, and
produces the same 4 -> 8 -> 3 module as the direct import (test accuracy 0.933 float and int8, agreement 1.000).

**Keras files.** `ml.from_keras("model.keras")` (or `.h5`) loads the file with `keras.models.load_model(path, compile=False)`
(`safe_mode` stays on, so a file with a `Lambda` layer is refused) and then runs the Keras front end; the generated module is
byte-identical to the one from the live model.

**TensorFlow Lite.** `ml.from_tflite(path_or_bytes, calib_x, normalize=None, input_shape=None)` reads the `.tflite`
flatbuffer with the schema that ships in TensorFlow (the interpreter's op list lacks strides, padding and fused
activations), so it needs `tensorflow` installed. `input_shape` is channels-last, `(H, W, 1)` or `(features,)`, default the
model input's. TFLite is channels-last like Keras, so the Keras front end's helpers are shared (one input channel; transposed
kernels; the layer after a flatten gets its columns reordered). The converter's shape arithmetic around a flatten (`SHAPE`,
`STRIDED_SLICE`, `PACK`) is skipped. *Quantization policy* (the same as ONNX QDQ): an int8/uint8/int16 model's weights and
biases are dequantized to float (scale and zero point, per tensor or per channel), `QUANTIZE`/`DEQUANTIZE` on activations
are dropped, and siliconize quantizes the float function again, so the integer model is *siliconize's*, not the TFLite kernels'; it
agrees with the TFLite interpreter on the class, not bit for bit. `TANH`, `RELU6`, `ADD` and `MUL`
are accepted. `SAME` pooling etc. raise `UnsupportedLayer` naming the operator. Tests:
`tests/test_ml_tf.py`. Example: `examples/ml/train_tflite.py` (Keras Iris -> int8 `examples/ml/iris.tflite` -> `iris_tflite_fpga.py`, test accuracy 0.933 float and int8, agreement 1.000; the importer check differs by ~0.1 from the interpreter's logits because the interpreter runs int8 kernels).

`jax.jit`-wrapped helpers and `jax.nn` functions are traced through (`pjit`, `custom_jvp_call`, ...). **JAX conv nets** take
the flat row and reshape it themselves (`x.reshape(-1, 8, 8, 1)`), or are traced on an image-shaped `example_x` (batch
first). The convolution's dimension numbers name each axis of the feature map, so any layout works between layers. A
channels-last map that is flattened gets the next Dense layer's columns reordered to the graph's (C, H, W) order, as for
Keras. The input row itself is the hardware input and must be channels-first: one channel, or NCHW/NCW.

**Grouped, depthwise and dilated convolutions.** `Conv2D(groups=G)` splits the input and output channels into `G`
groups; an output channel reads only the input channels of its group (depthwise: `G` = the number of input channels, a
channel multiplier gives more outputs per group). `dilation` spreads the kernel taps (a 3x3 kernel with dilation 2 spans
5x5 and still has 9 weights, so it costs the multipliers of a 3x3 convolution). Both go into the same folded hardware
loop as a plain convolution, quantized the same way (int8 weights, one scale per output channel); each tap reads its
group's channel through a `G`-way select of the rotating input map, and a dilated tap reads the position `dilation`
apart. Not supported with them: float inference (`weight_format=`) and input normalization folded into a grouped first
layer, both refused by name. Tests: `tests/test_ml_conv_variants.py` (float vs the framework, int8 model = generated module =
IR = RTL simulation), the vendor netlist and timing cases (built through the board flow's layout and compile, `harness.build(board=)`, at the board's clock) `conv_grouped`, `conv_depthwise` and `conv_dilated` in `tests/test_ml_ise.py`,
and the board designs `ml_conv_grouped` and `ml_conv_dilated` in `scripts/hw_regress.py`.

**Anything else raises `siliconize.ml.UnsupportedLayer`** naming the layer or primitive: activations that are not in the table above (Mish, Softplus, ...), `GroupNorm` /
`InstanceNorm`, several inputs or outputs.

**Input normalization.** `normalize=(mean, std)` folds `(x - mean) / std` into the first
Dense layer (`W' = W / std`, `b' = b - W' @ mean`). The hardware, `predict_int` and the
calibration data then all use raw features. The Iris examples use this, so the FPGA takes
raw measurements in centimetres.

## scikit-learn models

`ml.from_sklearn(estimator, calib_x)` reads a *fitted* estimator (`siliconize/ml/sklearn_frontend.py`, dispatching on the
estimator type, so other families can be added there). `examples/ml/train_sklearn.py` trains a
`make_pipeline(StandardScaler(), MLPClassifier((8,)))` on Iris and writes `examples/ml/iris_sklearn_fpga.py`.

| Estimator | Imported as |
|---|---|
| `MLPClassifier`, `MLPRegressor` (`activation="relu"` or `"identity"`) | Dense + ReLU chain (`coefs_`, `intercepts_`); a classifier ends in Argmax |
| `LogisticRegression`, `LinearSVC`, `RidgeClassifier`, `SGDClassifier`, `Perceptron` | Dense (`coef_`, `intercept_`) + Argmax |
| `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor` (single or multi output) | one Dense, no Argmax (use `outputs="logits"`, `qm.logits_float(x)` is the prediction) |
| `Pipeline([StandardScaler or MinMaxScaler, estimator])` | the scaler folded into the first Dense, like `normalize=(mean, std)`; the hardware takes raw features |

For every classifier, `predict` is the argmax of its scores (one-vs-rest and multinomial alike), so the imported float graph
reproduces `predict`. `tanh`/`logistic` MLPs, multilabel models, other Pipeline steps, and a scaler together with
`normalize=` raise `UnsupportedLayer`; so does any other estimator (tree models are read by `ml.from_trees`, below).

**Binary classifiers** have one score `z` (the decision function; for `MLPClassifier` the single logistic output, class 1
iff its logit is > 0). It becomes two logits `[-z/2, +z/2]`, so the first-maximum Argmax returns class 1 iff `z > 0`
and class 0 on a tie, exactly like `predict`. The logit scale is half the score scale.

**Labels.** The hardware returns the class *index* into `estimator.classes_`. The labels are written to the generated module
as `CLASS_NAMES` (`CLASS_NAMES[index]` is the label); `qm.predict_int(x)` also returns indices.

### Nonlinearities: one lookup table (`QLut`)

Sigmoid, tanh, GELU (the erf form and the tanh approximation), SiLU/Swish, HardSigmoid, HardSwish, LeakyReLU, ELU,
Clip/ReLU6 and Exp are all the same layer, `siliconize.ml.Activation(op, alpha, beta)`; the quantizer turns it into one
`QLut`. An int8 input has only 256 values, so the table is **exact**, not an approximation of the function:

    table[q + 128] = clamp(floor(f(s_in * q) / s_out + 1/2), -128, 127)   for q = -128 .. 127

`s_in` is the scale of the layer before (the Dense layer's calibrated output scale), `s_out = max |f(y_float)| / 127`
from the calibration set, like every other layer. The generated module holds the 256 entries as a constant list and
indexes it with the activation (`A0_TABLE[x + 128]`), which siliconize compiles to a ROM (block RAM or LUTs, the tool's
choice): there is no per-op hardware, so every op costs the same and a new op is only a new float function.
The Dense layer in front of a table is requantized to int8 first (its own scale), so the error of the pair is the int8
rounding of the pre-activation plus the int8 rounding of the output. Where the framework has a native op, that is what
the import reads; the constants (`alpha` of LeakyReLU/ELU, the bounds of Clip, the `approximate` flavour of GELU) come
from the model. In JAX, which has no layer objects, any elementwise function of the activation (a run of primitives such as
`mul`, `tanh`, `logistic`, `erf`, `max`, `select_n`, hand-written or from `jax.nn`) becomes one table of the whole function.

Limits: a table after the last Dense layer is allowed (that Dense is then requantized to int8 like a hidden layer, and
the module returns the table's int8 output; a sigmoid or tanh on the logits therefore costs int8 resolution); an int8 output has one step of `max / 127` over the whole range, so `exp` of a wide input (three decades) keeps only
its top values: scale the input or the model so the pre-activation stays within a few units. Softmax and LayerNorm are not
tables (they need a reduction); a SiLU written as `x * sigmoid(x)` is a table in JAX (one function of x), but ONNX and TFLite
store it as a `Mul` of two activations (a branch), which the table layer does not read: ONNX and TFLite refuse it.

## Quantization (integer-only inference)

This is the scheme of TFLite int8 and of most FPGA inference engines. A real value `r` is an
integer `q` times a scale `s`, symmetric (zero point 0): `r ≈ s·q`.

| Step | Integer form | Where the numbers come from |
|---|---|---|
| Input | `q_x = clamp(floor(x / s_in + ½), −128, 127)` | `s_in = max|x_calib| / 127`. This is the only float step, and it runs on the host. |
| Weights | int8 `q_w = round(w / s_w)` in [−127, 127] | Hidden layers: one scale per output channel, `s_w[j] = max_i |w[j,i]| / 127`. Output layer: one scale for the whole tensor. |
| Bias | int32 `q_b = round(b / (s_in·s_w))` | Already on the accumulator's scale. |
| Accumulate | `acc[j] = q_b[j] + Σ_i q_w[j,i]·q_x[i]` | Exact: siliconize sizes every adder from the value ranges. |
| Requantize | `y = (acc·M0 + (1 << (n−1))) >> n` | `M = s_in·s_w[j] / s_out = M0·2⁻ⁿ`, with a 15-bit `M0` (`multiplier_bits`). |
| Nonlinearity | `table[q + 128]`, 256 entries | `f` of the dequantized input, requantized to `s_out` (see *Nonlinearities*). |
| ReLU and clamp | `min(max(y, lo), hi)` | `[0, 127]` after a ReLU (the ReLU *is* the lower clamp), otherwise `[−128, 127]`. |
| Output | logits = output-layer accumulators; class = first index of the maximum | `LOGIT_SCALE = s_in·s_w`. Every logit has the same scale, so the argmax compares like with like. |

`s_out` for each hidden layer comes from the calibration set: `max |y_float| / 127`.

**Rounding is round half up, also for negative values.** Python's `>>` is an arithmetic
shift that rounds toward −∞, so adding `1 << (n−1)` first gives `floor(acc·M + ½)`. For
example, −1.5 becomes −1 and 1.5 becomes 2. siliconize implements Python's `>>` exactly, so
the Python model and the hardware agree bit for bit on negative values too. The unit tests
check this identity against exact `Fraction` arithmetic.

**Why the output layer uses one weight scale.** With per-channel scales each logit would
have its own scale, so the argmax would need another requantization first. With one scale
the raw int32 accumulators are directly comparable, and the output layer needs no
multiplier at all.

**Multipliers.** The generated Python writes every weight and requantization multiply as a plain
`w * x` by a constant. Turning those into hardware is the compiler's job, for every program
([REFERENCE.md](REFERENCE.md), language section): a constant of at most four canonical-signed-digit terms becomes shifts
and adds (LUTs, no DSP), a longer one stays a `*` (one DSP48A1). Without this, Yosys maps every constant
multiply to a DSP48A1: 54 for the 4→8→3 net, but the XC6SLX9 has 16. With it (Yosys, core only):

| model | before (hand-written shift-add weights) | now |
|---|---|---|
| PyTorch | 1716 LUT, 8 DSP48A1 | 1452 LUT, 8 DSP48A1 |
| Keras | 1685 LUT, 8 DSP48A1 | 1797 LUT, 5 DSP48A1 |
| JAX | 1638 LUT, 8 DSP48A1 | 1609 LUT, 6 DSP48A1 |

The integers are the same as before, and the tests check the generated module against the quantized model.

## The generated module

The committed example is [examples/ml/iris_torch_fpga.py](../examples/ml/iris_torch_fpga.py).
It contains:

* a docstring with the model, the input/output contract, the arithmetic and the accuracy table;
* `INPUT_SCALE`, `LOGIT_SCALE`, `CLASS_NAMES`, and the `L<k>_WEIGHTS`, `_BIASES`,
  `_MULTIPLIERS` and `_SHIFTS` constant tables;
* helpers `_dense`, `_requantize`, `_relu` and `_argmax`, which siliconize inlines;
* the **top function**, `iris_torch(x: Array[SInt[8], 4]) -> tuple[Array[SInt[17], 3], UInt[2]]`,
  which returns the 3 integer logits (ports `result_0_0`..`result_0_2`) and then the class
  index (`result_1`). `outputs="logits"` or `outputs="class"` returns only one of them. The
  logit element type is the widest of the types siliconize computes: the generator compiles the
  module once and takes the types from the compiler;
* the host-side Python helpers `quantize_input(features)` and `predict(features)`, and
  `EXAMPLES` (the held-out set) for the `__main__` demo.

In Python the input is a plain list of 4 ints and the result is `([l0, l1, l2], class)`;
in hardware every element is its own port (`x_0`..`x_3`).

## Verification, both directions

1. **Integer model against the framework.** `siliconize.ml.evaluate` compares the
   framework's own float predictions with the integer model on held-out data. It reports the
   float accuracy, the int8 accuracy and the percentage of matching predictions. It also
   checks the importer: the imported float graph must reproduce the framework's logits to
   about 1e-6.
2. **Hardware against the generated Python.** This is siliconize's usual guarantee. The
   module's top function is the golden model for the IR interpreter, the RTL simulation
   (`--sim`), the vendor netlist and the board (`python -m siliconize.host`). The tests also
   check that the generated module equals `QuantizedModel.forward_int` on random and
   extreme int8 inputs.

### Results: Iris, 4 → 8 (ReLU) → 3

The model is trained with seed 0, full-batch Adam (lr 0.01, 500 epochs) on standardized
features. The split is a stratified 120/30 split with seed 0
(`siliconize.ml.datasets.iris_split`). Each training script prints its own table.

| Framework | float train | int8 train | agree train | float test | int8 test | agree test |
|---|---|---|---|---|---|---|
| PyTorch 2.15 | 1.000 | 1.000 | 1.000 | 0.933 | 0.933 | 1.000 |
| Keras 3.15 / TF 2.21 | 1.000 | 0.992 | 0.992 | 0.933 | 0.933 | 1.000 |
| JAX 0.12 | 1.000 | 1.000 | 1.000 | 0.933 | 0.933 | 1.000 |

### Hardware: Iris on a Spartan-6 board (XC6SLX9)

The three modules are built the way `scripts/hw_regress.py` builds them: `--board <spartan6-board>
--clock 80MHz` (pipelined, latency 6 cycles, one result per cycle). All 1512 golden vectors
match in Verilator, lint is clean, and the board-level UART simulation passes. ISE 14.7 full
build (map + place and route, 50 MHz constraint):

| Module | LUTs | FFs | DSP48A1 | ISE minimum period | Slack at 20 ns |
|---|---|---|---|---|---|
| iris_torch | 1708 | 912 | 8 | 16.56 ns | +3.4 ns |
| iris_keras | 1654 | 889 | 8 | 14.91 ns | +5.1 ns |
| iris_jax | 1639 | 953 | 8 | 15.19 ns | +4.8 ns |

The XC6SLX9 has 5720 LUTs and 16 DSP48A1. The numbers include the UART bridge and FIFOs.

**Why 80 MHz.** The compiler's delay model is calibrated on typical datapaths. For the torch
model, `--clock 50MHz` and `--clock 60MHz` still missed 50 MHz in the board build by about
1 ns (min period 21.1 ns): XST merged a shift-add adder tree into the DSP48 pre-adder, which
made the first stage slower than estimated, and the input FIFO read adds to it. Pipelining to
80 MHz leaves margin for all three. The check is the ISE report, not the estimate. Without
`--clock`, the single combinational block is estimated at 43 ns and does not meet 50 MHz.

The committed examples were also loaded onto the reference board; see [HW_RESULTS.md](HW_RESULTS.md).

## Convolution and pooling: the folded layout

A model with Conv2D or pooling layers is not unrolled (that would be one multiplier per weight). `siliconize/ml/folded.py`
(copied verbatim into the generated module) writes **one hardware loop per layer**: a Dense layer is a 1x1 convolution, and a
conv iteration produces one output value, with the weights of its output channel read from a constant table (a ROM of
`weights[ch][k]`). The feature map is a flat list that *rotates by one place per iteration*, so the sliding window is always at the
same constant positions: no run-time indexing and no multiplexers over the map. Positions that are not the top-left corner of a
window are computed and dropped, outputs are shifted into a result list, and zero padding is wiring. The requantization shift is one
per layer (`M0 * 2**(n_max - n)`, bit-exact with the per-channel `(M0, n)`). Pooling handles all channels at once, one iteration
per input position; AvgPool is `(sum + k // 2) // k`. The scheduler shares the multipliers over the device's DSP blocks
(`--board` implies the budget), and the loop-carried feature maps of 512 bits or more go to block RAM by the general rule in
`siliconize/memory.py` (a registers-only version of the 4-channel model needs 7,543 LUTs by the estimate and does not fit), at the cost
of serial map accesses. Plain Dense/ReLU chains keep the unrolled layout (the Iris modules are byte-identical).

### Example: handwritten digits, 8x8 (`examples/ml/train_ocr8_torch.py`)

scikit-learn's `load_digits` (no download), split 1437 / 360. Model: Conv2d(1 -> 3, 3x3) -> ReLU -> MaxPool(2) -> Linear(27 -> 10),
trained in a few seconds (22 s including the quantization), the pixel/16 scaling folded into the conv weights, so the hardware
takes the raw 0..16 pixels.

| split | n | float | int8 | agree |
|---|---|---|---|---|
| train | 1437 | 0.963 | 0.963 | 0.999 |
| test | 360 | 0.933 | 0.933 | 0.989 |

**4 channels** (`python examples/ml/train_ocr8_torch.py 4` -> `ocr8_cnn4_fpga.py`, test 0.950 float = int8, agree 1.000): see
"Where the area went" below; it fits the XC6SLX9 with no flags (ISE 3,613 LUTs, 16 DSP48A1, 1,248 of 1,430 slices, 50 MHz met).

Checked: Python = IR = Verilator RTL (1512 vectors) = board-level UART simulation. ISE 14.7 map of the whole board design:
3,597 LUTs of 5,720 (the fit estimate said 4,645), 5 DSP48A1, **timing met at 50 MHz** (minimum period 19.41 ns, slack +0.59 ns).
**Where the area went (2026-11-29).** The 4-channel model did not fit although its LUTs (3,669 by ISE) were far below 5,720: the
placer ran out of slices (5,916 flip-flops, "not enough sites"). The flip-flops were not the model: the first conv's feature map
(108 words, 144 with 4 channels) is a RAM that the next loop (the pool) needs as its own RAM, and the loop-entry rule latched every
word of it: the previous loop's exit read the whole RAM in 108 phases into 108 phase registers (756 flip-flops), latched them
(another 756 flip-flops plus a 108-way, 7-bit select), then wrote them one per cycle into the new RAM. The load stage now copies
RAM to RAM when a list is handed on whole (`siliconize/memory.py`, "Loading"); the conv's `out = out[1:] + [acc]` push is
recognised as the shifted copy. 3 channels: 3,551 -> 2,906 LUTs, 1,385 -> 1,043 slices (96% -> 73%), phase registers 1,772 ->
1,024 bits; 4 channels: does not place -> 3,613 LUTs, 1,248 slices.
Latency about 25,570 cycles per image (about 0.5 ms at 50 MHz), one image per call.

**The same network in JAX** (`examples/ml/train_ocr8_jax.py` -> `ocr8_jax_fpga.py`): `lax.conv_general_dilated` in flax's
NHWC/HWIO layout, `lax.reduce_window` max pooling, plain-JAX mini-batch Adam (no optax), about 10 s. Test accuracy 0.947 float,
0.942 int8 (agreement 0.994); the imported graph matches JAX's logits to 6e-6. The feature map is channels last, so the Dense
columns are reordered on import. Checked: Python = IR = Verilator RTL (1512 vectors) = board-level UART simulation; ISE 14.7:
3,447 LUTs, 16 DSP48A1 (the PyTorch model: 5; the reason is not yet investigated), timing met
at 50 MHz (19.19 ns, slack +0.81 ns); **on the reference board 1512/1512** (0 link retries).

The first ISE run missed 50 MHz by 1.9 ns: the scheduler charged one LUT level in front of a shared multiplier, but the path
was FSM state -> select decode -> operand multiplexer (with the weight ROM) -> DSP48 -> accumulate. The loop scheduler now
derives that cost (siliconize/scheduling.py `_select_levels`): one LUT level per factor of 4 sources per shared unit, one per factor of 6
of the state register's bits (a compare) and of the phases that route a source (an OR), plus the fanout delay of the select
(`timing.fanout_delay`); the state width comes from a first scheduling pass. A shared operation too long for one cycle with
that cost becomes a multi-cycle unit, and a recomputed (rematerialised) ROM operand is kept only if the shared operation still fits
after it. Effect on the other shared-multiplier designs (compiler estimate): systolic4 unchanged; matmul8_loop, mlp_m1 same latency;
fft32_loop 25 -> 26, mlp (fit) 4 -> 5, mlp (4 multipliers) 14 -> 15 cycles.

## Graph ops: residual connections, attention pieces, embeddings

`ModelGraph` is a list of layers in topological order over *numbered tensors* (0 is the input, `k + 1` the output of
layer `k`). A layer reads the previous tensor unless `layer.src` names its inputs, so a tensor may feed several layers
(a residual connection) and a layer may take several tensors. Every tensor is a flat list with a shape (batch axis
dropped); a `Dense` on a `(rows, features)` tensor is applied to every row (the weights are one table, the sums are
unrolled per row). The ops, all integer-only, one mechanism each:

| Op | Integer form |
|---|---|
| `Add(a, b)` | `(a * Ma + b * Mb + half) >> n`, `Ma = s_a / s_out`, `Mb = s_b / s_out` over one shared shift `n`, clamped to int8 |
| `Mul(a, b)` | `(a * b * M + half) >> n`, `M = s_a * s_b / s_out` |
| `Add` / `Mul` with a constant | the constant (broadcast to the tensor's shape) is quantized to int8 with its own scale and is the second operand |
| `MatMul(a, b)` | `(..., M, K) @ (..., K, N)`, int8 x int8 summed in int32, requantized with `M = s_a * s_b / s_out` (batched for heads; `q @ k.T` is a `Transpose` then a `MatMul`) |
| `Transpose`, `Reshape`, `Slice`, `Concat` (a Split is several Slices) | wiring or addressing: `out[j] = inputs[index[j]]`; a Concat first rescales inputs whose scale is not the largest one |
| `Gather(table)` | the int8 table (scale `max|table| / 127`) as a ROM padded to the id port's range; the model input is then integer token ids (`UInt` ports), and `quantize_input` is the identity |

`s_out` of a new tensor comes from the calibration set like a layer output (`max|y| / 127`). Value ranges are tracked
exactly per element (interval arithmetic, also through the wiring), so the compiler sizes every adder and register
from them. Chain models (Dense / Conv / Pool / ReLU) take the same code path and generate byte-identical modules
(checked on the committed examples' front ends: torch, Keras, TFLite, JAX and ONNX, MLP and CNN).

Verified (`tests/test_ml_graph_ops.py`): six small programs (a residual block, gating with `Mul` and constants, a
single-head attention, wiring with Transpose / Slice / Concat, Split and an embedding) are rendered by each front end's
own framework (ONNX, PyTorch, Keras, TFLite, JAX; Keras has no Split layer). For each, the framework's float output
equals the imported float graph, the int8 model agrees with the float one (`evaluate`: agreement >= 0.9, logits within 15%
of the largest), and the generated Python equals the siliconize IR (and the Verilator RTL simulation, bit-exact, for
the attention and embedding programs and a NumPy-only graph with batched `MatMul` and a Concat of two scales).

## Decision trees and ensembles

A tree is a set of comparators and a leaf select, which maps well to an FPGA: no multipliers, no DSP blocks.
`siliconize/ml/trees.py` (kept apart from the layer-graph importers) turns a trained tree model into the same kind of generated
module as the neural nets:

```python
qt = ml.from_trees(model, calib_x, input_bits=8, leaf_bits=10)   # sklearn / XGBoost / LightGBM model or booster
qt.predict_int(x_test)                                           # NumPy reference of the integer model
qt.write("examples/ml/iris_forest_fpga.py", top_name="iris_forest")   # outputs="both" | "scores" | "class"
```

`ml.from_sklearn(model, calib_x)` passes a scikit-learn tree, forest or gradient boosting model to `from_trees` too (trees
compare the raw features, so `normalize=` is refused for them).

| Source | Models | Scores |
|---|---|---|
| scikit-learn | `DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*` (default init) | forest: sum of the leaf probabilities (or values); boosting: init + learning rate * leaves |
| XGBoost | `XGBClassifier/Regressor` or a `Booster`, from `get_dump(dump_format="json")`; `reg:squarederror`, `binary:logistic`, `multi:softprob/softmax` | margin (base score included; binary class = margin > 0) |
| LightGBM | `LGBMClassifier/Regressor` or a `Booster`, from `dump_model()`; regression, `binary`, `multiclass` | raw score |

Classification gives one score per class and the class is the **first** largest (the numpy / framework tie rule); a binary
boosting model has one score and the class is `score > 0` (the framework's `p > 0.5`). The average of a forest is replaced by
the sum (same argmax). Regression returns the integer score, whose real value is `LEAF_SCALE * score`.

**Rejected with `UnsupportedModel`** (a subclass of `UnsupportedLayer`): multi-output trees, HistGradientBoosting, AdaBoost,
Bagging, gradient boosting with a custom `init`, XGBoost dart with dropout / gblinear / `num_parallel_tree > 1` /
categorical features / other objectives (Poisson, ...), LightGBM categorical splits, linear trees, `zero_as_missing` and other
objectives. **Missing values**: the hardware has no default branch. A trained model's NaN defaults are never used; a NaN in
`calib_x` or in the host-side `quantize_input` raises `ValueError`.

**Inputs.** The hardware takes `Array[UInt[8], n]`: `q = clamp(floor((x - offset) / scale + 1/2), 0, 255)`, per feature, a
host-side step like the int8 input of the dense models. The range is that of the calibration data *and every threshold of the
feature*, one step of margin on each side, so an input beyond the calibration range clamps to a code that is still on the
right side of every threshold. A feature whose calibration values all lie on a decimal grid (integers, Iris's 0.1 cm, ...) and
whose range fits in 8 bits keeps that grid as `scale` (1, 0.1, ... 1e-4): the quantization is then exact. Any other feature gets
an affine 8-bit grid; that is the only place the integer model can differ from the framework on raw inputs (`input_bits` up
to 16 trades LUTs for resolution).

**The threshold rule.** The reference of an integer comparison is the framework's own comparison on the *dequantized* input
`offset + q * scale`: `x <= t` for scikit-learn and LightGBM, `x < t` for XGBoost, with the inputs cast to float32 for
scikit-learn and XGBoost (and XGBoost's thresholds in float32), float64 for LightGBM. Because that comparison is monotone in
`q`, the integer threshold is simply `T = (number of codes that go left) - 1`, computed with the framework's own arithmetic
(not by a floor/ceil formula that could be off by one at a float32 rounding), and the hardware compares `x[f] <= T`. Comparisons
decided by the integer range or by the thresholds above them on the same path (`T >= max` or `T < min` of the path's range) are
removed, and two equal subtrees collapse. The tests check this at every threshold of every supported model, on integer
features at, below and above each threshold (`<=` and `<` land on different sides of the same input), and far outside the
calibration range.

**Leaves.** Every leaf value is `round(v / LEAF_SCALE)` with one scale for the model, `LEAF_SCALE = max |leaf| / (2**(leaf_bits-1) - 1)`
(`leaf_bits=10`), and the scores are exact integer sums (the compiler infers the widths from the ranges: 12 bits for the Iris
forest). Rounding is the only approximation. Per leaf it is at most half a step, so a score is off by at most half a step
times the number of trees, and the class can differ only when two scores were that close. `evaluate` reports both the agreement
on raw inputs and the `leaf_only_agreement` on the dequantized inputs, which isolates this (the comparisons are exact there).

**The generated module** has `INPUT_OFFSETS`, `INPUT_SCALES`, `LEAF_SCALE`, `BASE`, the top function
(nested `if x[f] <= T:` / `else:` per tree, `s_c = s_c + a_c` per tree; argmax or `score > 0`), `quantize_input`, `predict` and
`EXAMPLES`, like the other generated modules; it needs only `siliconize`.

### Results (`examples/ml/train_trees.py`)

Iris, the standard split (120 / 30), 5 trees of depth 3 (`n_estimators=5, max_depth=2` for the boosting models):

| Model | float test | integer test | agree test (raw) | agree test (leaf only) | agree train |
|---|---|---|---|---|---|
| RandomForestClassifier | 0.933 | 0.933 | 1.000 | 1.000 | 1.000 |
| GradientBoostingClassifier | 0.933 | 0.933 | 1.000 | 1.000 | 1.000 |
| XGBClassifier | 0.933 | 0.933 | 1.000 | 1.000 | 1.000 |
| LGBMClassifier | 0.933 | 0.933 | 1.000 | 1.000 | 1.000 |

`examples/ml/iris_forest_fpga.py` (the random forest, top `iris_forest`, 22 comparators): Python = IR = Verilator RTL (1512
vectors) = board-level UART simulation, lint clean, 2 pipeline stages for 50 MHz. Fit estimate **691 of 5,720 LUTs, 0 DSP**
(Yosys: 528 in the whole board design). Not yet run through ISE or on the board (`scripts/hw_regress.py iris_forest`).

Size on the XC6SLX9 (fit estimate; scikit-learn `load_digits`, 64 pixel inputs, 10 classes, random forest, 8x8 digits split
1437 / 360): 

| Forest | comparators | test accuracy float / integer | agree | fit estimate |
|---|---|---|---|---|
| 5 trees, depth 3 (Iris, 4 inputs, 3 classes) | 22 | 0.933 / 0.933 | 1.000 | 691 LUTs (12%) |
| 10 trees, depth 5 | 282 | 0.911 / 0.908 | 0.997 (leaf rounding: one near-tie) | 3,121 LUTs (55%) |
| 20 trees, depth 6 | 991 | 0.919 / 0.919 | 1.000 | 6,685 LUTs (117%): `--board` refuses it |

(Verilator RTL and board-level simulation pass for the first two; the third passes RTL simulation but does not fit.)

The hardware is combinational per tree (a comparator tree plus a leaf mux), so the cost grows with the comparator count and with
`classes * trees` (score adders); the compiler's pipelining adds stages for the clock. Deep trees on many classes are the
limit, not the number of features.

## Softmax, LayerNorm, RMSNorm and BatchNorm

All integer only, written as short helpers in the generated module (readable Python, compiled like the rest; `tests/test_ml_norm.py`).

* **Softmax** (over one axis of any tensor; the last layer or attention scores in the middle of a model, see "Attention" below): `k = max(x) - x_i` (0..255) indexes a 256-entry table of `round(65535 * exp(-s * k))`
  (`s` = real value of one int8 step; exact for every int8 difference), then `p_i = (255 * e_i + sum // 2) // sum`, a uint8
  probability (`LOGIT_SCALE` = 1/255). The layer before it is requantized to int8 like a hidden layer. The *class* output is the
  argmax of the int8 values going into the softmax, so `argmax(softmax(x)) == argmax(x)` always holds, also where two uint8
  probabilities round to the same value (`QuantizedModel.predict_int` and the generated `class` output do this; the host
  `predict` of `outputs="logits"` takes the argmax of the probabilities and can tie).
* **LayerNorm / RMSNorm** (every row of a vector or of a `(rows, features)` tensor): `d = n * x - sum(x)` (LayerNorm) or `d = x` (RMSNorm), `root = isqrt(sum(d * d) + E)`
  (a digit-by-digit integer square root; `E` is the layer's `eps` on the integer scale), one division `inv = C // root`, then
  `z = d * inv >> L` (`z` has 8 fractional bits, `|z| <= sqrt(n)`), and `y = (z * gain + offset) >> 16` clamped to int8. The learned scale
  and bias are quantized like weights: an integer gain with 8 fractional bits and an integer offset, on the calibrated output
  scale. Per-layer constants (`E`, `C`, `L`, the root width) come from the layer size and the input range, no flags.
* **BatchNorm** has no hardware: at import it is folded into the Dense/Conv2D right before it (`W' = W * g / sqrt(var + eps)`,
  `b' = (b - mean) * g / sqrt(var + eps) + beta`). After a ReLU or a pooling layer it cannot be folded and is refused.

Measured (400 random inputs, 4 -> 8 -> 3 models from the same parameters in PyTorch, Keras and ONNX; the importer check
reproduces each framework's float output to 3e-6): argmax agreement of the int8 model with the framework 0.9875 (softmax), 0.990
(LayerNorm), 0.9825 (RMSNorm), 1.000 (BatchNorm); the largest softmax probability error 0.071 (the int8 step of the logits;
one uint8 step is 0.004). The layers alone on int8 inputs: softmax within 0.50 uint8 steps of the float function, LayerNorm
0.60 and RMSNorm 0.87 int8 steps. TFLite (`SOFTMAX`, and the `LayerNormalization` chain of `MEAN`, `SQUARED_DIFFERENCE`, `RSQRT` ... read as a LayerNorm layer, M16.17) and JAX (`jax.nn.softmax`) give the same models. Python = IR = Verilator RTL
simulation is bit-exact for every op. Not supported: LayerNorm/BatchNorm written by hand in JAX, and `GroupNorm`/`InstanceNorm` in JAX and TFLite, and a TFLite LayerNorm chain that does not match the converter's exactly (RMS, another axis, the variance of x instead of x - mean).

**GroupNorm** (`nn.GroupNorm`, Keras `GroupNormalization`, ONNX `GroupNormalization` / `InstanceNormalization`; an instance norm is a
GroupNorm with one group per channel) normalizes each group of consecutive channels over all its channels and positions. The
consecutive channels of a group are consecutive in the flat (channels, height, width) order, so one group is one row: the model
graph builds it from the layers above, a `LayerNorm` over the rows `(groups, channels / groups * positions)` (no scale, no
offset) and, where the scale is not 1 and the offset not 0, a per-channel `Mul` and `Add`. It costs the LayerNorm loop and, with
an affine, two element-wise loops, and is requantized to int8 at each of them. The channels must be the first axis of the
feature map (Keras channels-last maps are, in the graph) and divisible by the groups; a GroupNorm on a sequence `(steps,
channels)` is refused. `tests/test_ml_groupnorm.py`.

## Attention and a tiny transformer

Multi-head attention is built from the pieces above, with no new mechanism for the arithmetic:
`softmax(Q K^T * c + mask) V` is `Dense` (Q, K, V projections on every row) -> `Reshape` / `Transpose` (heads first) ->
`MatMul` of two activations -> `Softmax` -> `MatMul` -> `Transpose` / `Reshape` (heads concatenated) -> `Dense` (output
projection). What this milestone adds to make that exact and cheap:

* **Softmax over any axis of any tensor, per row.** `Softmax(axis, mask)` on a `(heads, T, T)` score tensor is one row per
  `(head, query)`: the exp table (`round(65535 * exp(-s * k))`, `k = max - x`, exact for every int8 difference), the integer sum
  and the division are the helper of the last-layer Softmax, applied to every row (`_softmax(xs, table, width, mask)` in the
  generated module). The probabilities are uint8 with scale 1/255 and feed the second `MatMul` as they are (no requantization:
  the ranges of the stage sizing keep the product 0..255 x int8 exact). A softmax over an axis that is not the last one is
  the same stage between two wiring stages (the axis moved last and back; no arithmetic).
* **The scale is folded into the requantization.** A constant scalar `Mul` right before or after a `MatMul` (the
  `1 / sqrt(d)` of the scores, or `d**-0.25` on each of Q and K as `nn.MultiheadAttention` exports it) becomes `MatMul.alpha`: the
  requantization multiplier is `alpha * s_a * s_b / s_out`, so the scale costs no layer and no multiplier.
* **Masks are exact, not a big negative number.** A constant additive mask before a `Softmax` (0 where kept, `-inf`, the float
  minimum, `-1e9`, `-1e4`, ... where excluded: causal and padding masks, `attn_mask`, `is_causal`) is folded into
  `Softmax.mask` (it takes entries `<= -1e4` as excluded and refuses any other bias). An excluded score takes no part in the
  maximum, its exp is exactly 0 and its probability exactly 0, as for `-inf` in float. The mask is a constant list in the generated
  module (`N0_MASK`); only the rows that differ are stored (the tensor repeats them: `(T, T)` for any number of heads).
* **LayerNorm / RMSNorm of every row** of a sequence `(T, d)`: one isqrt and one division per row, the same stage.

Recognised exports (all become the layers above, so the float graph equals the framework to 1e-6 and the int8 model is the
same integer program):

| Source | What is read |
|---|---|
| PyTorch `nn.MultiheadAttention` (`batch_first` or not, `attn_mask`, `need_weights` either way), `F.scaled_dot_product_attention` (`attn_mask`, `is_causal`, `scale`), hand-written attention (`@`, `transpose`, `softmax`) | `torch.export` graph; the batch axis of 1 that `MultiheadAttention` moves around, and the unit axes of its `unsqueeze` / `squeeze` / `select` / `chunk`, do not exist in the graph (only axes with data are tracked); the unused attention weights of `need_weights=True` are not built |
| ONNX from `torch.onnx.export` of the same modules (MatMul / Transpose / Reshape / Softmax / Gather pattern), and the opset-23 `Attention` operator (3-D inputs with `q_num_heads`, or 4-D; `is_causal`, constant mask, `scale`) | the importer first folds the exporter's shape arithmetic (`Shape`, `Slice`, `Mod`, `Cast`, `Sqrt`, ... on constants) with shape inference and the ONNX reference evaluator |
| Keras `MultiHeadAttention` in a functional model (self or cross attention with `query`, `value`, optional `key`; `use_causal_mask`; any `num_heads`, `key_dim`, `value_dim`, with or without bias) | the layer's four `EinsumDense` kernels become the Q / K / V `Dense` layers (applied to every row), `Reshape` + `Transpose` to heads, and the output `Dense`: the same graph as the PyTorch layer; `float_graph.forward` equals `model.predict` to 1e-6 |
| TFLite export of the same Keras layer (`BATCH_MATMUL`, `SOFTMAX`, `FULLY_CONNECTED` on rank 3, `TRANSPOSE`, `RESHAPE`, `MUL`) | the causal mask the converter writes as `FILL` / `LOGICAL_AND` of constants and `SELECT_V2` is read as an additive mask (constants are folded; a `SELECT_V2` of anything else is refused) |
| JAX / Flax attention written with `jnp.einsum` (`MultiHeadDotProductAttention`'s own einsums: `btd,dhk->bthk`, `bqhd,bkhd->bhqk`, `bhqk,bkhd->bqhd`, `bqhd,hdD->bqD`), `jnp.where(mask, scores, -large)`, `jax.nn.softmax`, a scale of the scores or the queries | `dot_general` of two activations with the heads on any axis gets the `Transpose` layers that put the batch axes first; `DenseGeneral` kernels with several output or contracted axes become a `Dense` between `Reshape` layers; the scale of the queries is folded into the `Dense` weights, the scale of the scores into the `MatMul` |

Not supported: `jax.nn.dot_product_attention` itself (its jaxpr groups the heads with unit axes in a 5-D `dot_general`; write the
einsums, or use Flax), Keras `MultiHeadAttention` with an `attention_mask` tensor, `attention_axes`, `use_gate`, `sliding_window`,
`output_shape` or returned scores, in a `Sequential` model, grouped-query attention, dropout, a cache (`past_key`), `softcap`, a
mask that depends on the input, and an additive attention bias other than a mask (alibi, relative positions). TFLite
`LayerNormalization` (the converter emits `MEAN`, `RSQRT`, ... ) is not read.
An ONNX GELU exported at opset < 20 is the `Erf` formula, which is not read: export with `opset_version=20` (the `Gelu` operator).

### Example: a tiny transformer (`examples/ml/train_tiny_transformer.py`)

Task: 8 tokens from a vocabulary of 8; the class is how often the first token appears again later (never, once, twice or
more), so every position has to look at every other one. Model: `Embedding(8, 16)` + learned position -> `nn.MultiheadAttention`
(2 heads) -> residual -> `LayerNorm` -> `Linear(16, 32)` -> GELU -> `Linear(32, 16)` -> residual -> `LayerNorm` -> flatten ->
`Linear(128, 3)`. Trained in PyTorch (seeded, one thread: about a minute), exported with `torch.onnx.export(...,
opset_version=20)`, imported from the `.onnx` file by `ml.from_onnx`, written to `examples/ml/tiny_transformer_fpga.py`:

| Split | n | float (ONNX runtime) | int8 | agreement |
|---|---|---|---|---|
| train | 6000 | 1.000 | 1.000 | 1.000 |
| test | 1000 | 0.997 | 0.997 | 1.000 |

The importer reproduces the ONNX runtime's logits to 2.6e-5. **Size (M13.10): it fits the ECP5-25F** (the committed module is laid out for
it, `train_tiny_transformer.py --board ulx3s_25f`): 18.1k of 24.3k LUT4 equivalents with the output layer and the embedding
unrolled, 8.8k with every stage a loop; **M13.10b: it also fits the Mojo V3's XC6SLX9** (generated with `--board mojo_v3`: ISE
map 4,900 of 5,720 LUTs, timing met at 50 MHz); see "Transformer capacity" below. The generated module uses the loop layout (the weights in block RAM, the
tensors in RAM, one multiply-accumulate / norm / softmax / table unit per stage kind) and is verified at full size: Python = IR
= Verilator RTL, bit for bit (tests/test_ml_attention.py, `slow`), 27,609 cycles (0.55 ms at 50 MHz) on the ECP5.

Verified (`tests/test_ml_attention.py`): `nn.MultiheadAttention` (with and without `need_weights`), `scaled_dot_product_attention`
and the `Attention` operator on a small configuration (4 tokens, d = 8, 2 heads, causal): the framework's float output equals the
imported float graph (1e-4), the int8 model agrees with the float one (`evaluate`: agreement >= 0.9, logits within 15% of
the largest), and the generated Python equals the siliconize IR (and the Verilator RTL simulation, bit-exact, for the torch
`MultiheadAttention` and the `Attention` operator); the Softmax over every axis with a mask is within one uint8 step of the float
function with exact zeros at the masked entries.

## Capacity: weights in block RAM (`siliconize/ml/layout.py`)

An unrolled Dense layer makes every weight a constant multiplier (shifts and adds): about `terms x accumulator width` LUTs per
output, where `terms` is the number of non-zero signed digits of the row's weights. A few hundred weights fill a small FPGA's LUTs
while its block RAM stays empty. So each Dense layer has a second layout, `folded._dense_rom` (copied into the generated module
like the conv loops): **one multiply-accumulate per cycle over a flat weight ROM** (`n_in * n_out` iterations, the weight read at
the loop counter), the accumulator restarting at the next row's bias, requantization once per row. Yosys, XST and Quartus map the
ROM to block RAM (verified: iCE40 `SB_RAM40_4K`, ECP5 `DP16KD`); the LUT cost no longer depends on the weight count, only on
the activation vectors (input read through a multiplexer, output a register file) and on the one requantization multiplier.

The choice is one function, `layout.choose_layout(model, device)`, and general (no per-design setting): a layer stays unrolled
unless the model's estimated LUTs exceed the device's; then the layers that save most move to RAM until it fits, as far as the
device's block RAM allows (`ram_blocks` x `ram_block_bits` in `scheduling.DEVICES`, whole blocks per layer; `layout.device_ram_bits`
is the one on-chip capacity, which the SDRAM decision reads too). The result says
`Layout.fits` ("on chip"): a model whose weights exceed the block RAM (or whose activations exceed the LUTs) does not fit and
needs external memory. `device=` goes to `QuantizedModel.write` / `to_siliconize_source`
(`qm.write("m.py", device="ice40up5k")`); without it the largest known device (`layout.DEFAULT_DEVICE`: the ECP5-85F, 83,640 LUTs) is assumed, so existing
models keep the unrolled layout (byte-identical modules) unless no known device holds them. The generated module's docstring records the layout.
Pick the board's device: a model that fits the Mojo's XC6SLX9 unrolled may need the RAM layout on an iCE40 UP5K.

The estimates are cell counts of each family's own tool (`layout.FAMILY_COST`: the unrolled model x 1.15 / 0.65 / 0.60 for
iCE40 / ECP5 / Spartan-6, fitted once to 8x8 .. 32x32 models; the RAM layer terms measured since M16.27: base + per element of a
tensor that stays registers, 372 + 36 iCE40, 647 + 32 ECP5, 450 + 23 Spartan-6, 406 + 12 Artix-7, 0 + 150 MAX 10); they are upper bounds, never below a measured point (up to about 3x above it for the small models), not guarantees (the vendor map decides, `siliconize.fit`). iCE40 is dearest because Yosys' default `synth_ice40` builds
the multipliers from LUTs; ECP5 and Xilinx use DSP blocks. The RAM terms are the linear programme of `scripts/calibrate_ram_cost.py` over 8 MLPs of 8x8 .. 64x64 with every Dense layer in the RAM form, counted by Yosys (iCE40, ECP5, the calibrated Spartan-6 count), Vivado (Artix-7) and Quartus (MAX 10); data in `tests/data/ram_cost.json`, `tests/test_ram_cost.py` recomputes them. Quartus 25.1 keeps the weight ROM of a MAX 10 design in logic elements (9,552 for a 64x64 layer), so the MAX 10 per-element term is an upper bound of those points and a MAX 10 RAM layer is dearer than on the other families. Conv2D weights stay in logic ROMs, and
a tensor below 512 bits lives in registers (256 bits for a list that is only updated by indexed stores, `timing.RAM_MIN_BITS_STORED`) (a 64-wide hidden layer costs about 1,000 LUTs of multiplexer and registers); since
M13.10 a larger one is a RAM that the loop writes and the later loops read (`siliconize/memory.py`).
Placed since M13.9a / M13.10: per-row Dense, MatMul of two activations, LayerNorm / RMSNorm, Softmax, lookup tables, Add, Mul,
rescale and the embedding (below).

Compiler support this needed (general): a counted loop with more than 1,024 iterations gets its register ranges from widening, and
an accumulator that *restarts* every row (`acc = bias` under a condition) is bounded by its restart values plus the trip count's
increments (`sequential._delta`), a clamped register that depends on an accumulator is bounded by its own clamp, and the loop
counters are written with both-sided clamps (`max(min(i + 1, n - 1), 0)`) because widening cannot use a branch condition.

**int8 weights that fit** (a `32 -> h -> 10` MLP, largest `h`; unrolled = estimated LUTs of constants within the device,
RAM layout = `layout.choose_layout(...).fits`; the Mojo column is an estimate, Yosys-calibrated, not ISE):

| device | LUTs | block RAM | unrolled constants | with RAM layout | RAM bound (weights) |
|---|---|---|---|---|---|
| iCE40 UP5K (iCEBreaker) | 5,280 | 30 x 4 kbit | 84 | 2,940 | 15,360 |
| ECP5-25F | 24,288 | 56 x 16 kbit | 714 | 29,148 | 114,688 |
| XC6SLX9 (Mojo V3) | 5,720 | 32 x 16 kbit | 168 | 26,628 | 65,536 |

The gap to the RAM bound is the activation vectors and the requantization multiplier in LUTs (wide layers cost
`FAMILY_COST` per element), and a layer always takes whole RAM blocks.

### The fit judge: layouts checked by the vendor's own synthesis (M16.13)

`QuantizedModel.write(board=...)` compiles each candidate layout for the board and judges it with `fit.check` (`siliconize/ml/fitloop.py`),
moving one more stage to a loop with its weights in block RAM until the design fits. Spartan-6, ECP5 and Artix-7 have Yosys estimates calibrated against ISE, nextpnr and Vivado
([TIMING.md](TIMING.md), "Fit"). **MAX 10 has none**: YoWASP `synth_intel` fails on initialised block RAM. Its judge (`fit.vendor_check`):

1. **Quartus installed** (`QUARTUS_ROOTDIR` or `quartus_sh` on `PATH`): Quartus Analysis & Synthesis on the whole board design
   (`vendors.quartus.synthesize`, about a minute), counting its logic elements. Synthesis counts each register in an element of its own;
   the Fitter packs a register with the LUT in front of it, so it places **0.5 to 19.8% fewer** elements than the synthesis estimates (mean 6.6%,
   19 designs, table below). A design the synthesis puts over the device by up to `fit.SYNTHESIS_OVERESTIMATE` (20%, the largest
   shrink measured, 19.8%, rounded up) is therefore placed by the Fitter (minutes), and the Fitter's count decides. The message says which
   counted ("Quartus synthesis" or "Quartus synthesis and Fitter").
2. **No Quartus**: Yosys counts the same design as 4-input LUTs (`synth_ice40 -dsp`: multipliers stay out of the LUTs, as in Quartus'
   embedded multipliers) and a linear model gives the logic elements: `0.803 LUT + 0.836 flip-flop + 0.556 carry cell + 0.080 ROM bit`.
   The coefficients are not chosen by hand: a linear programme (as for Spartan-6) over **all 72 designs of `scripts/hw_regress.py` built for
   `--board max1000`** (the four cycle-level pin designs have no fit check), the estimate never below Quartus' synthesis count, its
   overestimate smallest where the design is big. Data: `tests/data/quartus_les.json`; regenerate with `scripts/calibrate_fit_quartus.py`
   (`--recount --fit NAMES` runs the Fitter on designs a run left); `tests/test_fit.py` pins the data. It is **conservative**: for
   the 26 designs over 3,000 elements the estimate is 1.2 times the synthesis count on average and up to 1.75 times (ROM-heavy
   designs most), and for the small ones up to 2.8 times (Quartus puts the wrapper's frame shift registers into block RAM, Yosys keeps
   flip-flops); without Quartus the loop therefore moves more stages to loops than needed. The tuples `fit.VENDOR` and `fit.PROXY`
   hold both rules; any other family without a Yosys estimate would add a line to each.

Quartus Prime Lite 25.1, 10M08 (8,064 elements), every design of the file built with `--board max1000`; the 20 on which the Fitter ran
(`ml_float16_norm` does not fit: the Fitter stops at the synthesis count; `riscv` and `fft32_loop` show the largest gaps between the two counts):

| design | Yosys 4-LUT count | calibrated estimate | Quartus synthesis | Quartus Fitter |
|---|---|---|---|---|
| `add` | 968 | 1,467 | 560 | 541 |
| `gcd` | 1,049 | 1,545 | 602 | 565 |
| `mlp_fit` | 3,040 | 3,826 | 2,500 | 2,433 |
| `iris_torch` | 3,371 | 3,939 | 2,710 | 2,676 |
| `ml_layernorm` | 3,331 | 4,188 | 3,557 | 3,510 |
| `seq_lstm` | 4,516 | 6,724 | 4,224 | 4,170 |
| `sha256` | 2,851 | 5,271 | 4,396 | 4,302 |
| `ml_int4_sigmoid` | 4,844 | 7,378 | 4,977 | 4,953 |
| `float_newton` | 4,987 | 6,339 | 5,945 | 5,864 |
| `ml_softmax` | 4,136 | 7,241 | 6,053 | 6,004 |
| `riscv` | 4,804 | 6,131 | 6,130 | 4,930 |
| `bitonic32_loop` | 5,148 | 7,458 | 6,622 | 6,407 |
| `ml_bilstm` | 8,142 | 12,332 | 7,064 | 6,785 |
| `fft32_loop` | 6,059 | 9,538 | 7,230 | 6,225 |
| `ocr8_cnn` | 5,672 | 8,257 | 7,279 | 6,428 |
| `matmul8_loop` | 3,741 | 8,926 | 7,624 | 6,971 |
| `ml_conv_grouped` | 5,423 | 8,787 | 8,035 | 7,305 |
| `ocr8_cnn4` | 7,579 | 10,327 | 8,084 | 6,858 |
| `ml_groupnorm` | 6,798 | 11,303 | 9,637 | 7,726 |
| `ml_float16_norm` | 7,900 | 10,051 | 10,049 | 10,049 (not placed: over the device) |

Three of the 72 designs are over the MAX1000 as the compiler builds them: `ml_float16_norm` (10,049 elements), `fft64_loop` (11,277)
and `tiny_transformer` (12,018, every stage already a loop). They are not shrunk and not put on a list: the build refuses them with the
numbers, and the general fix (a smaller form of the float and transformer loops, M16.8) is open in the WORKPLAN.

**Result** (`scripts/hw_regress.py --board max1000 --no-board ml_groupnorm ml_bilstm`, Quartus Prime Lite 25.1): both are laid out by the
loop, built by Quartus and meet the 12 MHz clock; both also pass Python = Verilator RTL simulation (1,512 vectors) and the UART board
simulation (256 transactions). Not run on a board.

| model | layout by the formula alone (earlier measurements) | the loop's layout: synthesis, Fitter | Quartus build |
|---|---|---|---|
| `ml_groupnorm` | 9,383 elements (does not fit) | 9,637, **7,726** (95.8%: the synthesis is 19.5% over the device, the Fitter decides) | 7,726 elements, 29 of 48 multipliers, Fmax 16.3 MHz |
| `ml_bilstm` | 8,373 (does not fit) | 7,064, **6,785** (84%) | 6,785 elements, 38 of 48 multipliers, 18 M9K, Fmax 19.0 MHz |

`ml_groupnorm` is above `fit.CROWDED` (90% of the elements): the message warns that it may not route (it did, with timing met).

#### Why a GroupNorm costs more than the model's 1,700

A GroupNorm is a LayerNorm over the groups (one row each) plus, with a scale and offset, a `Mul` and an `Add` loop. `layout.LOOP_COST` gave the
norm loop 1,700 LUTs for every family without a measurement of its own: the number measured on the tiny transformer's LayerNorm on Spartan-6
(the MAX 10 line said "as spartan6: not measured"). Measured on `ml_groupnorm` with the GroupNorm taken out and put back
(Conv2D 2 to 4 channels 3x3 on 4x4, ReLU, MaxPool, Dense; same weights), each built by the loop:

| | Spartan-6 (Yosys estimate, 6-input LUTs) | MAX 10 (Quartus Fitter, 4-input LUTs) | the formula |
|---|---|---|---|
| without GroupNorm | 3,265 | 3,331 | |
| GroupNorm without affine (the norm loop alone) | 5,525 (+2,260) | 7,385 (+4,054) | 1,700 |
| GroupNorm with scale and offset (+ Mul and Add loops) | 5,683 (+2,418) | 7,642 (+4,311) | 1,872 |

(The MAX 10 numbers are the Fitter's, with the board's constraints; `ml_groupnorm` as `hw_regress` builds it, 7,726, differs by 1% from
this copy of the model.) The norm loop is about 4,050 elements, not 1,700, for
two reasons: (1) the 1,700 was Spartan-6's, and even there this loop costs 2,260: the formula is one number per family, but the loop's
widths follow the model's value ranges (rows of 32 values give 27-bit sums and squares, a 31-bit integer square root, one digit per iteration, and
a 31-bit divider), and the scheduler splits the body into phases that carry their values in registers (930 of the loop's 1,185 register
bits are such phase registers); (2) a MAX 10 element has a 4-input LUT, so the same 27-bit adders, comparators and 31-bit multiplexers
take about 1.8 times the elements of Spartan-6's 6-input LUTs (the ECP5 line, also 4-input LUTs, already had 2,700). The tensors are not
the reason: they are block RAM (`ml_groupnorm`: three 64-word RAMs), which the formula counts as nothing. The formula is only the
first layout the loop tries; the judge's number decides. (`LOOP_COST["max10"]` norm was set to 4,000 from this one measurement; the
sweep below replaced it, see "The loop cost table".)

#### The loop cost table, measured per family (M16.21)

`layout.LOOP_COST` holds, per device family, the LUT equivalents of a norm loop and of a softmax loop at row lengths of 16, 32 and 64 values
(`layout.loop_cost` interpolates between them and is flat beyond: the cost of a loop grows with the row length, by 4.1 times from 16 to 64
values on Spartan-6). It is the mean of measured loops, not a guess:
`scripts/calibrate_loop_cost.py` builds, for each family's board, a model of a Dense loop, the stage and a Dense loop (every stage a
loop, 256 or 512 values in block RAM, the first Dense layer has 2 inputs) and the same model without the stage, counts both with
the family's own tool and takes the difference. LayerNorm (rows x row length 4x64, 8x32, 16x16, 8x64), RMSNorm (8x32, 16x16) and Softmax
(the four sizes): 10 stage points and 4 baselines per family, 70 builds (`tests/data/loop_cost.json`). Each entry is the mean of the points
with that row length (LayerNorm and RMSNorm together). `tests/test_loop_cost.py` recomputes the table from that file.


| family (board, tool, unit) | norm at 16 / 32 / 64 values per row | softmax at 16 / 32 / 64 |
|---|---|---|
| Spartan-6 (`mojo_v3`, Yosys count with the ISE-calibrated estimate, 6-input LUTs) | **1,060 / 2,260 / 4,380** | **360 / 360 / 1,100** |
| Artix-7 (`arty_a7_35`, Vivado synthesis, slice LUTs) | **850 / 830 / 1,000** | **560 / 610 / 600** |
| MAX 10 (`max1000`, Quartus Analysis & Synthesis, logic elements) | **1,830 / 1,660 / 2,020** | **1,310 / 1,400 / 1,550** |
| iCE40 (`icebreaker`, Yosys `synth_ice40` of the build flow, LUT4) | **1,310 / 1,370 / 1,840** | **730 / 760 / 850** |
| ECP5 (`ulx3s_25f`, Yosys `synth_ecp5` of the build flow, LUT4) | **920 / 880 / 1,360** | **750 / 770 / 970** |

What the sweep shows: (1) the old iCE40 and ECP5 numbers were far too high (the iCE40 one was scaled from ECP5 by a multiplier
ratio, never measured), the xilinx7 and MAX 10 softmax ones were Spartan-6's; (2) the cost is not a constant: on Spartan-6 a LayerNorm
loop of 16-value rows costs 1,087 and of 32 to 64-value rows 3,563 to 4,967 (the cause was not investigated), on the other families it varies by up to 2.1 between 16 and 64 values,
and on Vivado by 20%; the table therefore holds one value per row length and `layout.loop_cost` interpolates (a single mean made the
tiny transformer, whose rows are 16 values, 6,486 LUTs on the XC6SLX9, where ISE measured about 4,900);
(3) the earlier GroupNorm differential on MAX 10 (4,054
elements, with the Fitter, inside the whole `ml_groupnorm` model) is more than twice the isolated loop here (1,729 for 8x32 rows by
synthesis): the two were not reconciled (the GroupNorm model also changes the neighbouring loops when the stage is taken out). Spartan-6 was
not run through ISE for this table (the calibrated Yosys count stands in for it, as everywhere else in the layout loop); the Quartus
numbers are the synthesis count, which the Fitter lowers by up to 20%.

#### The unrolled cost table, measured per family (M16.25)

The layout rule weighs a stage's loop against its unrolled cost, `layout.OP_COST`: LUT equivalents per element of a multiply-accumulate
(a MatMul product, a `Mul`), a LayerNorm / RMSNorm element, a Softmax element and an Add element (a rescale takes half), per family. Like the loops
they were never measured, and with the loop costs measured and the unrolled ones guessed three layouts moved for the worse
(`ml_layernorm` on the iCEBreaker became a loop: Yosys 4,713 LUT4 unrolled, 5,527 as a loop). `scripts/calibrate_op_cost.py` (M16.25) measures
them the same way, with each family's own tool, as the difference over the stage's elements between a model with the stage unrolled and one
without it (a LayerNorm, RMSNorm or Softmax of 2 x 16, 4 x 16 and 2 x 32 values, 3 sizes of a square MatMul of 4 to 8, an Add of 16 to 64
values: 23 builds per family, `tests/data/op_cost.json`; both models end in the same Dense layer over the same number of values, so no logic
is removed in the baseline). The Vivado points are smaller (at most 125 multiply-accumulates, 32 Add values, rows of 4 to 16 values): synthesis
of the larger designs needed more than the 5 GB the run was limited to and was killed. `tests/test_op_cost.py` recomputes the table.

| family (board, tool, unit) | multiply-accumulate | LayerNorm / RMSNorm element | Softmax element | Add element | before |
|---|---|---|---|---|---|
| Spartan-6 (`mojo_v3`, calibrated Yosys count, 6-input LUTs) | **35** | **134** | **169** | **17** | 50, 180, 300, 70 |
| Artix-7 (`arty_a7_35`, Vivado synthesis, slice LUTs) | **57** | **218** | **942** | **26** | 50, 180, 300, 70 |
| MAX 10 (`max1000`, Quartus Analysis & Synthesis, logic elements) | **34** | **157** | **998** | **18** | 50, 180, 300, 70 |
| iCE40 (`icebreaker`, Yosys `synth_ice40`, LUT4) | **106** | **137** | **304** | **40** | 240, 890, 600, 70 |
| ECP5 (`ulx3s_25f`, Yosys `synth_ecp5`, LUT4) | **37** | **135** | **183** | **22** | 60, 100, 260, 70 |

What it shows: the LayerNorm element costs 134 to 218 on every family (the guess for iCE40 was 890, 6.5 times too much, which is why the iCEBreaker's
`ml_layernorm` became a loop), the Softmax element 169 to 304 on Spartan-6, ECP5 and iCE40 and about 1,000 on MAX 10 and Artix-7 (the exp table
and the divider are not packed into DSP blocks or 6-input LUTs there; 300 was a guess), a multiply-accumulate 34 to 106 and an Add element 17 to 40
(the Add is the least certain: its cost is a small difference of large counts, and single points vary by a factor of 2 or more; the fit is the mean over
the points). The Vivado softmax and multiply-accumulate values come from smaller designs than the others.

## Transformer capacity (M13.9a, M13.10)

`layout.choose_layout` places every stage that has a loop form, with one rule (a stage stays unrolled unless the model's estimated
LUTs exceed the device's; the ones that save most become loops first). The loop forms (`ml/folded.py`, copied into the module):

* **per-row Dense** (`_dense_rom`, `rows` > 1), **MatMul of two activations** (`_matmul_rom`): one multiply-accumulate per cycle,
  the operands read at counters.
* **LayerNorm / RMSNorm** (`_norm_stats`, `_norm_apply`): one *element* per iteration. Every row is read three times in one loop: its
  sum, the squares of d, and then the integer square root digit by digit (one `_isqrt` step per iteration, so the 14 unrolled
  steps, about 1,000 LUTs, are one); the sums and inverse roots go to a short list that `_norm_apply` reads. One multiplier and
  one divider whatever the row length.
* **Softmax** (`_softmax_stats`, `_softmax_apply`): the same shape (largest unmasked value, sum of the exp table entries, then the
  probabilities).
* **Lookup tables, Add, Mul, rescale, embedding** (`_lut_loop`, `_add_loop`, `_mul_loop`, `_rescale_loop`, `_embed_loop`): one
  element per iteration; the 256-entry GELU table is one ROM, not one per element.
* **Tensors in RAM.** Every loop above checks its exit first (`if t == n: break` before the body), so it leaves with every result
  stored and its registers are the plain exit values. `memory.py` makes a list of at least 512 bits (256 when it is only updated by a few indexed stores) that a loop writes a RAM
  also when *later* loops read it (they read the registers that hold still after it): their reads become RAM reads, a `sel` over
  a permutation or slice of the words (Transpose, Slice) a read at a ROM of addresses. No copies, no exit reads of whole tensors,
  no registers for tensors between loops.
* Compiler fixes this needed (general): the plain fixed-point rounds of the range analysis for a register that only copies bounded
  accumulators are `ASCEND_LIMIT` (the 14-digit root needs about 27), and the earlier ones of M13.9a (`sequential._depends_on_input`,
  `range(max(trips, 1025))`, 128-term operand multiplexers, `codegen._reuse_names`).

**Result for `examples/ml/tiny_transformer_fpga.py`**, Yosys 0.71 (yowasp), scheduled as the board flow does (50 MHz, the device's
DSP budget); before M13.10 (all ten Dense / MatMul / norm / Softmax stages loops, the rest unrolled, tensors in registers):

| device | M13.9a | after step 1 (RAM tensors, address remapping) | M13.10 |
|---|---|---|---|
| ECP5-25F (24,288 LUT4) | 94,216 LUT4, 50,630 FF, 42 MULT18X18D, 19,502 cycles | 62,931 LUT4 + 10,023 CCU2C, 38,113 FF, 88 MULT18X18D | **9,379 LUT4 + 4,368 CCU2C (= 18.1k LUT4 positions), 11,508 FF, 28 MULT18X18D, 7 DP16KD + 170 DPR16X4, 31,323 cycles** |
| ECP5-25F, every stage a loop | | | 5,814 LUT4 + 1,486 CCU2C (= 8.8k), 4,160 FF, 29 MULT18X18D, 8 DP16KD, 31,840 cycles |
| XC6SLX9 (5,720 LUT6) | 67,497 LUT6, 55,095 FF, 12 DSP48A1 | | 5,986 LUT6 (+ 66 RAM64M, 4 RAM32M), 4,032 FF, 4 DSP48A1, 5 RAMB8, 67,690 cycles: **5% over** |
| iCE40 UP5K (5,280 LUT4) | 112,671 LUT4, 66,191 FF | | 8,890 LUT4, 4,311 FF, 25 of 30 SB_RAM40_4K, 67,690 cycles: 1.7x over |

(The M13.9a and step-1 columns used a plain-`abc` mapping because Yosys' `abc9` flow crashed on those netlists; the M13.10
netlists, 8,000 to 12,000 lines instead of 120,000, go through `synth_ecp5` as it is. The ECP5 count is LUT4 plus two per CCU2C carry
cell. The cycle counts differ by device because the multiplier budget does: 56 DSP blocks against 16 and 8.) Compile time of the
example: about 13 s (it was over five minutes), Yosys 40 to 80 s (it was 30+ minutes).

`layout.choose_layout` estimates 18.2k LUTs for the ECP5-25F (measured 18.1k) and 5.3k for the XC6SLX9 (ISE map of the board
design 4.9k) and fits both; for iCE40 it estimates 33k (measured 8.9k): the iCE40 constants were not recalibrated. The scheduler
shares the multipliers and the divider across the loops of a design, so a second stage of a kind costs `layout.REPEAT_SHARE`
(60%) of the first. Activation RAM is not counted in `Layout.ram_bits` (about 1 kbit per tensor).

### M13.10b: the XC6SLX9 (Mojo V3): fits, timing met

Measured first (`train_tiny_transformer.py out.py --board mojo_v3`, then `python -m siliconize out.py --board mojo_v3 --build`
with ISE 14.7): before any change the ISE map of the board design was **6,173 LUTs of 5,720 (107%, overmapped)**, 3,904 FF,
26 RAMB8, 4 DSP48A1, 67,690 cycles; the fit check of `fit.py` estimated 6,622 and refused the build. General changes, each
measured (Yosys LUT6 / FF counts of the board design; the ISE map is the last column):

| step | Yosys LUT / FF | fit estimate | ISE map LUTs | cycles |
|---|---|---|---|---|
| M13.10 as it was | 6,304 / 4,143 | 6,622 | 6,173 (107%) | 67,690 |
| + statistics lists in RAM from 256 bits when only indexed stores update them (`timing.RAM_MIN_BITS_STORED`) | 6,028 / 3,223 | 6,164 | | |
| + registers that hold or are assigned bounded values narrowed (`sequential._assigned_range`) | 5,885 / 3,223 | 6,073 | 5,109 (89%) | |
| + accumulators wrapped to their proven width (`SInt[acc_bits]`, constant cast widths), ROM-bit term in the estimate | 5,809 / 3,171 | **4,908** | **4,900 (85%)** | **55,433** |

* **Statistics lists in RAM.** The two LayerNorm statistics lists (16 words of 26 bits) were 832 bits of registers with a
  write decode and read multiplexers (920 flip-flops, about 460 LUTs of the fit estimate). `memory.py` now converts a list of
  256 to 511 bits when it is updated by at most two indexed stores per iteration (`xs[i] = v`); a list that a loop rewrites as a
  whole (the FFT stages: 32 reads and 33 writes per pass) keeps its registers, so the generated Verilog of every other test
  program, example and benchmark is unchanged (`scripts/snapshot_verilog.py` compares identical on all 861 design variants).
* **Narrower counters and accumulators** (`sequential.py`, `frontend.py`, `folded.py`). A register of the form `if c: x =
  clamp(x + 1)` (a counter that holds) could not be narrowed from its widened range (the hold branch is itself) and was
  bounded by the loop's trip count (a 13-bit output counter for 384 outputs); the analysis now bounds a register by its start
  value and the values it is assigned (`sequential._assigned_range`). The multiply-accumulate accumulator restarts at every
  output but was bounded by the trip count of the whole loop (28 bits); `_dense_rom` and `_matmul_rom` now take the width of
  the layer's proven accumulator range and wrap to it (`acc = SInt[acc_bits](acc + w * x)`: exact, because the range holds; the
  frontend accepts a constant parameter as the width of a cast). 19 bits instead of 28: smaller adders and requantization
  multipliers (one multiplier chunk less), 55k instead of 68k cycles.
* **The fit estimate** (`fit.py`). Yosys leaves a constant `case` table in LUTs where XST puts it into block RAM (the 49 kbit of
  weights and tables), so the estimate refused a design that ISE maps in 4,900 LUTs. A term per ROM bit (`fit.rom_bits`) was
  fitted with the other four on 43 ISE maps (`scripts/calibrate_fit.py`; still never below ISE, mean over-estimate 21%).
* **The layout estimate** (`layout.py`): the second and later stage of a kind cost 60% (`REPEAT_SHARE`); it said "does not fit on
  chip" (6.5k) for a design that maps in 4.9k.

ISE 14.7, XC6SLX9-2, 50 MHz: **4,900 of 5,720 LUTs (85%)**, 2,933 flip-flops, 1,408 of 1,430 slices (98%: ISE packs a full
device densely, as for fft64_loop), 26 RAMB8, 4 of 16 DSP48A1, minimum period 17.7 ns (56.6 MHz, constraint met), 55,433 cycles
(1.1 ms at 50 MHz). ISE's `-opt_mode Area` makes 5,001 / 19.2 ns on the same design before the last step (not used: the flow's
mode is unchanged). Verified: Python = IR = Verilator RTL on the board-compiled design (`tests/test_ml_attention.py`, `slow`),
the board-level UART simulation, and (`hardware`, `tests/test_ml_ise.py`) the XST netlist against Python. It passes on the Mojo V3 (1512/1512, see [HW_RESULTS.md](HW_RESULTS.md)).

## Weights in external memory

A model whose weight matrices do not fit the device's on-chip RAM runs with its weights in the board's SDRAM. **The
decision is automatic**: `qm.to_siliconize_source(top, board=board)` (and `qm.write(path, top, board=board)`) streams the
weights when `siliconize.ml.streamed.streams_weights(qm, board)` holds: the board has an SDR SDRAM with a controller
(docs/BOARDS.md, "External memory"), the device's RAM is known (`layout.board_ram_bits(board)`: `scheduling.DEVICES`, the table `choose_layout` uses too), the model is a chain of Dense
layers and the weights exceed `WEIGHT_RAM_SHARE` (half) of that RAM. Nothing is set per design; without a board, or when the
weights fit, the module is the usual one, byte for byte. (That function is the one place the size decision lives.)

The streamed module is a **stream design** (siliconize/stream.py), generated by `siliconize/ml/streamed.py`, with a module
constant `WEIGHT_MEMORY = {inputs, bytes, crc16}` and an image file `<module>_weights.bin` that `qm.write` writes beside it:

* input stream: the int8 input vector, then every weight of every Dense layer in the order they are used (layer by layer, row
  by row), one element per handshake; output stream: the logits (the class is their argmax, on the host);
* state: one rotating activation vector per layer (registers), a column and a row counter, the accumulator. One weight per
  clock cycle: `acc = bias (first column) or acc, + weight * activation[0]`, the vector rotates, at the end of a row the
  accumulator is requantized and pushed into the next layer's vector. Biases and requantization multipliers (one per output)
  stay in on-chip tables; only the matrices stream;
* in Python the same function takes `streamed.input_and_weights(qm, x)` (a list), so the golden model is unchanged:
  Python generator = `qm.forward_int` = Verilator RTL, bit-exact (`tests/test_sdram.py`).

In hardware `siliconize/hdl/weight_mem.v` (`siliconize_weight_mem`) sits in front of that stream input. It owns the SDRAM
controller (`siliconize/hdl/sdram_ctrl.v`), reads the weights ahead in 8-word bursts into a 16-word FIFO and feeds them one
byte per cycle after the host's `inputs` elements; the design's own valid/ready handshake makes it wait whenever the memory is
slower (a refresh, a row change), so no timing assumption can make a result wrong. The host sends only the elements: with
`siliconize.device` every target takes the elements alone (python, ir and sim targets add the weights from the image file, the
board's memory adds them in hardware), `check_against_python` included. Two int8 weights per 16-bit word, earlier weight in
the low byte; `streamed.image_bytes(qm)` is the image (padded to whole 16-byte bursts).

**Loading the weights** is part of the link: `siliconize.host.Board.load_memory(image)` writes the image as LOAD frames and
verifies it by read-back CRC (docs/BOARDS.md, "Weights in the board's external memory"), and `siliconize.device` calls it
when it opens a board. `siliconize <model.py> --board ulx3s_85f` writes the board top with the SDRAM pins, constraints, the
board-level testbench and the image (`<name>_weights.bin`, `<name>_image.hex`) next to it; the full ULX3S board design
synthesizes in Yosys (ecp5) and lints clean.

Verified in simulation only: Python = integer model = Verilator RTL without memory = Icarus RTL with the weights written into
and read from the chip model (back-pressure on the results, gaps in the input; the chip model checks every protocol and timing
rule on the ULX3S and MAX1000 chips), the board-level UART testbench (load, read-back status, inference), and the host's
`load_memory` + `check_against_python` on the Verilator simulated board, also with a damaged frame. The 40-50-12 test model
waited 24 of 8003 cycles for the SDRAM (with refreshes 100 times more frequent than a real chip needs). **Not run on silicon**
(no SDRAM board here), the ISE/Yosys *netlist* simulations and a bitstream build are not done. Not streamed: convolutions
(they reuse each weight many times; they keep their on-chip weights) and models with other operators.

## Weights loaded at run time (`runtime_weights=True`, M16.6)

By default the weights are part of the bitstream (constants, a ROM, or initialised RAM): a new network is a new build. With
`runtime_weights=True` they are **data written to the board over the link**, so one bitstream runs every network of one
*shape* (the same layers, sizes and ReLUs; different weights, biases and scales):

```python
qa.write("net.py", "net", runtime_weights=True)         # the module and the bitstream are made from network A
...                                                      # build and load the bitstream once (siliconize net.py --board B)
qb.load_weights(board)                                   # network B: board = siliconize.host.Board or a device handle
```

* **Switch.** `QuantizedModel.write` / `to_siliconize_source(..., runtime_weights=True)`; off by default, and the modules and
  designs of every existing model are byte for byte what they were. Supported: models made of Dense layers (with ReLU), the
  MLP path. Convolutions, tables (GELU, sigmoid, ...), norms and the other operators raise a `ValueError` naming the stage:
  their lookup tables and scales depend on the network, so they would have to be loaded too (not done).
* **What is loaded.** Per Dense layer four tables, the module's `RUNTIME_TABLES` (docs/REFERENCE.md, "Tables loaded at run
  time"): `L<k>_WEIGHTS` (row-major, `weight_bits` wide), `L<k>_BIASES` (int32), and in a hidden layer `L<k>_MULTIPLIERS` (the
  requantization `M0`, `multiplier_bits + 1` bits) and `L<k>_SHIFTS` (`n - 1`, 6 bits). They are block RAMs that the design reads
  in its loop (`folded._dense_rom_rt`, `_dense_rom` with every number a table read) and that the board wrapper writes
  (docs/BOARDS.md, "Weights loaded at run time"). `qm.runtime_tables()` returns the words; the module's lists hold the same
  words, which is also the power-up content of the RAMs, so the design works before anything is loaded and the Python module
  is the golden model of the network it was generated from.
* **Exact for every network of the shape.** Nothing about the values is known when the design is compiled, so the widths are
  the widest any int8 input, weight and int32 bias can need: the accumulator holds `n_in * 128 * 128` more than an int32, the
  logits are about 33 bits wide, the requantization shifts by the table's amount (`((acc * M0 >> (n - 1)) + 1) >> 1` is
  `(acc * M0 + 2**(n-1)) >> n` exactly). A value that does not fit its table (an int4 design given int8 weights, a bias beyond
  int32) is refused by `load_tables` before a byte is sent, never wrapped. A network of another shape is refused for its table sizes.
* **Cost.** One multiply-accumulate per cycle like the RAM layout (a layer takes `n_in * n_out` cycles), wider arithmetic than a
  network-specific design, and the weights take block RAM (the layout decision of `layout.py` does not apply: every Dense layer is a loop).
  The weights cost one link frame per word to load: the `6 -> 8 -> 3` model of the tests is 99 words (72 weights, 11 biases, 8 multipliers, 8 shifts).
* **Verified** in simulation: Python module = integer NumPy model = Verilator RTL on the simulated board
  (`port="sim"`, the real wrapper) for network A, then B, then A on the same design, with a damaged table-write frame
  repeated by the host (`tests/test_runtime_weights.py`). On the Mojo: `scripts/hw_regress.py ml_runtime_weights` (one bitstream,
  two networks written over the link and checked against their Python; run on the Mojo: both matched Python, docs/HW_RESULTS.md).

## 4-bit weights (`weight_bits=4`)

Every import function (`from_torch`, `from_keras`, `from_jax`, `from_onnx`, `from_sklearn`, `from_tflite`, `from_graph`)
takes `weight_bits=` (2 to 8, default 8; the default output is byte-identical to before). `weight_bits=4` stores the
Dense and Conv weights as signed int4 in [-7, 7] with one scale per output channel (the output layer keeps one scale for
all logits, as in int8). Activations stay int8, accumulators are exact, and requantization is the same multiply-and-shift.
Below 8 bits the scale is not `max|w| / 7` but the clipping point (40% to 100% of the maximum, 31 candidates, per channel)
that minimizes the squared rounding error: a few outliers would otherwise leave most of the 15 levels unused (digits CNN:
test accuracy 0.861 with max scaling, 0.900 with the clipped scale).
int4 is never chosen automatically: its accuracy cost is model dependent and a silent drop is not a decision the
compiler can make for you. (An automatic choice, for example "the smallest width within a tolerance of int8 agreement on
the calibration data", would be a policy to agree on with the layout choice, which picks the memory layout from the device.)

Hardware: the compiler infers every width from ranges, so the 4-bit x 8-bit products and the narrower accumulators need no
extra rule; the generated module's header says `int4 weights`. `report.finish` (the example scripts) prints, for
`weight_bits != 8`, a second table with float, int8 and int4 accuracy and each one's agreement with float
(`report.weight_bits_report`).

Results (`tests/test_ml_int4.py`; held-out test sets, Iris 30 rows, digits 360 rows; the same numbers from both front ends):

| model (front ends) | float | int8 | int4 | int4 agreement with float |
|---|---|---|---|---|
| Iris 4-8-3 MLP (scikit-learn, ONNX) | 0.967 | 0.967 | 0.900 | 0.933 |
| digits CNN 8x8 (PyTorch, ONNX) | 0.933 | 0.933 | 0.900 | 0.956 |

(Training sets: Iris 0.983 / 0.983 / 0.950, digits 0.963 / 0.963 / 0.947.) On 30 Iris rows one row is 0.033.
Yosys `synth_xilinx` for Spartan-6, whole design: Iris 1630 LUT / 51 FF / 6 DSP (int8) -> 812 / 39 / 5 (int4); digits CNN
2917 LUT / 2645 FF / 14 DSP -> 2555 / 2234 / 14. Python = IR = Verilator RTL simulation is bit-exact for all four cases.
The ISE netlist simulation was not run for int4; `ml_int4_sigmoid` passes on the Mojo V3 ([HW_RESULTS.md](HW_RESULTS.md)).

## Float inference (`weight_format=`)

Every import function takes `weight_format="float16"`, `"bfloat16"` or `"float32"` (M14.7). The model then runs in that
IEEE format end to end, with no int8 quantization: the weights and biases are rounded once to the format, the activations are
values of the format, and the generated module is an ordinary siliconize program over `Float16` / `BFloat16` / `Float32`
(`docs/FLOAT.md`), so Python = IR = RTL is the same chain as for int8. It is opt-in and never chosen for you: the default
stays int8 (its output is unchanged), `weight_bits=` and `weight_format=` exclude each other (a `ValueError` names both),
and a model that does not fit is reported, not moved to a narrower format.

```python
fm = ml.from_torch(model, calib_x, normalize=(mean, std), weight_format="float16")   # a FloatModel
fm.write("iris_fp16.py", "iris")        # inputs x_0..x_3: Float16 ports, outputs: 3 Float16 logits and the class
fm.forward(x), fm.predict(x)            # the NumPy reference (bit-exact to the module)
fm.fit_estimate(layout.board_device("<board>"))   # the layout's LUT / DSP / RAM estimate; write(device=...) refuses a model that does not fit
```

**Layers.** Dense (also applied per row of a sequence), Conv (any stride and padding), MaxPool, AvgPool, ReLU, Flatten/Reshape,
Transpose, Slice, Concat, Add (two activations or a constant), MatMul of two activations, GELU (tanh form), LayerNorm, RMSNorm,
Softmax (last axis, optional mask; M14.13) and a final Argmax; the transformer block of M14.18 is described below. Anything else
(the other lookup-table activations, the erf-form GELU, Mul, Gather, recurrent layers ...) is refused in float mode with
an error naming the layer; import it with the default int8 flow instead.
`calib_x` is not used (floats need no calibration; it is only the signature shared with the int8 import).

**Arithmetic (the order is part of the golden model).** `acc = bias`; then for each input in order (Dense: 0, 1, ...;
Conv: channel, kernel row, kernel column) `acc = acc + w * x`: the product is rounded to the format, then the sum is rounded,
all in the weight's own format (no fused multiply-add, no float32 accumulator; a wider accumulator is not an option yet).
A convolution skips the taps in the zero padding. ReLU is `x if x > 0 else 0`, MaxPool keeps the first of equal values,
AvgPool is the window sum (left to right) times the rounded reciprocal of the window size, the class is the first largest
logit. The module's top function takes one port per feature (raw features, rounded to the format by the host: with
bfloat16 that is 8 significant bits) and returns one port per logit plus the class index. `FloatModel.forward` repeats
this in NumPy (float64 arithmetic, rounded to the format after every operation: exact for these formats) and the tests
check it equals the generated module for every format and layer.

**LayerNorm, RMSNorm and Softmax (M14.13).** Per row of the last axis (`f` features), every operation rounded to the format
(round to nearest even), sums left to right, in this fixed order (`FloatModel.forward` repeats it in NumPy, bit-exact with the module):

* LayerNorm: `mean = sum(x) / f`, `d = x - mean`, `inv = 1 / sqrt(sum(d * d) / f + eps)`, `y = (d * inv) * weight + bias`;
  RMSNorm: `inv = 1 / sqrt(sum(x * x) / f + eps)`, `y = (x * inv) * weight`. `eps`, `f`, the weights and biases are rounded to the
  format first; division and square root are the correctly rounded `div` / `sqrt` of softfloat. Squares overflow float16 beyond
  |x - mean| = 256: use bfloat16 or float32 (or scale the activations) for such data.
* Softmax: `best` = first largest entry, `e = exp(x - best)` with `siliconize.exp` (the float exponential of `docs/FLOAT.md`, within
  0.52 ulp), `p = e * (1 / sum(e))`. The mask (constant, as in the int8 model) leaves entries out: their probability is exactly 0,
  a row with nothing kept gives zeros. Only the last axis is done (another axis is refused by name).
* A Softmax that is the last layer leaves the class to its scores, as in the int8 models: the class is the first largest score,
  and `write(outputs="class")` does not build the Softmax at all (the model's cost estimate still counts it).

Unrolled (M14.13), every element gets its own units (`FLOAT_COST`: div, sqrt and exp measured with `scripts/float_cost.py`); the
exponential is 414 LUTs and 11 DSP blocks in float16 (362 / 6 in bfloat16, 1,079 / 31 in float32), so an unrolled Softmax of `n`
entries costs `n` of them, and a LayerNorm / Softmax model of any size does not fit a small device (a float16 Dense-LayerNorm-ReLU-
Dense-Softmax model of 8 and 5 units is 44,115 LUTs). They have loop forms too (M14.15, below). Tests
(`tests/test_ml_float_norm.py`): Python module = NumPy reference for a Dense-LayerNorm-Softmax MLP, a convolution with an RMSNorm over
the rows of the feature map, and a causally masked Softmax, in float16, bfloat16 and float32; Python = IR = Verilator RTL on small
models in float16; accuracy against the float64 graph (largest output error on the test models: float16 below 5e-3, bfloat16 below
4e-2, float32 below 2e-6).

**Layout: loops, like int8 (M14.9).** The layers are placed by the same rule as the int8 ones, `layout.choose_layout`, from the
target device's LUTs and block RAM (`--board` gives the device, `layout.board_device`; without one the largest known device is
assumed, where a small model stays unrolled): a layer stays unrolled (one float multiplier and adder per weight use) while the
model fits; otherwise the layers that save the most LUTs become hardware loops until it does, as far as the block RAM lasts.
A Dense or Conv layer as a loop (`folded._fconv`, one loop for both: a Dense layer is the 1x1 case) does one float
multiply-add per iteration, `cout * oh * ow * cin * kh * kw` iterations; its weights are a flat ROM of float bit patterns
(`L0_WEIGHTS = [Float16(v) for v in [...]]`, whole RAM blocks of 16 bits per weight) read at a counter, the activations a
list read at a computed address (a RAM from 512 bits, as in the int8 loops), and a ReLU after the layer is fused into the
loop. Max and average pooling are loops too (`folded._fpool`, one window element per iteration). Taps in the zero padding
are skipped (their iterations change nothing). The multiplier is the scheduler's shared unit and the adder is one logic
adder per loop (M14.8 shares adders across loops). The accumulation order is the same as unrolled, left to right with a
rounding after the product and after the sum, so the module, `FloatModel.forward` and the RTL stay bit-identical
(`tests/test_ml_float.py`, folded Iris in float16 and bfloat16 and a stride / padding / two-pool CNN in float16, Python =
Verilator RTL). The `weight_format` is never changed to make a model fit: a model that does not fit even as loops (weights
beyond the block RAM, or the LUTs of the loops' control) raises `ModelDoesNotFit` with the layout's numbers; ReLU / Add layers
that cannot fuse (after an Add, say) and Argmax stay unrolled.

**LayerNorm, RMSNorm and Softmax as loops (M14.15).** The same placement rule (`layout.choose_layout`, no flag) turns these
layers into loops when the model does not fit the device unrolled: `folded._fnorm` and `folded._fsoftmax`, one element per
iteration, one shared float unit per operation kind (the scheduler builds them multi-cycle), the activations in RAM where the
folded path keeps them, the gains / offsets / mask in ROMs. A row is read once per pass, and the passes of a row follow each other:
`_fnorm` does the sum (LayerNorm: `mean = sum / f`), the sum of the squares of `d = x - mean` (RMSNorm: of `x`) with
`inv = 1 / sqrt(sum / f + eps)` at its end, then `y = (d * inv) * weight (+ bias)`, a following ReLU fused into the last pass
(like `_fconv`); `_fsoftmax` finds the first largest kept entry, then computes `e = exp(x - best)` once per element (kept in a
RAM) summed left to right over the kept entries with `inv = 1 / sum` at the end of the pass, then `p = e * inv` (masked entries
are exactly zero; the mask is `period` rows that repeat down the tensor, `FloatModel.softmax_mask`). The arithmetic order is the
unrolled one, so `FloatModel.forward` is unchanged and Python = IR = RTL stays bit-exact. A row of `n` elements costs
`3n` iterations (LayerNorm, Softmax; `2n` for RMSNorm), each as long as the shared units' latency makes it.
The test model above (`tests/test_ml_float_norm.py`, Dense 6-8, LayerNorm, ReLU, Dense 8-5, Softmax, Argmax) with the loop layout for the
XC6SLX9 of the Mojo V3 (`layout.board_device`):

| model, float16 | layout | LUT | FF | DSP | cycles per result |
|---|---|---|---|---|---|
| Dense-LayerNorm-ReLU-Dense-Softmax | unrolled (M14.13) | 44,115 | | | 258 |
| same | 4 loops (M14.15) | 4,735 | 3,049 | 7 | 1,309 |
| Dense-Softmax (causal 3x3)-Dense | 3 loops | 3,176 | 2,124 | 10 | 717 |
| Dense-RMSNorm-Softmax (masked rows)-Dense | 4 loops | 4,358 | 2,834 | 9 | 556 |
| Conv-RMSNorm-ReLU-Dense | 3 loops | 4,106 | 3,154 | 2 | 7,923 |

(Yosys `synth_xilinx` on the bare design, 50 MHz, `benchmarks/harness`; the first model through the whole board flow
(`--board mojo_v3`: UART bridge and frame included, the board simulation of 256 UART transactions passes) is 5,456 LUTs by
Yosys and 5,631 by the fit check of `siliconize/fit.py`, 98% of the XC6SLX9; `fit_estimate` says 4,926 for the bare design.
`FLOAT_COST["norm"]` and `["softmax"]` are the fitted LUTs of one such loop. bfloat16: the first model is 4,017 LUTs and the
Softmax model 2,693; float32: 10,395 and 6,872, which do not fit the XC6SLX9.) The unrolled cycle count is lower because every
element has its own unit. Folding the sum and the sum of squares of a LayerNorm into one accumulator (one adder, one
division) and keeping the division and square root in the pass-ending iteration trade cycles for LUTs: the first version of
`_fnorm` with separate accumulators took 913 cycles but was 5,734 LUTs in the board flow, over the device.

**Fit.** `fit_estimate(device)` is the layout's estimate (LUTs from `floatmodel.FLOAT_COST`: the stand-alone operators of
docs/FLOAT.md plus the fitted LayerNorm / Softmax loops, see "Float layout cost model" below), the DSP blocks (one multiplier for loops) and the weights' block RAM; `write(..., device=)` raises when it does not fit
and the module header states the layout. The real figure comes from the board flow (`--board` runs the fit check of
`siliconize/fit.py`, which refuses what overmaps on Spartan-6).

### Float layout cost model (M16.19)

`floatmodel.FLOAT_COST` prices the layout decision (`layout.float_costs`, from the terms of `layout.float_terms`). The float
operators (add, mul, cmp, div, sqrt, exp, DSP blocks) are measured stand-alone (`scripts/float_cost.py`); "norm" and "softmax", the
LUTs of a LayerNorm / RMSNorm loop and of a Softmax loop beyond the loops before them, are **fitted**, not typed in. The terms
"loop" (control per hardware loop) and "input" (per input port) of the earlier model fitted to zero once the designs were measured
after M16.8 and are gone. A later loop of a kind costs `REPEAT_SHARE` (0.6) of the first.

Method (`scripts/fit_float_cost.py`): every float model the repository builds (the regression models `float16` / `float16_norm`, the
small and folded CNNs, the six LayerNorm / RMSNorm / Softmax test models, Iris, the digits CNN, five transformer blocks) in float16,
bfloat16 and float32, laid out with every stage a loop (unrolled, one stage is 5 to 1000 times a device: a 4 x 8 float16 Dense is
17k LUTs), compiled for the Mojo V3 with one lane (`auto_lanes=False`: lanes copy the whole design and are chosen by the board flow
afterwards), Yosys `synth_xilinx` Spartan-6 LUTs and inverters of the bare design, stored in `tests/data/float_cost.json`. Per
format one linear programme (the rule of `siliconize/fit.py`): the smallest total relative overestimate such that the estimate
plus ROM >= Yosys for every design, terms >= 0, rounded up to whole LUTs. "ROM" is a column of the fit, not a term of the estimate:
Yosys maps no block RAM for Spartan-6 and leaves every weight in LUTs (fitted 508 / 453 / 289 LUTs per kbit of constants in float16
/ bfloat16 / float32), where the vendor flow puts them in block RAM, which `layout.float_costs` counts as RAM (`need`).
`tests/test_float_cost_fit.py` recomputes the fit from the data and requires the constants to be equal, the inequality to hold
and the stored terms to be what the code derives from the models.

| format | norm | softmax |
|---|---|---|
| float16 | 914 | 2,124 |
| bfloat16 | 1,229 | 1,309 |
| float32 | 4,648 | 2,978 |

Measured (Yosys LUTs of the bare design) against the estimate, float16 (`python scripts/fit_float_cost.py` prints all formats):

| model | loops | Yosys | estimate | ROM LUTs | estimate / Yosys | (estimate + ROM) / Yosys |
|---|---|---|---|---|---|---|
| block | 17 | 8,434 | 9,495 | 6,056 | 1.13 | 1.84 |
| block_d16 | 17 | 10,297 | 9,495 | 17,169 | 0.92 | 2.59 |
| block_p2 | 17 | 10,436 | 9,495 | 18,693 | 0.91 | 2.70 |
| block_small | 17 | 9,722 | 9,495 | 1,865 | 0.98 | 1.17 |
| block_tiny | 17 | 7,334 | 9,495 | 508 | 1.29 | 1.36 |
| digits_cnn | 3 | 2,615 | 1,170 | 2,461 | 0.45 | 1.39 |
| folded_cnn | 5 | 2,233 | 2,034 | 373 | 0.91 | 1.08 |
| hw_float16 | 2 | 1,240 | 864 | 532 | 0.70 | 1.13 |
| hw_float16_norm | 4 | 4,402 | 3,902 | 659 | 0.89 | 1.04 |
| iris | 2 | 1,261 | 864 | 532 | 0.69 | 1.11 |
| norm_conv | 3 | 2,970 | 1,994 | 976 | 0.67 | 1.00 |
| norm_mask | 3 | 3,073 | 2,988 | 738 | 0.97 | 1.21 |
| norm_mlp | 4 | 4,712 | 3,902 | 929 | 0.83 | 1.03 |
| norm_period | 3 | 2,991 | 2,988 | 587 | 1.00 | 1.20 |
| norm_rows | 4 | 4,330 | 3,902 | 429 | 0.90 | 1.00 |
| norm_tiny | 4 | 4,221 | 3,902 | 341 | 0.92 | 1.01 |
| small_cnn | 3 | 1,543 | 1,170 | 373 | 0.76 | 1.00 |

The transformer blocks (17 loops) are 7.3k to 10.4k LUTs in float16 in Yosys, the estimate says 9.5k (17.5k before). Findings
of the measurement, not fixed here: (1) a float16 `Dense(4 -> 32)`, ReLU, `Dense(32 -> 3)` as loops (any float list of 32 or more
elements as a bias) does not compile on any board: "the index range [0, 1.3e153] may be out of range ... `acc = biases[ch]`" (the
range analysis of the loop counter diverges; `block_wide` and `block_example` of the data file are such models, error rows, no fit
data); (2) the board flow's automatic lanes copy the whole design: the same block was 18.5k LUTs with 2 lanes and 75k with 4 (Yosys
numbers above are one lane); (3) mixed layouts (some stages unrolled) were not built or simulated, only decided by the estimate.
ISE was not run for any of these designs.

Layouts that change with the refit (all-loops estimate of the float16 transformer blocks 18.4k -> 9.5k, folded CNN 6.9k -> 2.0k,
float16 Dense-LayerNorm-Softmax models 4.9k -> 3.9k): the Mojo's XC6SLX9 (5,720 LUTs) now holds the bfloat16 folded CNN with 4 of 5
stages as loops (was: did not fit), the XC6SLX25 holds the float16 transformer blocks as loops (was: does not fit), and on devices
where the model fits unrolled in part (ECP5, Artix-7) a few stages stay unrolled where the old overestimate made them loops (e.g.
`block_tiny` float16 on the XC7A35T 14 -> 12 loops). Verification of the changed layouts (65 distinct layouts of 16 models in three formats, 3 vectors each, `benchmarks/harness`
Verilator RTL, lint included): Python = RTL for 61 of the 65 (lint clean, no failure); not finished (the compile of these mostly unrolled designs ran for hours and was stopped): `block_p2` bfloat16 on the LFE5U-45F, `block_tiny` float32 on the LFE5U-45F and LFE5U-85F, `block_small` float32 on the LFE5U-45F. The models blocked by
the known 32-output float16 Dense compile error (`block_wide`, `block_example`) have no row. ISE 14.7 on the bfloat16 folded CNN
laid out for the XC6SLX9 (4 of 5 stages as loops, the layout that did not fit before): XST netlist simulation equals Python
(47 of 47 vectors), XST 4,887 LUTs / 2,703 FFs / 1 DSP48A1 (the estimate says 3,874; the device has 5,720), place and route in the
register harness at 50 MHz: timing met, worst slack +6.93 ns (Fmax 76.5 MHz). The whole Mojo board flow and the board were not run.

**Results** (`tests/test_ml_float.py`; held-out sets: Iris 30 rows, digits 360 rows; the float32 column is the framework's
own model):

| model | float32 | int8 | float16 | bfloat16 | float16 / bfloat16 agreement with float32 |
|---|---|---|---|---|---|
| Iris 4-8-3 MLP (scikit-learn), test | 0.967 | 0.967 | 0.967 | 0.967 | 1.000 / 1.000 |
| digits CNN 8x8 (PyTorch), test | 0.933 | 0.933 | 0.933 | 0.933 | 1.000 / 1.000 |

(int8 agreement with float32: Iris 1.000, digits 0.989. Training sets: Iris 0.983 for all; digits 0.963 / 0.963 / 0.963 /
0.962.) Python = IR = Verilator RTL simulation is bit-exact for the Iris MLP in float16 and bfloat16 and for a small CNN
layer stack (Conv 3x3 with padding, ReLU, MaxPool, Dense) in float16; the ISE netlist simulation was not run for float models. `ml_float16` and `ml_float16_norm` pass on the Mojo V3 ([HW_RESULTS.md](HW_RESULTS.md)).

**Cost against int8** (Yosys `synth_xilinx` Spartan-6, the whole design built for the Mojo V3 flow at 50 MHz, `benchmarks/harness`,
`write(device=layout.board_device(board))` for a Spartan-6 XC6SLX9 board, 5,720 LUTs):

| model | layout | LUT | FF | DSP | RAM8 | cycles per result |
|---|---|---|---|---|---|---|
| Iris 4-8-3 MLP, int8 | unrolled | 1,523 | 299 | 6 | 0 | 5 |
| Iris, float16 | unrolled (M14.7) | 48,204 | 21,042 | 15 | 0 | 67 |
| Iris, bfloat16 | unrolled (M14.7) | 37,828 | 16,995 | 1 | 0 | 70 |
| Iris, float16 | 2 loops | 2,231 | 1,180 | 2 | 0 | 304 |
| Iris, bfloat16 | 2 loops | 1,902 | 1,038 | 2 | 0 | 304 |
| Iris, float32 | 2 loops | 4,898 | 2,528 | 2 | 0 | 375 |
| digits CNN 8x8, int8 | folded | 2,917 | 2,645 | 14 | | |
| digits CNN, float16 | conv, pool, Dense loops | 3,794 | 3,657 | 2 | 1 | 6,485 |
| digits CNN, float16 | conv, Dense loops, pooling unrolled | 10,418 | 5,406 | 2 | 0 | 6,239 |

The Iris float16 model is 22 times smaller as loops than unrolled and fits the XC6SLX9 (39%); the digits CNN, which needed at
least 0.67 M LUTs unrolled (1,242 multiplies and 1,242 adds), fits it too (66%, 6,485 cycles = 130 us per image at 50 MHz). The
price is time: one multiply-add per iteration instead of every product in parallel. The ROMs are small enough that Yosys keeps
the Iris ones in LUTs (no RAM cell); the digits ROMs and activations use one RAMB8. Pooling is a loop only when the layout
needs it (the placement stops as soon as the model fits): with `lfe5u-25f` as the target the digits CNN keeps its pooling
unrolled, and the 10,418-LUT figure above is what that costs on the Spartan-6 flow, which is why the pooling comparisons are
priced at 90 LUTs each in the estimate. Float arithmetic is still far larger than int8 for the same model. The ISE
netlist simulation was not run for float models; `ml_float16` and `ml_float16_norm` pass on the Mojo V3.


**Transformer blocks (M14.18).** A float model also does what a small transformer block needs, in the same fixed rounding order
for `FloatModel.forward` (the golden model) and the hardware:

* Dense per row of a sequence (`(rows, in)` -> `(rows, out)`: the Dense rule for every row), MatMul of two activations
  (`(.., M, K) @ (.., K, N)`; `acc = 0`, then `acc = acc + a * b` over the inner index in order, each product and sum rounded, then
  `acc * alpha` rounded when the scale `alpha` (rounded to the format first, e.g. `1/sqrt(d)`) is not 1), Transpose / Slice / Concat /
  Reshape (pure reindexing, the same `_take` wiring as int8), Add for residuals and position embeddings.
* GELU, tanh form only: `y = x / (1 + exp(C2 * (x + K1 * (x * x * x))))` with `K1 = 0.044715`, `C2 = -2 sqrt(2/pi)` rounded to the
  format, every operation rounded, `exp` the float exponential of softfloat. This is exactly `0.5 x (1 + tanh(u))`
  rewritten without `tanh`. The erf form (PyTorch's default `nn.GELU()`) has no definition from the softfloat operations and is
  refused by name; export with `approximate="tanh"`. Token embeddings (Gather) are refused: feed the tokens one-hot and use a
  Linear layer (the example does).
* Every one of these stages has a loop form priced by `layout.choose_layout` like the Dense layers: `folded._frows` (Dense per row),
  `_fmatmul`, `_fadd_loop`, `_fgelu_loop`; LayerNorm / RMSNorm and Softmax use the loops of M14.15 (`_fnorm`, `_fsoftmax`, which
  already take a row count and a mask period). One element per iteration; the scheduler shares one unit of each kind. The unrolled
  form is the same arithmetic written out; `ReLU` after a per-row Dense fuses into its loop as before. A model that fits unrolled
  stays unrolled; the Add layers are counted in the cost numbers of a module header now.

*Example and resources* (`python examples/ml/train_tiny_transformer.py --weight-format float16 --board <board>`; the int8 flow and
its committed module are unchanged): the example's task (8 tokens, `d = 16`, 2 heads, MLP 32, 3 classes), tokens one-hot (64 float16
ports), tanh GELU. Float16 with every stage a loop (15 loops: 5 per-row Dense, 2 MatMul, 2 LayerNorm, 1 Softmax, 1 GELU, 3 Add, the
output Dense), Yosys `synth_xilinx` Spartan-6 on the design without the board wrapper: **7,656 LUT, 6,557 FF, 13 DSP48A1, 19 block RAMs,
306,112 cycles per inference (6.1 ms at 50 MHz)**; before M16.8 the same network was 27,099 LUT, 21,772 FF and 454,209 cycles (28,017 LUT and 23,034 FF
with the board wrapper, against 8,807 and 7,937 now). Python = IR = Verilator RTL bit for bit on the whole block
after M16.8 (515 vectors), lint clean. It does **not** fit the Mojo V3's XC6SLX9 (5,720 LUTs, 16 DSP): the board flow's fit check (`siliconize.fit`) estimates 8,612 LUTs (25,666 before). Where the LUTs went (Yosys, each LUT charged
to the registers its logic feeds): 8.3k in three tensors that a loop rewrote as a whole in every iteration (a store guarded by
`if ph == 2:` was taken for the index test of element 2, so the block RAM pass found no store chain and wrote all 128 elements of
the LayerNorm and Softmax output per iteration: 128 FSM states and a 128-way data multiplexer each), 4.1k flip-flops and their
read multiplexers of the two Softmax lists (read after a store of the same iteration: the block RAM pass forwards such a read since M16.18), and the rest as it is now: the shared units
(add 0.8k, multiply 0.8k, square root 0.5k, exponential 0.5k, with the operand multiplexers of their loops), six lowered
float divisions (about 300 LUTs each of unpacking, normalising and rounding), the loops' phase registers and the FSM (0.3k). The
weights are one RAM block each. `fit_estimate` said 17,458 LUTs before M16.19 and says about 9.5k now (the refit below). It fits an
ECP5-45F (`--board ulx3s_45f`, 43,848 LUTs). `write(device=...)` for the XC6SLX9 raises `ModelDoesNotFit` with these numbers; the format is not
narrowed. The int8 version of the same network takes 4,900 LUTs on that device. Accuracy and equality tests:
`tests/test_ml_float_transformer.py` (Python module = NumPy reference unrolled and as loops in float16 / bfloat16 / float32,
RTL float16 / bfloat16, the example's accuracy, the board-level UART simulation). ISE netlist simulation and the real board were not run.

## Recurrent layers, transposed convolution and upsampling

`LSTM` and `GRU` (one layer or a stack, unidirectional, batch 1, zero initial state, a fixed number of steps taken from the model's
input shape) and the resampling layers of decoders. Input of a recurrent layer is the flat (time, feature) vector; the output is
the last hidden state or, for a sequence, every hidden state (flat, time-major). `tests/test_ml_recurrent.py`.

**Hardware.** One hardware loop over the time steps **and the hidden units** (`folded._lstm`, `_gru`; `steps * hid` iterations):
`h` and `c` are loop-carried registers, written at the unit's index (a shift register is a copy chain too long for the range
analysis of a long loop), and one unit's elementwise work is done per iteration: its table lookups (sigmoid x3 and tanh x2 for an
LSTM), the products and the cell update (`_lstm_unit`, `_gru_unit`). The tables and multipliers exist once, whatever the
hidden size; the elementwise part no longer scales with the layer (it was replicated per unit: hidden 4 took 87% of the
Mojo's LUTs, hidden 8 186%). The gate pre-activations are one Dense over `[x_t, h]`: the weights absorb both input scales
(`W * s_x`, `U / 128`), so one accumulator scale per row; the row is requantized to an int8 table index. Sigmoid and
tanh are the exact 256-entry tables of the lookup-table layers, but with outputs on a fixed grid of 1/128 (sigmoid 0..128, tanh
-127..127), so `h` is int8 with step 1/128 and the gate products are integers.

The gate matrices have the two layouts of a Dense layer (`layout.choose_layout`, the same rule: logic while the model fits the
device, else block RAM). In logic (`_lstm`) the gate rows are constant multipliers evaluated every iteration (h only changes
at the end of a step). In RAM (`_lstm_rom`, `_gru_rom`) the four gate rows are four flat ROMs and one iteration is one input of
`[x_t, h]` of one unit (`steps * hid * (feats + hid)` iterations): four multiply-accumulates per cycle, the accumulators restart at
the unit's biases, and the last input requantizes them and runs the unit. No weight costs LUTs then; the cost is time.

* LSTM (gate rows i, f, g, o): `c = ((f * c + 64) >> 7) + ((i * g + 8) >> 4)` with 10 fractional bits, clamped to twice the range
  seen in calibration (at least +-1); `h = (o * tanh(c) + 64) >> 7`, `c` is requantized to the int8 index of the tanh table.
* GRU (gate rows r, z, n-input, n-hidden; the reset applies after the hidden matmul, as in PyTorch and Keras 3):
  `n = tanh(xn + ((r * hn + 64) >> 7))`, `h = ((128 - z) * n + z * h + 64) >> 7`. A GRU with the reset before the matmul
  (ONNX `linear_before_reset=0`, Keras `reset_after=False`) is refused.
* The table input step is the calibrated range of the pre-activation, limited to 6 (sigmoid) and 3 (tanh), where a 7-bit output
  has saturated. Everything is calibrated on float runs of the whole sequence; there are no flags.

**Upsample and transposed convolution** are re-indexing: `out[o] = (sum_k w_k * x[index_k] + half) >> 16` with constant indexes
and 16-bit weights (nearest: one tap, weight 1; bilinear: up to four, products of the two axis weights; they sum to exactly
65536), a few adders per output and no multipliers beyond constants. A transposed convolution is the same taps with weight 0 for
the inserted and padding zeros, followed by an ordinary stride-1 Conv2D with the flipped, transposed kernel (the folded conv
loop). The scale does not change.

**Bidirectional layers.** `Bidirectional` (PyTorch `bidirectional=True`, Keras `Bidirectional`, ONNX `direction="bidirectional"`) is
made of the layers above: the forward LSTM / GRU, a second one on the time-reversed input (a wiring-only `Flip` of the time axis),
and a `Concat` of the two outputs per step (a sequence output is `(steps, 2 * hidden)`, the backward half flipped back into
time order) or of the two final states (`2 * hidden` values). Each direction is its own hardware loop, quantized and placed
(logic or block-RAM gates) like a unidirectional layer. `out[:, -1]` of a bidirectional sequence is the last step of the
sequence, not the final states (the backward half has seen one step there). Keras `merge_mode` other than `concat`,
`return_state`, and the ONNX `reverse` direction are refused. `tests/test_ml_bidirectional.py`.

Not supported: initial state inputs, the cell state output, peepholes, other gate activations, dilation and
groups in transposed convolutions, bicubic resizing, fractional nearest scales other than the PyTorch floor rule, TFLite and JAX
(no recurrent / resampling recognition yet).

Measured (`tests/test_ml_recurrent.py`; a 5-step, 3-feature, 4-unit layer and a Dense head, 200 random sequences; every
model built in PyTorch, ONNX run by onnxruntime and Keras; the imported float graph reproduces each framework to 2e-4):

| Model | class agreement int8 vs float | int8 logit rmse (of the logit std) |
|---|---|---|
| LSTM, last state / every state | 0.995 / 0.995 | 0.021 / 0.026 |
| GRU, last state / every state | 0.990 / 1.000 | 0.025 / 0.022 |
| ConvTranspose2d (stride 2, padding 1, output padding 1) -> ReLU -> Dense | 0.995 | 0.018 (Keras `same`: 0.013) |
| ConvTranspose1d (stride 2) | 0.990 | 0.016 |
| Conv -> nearest x2 -> Dense | 0.995 | 0.016 |
| Conv -> bilinear x2 (half-pixel / align_corners) -> Dense | 0.990 / 0.995 | 0.024 / 0.024 |

The three front ends give the same integer model. Python = NumPy integer reference = IR = Verilator RTL (lint clean) is
bit-exact for the last-state models on all three front ends, the sequence output on PyTorch, and the resampling models on
PyTorch and ONNX. The LSTM example `seq_lstm` also passes the ISE build and the Mojo V3 board regression (1512/1512 results; docs/HW_RESULTS.md); the GRU and the resampling layers were not run on a board.

`examples/ml/train_seq_lstm.py` (noisy sine, 16 steps, LSTM 1 -> 8 -> 3 classes, PyTorch) writes
`examples/ml/seq_lstm_fpga.py`: test accuracy 0.834 float, 0.836 int8, agreement 0.992 (train 0.873 / 0.873; hidden 4 gave
0.804 / 0.806, hidden 12 / 16 / 24 0.810 / 0.812 / 0.826 on the test split: the noise limits what more units learn).
The committed module was generated with `--board mojo_v3`, so that the layout is chosen for the XC6SLX9; `python examples/ml/train_seq_lstm.py --board <your-board>` chooses it for yours. With that layout (`--quick`): gate weights in block RAM (`_lstm_rom`), **latency 10,372 cycles (207 us at 50 MHz)**, fit estimate
**3,197 of 5,720 LUTs (56%)**, RTL 1512/1512 and the board-level UART simulation 256/256 pass. Before (elementwise part per
unit, gates in logic): hidden 4 took 4,978 LUTs (87%), 114 cycles; hidden 8 10,626 (186%), no fit.

Size against hidden units H (this example, Yosys; latency is `steps * H * (1 + H)` iterations of about 8 cycles in the RAM
layout, `steps * H` iterations of about 8 cycles with the gates in logic):

| H | gates in logic, XC6SLX9 (fit estimate) | gate ROMs, XC6SLX9 (fit estimate, latency) | iCE40 UP5K, gates in logic / ROMs (Yosys, design only, scheduled) |
|---|---|---|---|
| 2 | | | 3,216 / |
| 4 | 3,932 (69%), 514 cycles | 2,550 (45%), 2,562 cycles | 6,231 (118%) / **4,452 (84%)** |
| 8 | 9,288 (162%) | 3,165 (55%), 10,372 cycles | / 6,054 (115%) |
| 12 | | 3,930 (69%), 22,468 cycles | |
| 16 | | 4,905 (86%), 39,172 cycles | |

So the largest hidden size that fits the XC6SLX9 is about 19 (extrapolating +240 LUTs per unit from H = 16; H = 16 measured,
86%), and the ROM layout's LUT cost grows by about 176 (Spartan-6) to 400 (iCE40) LUTs per input and hidden unit, the list
multiplexers and gate ROMs (the multipliers, tables and cell update do not grow). On the iCE40 UP5K, which has no DSP
blocks in Yosys' default flow (multipliers are LUTs), hidden 4 fits (4,452 of 5,280 LUTs before the board's UART wrapper;
the `fit` check is not calibrated for iCE40) and hidden 8 does not. The H = 8 design was run on a board (docs/HW_RESULTS.md); the other sizes were not.

## Later

* Fewer iterations per conv layer (skip the positions that are dropped) and RAM-friendly rotation.
