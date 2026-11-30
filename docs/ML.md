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

qm = ml.from_torch(model, calib_x, normalize=(mean, std))   # nn.Module of Linear + ReLU
qm = ml.from_keras(model, calib_x, normalize=(mean, std))   # keras.Sequential of Dense
qm = ml.from_jax(mlp, params, calib_x, normalize=(mean, std))   # pure fn(params, x)
qm = ml.from_sklearn(est, calib_x)                          # MLP, linear models, scaler Pipeline
qm = ml.from_onnx("model.onnx", calib_x)                    # Gemm/MatMul, Conv, pooling, ReLU, ArgMax; QDQ graphs too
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

The supported models are straight chains of layers on a flat feature vector or an image (channels, height, width):

| Layer | PyTorch (`torch.export`) | Keras (`Sequential`) | JAX (`make_jaxpr`) | ONNX | TFLite |
|---|---|---|---|---|---|
| Dense (+ bias) | `nn.Linear`, `x @ W.T + b`, `addmm`/`mm` | `Dense` | `x @ W + b`, `W @ x + b` | `Gemm`, `MatMul` + `Add` | `FULLY_CONNECTED` (+ fused `RELU`) |
| Conv1D / Conv2D | `nn.Conv1d/2d` (stride, padding; no dilation, groups) | `Conv1D/2D` (`valid`, or `same` with stride 1 and an odd kernel) | `lax.conv_general_dilated` in any layout (NCHW/OIHW, flax's NHWC/HWIO, 1-D NCW/NWC; stride, symmetric padding; no dilation, groups) | `Conv` (symmetric pads, `SAME_*` as above) | `CONV_2D` (`VALID`, or `SAME` as for Keras; no `DEPTHWISE_CONV_2D`) |
| MaxPool / AvgPool | `nn.MaxPool1d/2d`, `nn.AvgPool1d/2d` (no padding, no `ceil_mode`) | `MaxPooling/AveragePooling 1D/2D` (`valid`) | `lax.reduce_window` with `lax.max` (init `-inf`), or `lax.add` then `/ window size` (flax `max_pool`/`avg_pool`; no padding) | `MaxPool`, `AveragePool` | `MAX_POOL_2D`, `AVERAGE_POOL_2D` (`VALID`) |
| ReLU | `nn.ReLU`, `torch.relu`, `F.relu` | `activation="relu"`, `ReLU()` | `jax.nn.relu`, `jnp.maximum(x, 0)` | `Relu` | `RELU`, fused `RELU` |
| Flatten, Dropout, Identity | yes; a leading `view`/`Unflatten` gives the input its image shape | yes | no-ops; `x.reshape(N, C, H, W)` of the input row gives its image shape, `y.reshape(N, -1)` flattens | `Flatten`, `Reshape`, `Dropout`, `Identity` | `RESHAPE` to (batch, features), or of the input to an image |
| Argmax (last layer only) | `torch.argmax(x, -1)` | (use the class output) | `jnp.argmax(x, axis=-1)` | `ArgMax` | `ARG_MAX` |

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
`Sub`/`Div` by constants (input standardization) is folded into the first layer. `Softmax`, `QLinearConv`, residual `Add` etc.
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
agrees with the TFLite interpreter on the class, not bit for bit. `SOFTMAX` (also as the last op), `TANH`,
`DEPTHWISE_CONV_2D`, `ADD`, `RELU6`, `SAME` pooling etc. raise `UnsupportedLayer` naming the operator. Tests:
`tests/test_ml_tf.py`. Example: `examples/ml/train_tflite.py` (Keras Iris -> int8 `examples/ml/iris.tflite` -> `iris_tflite_fpga.py`, test accuracy 0.933 float and int8, agreement 1.000; the importer check differs by ~0.1 from the interpreter's logits because the interpreter runs int8 kernels).

`jax.jit`-wrapped helpers and `jax.nn` functions are traced through (`pjit`, `custom_jvp_call`, ...). **JAX conv nets** take
the flat row and reshape it themselves (`x.reshape(-1, 8, 8, 1)`), or are traced on an image-shaped `example_x` (batch
first). The convolution's dimension numbers name each axis of the feature map, so any layout works between layers. A
channels-last map that is flattened gets the next Dense layer's columns reordered to the graph's (C, H, W) order, as for
Keras. The input row itself is the hardware input and must be channels-first: one channel, or NCHW/NCW.

**Anything else raises `siliconize.ml.UnsupportedLayer`** naming the layer or primitive: other activations (sigmoid, tanh, ...),
BatchNorm, branches and skip connections (a layer may only consume the *latest* activation), several inputs or outputs.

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
`normalize=` raise `UnsupportedLayer`; so does any other estimator (trees are not supported yet).

**Binary classifiers** have one score `z` (the decision function; for `MLPClassifier` the single logistic output, class 1
iff its logit is > 0). It becomes two logits `[-z/2, +z/2]`, so the first-maximum Argmax returns class 1 iff `z > 0`
and class 0 on a tie, exactly like `predict`. The logit scale is half the score scale.

**Labels.** The hardware returns the class *index* into `estimator.classes_`. The labels are written to the generated module
as `CLASS_NAMES` (`CLASS_NAMES[index]` is the label); `qm.predict_int(x)` also returns indices.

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

## Later

* Depthwise/grouped/dilated convolutions, BatchNorm folding, residual connections.
* Fewer iterations per conv layer (skip the positions that are dropped) and RAM-friendly rotation.
