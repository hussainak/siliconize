# Examples

Run every command from the repository root after `pip install -e '.[tools]'`
([docs/GETTING_STARTED.md](../docs/GETTING_STARTED.md)). Each design is also an ordinary Python file:
`python examples/<name>.py` runs it as Python where it has a `__main__` block. Outputs go to `build/`
(change it with `-o DIR`). Add `--board <your-board>` (see `python -m siliconize --list-boards`) to any command
to generate and check the board design as well. The commands below were all run and pass in simulation.

## Single-call designs

| File | What it shows | Command |
|---|---|---|
| [add.py](add.py) | two 8-bit numbers added into a 9-bit result; exhaustive check of all 65536 inputs | `python -m siliconize examples/add.py --sim` |
| [neuron.py](neuron.py) | a quantized neural-network layer (4 int8 inputs, 2 ReLU neurons): constant weights, unrolled loops, inlined helpers | `python -m siliconize examples/neuron.py --sim` |
| [neuron_array.py](neuron_array.py) | the same layer with an array argument and an array result | `python -m siliconize examples/neuron_array.py --sim` |
| [fixed_neuron.py](fixed_neuron.py) | the layer in fixed point (`SFixed`), with exact products and a single rounding step | `python -m siliconize examples/fixed_neuron.py --sim` |
| [gcd.py](gcd.py) | greatest common divisor by repeated subtraction: a `while` loop becomes a multi-cycle FSM | `python -m siliconize examples/gcd.py --sim` |
| [numpy_dot.py](numpy_dot.py) | int8 dot product and matrix-vector product with NumPy's exact dtype and wrap-around rules (needs the `numpy` extra) | `python -m siliconize examples/numpy_dot.py --top matvec --sim` (also `--top dot`) |
| [numpy_saturate.py](numpy_saturate.py) | requantize int16 to int8 with `np.clip` saturation (needs the `numpy` extra) | `python -m siliconize examples/numpy_saturate.py --sim` |

## A whole program, and floating point

| File | What it shows | Command |
|---|---|---|
| [calculator.py](calculator.py) | a whole program: two `@siliconize.hardware` functions (`add`, `gcd`) called from ordinary Python that reads and prints | `python -m siliconize run --board <your-board> --port sim examples/calculator.py` |
| [float_axpy.py](float_axpy.py) | `a * x + y` in Float32, IEEE-754 exact | `python -m siliconize examples/float_axpy.py --sim` |
| [float_newton.py](float_newton.py) | Newton's square root in Float32: a `while` loop with shared float units | `python -m siliconize examples/float_newton.py --sim` |
| [float_moving_average.py](float_moving_average.py) | an exponential moving average of a Float32 stream, several cycles per element | `python -m siliconize examples/float_moving_average.py --sim` |

## Streams (valid/ready, state across inputs)

| File | What it shows | Command |
|---|---|---|
| [fir.py](fir.py) | a fixed-point FIR filter, one sample in and one out per handshake | `python -m siliconize examples/fir.py --sim` |
| [rle.py](rle.py) | run-length encoding: a data-dependent number of outputs | `python -m siliconize examples/rle.py --sim` |
| [sobel.py](sobel.py) | Sobel edge magnitude over an image streamed row by row, with line buffers | `python -m siliconize examples/sobel.py --sim` |
| [uart.py](uart.py) | UART 8N1 framing as stream functions (`uart_tx`, `uart_rx`) | `python -m siliconize examples/uart.py --top uart_tx --sim` (also `--top uart_rx`) |
| [i2c.py](i2c.py) | I2C bit sequencing as stream functions (`i2c_write`, `i2c_decode`) | `python -m siliconize examples/i2c.py --top i2c_write --sim` (also `--top i2c_decode`) |

## Cycle-level designs on pins

Generators where every `yield` is one clock cycle and the parameters are the FPGA's pins. With `--board`, the pins
are mapped by name and the constraints are written; the board's serial link rate is set in the file (`BAUD`).

| File | What it shows | Command |
|---|---|---|
| [blinky.py](blinky.py) | blink the board's first LED at 1 Hz; the counter width follows the board's clock | `python -m siliconize examples/blinky.py --board <your-board> --build` |
| [uart_pins.py](uart_pins.py) | UART 8N1 on the pins: baud timing and framing (`uart_tx`, `uart_rx`, `uart_echo`) | `python -m siliconize examples/uart_pins.py --top uart_echo --sim` |
| [i2c_pins.py](i2c_pins.py) | I2C master with open-drain pins and a simple target to test it (`i2c_master`, `i2c_regs`, `i2c_target`) | `python -m siliconize examples/i2c_pins.py --top i2c_master --sim` |
| [i2c_probe.py](i2c_probe.py) | an I2C bus scanner: UART in, I2C on the header, UART out | `python -m siliconize examples/i2c_probe.py --sim` |
| [concurrent.py](concurrent.py) | several concurrent processes joined by channels (`concurrent_echo`, `concurrent_probe`) | `python -m siliconize examples/concurrent.py --top concurrent_echo --sim` |

## Tests that run on every target

| File | What it shows | Command |
|---|---|---|
| [test_add.py](test_add.py) | ordinary pytest tests of `add.py`, unchanged on Python, IR, RTL simulation and a board | `pytest examples/test_add.py --siliconize-target sim` |
| [test_neuron.py](test_neuron.py) | the same for `neuron.py` | `pytest examples/test_neuron.py --siliconize-target sim` |

The `--siliconize-target` values are `python`, `ir`, `sim` and `fpga` (`fpga` also needs `--siliconize-port <port>`).

## Trained models ([ml/](ml/))

The `*_fpga.py` modules are generated by `siliconize.ml` from trained models and committed, so they compile
without any ML framework installed. The `train_*.py` scripts retrain a model and regenerate them (they need the `ml`
extra: `pip install -e '.[ml]'`). Guide: [docs/ML.md](../docs/ML.md), [docs/MODEL_IMPORT.md](../docs/MODEL_IMPORT.md).

| Generated module | Model | Retrain with | Compile with |
|---|---|---|---|
| [iris_torch_fpga.py](ml/iris_torch_fpga.py) | Iris classifier 4 -> 8 ReLU -> 3, PyTorch | `python examples/ml/train_torch.py` | `python -m siliconize examples/ml/iris_torch_fpga.py --sim` |
| [iris_keras_fpga.py](ml/iris_keras_fpga.py) | the same network in Keras | `python examples/ml/train_keras.py` | `python -m siliconize examples/ml/iris_keras_fpga.py --sim` |
| [iris_jax_fpga.py](ml/iris_jax_fpga.py) | the same network in JAX | `python examples/ml/train_jax.py` | `python -m siliconize examples/ml/iris_jax_fpga.py --sim` |
| [iris_onnx_fpga.py](ml/iris_onnx_fpga.py) | imported from the ONNX file [iris.onnx](ml/iris.onnx) | `python examples/ml/train_onnx.py` | `python -m siliconize examples/ml/iris_onnx_fpga.py --sim` |
| [iris_tflite_fpga.py](ml/iris_tflite_fpga.py) | imported from the int8 TFLite file [iris.tflite](ml/iris.tflite) | `python examples/ml/train_tflite.py` | `python -m siliconize examples/ml/iris_tflite_fpga.py --sim` |
| [iris_sklearn_fpga.py](ml/iris_sklearn_fpga.py) | scikit-learn `MLPClassifier` with its `StandardScaler` | `python examples/ml/train_sklearn.py` | `python -m siliconize examples/ml/iris_sklearn_fpga.py --sim` |
| [iris_forest_fpga.py](ml/iris_forest_fpga.py) | a random forest (5 trees): integer comparators, no multipliers | `python examples/ml/train_trees.py` | `python -m siliconize examples/ml/iris_forest_fpga.py --sim` |
| [ocr8_cnn_fpga.py](ml/ocr8_cnn_fpga.py) | digits CNN (8x8 image, Conv 3 channels, MaxPool, Dense), PyTorch | `python examples/ml/train_ocr8_torch.py` | `python -m siliconize examples/ml/ocr8_cnn_fpga.py --sim` |
| [ocr8_cnn4_fpga.py](ml/ocr8_cnn4_fpga.py) | the digits CNN with 4 channels | `python examples/ml/train_ocr8_torch.py 4` | `python -m siliconize examples/ml/ocr8_cnn4_fpga.py --sim` |
| [ocr8_jax_fpga.py](ml/ocr8_jax_fpga.py) | the digits CNN in JAX | `python examples/ml/train_ocr8_jax.py` | `python -m siliconize examples/ml/ocr8_jax_fpga.py --sim` |
| [seq_lstm_fpga.py](ml/seq_lstm_fpga.py) | an LSTM (16 samples, 8 hidden units) that tells the frequency of a noisy sine wave, PyTorch | `python examples/ml/train_seq_lstm.py` | `python -m siliconize examples/ml/seq_lstm_fpga.py --sim` |
| [tiny_transformer_fpga.py](ml/tiny_transformer_fpga.py) | a tiny transformer encoder block (8 tokens, attention, LayerNorm, GELU), exported to [tiny_transformer.onnx](ml/tiny_transformer.onnx) | `python examples/ml/train_tiny_transformer.py` | `python -m siliconize examples/ml/tiny_transformer_fpga.py --sim` |

## Larger designs

[../benchmarks](../benchmarks) holds bigger designs written in plain Python, each with its own README: an RV32I
CPU, AES-128, SHA-256, FFT, matrix multiplication, systolic arrays, bitonic sorting and multiplier architectures.
