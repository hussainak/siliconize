#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Hardware regression: every reference design, built for a board and checked on the real board.

One board-agnostic path; what differs per board (build flow, loader) comes from the board catalog
(siliconize/boards) and the flow modules (siliconize/vendors/flows.py), not from this script. For each design:
  1. compiles it with `--board BOARD` and runs the RTL and board-level simulations;
  2. builds the bitstream with the board's tested build flow (the one `--board BOARD --build` runs: ISE,
     Yosys + nextpnr, ...), cached by a hash of the generated sources so unchanged designs are not rebuilt;
  3. takes the timing verdict, Fmax and resources from that flow's own report;
  4. loads the bitstream into the board's volatile memory (FPGA RAM/SRAM, never flash) with the board's
     loader (`siliconize.boards.load_bitstream`) and checks the board against the Python golden vectors
     with `siliconize.host`;
  5. writes build/hw_regress/HW_RESULTS.md and results.json and prints a summary.

    python scripts/hw_regress.py --board B --port /dev/ttyUSB0             # all designs
    python scripts/hw_regress.py --board B --port /dev/ttyUSB0 gcd neuron  # a subset (names from DESIGNS)
    python scripts/hw_regress.py --board B                                 # build + timing only (no board)
    python scripts/hw_regress.py --board B --port P --jobs 6               # build 6 designs at a time

Tools: the board's flow tools (see docs/BOARDS.md; the open flows come with `pip install yowasp-yosys
yowasp-nextpnr-ice40 yowasp-icepack` and the like, ISE from a native install or the Docker image named by
ISE_IMAGE) and, for a board run, the board's loader (the Mojo's own, or openFPGALoader).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
BUILD = ROOT / "build" / "hw_regress"
CACHE = ROOT / "build" / "hw_regress_cache"
BOARD = PORT = FLOW = None        # set from --board / --port in main()

sys.path.insert(0, str(ROOT))
from siliconize import boards  # noqa: E402
from siliconize.vendors import flows  # noqa: E402

def riscv_source() -> Path:
    """rv32i.py with the sort program baked in as the ROM (the program is a constant of the hardware)."""
    sys.path.insert(0, str(ROOT / "benchmarks" / "riscv"))
    import build_board
    import programs
    import rv32i

    out = BUILD / "riscv_src" / "rv32i.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_board.rom_source(programs.image(programs.SORT_SIGNED.source, rv32i.PROG_WORDS)))
    return out


def float_ml_model(name: str, weight_format: str = "float16"):
    """The model of the regression design `float16` (Dense, ReLU, Dense) or `float16_norm` (with a LayerNorm and a Softmax
    output, both as loops, M14.15); also the data of the float cost fit (scripts/fit_float_cost.py), in any format."""
    import numpy as np

    import siliconize.ml as ml

    rng = np.random.RandomState(7)
    dense = lambda n_out, n_in: ml.Dense(rng.randn(n_out, n_in) * 0.5, rng.randn(n_out) * 0.3)  # noqa: E731
    layers = [dense(8, 4), ml.ReLU(), dense(3, 8)]
    if name == "float16_norm":
        layers = [dense(8, 4), ml.LayerNorm(0.5 + rng.rand(8), 0.2 * rng.randn(8), 1e-5), ml.ReLU(), dense(3, 8), ml.Softmax()]
    return ml.from_graph(ml.ModelGraph(layers, 4), rng.randn(300, 4), weight_format=weight_format)


def ml_source(name: str) -> Path:
    """A small model of the 0.2.0 operators, written as a generated module (deterministic weights): `nonlinear` is
    Dense, GELU table, Dense, LayerNorm, ReLU, Dense, Softmax; `int4` is 4-bit weights with a sigmoid table; `float16` /
    `float16_norm`: float16 inference (the latter with a LayerNorm and a Softmax output)."""
    import numpy as np

    import siliconize.ml as ml
    from siliconize.ml import layout

    device = layout.board_device(BOARD)       # every model is laid out for the board being built (the layout choice)
    rng = np.random.RandomState(7)
    dense = lambda n_out, n_in: ml.Dense(rng.randn(n_out, n_in) * 0.5, rng.randn(n_out) * 0.3)  # noqa: E731
    if name == "nonlinear":
        layers = [dense(8, 4), ml.Activation("gelu"), dense(3, 8)]
        qm = ml.from_graph(ml.ModelGraph(layers, 4), rng.randn(300, 4))
    elif name == "softmax":
        layers = [dense(3, 4), ml.Softmax()]
        qm = ml.from_graph(ml.ModelGraph(layers, 4), rng.randn(300, 4))
    elif name == "layernorm":
        layers = [dense(4, 4), ml.LayerNorm(0.5 + rng.rand(4), 0.2 * rng.randn(4), 1e-5), ml.ReLU(), dense(3, 4)]
        qm = ml.from_graph(ml.ModelGraph(layers, 4), rng.randn(300, 4))
    elif name == "conv_grouped":         # a grouped, then a strided depthwise convolution (M16.5)
        layers = [ml.Conv2D(rng.randn(6, 2, 3, 3) * 0.5, rng.randn(6) * 0.2, padding=1, groups=2), ml.ReLU(),
                  ml.Conv2D(rng.randn(6, 1, 3, 3) * 0.5, rng.randn(6) * 0.2, stride=2, padding=1, groups=6), ml.ReLU(),
                  ml.Flatten(), dense(3, 6 * 2 * 2)]
        qm = ml.from_graph(ml.ModelGraph(layers, 4 * 4 * 4, in_shape=(4, 4, 4)), rng.randn(300, 4 * 4 * 4))
    elif name == "conv_dilated":         # 3x3 taps two apart (padded), then 2x2 taps with dilation (1, 2) (M16.5)
        layers = [ml.Conv2D(rng.randn(3, 2, 3, 3) * 0.5, rng.randn(3) * 0.2, padding=2, dilation=2), ml.ReLU(),
                  ml.Conv2D(rng.randn(2, 3, 2, 2) * 0.5, rng.randn(2) * 0.2, dilation=(1, 2)), ml.ReLU(),
                  ml.Flatten(), dense(3, 2 * 4 * 3)]
        qm = ml.from_graph(ml.ModelGraph(layers, 2 * 5 * 5, in_shape=(2, 5, 5)), rng.randn(300, 2 * 5 * 5))
    elif name == "groupnorm":            # Conv2D, GroupNorm over 2 groups (a LayerNorm per group), ReLU, MaxPool, Dense (M16.5)
        layers = [ml.Conv2D(rng.randn(4, 2, 3, 3) * 0.5, rng.randn(4) * 0.3, padding=1),
                  ml.GroupNorm(2, 0.5 + rng.rand(4), 0.3 * rng.randn(4), 1e-5), ml.ReLU(), ml.MaxPool(2), ml.Flatten(),
                  dense(3, 4 * 2 * 2)]
        qm = ml.from_graph(ml.ModelGraph(layers, 2 * 4 * 4, in_shape=(2, 4, 4)), rng.randn(300, 2 * 4 * 4))
    elif name == "bilstm":               # a bidirectional LSTM over 8 steps of 1 feature, then Dense on both final states (M16.5)
        steps, hid = 8, 4
        cell = lambda: ml.LSTM(rng.randn(4 * hid, 1) * 0.8, rng.randn(4 * hid, hid) * 0.8, rng.randn(4 * hid) * 0.4,  # noqa: E731
                               rng.randn(4 * hid) * 0.4, steps=steps)
        layers = [ml.Bidirectional(cell(), cell()), dense(3, 2 * hid)]
        qm = ml.from_graph(ml.ModelGraph(layers, steps), rng.randn(300, steps))
    elif name in ("runtime_a", "runtime_b"):     # two networks of one shape, weights loaded at run time (M16.6)
        rng = np.random.RandomState(11 if name == "runtime_a" else 12)
        dense = lambda n_out, n_in: ml.Dense(rng.randn(n_out, n_in) * 0.5, rng.randn(n_out) * 0.3)  # noqa: E731
        qm = ml.from_graph(ml.ModelGraph([dense(16, 8), ml.ReLU(), dense(4, 16)], 8), rng.randn(300, 8))
        return qm.write(BUILD / "ml_src" / f"ml_{name}.py", f"ml_{name}", runtime_weights=True)
    elif name in ("float16", "float16_norm"):
        return float_ml_model(name).write(BUILD / "ml_src" / f"ml_{name}.py", f"ml_{name}", device=device)
    else:
        layers = [dense(16, 4), ml.Activation("sigmoid"), dense(3, 16)]
        qm = ml.from_graph(ml.ModelGraph(layers, 4), rng.randn(300, 4), weight_bits=4)
    return qm.write(BUILD / "ml_src" / f"ml_{name}.py", f"ml_{name}", board=boards.get(BOARD))


def ml_example(script: str) -> Path:
    """An example of examples/ml generated for the board being built: its train script takes `--board` (the weight
    layout and the loop forms depend on the device, siliconize.ml.layout), so the module is made for the board's
    device, never for the one the committed module documents. Training is deterministic."""
    out = BUILD / "ml_src" / script.replace("train_", "").replace(".py", "_fpga.py")
    out.parent.mkdir(parents=True, exist_ok=True)
    code, log = run([PY, str(ROOT / "examples" / "ml" / script), str(out), "--board", BOARD])
    if code != 0:
        raise RuntimeError(f"{script} --board {BOARD}: failed\n{log[-1500:]}")
    return out


# name: (source, top or None, extra compile flags). Every design must meet timing at the board's clock and
# match Python on the board, built exactly as a user would build it: `--board BOARD` alone, which
# targets the board's clock and device (no per-design tuning). The only flags left are
# user options a design exists to test (ratios_1div: divider sharing).
DESIGNS = {
    "add": ("examples/add.py", None, []),
    "neuron": ("examples/neuron.py", None, []),
    "fixed_neuron": ("examples/fixed_neuron.py", None, []),
    "neuron_array": ("examples/neuron_array.py", None, []),
    "gcd": ("examples/gcd.py", None, []),
    # two hardware functions in ONE board design (M15.1): one core each, the function select in the call frame
    "bundle_add_gcd": ("tests/bundle_programs.py", None, ["--bundle"]),
    # functions without parameters (M16.2): an empty call frame, a loop (FSM) with no arguments, one with arguments
    "bundle_noparam": ("tests/noparam_programs.py", None, ["--bundle"]),
    # streams and functions of numbers in one board design (M16.2): the link in stream mode, one stream at a time
    "bundle_streams": ("tests/stream_bundle_programs.py", None, ["--bundle"]),
    "float_axpy": ("examples/float_axpy.py", None, []),         # Float32 a * x + y (IEEE, M14)
    "float_newton": ("examples/float_newton.py", None, []),     # Float32 Newton sqrt in a while loop (M14.6)
    "float_moving_average": ("examples/float_moving_average.py", None, []),  # Float32 stream, multi-cycle update (M14.10)
    "ml_float16": (lambda: ml_source("float16"), "ml_float16", []),  # float16 inference, folded (M14.9)
    "ml_float16_norm": (lambda: ml_source("float16_norm"), "ml_float16_norm", []),  # float LayerNorm + Softmax loops
    "rom_big": ("tests/programs.py", "rom_big", []),
    "sort4": ("tests/programs.py", "sort4", []),
    "wraps": ("tests/programs.py", "wraps", []),                      # 1-byte results (USB ZLP case)
    # pipelining
    "div_var_50mhz": ("tests/programs.py", "div_var", []),             # pipelined for the board clock
    "div_wide_50mhz": ("tests/programs.py", "div_wide", []),
    # RAM address analysis in the modulo scheduler (M16.7): ram_stride and ram_scan overlap their iterations (II 2 -> 1),
    # ram_alias keeps the order of its data-dependent read-modify-write (a histogram)
    "ram_stride": ("tests/modulo_programs.py", "ram_stride", []),
    "ram_scan": ("tests/modulo_programs.py", "ram_scan", []),
    "ram_alias": ("tests/modulo_programs.py", "ram_alias", []),
    # scheduling
    "mlp_shared": ("tests/sched_programs.py", "mlp_shared", []),       # 4 shared multipliers
    "mlp_fit": ("tests/sched_programs.py", "mlp", []),               # shares multipliers to fit the 16 DSPs
    "gcd_lanes": ("tests/sched_programs.py", "gcd_lanes", []),         # 4 lanes, in-order results
    "ratios_1div": ("tests/sched_programs.py", "ratios", ["--max-dividers", "1"]),  # the user option
    # streams (generators over Stream[T]; the host checks the golden streams)
    "fir": ("examples/fir.py", None, []),                              # fixed-point FIR
    "rle": ("examples/rle.py", None, []),                              # variable output count
    "sobel": ("examples/sobel.py", None, []),                          # line buffers
    "rle_decode": ("tests/stream_programs.py", "rle_decode", []),      # up to 7 outputs per input
    # protocol logic as streams (UART framing, I2C bit sequencing)
    "uart_tx": ("examples/uart.py", "uart_tx", []),                    # 40 line samples per byte
    "uart_rx": ("examples/uart.py", "uart_rx", []),
    "i2c_write": ("examples/i2c.py", "i2c_write", []),                 # 77 samples per command
    "i2c_decode": ("examples/i2c.py", "i2c_decode", []),
    # cycle-level designs on the board's pins (the host runs the serial exchanges the Python model gives)
    "uart_echo": ("examples/uart_pins.py", "uart_echo", []),           # the USB link's UART is the other end
    "i2c_probe": ("examples/i2c_probe.py", "i2c_probe", []),           # open-drain I2C, nothing attached: NACK
    # concurrent processes connected by channels (siliconize/procs.py)
    "concurrent_echo": ("examples/concurrent.py", "concurrent_echo", []),    # UART rx -> FIFO -> UART tx
    "concurrent_probe": ("examples/concurrent.py", "concurrent_probe", []),  # UART rx -> I2C -> UART tx: answer 3
    # benchmarks
    "aes128": ("benchmarks/aes/aes128.py", "encrypt", []),
    "sha256": ("benchmarks/sha256/sha256.py", "compress", []),
    "riscv": (riscv_source, "rv32i_rom", []),
    "matmul4_fit": ("benchmarks/matmul/matmul.py", "matmul4", []),
    "matmul8_loop": ("benchmarks/matmul/matmul.py", "matmul8_loop", []),
    "systolic2": ("benchmarks/systolic/systolic.py", "systolic2", []),
    "systolic4": ("benchmarks/systolic/systolic.py", "systolic4", []),
    "bitonic16": ("benchmarks/bitonic/bitonic.py", "sort16", []),
    "bitonic32_loop": ("benchmarks/bitonic/bitonic.py", "sort32_loop", []),
    "fft32_loop": ("benchmarks/fft/fft.py", "fft32_loop", []),
    "fft64_loop": ("benchmarks/fft/fft.py", "fft64_loop", []),         # 400-byte frames; fits since the break rule
    "mul_booth_s": ("benchmarks/multipliers/multipliers.py", "mul_booth_s", []),
    "mul_wallace_u": ("benchmarks/multipliers/multipliers.py", "mul_wallace_u", []),
    "mul_shiftadd_s": ("benchmarks/multipliers/multipliers.py", "mul_shiftadd_s", []),
    # NumPy types (golden model: the function run with real NumPy)
    "numpy_matvec": ("examples/numpy_dot.py", "matvec", []),
    "numpy_dot_wrapping": ("examples/numpy_dot.py", "dot_wrapping", []),   # int8 accumulation wraps, as in NumPy
    "numpy_saturate": ("examples/numpy_saturate.py", None, []),
    # NumPy values in while loops (M16.2): scalars of two dtypes; a uint8 array updated element by element
    "numpy_loop_mix": ("tests/numpy_loop_programs.py", "numpy_loop_mix", []),
    "numpy_loop_lfsr": ("tests/numpy_loop_programs.py", "lfsr_block", []),
    # trained models (examples/ml: int8 Iris 4->8->3 classifiers from PyTorch, Keras, JAX, an ONNX file and a TFLite file)
    **{f"iris_{fw}": (f"examples/ml/iris_{fw}_fpga.py", f"iris_{fw}", [])
       for fw in ("torch", "keras", "jax", "onnx", "sklearn", "tflite")},
    # a CNN (Conv2d + ReLU + MaxPool + Linear, folded into hardware loops with shared multipliers) on 8x8 digits
    "ocr8_cnn": ("examples/ml/ocr8_cnn_fpga.py", "ocr8_cnn", []),
    "ocr8_jax": ("examples/ml/ocr8_jax_fpga.py", "ocr8_jax", []),
    "ocr8_cnn4": ("examples/ml/ocr8_cnn4_fpga.py", "ocr8_cnn4", []),
    # 0.2.0 operators: LSTM time loop, nonlinear tables + LayerNorm + Softmax, int4 weights + sigmoid table, a transformer
    "seq_lstm": (lambda: ml_example("train_seq_lstm.py"), "seq_lstm", []),
    "tiny_transformer": (lambda: ml_example("train_tiny_transformer.py"), "tiny_transformer", []),
    "ml_nonlinear": (lambda: ml_source("nonlinear"), "ml_nonlinear", []),
    "ml_softmax": (lambda: ml_source("softmax"), "ml_softmax", []),
    "ml_layernorm": (lambda: ml_source("layernorm"), "ml_layernorm", []),
    "ml_int4_sigmoid": (lambda: ml_source("int4"), "ml_int4", []),
    # M16.5 layers: grouped + depthwise, dilated convolutions, GroupNorm, a bidirectional LSTM
    "ml_conv_grouped": (lambda: ml_source("conv_grouped"), "ml_conv_grouped", []),
    "ml_conv_dilated": (lambda: ml_source("conv_dilated"), "ml_conv_dilated", []),
    "ml_groupnorm": (lambda: ml_source("groupnorm"), "ml_groupnorm", []),
    "ml_bilstm": (lambda: ml_source("bilstm"), "ml_bilstm", []),
    # weights loaded at run time (M16.6): one bitstream, two networks of one shape; both are written over the link and checked
    "ml_runtime_weights": (lambda: ml_source("runtime_a"), "ml_runtime_a", []),
    # a random forest (5 trees of depth 3) on Iris: integer comparators, no multipliers
    "iris_forest": ("examples/ml/iris_forest_fpga.py", "iris_forest", []),
}


# Designs whose weights are loaded at run time: the second network of the same shape (its module is compiled for its golden
# vectors and table words; it is never built: the first network's bitstream runs it).
SECOND_NETWORK = {"ml_runtime_weights": (lambda: ml_source("runtime_b"), "ml_runtime_b")}


def run(cmd, cwd=ROOT, timeout=3600):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return p.returncode, p.stdout


def last(text: str, pattern: str) -> str:
    lines = [ln for ln in text.splitlines() if re.search(pattern, ln)]
    return lines[-1].strip() if lines else ""


def prepare(name, source, top, flags) -> dict:
    """Compile, simulate, build with the board's flow (cached) and read its timing and resources. Needs no
    board, so several designs can be prepared at once."""
    out = BUILD / name
    shutil.rmtree(out, ignore_errors=True)
    if callable(source):
        try:
            source = source()
        except RuntimeError as e:       # (the module could not be generated: this design fails, the others run)
            return {"design": name, "target": BOARD, "status": "FAIL (generate)", "log": str(e)[-2000:]}
    cmd = [PY, "-m", "siliconize", source, "--board", BOARD, "-o", str(out), "--sim", *flags]
    if top:
        cmd += ["--top", top]
    code, log = run(cmd)
    res = {"design": name, "target": BOARD, "sim": last(log, r"^simulation"), "board_sim": last(log, r"^board simulation")}
    if code != 0:
        refusal = last(log, r"^error: .* does not fit ")
        if refusal and any(out.glob("*.v")):      # a valid result: the Verilog is written, the board is too small
            res["status"] = f"does not fit {BOARD}"
            res["log"] = refusal
            return res
        res["status"] = "FAIL (compile/simulation)"
        res["log"] = log[-2000:]
        return res

    if name in SECOND_NETWORK:
        second, top2 = SECOND_NETWORK[name]
        code, log = run([PY, "-m", "siliconize", second(), "--board", BOARD, "-o", str(BUILD / f"{name}_b"), "--sim", "--top", top2])
        if code != 0:
            res["status"], res["log"] = "FAIL (compile/simulation of the second network)", log[-2000:]
            return res
    spec = boards.get(BOARD)
    r, cached = flows.run_flow_cached(out, spec, FLOW, CACHE)
    if not r.ok:
        too_big = last(r.log, r"Can't fit design in device|design is too large to fit|OVERMAPPED|Design contains .* blocks of type")
        res["status"] = f"does not fit {BOARD}" if too_big else f"FAIL ({FLOW} build)"
        res["log"] = (f"{too_big} (fit: not verified: no enforced fit estimate for this family, the layout is the formula's choice)"
                      if too_big else r.log[-2000:])
        return res
    res["build"] = "cached" if cached else "built"
    res.update(bitstream=str(r.bitstream), timing=r.timing, fmax=None if r.fmax_mhz is None else round(r.fmax_mhz, 1),
               **r.generic_resources())
    res["status"] = "built (board not run)" if r.timing_met else "FAIL (timing)"
    return res


def board_check(res: dict) -> dict:
    """Load the design into the board's volatile memory and check it against Python (one board: strictly one
    at a time)."""
    out = BUILD / res["design"]
    layout = next(out.glob("*_board.json"))
    code, log = run([PY, "-m", "siliconize.host", str(layout), "--port", PORT,
                     "--load", res["bitstream"], "--limit", "100000"], timeout=1800)
    res["board"] = last(log, r"^(PASS|FAIL|MISMATCH|LinkTimeout|Traceback|error:)") or log.strip()[-200:]
    m = re.search(r"(\d+) link retries", res["board"])      # flakiness of the link (CRC-checked since protocol 3)
    res["retries"] = m.group(1) if m else "?"
    board_ok = code == 0 and res["board"].startswith("PASS")
    if board_ok and res["design"] in SECOND_NETWORK:     # the second network of the same shape, written over the link
        other = BUILD / f"{res['design']}_b"
        tables, vectors = next(other.glob("*_tables.json")), next(other.glob("*_vectors.hex"))
        code2, log2 = run([PY, "-m", "siliconize.host", str(layout), "--port", PORT, "--tables", str(tables),
                           "--vectors", str(vectors), "--limit", "100000"], timeout=1800)
        res["board"] += " | second network: " + (last(log2, r"^(PASS|FAIL|MISMATCH|LinkTimeout|Traceback|error:)") or log2.strip()[-200:])
        board_ok = code2 == 0 and "second network: PASS" in res["board"]
        log += log2
    if not board_ok:
        res["board_log"] = log[-3000:]          # the whole error (a traceback's first line says nothing)
    if board_ok and res["timing"] == "met":
        res["status"] = "PASS"
    elif board_ok:  # correct on this board today, but not guaranteed: timing is not met
        res["status"] = "FAIL (timing; board results matched)"
    else:
        res["status"] = "FAIL"
    return res


def cell(value) -> str:
    return "-" if value is None else str(value)


def table(spec, results: list[dict], commit: str, stamp: str) -> str:
    """The results as Markdown. Resources are what the flow reports: LUTs (an iCE40 logic cell counts as one),
    flip-flops (not reported separately by every flow), multipliers/DSP blocks, block RAMs."""
    lines = ["# Hardware regression results", "",
             f"{spec.title} ({spec.part}, {spec.clock_hz / 1e6:g} MHz), build flow `{FLOW}`, commit `{commit}`, {stamp}.",
             f"Each design: RTL + board-level simulation, `{FLOW}` build, the flow's timing report against the board "
             "clock, then loaded into the board's volatile memory and checked against the Python golden vectors.", "",
             "Link retries: how often the CRC-checked UART link had to re-send (0 = no link fault seen).",
             "Resources as the flow reports them (`-`: the flow does not report that kind).", "",
             "| Design | Result | Timing met | Fmax (MHz) | LUTs | FFs | DSP/mult | BRAM | Build | Link retries | Board (vs Python) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append("| " + " | ".join([r["design"], r["status"], *(cell(r.get(k)) for k in (
            "timing", "fmax", "luts", "ffs", "dsps", "brams", "build", "retries", "board"))]) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("designs", nargs="*", help=f"subset of: {', '.join(DESIGNS)}")
    ap.add_argument("--board", required=True, help="board to build for (see `python -m siliconize --list-boards`)")
    ap.add_argument("--port", help="the board's serial port, e.g. /dev/ttyUSB0; without it: build and check timing only")
    ap.add_argument("--no-board", action="store_true", help="build and check timing only, even with --port")
    ap.add_argument("--jobs", type=int, default=4, help="designs built (compile + the board's flow) at the same time (default 4)")
    args = ap.parse_args()
    global BOARD, PORT, FLOW
    spec = boards.get(args.board)
    FLOW = flows.tested_flow(spec)
    if FLOW is None:
        ap.error(f"board {args.board!r} has no build flow siliconize can run (generated only: "
                 f"{', '.join(spec.toolchains)}); run those scripts with the vendor tools yourself")
    BOARD, PORT = spec.name, args.port
    names = args.designs or list(DESIGNS)
    board = not args.no_board and PORT is not None and os.path.exists(PORT)
    if not args.no_board and PORT and not board:
        print(f"note: {PORT} not present: building and checking timing only")
    BUILD.mkdir(parents=True, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:      # builds in parallel ...
        futures = {n: pool.submit(prepare, n, *DESIGNS[n]) for n in names}
        for name in names:                                       # ... board checks in order, one at a time
            r = futures[name].result()
            if board and "timing" in r:          # built: run it on the board even if timing failed
                r = board_check(r)
            results.append(r)
            print(f"== {name}\n   {r['status']}  timing={r.get('timing', '-')}  Fmax={cell(r.get('fmax'))}  "
                  f"LUTs={cell(r.get('luts'))}  FFs={cell(r.get('ffs'))}  DSP={cell(r.get('dsps'))}  "
                  f"BRAM={cell(r.get('brams'))}  {FLOW}={r.get('build', '-')}  link retries={r.get('retries', '-')}  "
                  f"board: {r.get('board', '-')}", flush=True)
            for key in ("log", "board_log"):    # a failure's whole log, in the summary (results.json is rewritten)
                if key in r:
                    print("   | " + r[key].rstrip().replace("\n", "\n   | "), flush=True)

    # Keep earlier results for designs not run this time, so the table always covers every design.
    previous = {}
    if (BUILD / "results.json").exists():
        previous = {r["design"]: r for r in json.loads((BUILD / "results.json").read_text())
                    if r.get("target") == BOARD}      # (results of another board are not this board's)
    previous.update({r["design"]: r for r in results})
    all_results = [previous[n] for n in DESIGNS if n in previous]
    code, out = run(["git", "rev-parse", "--short", "HEAD"])
    commit = out.strip() if code == 0 else "no commit"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    (BUILD / "HW_RESULTS.md").write_text(table(spec, all_results, commit, stamp))
    (BUILD / "results.json").write_text(json.dumps(all_results, indent=2))
    failed = [r["design"] for r in results if not r["status"].startswith(("PASS", "built", "does not fit"))]
    too_big = [r["design"] for r in results if r["status"].startswith("does not fit")]
    print(f"\n{len(results) - len(failed) - len(too_big)}/{len(results)} OK"
          + (f"; DOES NOT FIT {BOARD} (Verilog written, see the message above): {', '.join(too_big)}" if too_big else "")
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
