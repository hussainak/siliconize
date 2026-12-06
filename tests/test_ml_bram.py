# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""M13.8: the weights of large Dense layers live in block RAM (siliconize/ml/layout.py, folded._dense_rom).

An unrolled Dense layer turns every weight into constant-multiplier logic, so a model of a few hundred weights
already exceeds a small FPGA's LUTs while its block RAM is nearly empty. ``choose_layout`` decides per layer, from
the model and the device only, and the RAM layout is one multiply-accumulate loop over a flat weight ROM. Checked:

* the decision (small models keep the unrolled layout and generate the same module as without a device);
* Python = NumPy integer model = IR = Verilator RTL, bit for bit, for the RAM layout (also > 1024 loop trips,
  where the range analysis is the widening one);
* Yosys infers block RAM for the ROM on iCE40 and ECP5, and the estimate stays within the device.
"""

import pytest

from siliconize.frontend import compile_file
from siliconize.scheduling import DEVICES
from siliconize.tools import cell_counts, find_verilator, find_yosys, synthesize

from .test_ml import _check_module_matches, _generate, _simulate_module

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml.layout import DEFAULT_DEVICE, choose_layout, ram_luts  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")


def mlp(sizes, seed=0, calib=64, **kwargs):
    """A random MLP ``sizes[0] -> ... -> sizes[-1]`` with ReLU between the layers, quantized."""
    rng = np.random.RandomState(seed)
    layers = []
    for k, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        layers += [ml.Dense(rng.randn(n_out, n_in) * 0.5, rng.randn(n_out))] + ([ml.ReLU()] if k < len(sizes) - 2 else [])
    return ml.from_graph(ml.ModelGraph(layers, sizes[0]), rng.randn(calib, sizes[0]), **kwargs)


# -- the decision ---------------------------------------------------------------------------
def test_small_model_keeps_the_unrolled_layout():
    qm = mlp((4, 8, 3))
    for device in DEVICES:
        lay = choose_layout(qm, device)
        assert lay.ram_layers == frozenset() and lay.fits and lay.ram_bits == 0, device
    assert qm.to_siliconize_source("net") == qm.to_siliconize_source("net", device="xc6slx9")
    assert "_dense_rom" not in qm.to_siliconize_source("net", device="xc7a35t")


def test_large_model_moves_to_ram_when_the_device_cannot_hold_the_constants():
    qm = mlp((16, 16, 4))
    assert choose_layout(qm, "lfe5u-25f").ram_layers == frozenset()
    lay = choose_layout(qm, "ice40up5k")
    dense = [s for s in qm.stages if isinstance(s, ml.QDense)]
    assert lay.ram_layers == {id(dense[0])}                  # the big layer; the 16 -> 4 output layer stays constants
    assert lay.fits and lay.luts <= DEVICES["ice40up5k"]["luts"] and 0 < lay.ram_bits <= 30 * 4096
    assert "_dense_rom(" in qm.to_siliconize_source("net", device="ice40up5k")


def test_model_beyond_the_block_ram_does_not_fit_on_chip():
    qm = mlp((600, 300, 4), calib=4)          # 180,000 weights: more than the 122,880 RAM bits of an iCE40 UP5K
    for device in ("ice40up5k", "lfe5u-25f"):        # 1.44 Mbit of weights: more than either device's block RAM
        assert not choose_layout(qm, device).fits, device


def test_unknown_device_is_refused():
    with pytest.raises(ValueError, match="unknown device"):
        choose_layout(mlp((4, 4, 2)), "nope")
    assert DEFAULT_DEVICE in DEVICES


# -- Python = integer model = IR = RTL ------------------------------------------------------------
@needs_sim
@pytest.mark.parametrize("sizes, outputs", [((8, 8, 4), "both"), ((24, 40, 5), "both"), ((16, 8, 8, 3), "class")])
def test_ram_layout_is_bit_exact(tmp_path, sizes, outputs):
    qm = mlp(sizes)
    path, mod = _generate(tmp_path, qm, device="ice40up5k", outputs=outputs)
    assert "_dense_rom(" in path.read_text()
    _check_module_matches(qm, mod, "net", n=60, outputs=outputs)
    _simulate_module(tmp_path, path, vectors=40)


@needs_sim
def test_long_loop_widening_ranges_are_bit_exact(tmp_path):
    """48 x 48 = 2304 iterations: beyond the exact-range limit (sequential.EXACT_TRIP_LIMIT), the accumulator that
    restarts every row and the result list written once per row need the widening analysis."""
    qm = mlp((48, 48, 3))
    path, mod = _generate(tmp_path, qm, device="ice40up5k")
    _check_module_matches(qm, mod, "net", n=12)
    hw = _simulate_module(tmp_path, path, vectors=6)
    assert hw.warnings == []


def test_mixed_layouts_are_exact(tmp_path):
    """Layers placed independently: only the big one in RAM, the small ones unrolled."""
    qm = mlp((6, 40, 3), calib=32)
    dense = [s for s in qm.stages if isinstance(s, ml.QDense)]
    import siliconize.ml.codegen as codegen
    from siliconize.ml.layout import Layout

    original = codegen.choose_layout
    codegen.choose_layout = lambda q, d, min_ram=0: Layout("ice40up5k", frozenset({id(dense[0])}), 0, 0, True)
    try:
        path, mod = _generate(tmp_path, qm)
    finally:
        codegen.choose_layout = original
    src = path.read_text()
    assert src.count("= _dense_rom(") == 1 and "_requantize(_dense(" not in src and "_dense(h0" in src
    _check_module_matches(qm, mod, "net", n=80)
    compile_file(path)


# -- block RAM in the synthesis --------------------------------------------------------------
@needs_yosys
@pytest.mark.parametrize("family, ram_cell, blocks_per_4096_weights", [("ice40", "SB_RAM40_4K", 8), ("ecp5", "DP16KD", 2)])
def test_yosys_infers_block_ram_for_the_weight_rom(tmp_path, family, ram_cell, blocks_per_4096_weights):
    qm = mlp((64, 64, 2), calib=4)
    path, mod = _generate(tmp_path, qm, device="ice40up5k")
    hw, compiler = compile_file(path, option_defaults={"clock": 50.0, "family": family})   # the default board flow
    from siliconize.verilog import emit_verilog

    (tmp_path / "d.v").write_text(emit_verilog(hw))
    result = synthesize(tmp_path, "d.v", hw.name, family)
    assert result.ok, result.output[-1500:]
    cells = cell_counts(result.summary)
    # the 64 x 64 layer is 32,768 weight bits: that many RAM blocks, and the LUTs stay within the estimate
    assert cells.get(ram_cell, 0) >= blocks_per_4096_weights, cells
    luts = cells.get("SB_LUT4", cells.get("LUT4", 0))
    print(family, luts, cells)
    estimate = sum(ram_luts(s, family) for s in qm.stages if isinstance(s, ml.QDense))
    assert luts <= estimate, (luts, estimate)
    assert luts >= 0.4 * estimate, (luts, estimate)           # and it is not a vacuous bound


@needs_sim
def test_int4_weights_take_half_the_ram_and_stay_exact(tmp_path):
    """M13.7 weights are narrower words in the same ROM: the RAM estimate halves, the module stays bit-exact."""
    q8, q4 = mlp((24, 40, 5)), mlp((24, 40, 5), weight_bits=4)
    from siliconize.ml.layout import ram_bits

    dev = DEVICES["ice40up5k"]
    layer8 = q8.stages[0]
    assert ram_bits(layer8, dev, 4) * 2 == ram_bits(layer8, dev, 8)
    path, mod = _generate(tmp_path, q4, device="ice40up5k")
    assert "_dense_rom(" in path.read_text()
    _check_module_matches(q4, mod, "net", n=40)
    _simulate_module(tmp_path, path, vectors=30)


# -- M13.9a: per-row Dense, activation MatMul, row-wise Softmax and LayerNorm as loops over a RAM layout -------------
def _force_layout(monkeypatch, qm, kinds):
    """The layout decision replaced by "every stage of these kinds is a loop" (the decision itself is tested above)."""
    import siliconize.ml.codegen as codegen
    from siliconize.ml.layout import Layout

    ids = frozenset(id(s) for s in qm.stages if isinstance(s, kinds))
    monkeypatch.setattr(codegen, "choose_layout", lambda q, d, min_ram=0: Layout("ice40up5k", ids, 0, 0, True))
    return ids


def _row_models():
    """(name, quantized model): per-row Dense + batched activation MatMul; a masked Softmax of rows; LayerNorm of rows."""
    from .test_ml_attention import D, T, _softmax_graph
    from .test_ml_graph_ops import _numpy_graph

    graph, rng = _numpy_graph()
    rng2 = np.random.RandomState(5)
    norm = ml.ModelGraph([ml.Reshape((T, D)), ml.LayerNorm(0.5 + rng2.rand(D), rng2.randn(D) * 0.2, 1e-5), ml.Flatten(),
                          ml.Dense(rng2.randn(3, T * D), rng2.randn(3))], T * D)
    mask = np.zeros((T, D), dtype=bool)
    mask[:, ::3] = True
    mask[0, :] = mask[:, 0] = False
    return [("rows_matmul", ml.from_graph(graph, rng.randn(200, 12))),
            ("softmax", ml.from_graph(_softmax_graph(-1, mask), rng2.randn(100, T * D) * 3)),
            ("layernorm", ml.from_graph(norm, rng2.randn(100, T * D)))]


@needs_sim
@pytest.mark.parametrize("which", [0, 1, 2])
def test_row_loops_are_bit_exact(tmp_path, monkeypatch, which):
    """Python = integer model = IR = Verilator RTL for the loop forms of `_rows`/`_matmul`/`_softmax`/`_norm`."""
    from siliconize.ml.layout import ELEMENTWISE
    from siliconize.ml.quantize import QDense, QMatMul, QNorm, QSoftmax

    name, qm = _row_models()[which]
    ids = _force_layout(monkeypatch, qm, (QDense, QMatMul, QNorm, QSoftmax, *ELEMENTWISE))
    path, mod = _generate(tmp_path, qm)
    src = path.read_text()
    assert ids and any(f"= {h}(" in src for h in ("_dense_rom", "_matmul_rom", "_softmax_apply", "_norm_apply", "_add_loop",
                                                    "_mul_loop", "_lut_loop", "_rescale_loop")), name
    _check_module_matches(qm, mod, "net", n=120)
    _simulate_module(tmp_path, path, vectors=30)


# -- one "fits on chip" rule -----------------------------------------------------------------------
def test_on_chip_capacity_has_one_source():
    """Both decisions (where the weights live: layout; whether they stream from SDRAM) read `device_ram_bits`."""
    from siliconize import boards
    from siliconize.ml import streamed
    from siliconize.ml.layout import board_ram_bits, device_ram_bits

    assert device_ram_bits("ice40up5k") == 30 * 4096 and device_ram_bits("xc6slx9") == 32 * 16384
    for board, device in (("icebreaker", "ice40up5k"), ("mojo_v3", "xc6slx9"), ("ulx3s_85f", "lfe5u-85f"),
                          ("ulx3s_25f", "lfe5u-25f"), ("max1000", "10m08")):
        assert board_ram_bits(boards.get(board)) == device_ram_bits(device), board
    assert board_ram_bits(boards.get("tangnano9k")) is None                  # not in the table: never streamed
    # the streaming threshold is a share of exactly that capacity
    big = boards.get("ulx3s_85f")
    cap = device_ram_bits("lfe5u-85f")
    side = int((streamed.WEIGHT_RAM_SHARE * cap / 8) ** 0.5) + 2
    q = mlp((side, side, 2), calib=4)
    assert streamed.weight_bits(q) > streamed.WEIGHT_RAM_SHARE * cap and streamed.streams_weights(q, big)
    assert not streamed.streams_weights(mlp((16, 16, 2), calib=4), big)


def test_transformer_stages_follow_the_same_rule():
    """Small graph models stay unrolled on the default (largest) device and move to loops on a small one; the tiny
    transformer of examples/ml needs the loops on every small device and fits the XC6SLX9 (docs/ML.md, "Transformer capacity")."""
    from pathlib import Path

    for name, qm in _row_models():
        assert choose_layout(qm).ram_layers == frozenset(), name
        small = choose_layout(qm, "ice40up5k")
        assert small.ram_layers, name                                  # something is a loop, and the estimate says it
    pytest.importorskip("onnx")
    xs = np.random.RandomState(1).randint(0, 8, size=(200, 8))
    qm = ml.from_onnx(Path(__file__).resolve().parents[1] / "examples/ml/tiny_transformer.onnx", calib_x=xs)
    from siliconize.ml.layout import ELEMENTWISE
    from siliconize.ml.quantize import QDense, QEmbed, QMatMul, QNorm, QSoftmax

    big = [s for s in qm.stages if isinstance(s, (QDense, QMatMul, QNorm, QSoftmax))]
    assert len(big) == 10
    loops = {id(s) for s in qm.stages if isinstance(s, (QDense, QMatMul, QNorm, QSoftmax, *ELEMENTWISE))}
    embeds = {id(s) for s in qm.stages if isinstance(s, QEmbed)}
    lay = choose_layout(qm, "xc6slx9")             # the small devices: the stages are loops; on the XC6SLX9 it fits (ISE map
    # 4,900 of 5,720 LUTs for the board design, docs/ML.md "Transformer capacity"): the formula says 3,559 LUTs with every stage a
    # loop and stops before the embedding (the one with the least to save), which stays unrolled at 4,017
    assert lay.ram_layers == loops - embeds and lay.fits
    lay = choose_layout(qm, "ice40up5k")           # the iCE40 UP5K does not (Yosys: 8.9k LUT4 of 5.3k)
    assert lay.ram_layers == loops and not lay.fits
    lay = choose_layout(qm, "lfe5u-25f")                                 # the ECP5-25F: measured 10k of 24k LUT4 equivalents
    assert lay.fits and {id(s) for s in big} - lay.ram_layers <= {id(big[-1])}, lay
