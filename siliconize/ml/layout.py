# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Where the weights of a Dense layer live: constants in the logic, or a ROM in block RAM.

Two layouts exist for a Dense layer (codegen.py):

* **unrolled** (``_dense``): one constant multiplier per weight, all in one cycle. The weights are shifts and adds,
  i.e. LUTs: about ``terms * accumulator width`` LUTs per output, where ``terms`` is the number of non-zero digits of
  the weights (canonical signed digit form). Fast, and the right choice while it fits.
* **RAM** (``folded._dense_rom``): one multiply-accumulate per cycle, the weights a flat ROM that Yosys, XST and Quartus
  map to block RAM (``n_in * n_out`` cycles). The LUT cost does not depend on the weight count, only on the
  activation vectors (the input is a register file read through a multiplexer, the output a register file).

:func:`choose_layout` is the decision, the same rule for every model (nothing is set per design): a layer
stays unrolled unless the model would not fit the device's LUTs; then the layers that save the most LUTs move to
RAM until it does, as far as the device's block RAM allows. ``Layout.fits`` says whether that worked ("fits on
chip"); a model that does not fit even then (its weights exceed the block RAM, or its activations the LUTs) needs
external memory (M13.6).

A recurrent layer (LSTM / GRU) has the same two layouts for its gate matrices: constants in logic (``folded._lstm``,
``_gru``: one hardware loop over time steps and hidden units, the gates of a step computed at once) or four ROMs
(``_lstm_rom``, ``_gru_rom``: one multiply-accumulate per gate row, one iteration per input of ``[x_t, h]``). The
elementwise part (tables, products, cell update) is one hidden unit per iteration in both, so its cost does not grow
with the layer. The rule is the Dense layers' rule: the gates stay logic unless the model does not fit.

M13.9a adds the stages of a transformer, with the same rule: a per-row Dense layer (the same weights for every row of a
tensor: ``_dense_rom`` with ``rows``), the MatMul of two activations (``_matmul_rom``: one multiply-accumulate per cycle), and
LayerNorm / RMSNorm and Softmax of every row. M13.10 makes the rest loops too, one element per iteration: LayerNorm / RMSNorm
(``_norm_stats``: the sums, then the square root digit by digit, ``_norm_apply``), Softmax (``_softmax_stats``,
``_softmax_apply``), the lookup tables, Add, Mul and rescale (``_lut_loop`` ... ``_rescale_loop``) and the embedding
(``_embed_loop``). A loop writes its result tensor into a RAM (``memory.py``: a tensor of at least ``timing.RAM_MIN_BITS``) and
the later loops read it there, so the tensors cost no registers or multiplexers (``tensor_luts``): one unit of each kind,
whatever the tensor sizes. Wiring (Transpose, Slice) is address arithmetic in the reading loop.

M14.9: a float model (``weight_format=``, floatmodel.py) follows the same rule (``_place``) over its Dense, Conv and pooling
layers and (M14.13, M14.15, M14.18) its LayerNorm, RMSNorm, Softmax, MatMul, GELU and Add: unrolled, one float multiplier and adder per weight use, one
divider / square root / exponential per row or element (``FLOAT_COST``); as a loop (``folded._fconv``, ``_fpool``, ``_fnorm``,
``_fsoftmax``, ``_frows``, ``_fmatmul``, ``_fgelu_loop``, ``_fadd_loop``) one multiply-add, comparison or element of a row per iteration with the weights in a ROM of ``weight_bits``
words in block RAM. The format is never
changed to make a model fit; one that does not fit even as loops is reported (``floatmodel.ModelDoesNotFit``).

One capacity: ``device_ram_bits`` (``scheduling.DEVICES``) is the on-chip RAM of a device, for this module and for the SDRAM
decision of M13.6 (``streamed.streams_weights``).

Without a target device the largest known one is assumed, so a model keeps the unrolled layout unless no known
device holds it; pass ``device=`` (``QuantizedModel.write(..., device="ice40up5k")``) to place it for a smaller one.

The estimates are Yosys' cell counts (4-input LUTs for iCE40 and ECP5, 6-input for Xilinx) of generated layers, fitted
once per family (``FAMILY_COST``, ``OP_COST``; tests/test_ml_bram.py checks the Dense ones against a fresh synthesis). Dense layers,
recurrent gate matrices and the transformer stages above are placed: Conv2D weights stay in logic ROMs (conv models are
weight-light), and the other stages are not counted.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import timing
from ..ir import csd_digits
from ..scheduling import DEVICES
from ..types import signed_width
from .quantize import QBinary, QDense, QEmbed, QLut, QMatMul, QNorm, QRecurrent, QRescale, QSoftmax

DEFAULT_DEVICE = max(DEVICES, key=lambda d: DEVICES[d]["luts"])


def device_ram_bits(name: str) -> int:
    """THE on-chip capacity: usable block RAM bits (as 8-bit words) of a device of ``scheduling.DEVICES``. Both
    decisions use it: where the weights live on chip (:func:`choose_layout`) and whether they fit at all
    (``streamed.streams_weights``, external memory)."""
    d = DEVICES[name]
    return d["ram_blocks"] * d["ram_block_bits"]


def board_device(board) -> str | None:
    """The ``scheduling.DEVICES`` entry of a board's FPGA, from its part number (a board name or a ``Board``;
    None: no board, or its FPGA is not in the table). The layout's ``device`` for ``--board``."""
    if board is None:
        return None
    from .. import boards

    part = boards.get(board).part.lower()
    return next((d for d in DEVICES if part.startswith(d)), None)


def board_ram_bits(board) -> int | None:
    """:func:`device_ram_bits` of a board's FPGA (None: the device is not in the table). ``board.device["ram_bits"]``
    overrides it for a board whose FPGA is not listed there."""
    override = board.device.get("ram_bits")
    if override is not None:
        return override
    name = board_device(board)
    return None if name is None else device_ram_bits(name)

# Per family: the scale of the adder model for unrolled layers, and the LUTs of a RAM layer =
# base + per_unit * (the tensor elements that stay registers, `tensor_luts`). The unrolled scale was fitted to generated
# 8x8 .. 32x32 models (docs/ML.md, "Capacity"). The RAM terms are measured per family with its own tool (the linear programme
# of scripts/calibrate_ram_cost.py over 8 MLPs of 8x8 .. 64x64 with every Dense layer in the RAM form, never below a measured
# count: tests/data/ram_cost.json; tests/test_ram_cost.py recomputes them; docs/ML.md "Capacity"). The base is the
# requantization multiplier and the multiply-accumulate: iCE40 builds them from LUTs (Yosys' default `synth_ice40`
# infers no SB_MAC16), ECP5 and Xilinx put them in DSP blocks. MAX 10: Quartus 25.1 keeps the weight ROM in logic elements
# (9,552 for a 64x64 layer, growing with the weights), so its per-unit term (150) is an upper bound of the points, not a model.
# xilinx7 and max10 share the unrolled scale of spartan6 (not measured).
FAMILY_COST = {
    #            unrolled scale, RAM base, RAM per input/output
    "ice40": (1.15, 372, 36),
    "ecp5": (0.65, 647, 32),
    "spartan6": (0.60, 450, 23),
    "xilinx7": (0.60, 406, 12),
    "max10": (0.60, 0, 150),
}

# The other stages unrolled, per family, in LUT equivalents per element: of one general 8 x 8 multiply-accumulate (a MatMul
# product, a `Mul`), of one element of a LayerNorm row (a square, a product with the reciprocal, a gain; the divider and square
# root once per row), of one element of a Softmax row (an exp table lookup, a division by the row sum) and of one element of an
# Add of two int8 tensors (two constant multiplications and the sum; a rescale takes half). The mean of designs measured with
# each family's own tool, like `LOOP_COST` (tests/data/op_cost.json, scripts/calibrate_op_cost.py; tests/test_op_cost.py
# recomputes this table from the data; docs/ML.md "The unrolled cost table").
OP_COST = {
    #            multiply-accumulate, norm element, softmax element, add element
    "ice40": (106, 137, 304, 40),
    "ecp5": (37, 135, 183, 22),
    "spartan6": (35, 134, 169, 17),
    "xilinx7": (57, 218, 942, 26),
    "max10": (34, 157, 998, 18),
}


# The loop forms of LayerNorm / RMSNorm (`_norm_stats`, `_norm_apply`) and Softmax (`_softmax_stats`, `_softmax_apply`), in LUT
# equivalents per family: the mean cost of the measured loops with that row length (16, 32 and 64 values: `LOOP_ROWS`), each
# measured with its family's own tool (tests/data/loop_cost.json, scripts/calibrate_loop_cost.py; tests/test_loop_cost.py
# recomputes this table from the data; docs/ML.md "The loop cost table"). The cost of a norm loop grows with the row length
# (by a factor of 4.1 from 16 to 64 values on Spartan-6, 1.2 to 2.1 elsewhere), so `loop_cost` interpolates between the points.
LOOP_ROWS = (16, 32, 64)
LOOP_COST = {
    #            norm at 16, 32, 64 values per row      softmax at 16, 32, 64
    "ice40": ((1310, 1370, 1840), (730, 760, 850)),
    "ecp5": ((920, 880, 1360), (750, 770, 970)),
    "spartan6": ((1060, 2260, 4380), (360, 360, 1100)),
    "xilinx7": ((850, 830, 1000), (560, 610, 600)),
    "max10": ((1830, 1660, 2020), (1310, 1400, 1550)),
}


def loop_cost(stage, family: str) -> int:
    """LUTs of the loop form of a LayerNorm / RMSNorm / Softmax stage: `LOOP_COST` at the stage's row length, linear between
    the measured lengths and flat beyond them."""
    norm = isinstance(stage, QNorm)
    costs = LOOP_COST[family][0 if norm else 1]
    d = len(stage.gains) if norm else stage.width
    for (d0, c0), (d1, c1) in zip(zip(LOOP_ROWS, costs), zip(LOOP_ROWS[1:], costs[1:])):
        if d <= d1:
            return c0 if d <= d0 else round(c0 + (c1 - c0) * (d - d0) / (d1 - d0))
    return costs[-1]


# Recurrent layers (LSTM / GRU), per family, fitted to generated seq_lstm models (docs/ML.md, "Recurrent layers"): the
# gate rows in logic cost base + scale * (the adders of the rows, `gate_luts`: H = 2..8 hidden units); with the gate
# weights in block RAM base + per_unit * (features + hidden units) (H = 4..16: the multiply-accumulates, requantization
# and tables do not grow with the layer, the list multiplexers and ROMs do). iCE40: the board's scheduled design
# (shared multipliers), Spartan-6: Yosys on the design. ecp5 and xilinx7 reuse spartan6 (not measured).
RECURRENT_COST = {
    #            logic base, logic scale, RAM base, RAM per input/hidden unit
    "ice40": (2135, 1.0, 2450, 400),
    "ecp5": (580, 1.21, 1090, 176),
    "spartan6": (580, 1.21, 1090, 176),
    "xilinx7": (580, 1.21, 1090, 176),
    "max10": (580, 1.21, 1090, 176),
}


@dataclass(frozen=True)
class Layout:
    device: str
    ram_layers: frozenset          # id() of the stages that run as loops (folded._dense_rom, _matmul_rom, _norm_stats ...)
    luts: int                      # estimated LUTs of the model's Dense, MatMul, norm and Softmax stages in this layout
    ram_bits: int                  # block RAM used by the weights (whole blocks per layer)
    fits: bool                     # on chip: the LUTs and the block RAM are within the device

    def summary(self) -> str:
        d = DEVICES[self.device]
        return (f"{len(self.ram_layers)} stage(s) as loops or with weights in block RAM for {self.device}: about {self.luts} of "
                f"{d['luts']} LUTs, {self.ram_bits} of {device_ram_bits(self.device)} RAM bits"
                + ("" if self.fits else "; does not fit on chip"))


def unrolled_luts(stage, family: str) -> int:
    """LUTs of the stage unrolled.

    Dense: per output, the adders of its weights' signed-digit terms at the accumulator's width, the adders of the
    requantization constant (per channel), and the ReLU / clamp; a per-row layer builds that once per row. The other
    stages are counted by their arithmetic (`OP_COST`): a general multiplier per product of a MatMul, and for every
    element of a LayerNorm or Softmax tensor its share of a row's multipliers, divider and table lookup."""
    if isinstance(stage, QDense):
        luts = 0
        for n, row in enumerate(stage.weight):
            width = signed_width(*stage.acc_ranges[n])
            luts += (sum(len(csd_digits(int(w))) for w in row) - 1) * width + 2 * width
            if stage.requant:
                luts += (len(csd_digits(stage.requant[n][0])) - 1) * (width + 8)
        return round(luts * stage.rows * FAMILY_COST[family][0])
    if isinstance(stage, ELEMENTWISE):
        return elementwise_luts(stage, family)
    mac, norm_elem, soft_elem, _ = OP_COST[family]
    if isinstance(stage, QMatMul):
        batch, m, k, n = stage.dims
        return batch * m * n * k * mac
    return len(stage.in_ranges) * (norm_elem if isinstance(stage, QNorm) else soft_elem)


LUT_BITS = {"ice40": 16, "ecp5": 16, "max10": 16, "spartan6": 64, "xilinx7": 64}     # table bits of one LUT


ELEMENTWISE = (QLut, QBinary, QRescale, QEmbed)
ELEMENT_EMBED = 4        # LUTs of one element of an unrolled embedding (a mux of the rows, and the register behind it)
LOOP_LUTS = 50           # the counter, the exit check and the addresses of one element-wise loop


def elementwise_luts(stage, family: str, n: int | None = None) -> int:
    """LUTs of an element-wise stage unrolled (one copy of its logic per element, `n` elements: the stage's own by
    default): a lookup-table activation (256 entries of 8 bits per element), the two constant multiplications of a
    residual Add, a product of two tensors, a rescale, an embedding (a mux of the rows). Wiring costs nothing."""
    n = len(stage.out_ranges) if n is None else n
    if isinstance(stage, QLut):
        return n * (256 * 8 // LUT_BITS[family])
    if isinstance(stage, QBinary):
        return n * (OP_COST[family][0] if stage.op == "mul" else OP_COST[family][3])
    if isinstance(stage, QRescale):
        return n * OP_COST[family][3] // 2
    if isinstance(stage, QEmbed):
        return n * ELEMENT_EMBED
    return 0


def tensor_luts(per_unit: int, n: int, from_input: bool = False) -> int:
    """LUTs of a tensor of `n` int8 elements that a loop reads or writes: a register file and its multiplexer
    (`per_unit` per element) where it stays registers (the model's input ports, and a tensor below
    ``timing.RAM_MIN_BITS``, `memory.py`), nothing where it is a RAM (the common case: a loop writes its result into one
    and the later loops read it there)."""
    return per_unit * n if from_input or n * 8 < timing.RAM_MIN_BITS else 0


def ram_luts(stage, family: str) -> int:
    """LUTs of the loop form. Dense: multiply-accumulate and requantization, plus the tensors that stay registers
    (`tensor_luts`). MatMul: one multiply-accumulate. LayerNorm / Softmax: the statistics loop (a divider, a square
    root or the exp table) and the normalising one (`loop_cost`). Element-wise stages: one element's arithmetic."""
    _, base, per_unit = FAMILY_COST[family]
    mac = OP_COST[family][0]
    from_input = stage.src[0] == 0
    if isinstance(stage, ELEMENTWISE):
        return LOOP_LUTS + elementwise_luts(stage, family, 1)
    if isinstance(stage, QDense):
        return (base + tensor_luts(per_unit, stage.rows * stage.in_features, from_input)
                + tensor_luts(per_unit, stage.rows * stage.out_features))
    if isinstance(stage, QMatMul):
        batch, m, k, n = stage.dims
        return (base + mac + tensor_luts(per_unit, batch * m * k, from_input)
                + tensor_luts(per_unit, batch * k * n, stage.src[1] == 0) + tensor_luts(per_unit, batch * m * n))
    n = len(stage.in_ranges)
    return loop_cost(stage, family) + tensor_luts(per_unit, n, from_input) + tensor_luts(per_unit, n)


def ram_bits(stage, device: dict, weight_bits: int = 8) -> int:
    """Block RAM the stage's weight ROM takes: whole blocks (the ROM word is as wide as the weights, int4: 4 bits).
    The stages without weights take none."""
    if not isinstance(stage, QDense):
        return 0
    block = device["ram_block_bits"]
    return -(-stage.in_features * stage.out_features * weight_bits // block) * block


def gate_luts(stage: QRecurrent, family: str) -> int:
    """LUTs of the gate rows of a recurrent layer in logic (one constant multiplier per weight, as an unrolled Dense
    layer over [x_t, h]) and of its elementwise part."""
    base, scale, _, _ = RECURRENT_COST[family]
    luts = 0
    for row, bias in zip(stage.weights, stage.biases):
        bound = abs(bias) + 128 * sum(abs(int(w)) for w in row)
        width = signed_width(-bound, bound)
        luts += (sum(len(csd_digits(int(w))) for w in row) - 1) * width + 2 * width
    return base + round(luts * scale * FAMILY_COST[family][0])


def recurrent_ram_luts(stage: QRecurrent, family: str) -> int:
    """LUTs of a recurrent layer with the gate weights in block RAM."""
    _, _, base, per_unit = RECURRENT_COST[family]
    return base + per_unit * (stage.feats + stage.hid)


def recurrent_ram_bits(stage: QRecurrent, device: dict) -> int:
    """Block RAM of the four gate ROMs (hid rows of feats + hid int8 weights each), whole blocks per ROM."""
    block = device["ram_block_bits"]
    return 4 * -(-stage.hid * (stage.feats + stage.hid) * 8 // block) * block


# The loops of one design share the multipliers and the divider (siliconize.scheduling), so a second stage of a kind
# (the fourth Dense loop, the second LayerNorm) costs only its control, counters and phase registers: this share of
# the first one. Fitted to the tiny transformer (15 loops): ISE map 5,109 -> 5,007 LUTs of the board design on the
# XC6SLX9 against the layout's 6,525 without it, Yosys on the ECP5-25F 18.1k against 20.4k.
REPEAT_SHARE = 0.6


def _repeat_discount(layers, family: str) -> dict:
    """{id(stage): LUTs of its loop form} with the repeat discount (`REPEAT_SHARE`) for every stage of a kind after the
    first one in the model."""
    seen, costs = set(), {}
    for s in layers:
        cost = ram_luts(s, family)
        costs[id(s)] = round(cost * REPEAT_SHARE) if type(s) in seen else cost
        seen.add(type(s))
    return costs


def _place(dev: dict, name: str, stages: list, logic: dict, in_ram: dict, need: dict, min_ram: int = 0) -> Layout:
    """THE placement rule, the same for int8 and float models: every stage starts in logic; while the model does not fit
    the device's LUTs, the stages that save the most LUTs move to the loop form with their weights in block RAM, as far as
    the block RAM lasts. `logic` / `in_ram` / `need` map id(stage) to its LUTs unrolled, as a loop, and the block RAM bits
    of its weights. `min_ram`: at least this many stages go to the loop form, as far as there are any that save LUTs
    (the next layout to try when the real fit estimate says the formula's choice does not fit, `fitloop.py`)."""
    luts = sum(logic.values())
    ram, ram_used = set(), 0
    capacity = device_ram_bits(name)
    for s in sorted(stages, key=lambda s: logic[id(s)] - in_ram[id(s)], reverse=True):
        saving = logic[id(s)] - in_ram[id(s)]
        if (luts <= dev["luts"] and len(ram) >= min_ram) or saving <= 0:
            break
        if ram_used + need[id(s)] <= capacity:
            ram.add(id(s))
            ram_used += need[id(s)]
            luts -= saving
    return Layout(name, frozenset(ram), luts, ram_used, luts <= dev["luts"])


def choose_layout(q, device: str | None = None, min_ram: int = 0) -> Layout:
    """Decide for every stage that has a loop form (Dense, MatMul, LayerNorm / RMSNorm, Softmax, lookup tables, Add, Mul
    and rescale) of the quantized model `q` (see the module docstring). A float model (`floatmodel.FloatModel`, M14.9)
    follows the same rule over its Dense, Conv and pooling layers (`float_costs`)."""
    name = device or DEFAULT_DEVICE
    if name not in DEVICES:
        raise ValueError(f"unknown device {name!r}; known: {', '.join(DEVICES)}")
    dev = DEVICES[name]
    family = dev["family"]
    if hasattr(q, "weight_format"):
        return _place(dev, name, *float_costs(q, dev))
    layers = [s for s in q.stages if isinstance(s, (QDense, QMatMul, QNorm, QSoftmax, *ELEMENTWISE))]
    recurrent = [s for s in q.stages if isinstance(s, QRecurrent)]
    # per stage: LUTs unrolled / in logic and as a loop / with the weights in block RAM, and the block RAM that takes
    logic = {id(s): unrolled_luts(s, family) for s in layers} | {id(s): gate_luts(s, family) for s in recurrent}
    in_ram = _repeat_discount(layers, family) | {id(s): recurrent_ram_luts(s, family) for s in recurrent}
    need = {id(s): ram_bits(s, dev, getattr(q, "weight_bits", 8)) for s in layers} | {
        id(s): recurrent_ram_bits(s, dev) for s in recurrent}
    return _place(dev, name, layers + recurrent, logic, in_ram, need, min_ram)


def float_terms(fm) -> list:
    """[(layer, unrolled, loop)] for every placed stage of a float model: the stage's cost in logic and as a loop, each as
    `{term of FLOAT_COST: how many}` (the LUTs are the sum of count x `FLOAT_COST[format][term]`), so that the same terms
    price a layout (`float_costs`) and are the columns of the refit of the constants (scripts/fit_float_cost.py). Unrolled,
    a layer is one float multiplier and adder per weight use (a pooling window: a comparator or adder per element; a
    LayerNorm, RMSNorm or Softmax one unit of every kind per use). As a loop (`folded._fconv`, `_fpool`, `_fnorm`,
    `_fsoftmax`, ...) it is one multiply-add, comparison or row element per iteration whatever the layer's size: one shared
    unit per operation kind (a LayerNorm, RMSNorm or Softmax: its "norm" / "softmax" term, units included). A later loop of
    the same kind costs `REPEAT_SHARE` of the first (the scheduler shares the units). The memory is not a term: the weights
    are a ROM in block RAM (`float_costs` counts the RAM, `need`) and the tensors a loop writes are RAMs."""
    from .floatmodel import loop_units
    from .graph import LayerNorm, RMSNorm, Softmax

    terms, seen = [], set()
    for layer, uses in fm.stage_uses():
        norm = isinstance(layer, (LayerNorm, RMSNorm, Softmax))
        units = ("softmax" if isinstance(layer, Softmax) else "norm",) if norm else loop_units(layer)
        share = REPEAT_SHARE if type(layer) in seen else 1
        loop = {k: share for k in units}
        terms.append((layer, {k: n for k, n in uses.items() if n}, loop))
        seen.add(type(layer))
    return terms


def float_costs(fm, dev: dict) -> tuple:
    """(stages, logic, in_ram, need) of a float model for :func:`_place`: its Dense, Conv, pooling, LayerNorm, RMSNorm and
    Softmax layers (ReLU, Add and the class are comparators and adders that stay logic: not placed), priced by
    `float_terms` with `FLOAT_COST`. The weights of a loop are a ROM of whole RAM blocks of `weight_bits` words."""
    from .floatmodel import FLOAT_COST
    from .graph import Conv2D, Dense

    cost, block = FLOAT_COST[fm.weight_format], dev["ram_block_bits"]
    price = lambda t: round(sum(n * cost[k] for k, n in t.items()))      # noqa: E731
    stages, logic, in_ram, need = [], {}, {}, {}
    for layer, unrolled, loop in float_terms(fm):
        stages.append(layer)
        logic[id(layer)], in_ram[id(layer)] = price(unrolled), price(loop)
        need[id(layer)] = -(-layer.weight.size * fm.weight_bits // block) * block if isinstance(layer, (Dense, Conv2D)) else 0
    return stages, logic, in_ram, need
