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
LayerNorm / RMSNorm and Softmax of every row (``_norm_rows``, ``_softmax_rows``: one row per iteration). Their tensors stay
registers; the element-wise stages (lookup tables, Add, Mul) stay unrolled and only count (``elementwise_luts``).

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

from ..ir import csd_digits
from ..scheduling import DEVICES
from ..types import signed_width
from .quantize import QBinary, QDense, QLut, QMatMul, QNorm, QRecurrent, QRescale, QSoftmax

DEFAULT_DEVICE = max(DEVICES, key=lambda d: DEVICES[d]["luts"])


def device_ram_bits(name: str) -> int:
    """THE on-chip capacity: usable block RAM bits (as 8-bit words) of a device of ``scheduling.DEVICES``. Both
    decisions use it: where the weights live on chip (:func:`choose_layout`) and whether they fit at all
    (``streamed.streams_weights``, external memory)."""
    d = DEVICES[name]
    return d["ram_blocks"] * d["ram_block_bits"]


def board_ram_bits(board) -> int | None:
    """:func:`device_ram_bits` of a board's FPGA (None: the device is not in the table). ``board.device["ram_bits"]``
    overrides it for a board whose FPGA is not listed there."""
    override = board.device.get("ram_bits")
    if override is not None:
        return override
    part = board.part.lower()
    name = next((d for d in DEVICES if part.startswith(d)), None)
    return None if name is None else device_ram_bits(name)

# Per family: the scale of the adder model for unrolled layers, and the LUTs of a RAM layer =
# base + per_unit * (n_in + n_out). Fitted to generated 8x8 .. 32x32 models (docs/ML.md, "Capacity"). The base is the
# requantization multiplier and the multiply-accumulate: iCE40 builds them from LUTs (Yosys' default `synth_ice40`
# infers no SB_MAC16), ECP5 and Xilinx put them in DSP blocks. xilinx7 reuses spartan6 (not measured).
FAMILY_COST = {
    #            unrolled scale, RAM base, RAM per input/output
    "ice40": (1.15, 1236, 15),
    "ecp5": (0.65, 378, 7),
    "spartan6": (0.60, 231, 4),
    "xilinx7": (0.60, 231, 4),
    "max10": (0.60, 231, 4),            # (as spartan6: not measured)
}

# The other stages, per family: LUTs of one general 8 x 8 multiply-accumulate, of one element of a LayerNorm row (a
# square, a product with the reciprocal, a gain; the divider and square root once per row) and of one element of a
# Softmax row (an exp table lookup, a division by the row sum): docs/ML.md, "Transformer capacity".
ELEMENT_ADD = 70         # LUTs of one element of an Add of two int8 tensors (two constant multiplications and the sum)
OP_COST = {
    #            multiply-accumulate, norm element, softmax element
    "ice40": (240, 890, 600),
    "ecp5": (60, 100, 260),
    "spartan6": (50, 180, 300),
    "xilinx7": (50, 180, 300),
    "max10": (50, 180, 300),
}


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
    ram_layers: frozenset          # id() of the stages that run as loops (folded._dense_rom, _matmul_rom, _norm_rows ...)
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
    mac, norm_elem, soft_elem = OP_COST[family]
    if isinstance(stage, QMatMul):
        batch, m, k, n = stage.dims
        return batch * m * n * k * mac
    return len(stage.in_ranges) * (norm_elem if isinstance(stage, QNorm) else soft_elem)


LUT_BITS = {"ice40": 16, "ecp5": 16, "max10": 16, "spartan6": 64, "xilinx7": 64}     # table bits of one LUT


def elementwise_luts(stage, family: str) -> int:
    """LUTs of a stage that has no loop form yet and stays unrolled (one copy of its logic per element): a lookup-table
    activation (256 entries of 8 bits per element), the two constant multiplications of a residual Add, a product of two
    tensors, a rescale. Everything else (wiring, embeddings) costs nothing here."""
    n = len(stage.out_ranges)
    if isinstance(stage, QLut):
        return n * (256 * 8 // LUT_BITS[family])
    if isinstance(stage, QBinary):
        return n * (OP_COST[family][0] if stage.op == "mul" else ELEMENT_ADD)
    if isinstance(stage, QRescale):
        return n * ELEMENT_ADD // 2
    return 0


def ram_luts(stage, family: str) -> int:
    """LUTs of the loop form. Dense: multiply-accumulate and requantization, input multiplexer, result registers
    (the tensors are registers, `per_unit` LUTs per element). MatMul: one multiply-accumulate and the registers of
    its three tensors. LayerNorm / Softmax: one row's arithmetic and the registers of the tensor in and out."""
    _, base, per_unit = FAMILY_COST[family]
    mac, norm_elem, soft_elem = OP_COST[family]
    if isinstance(stage, QDense):
        return base + per_unit * stage.rows * (stage.in_features + stage.out_features)
    if isinstance(stage, QMatMul):
        batch, m, k, n = stage.dims
        return base + mac + per_unit * (batch * m * k + batch * k * n + batch * m * n)
    isnorm = isinstance(stage, QNorm)
    return base + (stage.n if isnorm else stage.width) * (norm_elem if isnorm else soft_elem) \
        + per_unit * 2 * len(stage.in_ranges)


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


def choose_layout(q, device: str | None = None) -> Layout:
    """Decide for every stage that has a loop form (Dense, MatMul, LayerNorm / RMSNorm, Softmax) of the quantized
    model `q` (see the module docstring)."""
    name = device or DEFAULT_DEVICE
    if name not in DEVICES:
        raise ValueError(f"unknown device {name!r}; known: {', '.join(DEVICES)}")
    dev = DEVICES[name]
    family = dev["family"]
    layers = [s for s in q.stages if isinstance(s, (QDense, QMatMul, QNorm, QSoftmax))]
    recurrent = [s for s in q.stages if isinstance(s, QRecurrent)]
    # per stage: LUTs unrolled / in logic and as a loop / with the weights in block RAM, and the block RAM that takes
    logic = {id(s): unrolled_luts(s, family) for s in layers} | {id(s): gate_luts(s, family) for s in recurrent}
    in_ram = {id(s): ram_luts(s, family) for s in layers} | {id(s): recurrent_ram_luts(s, family) for s in recurrent}
    need = {id(s): ram_bits(s, dev, getattr(q, "weight_bits", 8)) for s in layers} | {
        id(s): recurrent_ram_bits(s, dev) for s in recurrent}
    luts = sum(logic.values()) + sum(elementwise_luts(s, family) for s in q.stages)
    ram, ram_used = set(), 0
    capacity = device_ram_bits(name)
    # the stages that save the most LUTs first, while the model does not fit and the block RAM lasts
    for s in sorted(layers + recurrent, key=lambda s: logic[id(s)] - in_ram[id(s)], reverse=True):
        saving = logic[id(s)] - in_ram[id(s)]
        if luts <= dev["luts"] or saving <= 0:
            break
        if ram_used + need[id(s)] <= capacity:
            ram.add(id(s))
            ram_used += need[id(s)]
            luts -= saving
    return Layout(name, frozenset(ram), luts, ram_used, luts <= dev["luts"])
