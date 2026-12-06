# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A tiny transformer encoder, trained in PyTorch, exported to ONNX and turned into siliconize hardware.

    pip install -e '.[ml]'            # torch, onnx, onnxruntime (no download: the task is synthetic)
    python examples/ml/train_tiny_transformer.py [--board <your-board>] [--weight-format float16]
    python -m siliconize examples/ml/tiny_transformer_fpga.py --board <your-board> --sim

The task: a sequence of 8 digit tokens (vocabulary 8); the class is how often the first token appears again later
in the sequence: never, once, or twice or more. Telling that needs every position to look at every other one, which
is what attention does. The network is one encoder block (post-norm) behind a token + position embedding:

    Embedding(8, 16) + position -> MultiheadAttention(16, 2 heads) -> +residual -> LayerNorm
        -> Linear(16, 32) -> GELU -> Linear(32, 16) -> +residual -> LayerNorm -> Flatten -> Linear(128, 3)

The importer reads the ONNX file only (the attention is the exporter's Reshape / Transpose / MatMul / Softmax
pattern), so any framework that exports ONNX takes the same path. Deterministic: fixed seeds, one thread.

Size: `--board` picks the device the module is laid out for (siliconize.ml.layout; without it the largest known device) and checks it
with the board's fit estimate: while the design does not fit, more stages become loops.
The committed module was generated with `--board ulx3s_25f` (ECP5-25F): the Dense layers (weights in block RAM), the MatMuls,
norms, Softmax, GELU table and residual Adds are hardware loops over RAM tensors; the output layer and the embedding stay
unrolled because the model fits. Yosys, whole board design: 9.5k LUT4 (+ carry cells), 27,609 cycles (0.55 ms at 50 MHz),
verified at full size: Python = IR = Verilator RTL, bit for bit (tests/test_ml_attention.py). For a smaller device, generate
it for that board: `--board mojo_v3` (XC6SLX9, 5,720 LUTs) makes every stage a loop and the board design takes 4,900 LUTs in
the ISE map (85%), 55,433 cycles (1.1 ms), timing met at 50 MHz (docs/ML.md, "Transformer capacity"; scripts/hw_regress.py
generates it for the board it builds).

`--weight-format float16` (or bfloat16, float32) builds the same network with float weights and activations instead of int8
(docs/ML.md, "Float inference"): the model takes the tokens one-hot encoded (8 x 8 float features) and its embedding is a
Linear layer on them, and the GELU is the tanh form (float inference has no erf-form GELU); the rest is the same block. The
module is then `tiny_transformer_float16_fpga.py` (never the int8 file), its attention, norms, MLP and residuals are float
loops on a small device, and it equals its NumPy reference bit for bit (tests/test_ml_float_transformer.py).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

import siliconize.ml as ml
from siliconize import boards
from siliconize.ml import report

SEED = 0
VOCAB, SEQ, D_MODEL, HEADS, FFN, CLASSES = 8, 8, 16, 2, 32, 3
EPOCHS, BATCH, LEARNING_RATE = 40, 64, 0.003
CLASS_NAMES = ["first token never repeats", "repeats once", "repeats twice or more"]


def make_data(n, seed):
    """``n`` random token sequences and their class: how many later tokens equal the first one (0, 1, 2+)."""
    x = np.random.RandomState(seed).randint(0, VOCAB, size=(n, SEQ))
    return x, np.minimum((x[:, 1:] == x[:, :1]).sum(axis=1), CLASSES - 1)


def split():
    """(x_train, y_train, x_test, y_test): 6000 training and 1000 held-out sequences."""
    return (*make_data(6000, SEED + 1), *make_data(1000, SEED + 2))


class TinyTransformer(nn.Module):
    def __init__(self, one_hot=False):
        """`one_hot`: float inference (the tokens come one-hot encoded, the embedding is a Linear layer, GELU in its tanh form)."""
        super().__init__()
        self.embed = nn.Linear(VOCAB, D_MODEL, bias=False) if one_hot else nn.Embedding(VOCAB, D_MODEL)
        self.gelu = nn.GELU(approximate="tanh" if one_hot else "none")
        self.position = nn.Parameter(0.1 * torch.randn(SEQ, D_MODEL))
        self.attn = nn.MultiheadAttention(D_MODEL, HEADS, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.up, self.down = nn.Linear(D_MODEL, FFN), nn.Linear(FFN, D_MODEL)
        self.head = nn.Linear(SEQ * D_MODEL, CLASSES)

    def forward(self, ids):
        x = self.embed(ids) + self.position
        x = self.norm1(x + self.attn(x, x, x, need_weights=False)[0])
        x = self.norm2(x + self.down(self.gelu(self.up(x))))
        return self.head(x.flatten(1))


def one_hot(ids):
    """(n, SEQ) token ids -> (n, SEQ * VOCAB) one-hot float features (the float model's input)."""
    return np.eye(VOCAB)[ids].reshape(len(ids), -1)


def train(float_input=False):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    x_train, y_train, _, _ = split()
    xs, ys = torch.tensor(x_train), torch.tensor(y_train)
    if float_input:
        xs = torch.tensor(one_hot(x_train), dtype=torch.float32).reshape(-1, SEQ, VOCAB)
    model = TinyTransformer(float_input)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    shuffle = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        order = torch.randperm(len(xs), generator=shuffle)
        for i in range(0, len(xs), BATCH):
            batch = order[i:i + BATCH]
            opt.zero_grad()
            nn.functional.cross_entropy(model(xs[batch]), ys[batch]).backward()
            opt.step()
    return model.eval()


def main(out=None, board=None, weight_format=None):
    flt = weight_format is not None
    model = train(flt)
    here = Path(__file__).resolve()
    default = here.with_name(f"tiny_transformer_{weight_format}_fpga.py" if flt else "tiny_transformer_fpga.py")
    out = out or (default if flt else None)
    onnx_path = Path(out).with_suffix(".onnx") if out else here.with_name("tiny_transformer.onnx")
    dummy = torch.zeros(1, SEQ, VOCAB) if flt else torch.zeros(1, SEQ, dtype=torch.int64)
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["tokens"],
                      output_names=["logits"], dynamic_axes={"tokens": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
                      opset_version=20)

    def float_logits(ids):                        # the ONNX runtime's own output, not our re-implementation
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        feed = (lambda row: row.reshape(1, SEQ, VOCAB).astype("float32")) if flt else (lambda row: row[None].astype("int64"))
        return np.concatenate([sess.run(None, {"tokens": feed(ids[i])})[0] for i in range(len(ids))]).astype("float64")

    data = split()
    if flt:
        data = (one_hot(data[0]), data[1], one_hot(data[2]), data[3])
    qm = ml.from_onnx(onnx_path, calib_x=data[0][:500], **({"weight_format": weight_format} if flt else {}))
    return report.finish(qm, float_logits, data, out or default,
                         "tiny_transformer", "synthetic digit sequences, PyTorch float model (ONNX)",
                         "Tiny transformer (8 tokens -> attention block -> 3 classes)", CLASS_NAMES,
                         board=boards.get(board) if board else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", nargs="?", help="output module (default: tiny_transformer_fpga.py next to this script)")
    parser.add_argument("--board", help="board whose device the module is laid out for (default: the largest known device)")
    parser.add_argument("--weight-format", choices=("float16", "bfloat16", "float32"),
                        help="float weights and activations instead of int8 (one-hot input, tanh-form GELU)")
    args = parser.parse_args()
    main(args.out, board=args.board, weight_format=args.weight_format)
