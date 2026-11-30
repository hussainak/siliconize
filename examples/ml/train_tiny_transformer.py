# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A tiny transformer encoder, trained in PyTorch, exported to ONNX and turned into siliconize hardware.

    pip install -e '.[ml]'            # torch, onnx, onnxruntime (no download: the task is synthetic)
    python examples/ml/train_tiny_transformer.py
    python -m siliconize examples/ml/tiny_transformer_fpga.py --board <your-board> --sim

The task: a sequence of 8 digit tokens (vocabulary 8); the class is how often the first token appears again later
in the sequence: never, once, or twice or more. Telling that needs every position to look at every other one, which
is what attention does. The network is one encoder block (post-norm) behind a token + position embedding:

    Embedding(8, 16) + position -> MultiheadAttention(16, 2 heads) -> +residual -> LayerNorm
        -> Linear(16, 32) -> GELU -> Linear(32, 16) -> +residual -> LayerNorm -> Flatten -> Linear(128, 3)

The importer reads the ONNX file only (the attention is the exporter's Reshape / Transpose / MatMul / Softmax
pattern), so any framework that exports ONNX takes the same path. Deterministic: fixed seeds, one thread.

Size (M13.9a): the generated module is the loop layout, chosen by siliconize.ml.layout for the ECP5-25F default device: the five
Dense layers (weights in block RAM), the two attention MatMuls, the Softmax and the two LayerNorms are hardware loops. It compiles
in about a minute, takes 19,502 cycles (0.39 ms at 50 MHz) and is verified at full size: Python = IR = Verilator RTL, bit for bit
(tests/test_ml_attention.py). It still does NOT fit a mid-size FPGA (Yosys: 67k LUTs and 55k flip-flops for the XC6SLX9's 5.7k / 11k):
the element-wise stages, the norm and Softmax rows and the activation tensors are still logic and registers; see docs/ML.md,
"Transformer capacity (M13.9a)", for the measured numbers and what is still needed.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import siliconize.ml as ml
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
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.position = nn.Parameter(0.1 * torch.randn(SEQ, D_MODEL))
        self.attn = nn.MultiheadAttention(D_MODEL, HEADS, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.up, self.down = nn.Linear(D_MODEL, FFN), nn.Linear(FFN, D_MODEL)
        self.head = nn.Linear(SEQ * D_MODEL, CLASSES)

    def forward(self, ids):
        x = self.embed(ids) + self.position
        x = self.norm1(x + self.attn(x, x, x, need_weights=False)[0])
        x = self.norm2(x + self.down(nn.functional.gelu(self.up(x))))
        return self.head(x.flatten(1))


def train():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    x_train, y_train, _, _ = split()
    xs, ys = torch.tensor(x_train), torch.tensor(y_train)
    model = TinyTransformer()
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


def main(out=None):
    model = train()
    onnx_path = Path(out).with_suffix(".onnx") if out else Path(__file__).resolve().with_name("tiny_transformer.onnx")
    torch.onnx.export(model, torch.zeros(1, SEQ, dtype=torch.int64), str(onnx_path), input_names=["tokens"],
                      output_names=["logits"], dynamic_axes={"tokens": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
                      opset_version=20)

    def float_logits(ids):                        # the ONNX runtime's own output, not our re-implementation
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        return np.concatenate([sess.run(None, {"tokens": ids[i:i + 1].astype("int64")})[0] for i in range(len(ids))]
                              ).astype("float64")

    data = split()
    qm = ml.from_onnx(onnx_path, calib_x=data[0][:500])
    return report.finish(qm, float_logits, data, out or Path(__file__).resolve().with_name("tiny_transformer_fpga.py"),
                         "tiny_transformer", "synthetic digit sequences, PyTorch float model (ONNX)",
                         "Tiny transformer (8 tokens -> attention block -> 3 classes)", CLASS_NAMES)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
