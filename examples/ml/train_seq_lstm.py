# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Train an LSTM on a synthetic sequence task in PyTorch and turn it into siliconize hardware.

    pip install -e '.[ml]'            # torch
    python examples/ml/train_seq_lstm.py [--board <your-board>]
    python -m siliconize examples/ml/seq_lstm_fpga.py --board <your-board> --sim

The task needs no download: a noisy sine wave of 16 samples (random phase and amplitude, noise as large as the signal), whose frequency
(1, 2 or 3 periods per window) is the class. The network is LSTM(1 -> 8) -> Linear(8 -> 3) on the last hidden state;
the generated module runs the 16 time steps and the 8 hidden units as one hardware loop (one unit per iteration: the
tables and products are shared by all units, and for a device this small the gate weights are ROMs, one multiply-accumulate per cycle).
--board picks the device the weight layout is chosen for (siliconize.ml.layout): the gate weights move to ROMs when the
unrolled model would not fit it. Without --board the largest known device is assumed.
Deterministic: fixed seed, one thread. The input scale is chosen from the training data and the hardware takes int8.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

import siliconize.ml as ml
from siliconize import boards
from siliconize.ml import report
from siliconize.scheduling import DEVICES

STEPS, HIDDEN, CLASSES = 16, 8, 3
SEED, EPOCHS, BATCH, LEARNING_RATE = 0, 40, 64, 0.01


def make_data(n, seed):
    """``n`` noisy sine windows (n, STEPS) with a random phase and amplitude; the label is the frequency - 1."""
    rng = np.random.RandomState(seed)
    y = rng.randint(CLASSES, size=n)
    t = np.arange(STEPS) / STEPS
    phase, amp = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.7, 1.3, n)
    x = amp[:, None] * np.sin(2 * np.pi * (y[:, None] + 1) * t[None] + phase[:, None]) + rng.randn(n, STEPS) * 1.0
    return x, y.astype(np.int64)


class SeqNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(1, HIDDEN, batch_first=True)
        self.fc = nn.Linear(HIDDEN, CLASSES)

    def forward(self, x):                       # x: (batch, STEPS), one feature per step
        _, (h, _) = self.rnn(x.reshape(-1, STEPS, 1))
        return self.fc(h[0])


def train():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    x, y = make_data(1500, 1)
    xs, ys = torch.tensor(x, dtype=torch.float32), torch.tensor(y)
    model = SeqNet()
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


def device_of(board_name):
    """The scheduling device of a board (None: no board given, or its FPGA is not in the device table)."""
    if board_name is None:
        return None
    part = boards.get(board_name).part.lower()
    return next((d for d in DEVICES if part.startswith(d)), None)


def main(out=None, board=None):
    model = train()
    x_train, y_train = make_data(1500, 1)
    x_test, y_test = make_data(500, 2)

    def float_logits(x):
        with torch.no_grad():
            return model(torch.tensor(x, dtype=torch.float32)).double().numpy()

    qm = ml.from_torch(model, calib_x=x_train)
    out = out or Path(__file__).resolve().with_name("seq_lstm_fpga.py")
    return report.finish(qm, float_logits, (x_train, y_train, x_test, y_test), out, "seq_lstm", "PyTorch",
                         "Sequence classifier (16 samples -> LSTM 8 -> frequency 1, 2 or 3)", ["1 period", "2 periods", "3 periods"],
                         device=device_of(board))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--board", help="board whose device the weight layout is chosen for (default: the largest known device)")
    main(board=parser.parse_args().board)
