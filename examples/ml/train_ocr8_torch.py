# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Train a small CNN on 8x8 handwritten digits in PyTorch and turn it into siliconize hardware.

    pip install -e '.[ml]'            # torch, scikit-learn (the digits ship with scikit-learn: no download)
    python examples/ml/train_ocr8_torch.py [4]      # the number of conv channels: 3 (default) or 4 (test 0.950)
    python -m siliconize examples/ml/ocr8_cnn_fpga.py --board <your-board> --sim

The network is Conv2d(1 -> 3 or 4, 3x3) -> ReLU -> MaxPool(2) -> Flatten -> Linear(27 or 36 -> 10); a few seconds on one core.
Deterministic: fixed seed, one thread, a fixed shuffle. The model sees pixel / 16; the division is folded
into the convolution weights, so the hardware takes the raw 0..16 pixels.
"""

import sys

import torch
from torch import nn

import siliconize.ml as ml
from siliconize.ml import digits
from siliconize.ml.datasets import digits_split

CHANNELS = 3              # 4 channels reach 0.950 (examples/ml/ocr8_cnn4_fpga.py, docs/ML.md)


def build_model(channels=CHANNELS):
    return nn.Sequential(nn.Unflatten(1, (1, 8, 8)), nn.Conv2d(1, channels, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                         nn.Linear(9 * channels, 10))


def train(channels=CHANNELS):
    torch.manual_seed(digits.SEED)
    torch.set_num_threads(1)
    x_train, y_train, _, _ = digits_split()
    xs = torch.tensor(x_train / digits.PIXEL_RANGE, dtype=torch.float32)
    ys = torch.tensor(y_train)
    model = build_model(channels)
    opt = torch.optim.Adam(model.parameters(), lr=digits.LEARNING_RATE)
    shuffle = torch.Generator().manual_seed(digits.SEED)
    for _ in range(digits.EPOCHS):
        order = torch.randperm(len(xs), generator=shuffle)
        for i in range(0, len(xs), digits.BATCH):
            batch = order[i:i + digits.BATCH]
            opt.zero_grad()
            nn.functional.cross_entropy(model(xs[batch]), ys[batch]).backward()
            opt.step()
    return model.eval()


def main(out=None, channels=CHANNELS):
    name = "ocr8_cnn" if channels == CHANNELS else f"ocr8_cnn{channels}"
    model = train(channels)

    def float_logits(x_raw):
        with torch.no_grad():
            return model(torch.tensor(x_raw / digits.PIXEL_RANGE, dtype=torch.float32)).double().numpy()

    x_train, _, _, _ = digits_split()
    qm = ml.from_torch(model, calib_x=x_train, normalize=(0.0, digits.PIXEL_RANGE))
    return digits.finish(qm, float_logits, out or digits.output_path(__file__, f"{name}_fpga.py"), name,
                         "PyTorch", f"Digits classifier (8x8 -> Conv {channels} -> MaxPool -> 10)")


if __name__ == "__main__":
    main(channels=int(sys.argv[1]) if len(sys.argv) > 1 else CHANNELS)
