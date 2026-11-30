# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Train an Iris classifier (4 -> 8 ReLU -> 3) in PyTorch and turn it into siliconize hardware.

    pip install -e '.[ml]'            # or: pip install torch --index-url https://download.pytorch.org/whl/cpu
    python examples/ml/train_torch.py
    python -m siliconize examples/ml/iris_torch_fpga.py --lint --sim --synth spartan6

Deterministic: fixed seed, full-batch training, single thread.
"""

import torch
from torch import nn

import siliconize.ml as ml
from siliconize.ml import iris
from siliconize.ml.datasets import iris_split, standardization


def train():
    torch.manual_seed(iris.SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    x_train, y_train, _, _ = iris_split()
    mean, std = standardization(x_train)
    xs = torch.tensor((x_train - mean) / std, dtype=torch.float32)
    ys = torch.tensor(y_train)
    model = nn.Sequential(nn.Linear(4, iris.HIDDEN), nn.ReLU(), nn.Linear(iris.HIDDEN, 3))
    opt = torch.optim.Adam(model.parameters(), lr=iris.LEARNING_RATE)
    for _ in range(iris.EPOCHS):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(xs), ys)
        loss.backward()
        opt.step()
    return model.eval(), (mean, std)


def main(out=None):
    model, (mean, std) = train()

    def float_logits(x_raw):
        with torch.no_grad():
            return model(torch.tensor((x_raw - mean) / std, dtype=torch.float32)).double().numpy()

    x_train, _, _, _ = iris_split()
    qm = ml.from_torch(model, calib_x=x_train, normalize=(mean, std))
    return iris.finish(qm, float_logits, out or iris.output_path(__file__, "iris_torch_fpga.py"), "iris_torch", "PyTorch")


if __name__ == "__main__":
    main()
