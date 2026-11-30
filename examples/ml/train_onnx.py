# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Iris through ONNX: train in PyTorch, export to ONNX, import the .onnx file, generate siliconize hardware.

    pip install -e '.[ml]'            # torch, onnx, onnxruntime
    python examples/ml/train_onnx.py
    python -m siliconize examples/ml/iris_onnx_fpga.py --board <your-board> --sim

The importer sees only the ONNX file (examples/ml/iris.onnx: Sub, Div, Gemm, Relu, Gemm), the path any framework
that exports ONNX would take. The standardization is part of the exported graph, so the file takes raw features
like the hardware; the importer folds it into the first layer.
"""

import sys
from pathlib import Path

import torch

import siliconize.ml as ml
from siliconize.ml import iris
from siliconize.ml.datasets import iris_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_torch  # noqa: E402


class RawFeatures(torch.nn.Module):
    """The trained network behind its input standardization: takes raw features."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def main(out=None):
    model, (mean, std) = train_torch.train()
    onnx_path = Path(out).with_suffix(".onnx") if out else Path(__file__).resolve().with_name("iris.onnx")
    torch.onnx.export(RawFeatures(model, mean, std).eval(), torch.zeros(1, 4), str(onnx_path),
                      input_names=["features"], output_names=["logits"], dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False, opset_version=13)

    def float_logits(x_raw):
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        return sess.run(None, {"features": x_raw.astype("float32")})[0].astype("float64")

    x_train, _, _, _ = iris_split()
    qm = ml.from_onnx(onnx_path, calib_x=x_train)
    return iris.finish(qm, float_logits, out or iris.output_path(__file__, "iris_onnx_fpga.py"), "iris_onnx", "ONNX")


if __name__ == "__main__":
    main()
