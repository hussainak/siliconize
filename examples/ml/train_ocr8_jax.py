# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Train the digits CNN of train_ocr8_torch.py in plain JAX (flax-style, channels last) and turn it into hardware.

    pip install -e '.[ml]'            # or: pip install 'jax[cpu]' scikit-learn
    python examples/ml/train_ocr8_jax.py
    python -m siliconize examples/ml/ocr8_jax_fpga.py --board <your-board> --sim

The network is ``lax.conv_general_dilated`` (1 -> 3, 3x3, NHWC/HWIO) -> ReLU -> max pooling by ``lax.reduce_window``
-> flatten -> Dense(27 -> 10), the same as the PyTorch example; siliconize.ml traces ``cnn(params, x)`` with
``jax.make_jaxpr``. The feature map is channels last, so the flattened columns are reordered to the graph's
(C, H, W) order on import. Deterministic: fixed PRNG key and shuffle, mini-batch Adam written out by hand (no optax).
The model sees pixel / 16; the division is folded into the convolution, so the hardware takes the raw 0..16 pixels.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import siliconize.ml as ml
from siliconize.ml import digits
from siliconize.ml.datasets import digits_split

CHANNELS = 3


def cnn(params, x):
    x = x.reshape(-1, 8, 8, 1)                                                       # a row is the 8x8 image
    y = lax.conv_general_dilated(x, params["conv_w"], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC"))
    y = jax.nn.relu(y + params["conv_b"])
    y = lax.reduce_window(y, -jnp.inf, lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")
    return y.reshape(y.shape[0], -1) @ params["dense_w"] + params["dense_b"]


def init(key):
    def uniform(key, shape, fan_in):                  # same scheme as torch.nn.Conv2d / Linear
        bound = 1.0 / np.sqrt(fan_in)
        return jax.random.uniform(key, shape, minval=-bound, maxval=bound)

    k = jax.random.split(key, 4)
    return {"conv_w": uniform(k[0], (3, 3, 1, CHANNELS), 9), "conv_b": uniform(k[1], (CHANNELS,), 9),
            "dense_w": uniform(k[2], (9 * CHANNELS, 10), 9 * CHANNELS), "dense_b": uniform(k[3], (10,), 9 * CHANNELS)}


def loss(params, x, y):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(cnn(params, x)), y[:, None], axis=1))


def train():
    x_train, y_train, _, _ = digits_split()
    xs = jnp.asarray(x_train / digits.PIXEL_RANGE, dtype=jnp.float32)
    ys = jnp.asarray(y_train)
    params = init(jax.random.PRNGKey(digits.SEED))
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, digits.LEARNING_RATE

    @jax.jit
    def step(params, m, v, t, x, y):
        g = jax.grad(loss)(params, x, y)
        m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        params = jax.tree_util.tree_map(
            lambda p, m, v: p - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps), params, m, v)
        return params, m, v

    shuffle, t = np.random.RandomState(digits.SEED), 0
    for _ in range(digits.EPOCHS):
        order = shuffle.permutation(len(xs))
        for i in range(0, len(xs), digits.BATCH):
            t += 1
            batch = order[i:i + digits.BATCH]
            params, m, v = step(params, m, v, t, xs[batch], ys[batch])
    return params


def main(out=None):
    params = train()

    def float_logits(x_raw):
        return np.asarray(cnn(params, jnp.asarray(x_raw / digits.PIXEL_RANGE, dtype=jnp.float32)), dtype=np.float64)

    x_train, _, _, _ = digits_split()
    qm = ml.from_jax(cnn, params, calib_x=x_train, normalize=(0.0, digits.PIXEL_RANGE))
    return digits.finish(qm, float_logits, out or digits.output_path(__file__, "ocr8_jax_fpga.py"), "ocr8_jax",
                         "JAX", "Digits classifier (8x8 -> Conv 3 -> MaxPool -> 10)")


if __name__ == "__main__":
    main()
