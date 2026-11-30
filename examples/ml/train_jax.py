# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Train an Iris classifier (4 -> 8 ReLU -> 3) in plain JAX and turn it into siliconize hardware.

    pip install -e '.[ml]'            # or: pip install 'jax[cpu]'
    python examples/ml/train_jax.py
    python -m siliconize examples/ml/iris_jax_fpga.py --lint --sim --synth spartan6

The model is a pure function ``mlp(params, x)``; siliconize.ml traces it with ``jax.make_jaxpr``.
Deterministic: fixed PRNG key, full-batch Adam written out by hand (no optax needed).
"""

import jax
import jax.numpy as jnp
import numpy as np

import siliconize.ml as ml
from siliconize.ml import iris
from siliconize.ml.datasets import iris_split, standardization


def mlp(params, x):
    h = jax.nn.relu(x @ params["w1"] + params["b1"])
    return h @ params["w2"] + params["b2"]


def init(key, sizes=(4, iris.HIDDEN, 3)):
    params = {}
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
        key, sub = jax.random.split(key)
        bound = 1.0 / np.sqrt(n_in)                       # same scheme as torch.nn.Linear
        params[f"w{i}"] = jax.random.uniform(sub, (n_in, n_out), minval=-bound, maxval=bound)
        key, sub = jax.random.split(key)
        params[f"b{i}"] = jax.random.uniform(sub, (n_out,), minval=-bound, maxval=bound)
    return params


def loss(params, x, y):
    logits = mlp(params, x)
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], axis=1))


def train():
    x_train, y_train, _, _ = iris_split()
    mean, std = standardization(x_train)
    x = jnp.asarray((x_train - mean) / std, dtype=jnp.float32)
    y = jnp.asarray(y_train)
    params = init(jax.random.PRNGKey(iris.SEED))
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, iris.LEARNING_RATE

    @jax.jit
    def step(params, m, v, t):
        g = jax.grad(loss)(params, x, y)
        m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        params = jax.tree_util.tree_map(
            lambda p, m, v: p - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps), params, m, v)
        return params, m, v

    for t in range(1, iris.EPOCHS + 1):
        params, m, v = step(params, m, v, t)
    return params, (mean, std)


def main(out=None):
    params, (mean, std) = train()

    def float_logits(x_raw):
        return np.asarray(mlp(params, jnp.asarray((x_raw - mean) / std, dtype=jnp.float32)))

    x_train, _, _, _ = iris_split()
    qm = ml.from_jax(mlp, params, calib_x=x_train, normalize=(mean, std))
    return iris.finish(qm, float_logits, out or iris.output_path(__file__, "iris_jax_fpga.py"), "iris_jax", "JAX")


if __name__ == "__main__":
    main()
