# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Ordinary pytest tests for examples/neuron.py that run unchanged on every target.

    pytest examples/test_neuron.py --siliconize-target sim
"""

import pytest

from siliconize.device import check_against_python

from neuron import BIASES, WEIGHTS  # noqa: E402 - the example module itself (pytest puts examples/ on sys.path)


@pytest.fixture
def dev(siliconize_device):
    return siliconize_device("neuron.py")


def expected(xs):
    """An independent restatement of the layer: dot product + bias, then ReLU."""
    return tuple(max(0, b + sum(w * x for w, x in zip(ws, xs))) for ws, b in zip(WEIGHTS, BIASES))


def test_two_results_come_back_as_a_tuple(dev):
    assert dev.layer(10, -3, 7, 100) == expected((10, -3, 7, 100))
    assert isinstance(dev.layer(0, 0, 0, 0), tuple)


def test_relu_clips_negative_sums(dev):
    assert dev.layer(-128, 127, -128, -128) == (0, expected((-128, 127, -128, -128))[1])


@pytest.mark.parametrize("xs", [(0, 0, 0, 0), (127, 127, 127, 127), (-128, -128, -128, -128), (1, -1, 1, -1)])
def test_corners(dev, xs):
    assert dev.layer(*xs) == expected(xs)


def test_batch(dev):
    batch = [(i, -i, i // 2, 3 - i) for i in range(-60, 60)]
    assert dev.call_many(batch) == [expected(xs) for xs in batch]


def test_rejects_out_of_range_arguments(dev):
    with pytest.raises(ValueError):
        dev.layer(128, 0, 0, 0)


def test_matches_python_on_golden_vectors(dev):
    assert check_against_python(dev, count=1000) > 0
