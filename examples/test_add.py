# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Ordinary pytest tests for examples/add.py that run unchanged on every target.

    pytest examples/test_add.py                               # the Python function itself
    pytest examples/test_add.py --siliconize-target ir            # the compiler's dataflow graph
    pytest examples/test_add.py --siliconize-target sim           # the generated Verilog (Verilator)
    pytest examples/test_add.py --siliconize-target fpga --siliconize-port <port>
"""

import pytest

from siliconize.device import check_against_python


@pytest.fixture
def dev(siliconize_device):
    return siliconize_device("add.py")


def test_add_small(dev):
    assert dev.add(2, 3) == 5


def test_add_carries_into_the_ninth_bit(dev):
    assert dev.add(200, 100) == 300
    assert dev.add(255, 255) == 510


def test_many_calls_at_once(dev):
    pairs = [(a, 255 - a) for a in range(256)]
    assert dev.call_many(pairs) == [255] * 256


def test_rejects_out_of_range_arguments(dev):
    with pytest.raises(ValueError):
        dev.add(256, 0)
    with pytest.raises(ValueError):
        dev.add(-1, 0)


def test_matches_python_on_golden_vectors(dev):
    # 65536 possible inputs: every one of them on python/ir/sim, a spread-out 2000 on the board
    count = 2000 if dev.target == "fpga" else 70000
    assert check_against_python(dev, count=count) > 0
