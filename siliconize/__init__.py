# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize: compile Python functions to synthesizable Verilog for FPGAs."""

__version__ = "0.10.0"

from .types import Array, ArrayType, Bool, HWType, SInt, UInt  # noqa: E402
from .fixed import Fixed, FixedPoint, FixedType, SFixed, UFixed, saturate, wrap  # noqa: E402
from .floats import BFloat16, Float, Float8E4M3FN, Float8E5M2, Float16, Float32, Float64, FloatType, exp  # noqa: E402
from .scheduling import schedule, share  # noqa: E402
from .stream import Stream  # noqa: E402
from .cycle import In, OpenDrain, Out, clock_hz  # noqa: E402
from .procs import Channel, get, put  # noqa: E402  (concurrent processes)
from .np_lower import NDArray  # noqa: E402  (NumPy itself is only imported by programs that use it)
from .hardware import hardware  # noqa: E402  (@siliconize.hardware(board=...))
from .api import compile  # noqa: E402,A004  siliconize.compile(fn, example_args=...)

__all__ = ["UInt", "SInt", "Bool", "HWType", "Array", "ArrayType", "SFixed", "UFixed", "Fixed", "FixedType",
           "FixedPoint", "Float", "FloatType", "Float16", "BFloat16", "Float32", "Float64", "Float8E5M2", "Float8E4M3FN", "exp", "saturate", "wrap", "schedule", "share", "Stream", "In", "Out", "OpenDrain", "clock_hz", "Channel", "put", "get", "NDArray", "compile", "hardware", "__version__"]
