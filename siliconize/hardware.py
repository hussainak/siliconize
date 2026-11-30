# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""``@siliconize.hardware(board=...)``: call your own function and let the FPGA answer when it can.

    import siliconize

    @siliconize.hardware(board="mojo_v3")
    def mac(a: UInt[8], b: UInt[8], c: UInt[16]) -> UInt[17]:
        return a * b + c

    mac(3, 4, 5)                    # on the board when it holds exactly this design, else plain Python
    mac.call_many([(1, 2, 3)])      # many calls, batched and pipelined on the link
    mac.python(3, 4, 5)             # always the original function (the golden model)
    mac.device                      # the open siliconize.device.Device, or None

The first call looks for the board: ``port`` if given, else the serial ports with the board's USB ids
(:func:`siliconize.boards.find_ports`; needs pyserial), and opens it through the Device API
(``siliconize.device.open(target="fpga")``), which checks that the board reports the design hash of this very
function.  If that is not possible, the call runs the plain Python function instead and ONE line on stderr says
why (once per function): no port found, the board holds another design, or a tool is missing.  Nothing is
opened before the first call, and nothing is ever written to the board's flash; a ``bitstream`` is loaded
into the FPGA's RAM before the check, only when you give one.  ``port="sim"`` runs the simulated board.

Differences from calling the plain function: the FPGA path raises ``ValueError`` for an argument outside the
declared type, and a link fault raises (siliconize.host.LinkError), it does not fall back silently.  A stream
design (a generator over ``Stream[T]``) is called with the whole stream and returns the list of outputs, on
the FPGA and on the Python path alike.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import inspect
import sys
import threading
from pathlib import Path

_compiling = threading.local()


@contextlib.contextmanager
def compiling():
    """While siliconize itself imports the program to compile it, ``@hardware`` returns the function unchanged:
    the golden model must be the plain Python function, never a call to a board."""
    _compiling.depth = getattr(_compiling, "depth", 0) + 1
    try:
        yield
    finally:
        _compiling.depth -= 1


class HardwareFunction:
    """The decorated function; see the module docstring."""

    def __init__(self, fn, board: str, port: str | None = None, bitstream: str | Path | None = None):
        from . import boards

        boards.get(board)                       # an unknown board is a mistake now, not at the first call
        functools.update_wrapper(self, fn)
        self.python = fn
        self.board = board
        self.port = port
        self.bitstream = bitstream
        self.device = None                      # the open FPGA Device, or None (not opened yet / fallback)
        self.reason: str | None = None          # why the plain Python function runs, once that is known
        self._python_device = None
        self._lock = threading.Lock()
        self._tried = False
        self._stream = inspect.isgeneratorfunction(inspect.unwrap(fn))
        atexit.register(self.close)

    # -- calls -------------------------------------------------------------------
    def __call__(self, *args):
        if self._stream:
            if len(args) != 1:
                raise TypeError(f"{self.__name__} is a stream design: call it with one iterable of elements")
            return self._target().stream(list(args[0]))
        dev = self._fpga()
        return dev.call(*args) if dev else self.python(*args)

    def call_many(self, arg_list) -> list:
        """The results of many calls, in order (batched and pipelined on the FPGA)."""
        if self._stream:
            raise TypeError(f"{self.__name__} is a stream design: call it with the stream")
        arg_list = [tuple(a) if isinstance(a, (tuple, list)) else (a,) for a in arg_list]
        dev = self._fpga()
        return dev.call_many(arg_list) if dev else [self.python(*a) for a in arg_list]

    def _target(self):
        """Stream designs: the FPGA device, else the Python-target device (same raw element format)."""
        dev = self._fpga()
        if dev:
            return dev
        if self._python_device is None:
            from . import device

            self._python_device = device.open(self._source(), self.python.__name__, target="python")
        return self._python_device

    # -- finding the board -----------------------------------------------------------
    def _source(self) -> Path:
        src = inspect.getsourcefile(inspect.unwrap(self.python))
        if src is None:
            raise ValueError(f"{self.python!r} has no source file; siliconize compiles functions defined in a .py file")
        return Path(src)

    def _fpga(self):
        with self._lock:
            if not self._tried:
                self._tried = True
                self.device, self.reason = self._open()
                if self.device is None:
                    print(f"siliconize: {self.python.__name__}: running as plain Python ({self.reason})",
                          file=sys.stderr)
            return self.device

    def _open(self):
        """(Device, None) for the first reachable port holding this design, else (None, the reason)."""
        from . import boards, device
        from .boards.mojo_loader import LoaderError
        from .host import DesignMismatch, LinkError

        if self.port:
            ports = [self.port]
        else:
            try:
                ports = boards.find_ports(self.board)
            except ImportError:
                return None, "pyserial is not installed, so no port can be searched for; pass port=..."
            if not ports:
                ids = ", ".join(f"{v:04x}:{p:04x}" for v, p in boards.get(self.board).usb_ids)
                return None, (f"no serial port with USB id {ids} found for the {self.board} board" if ids else
                              f"the {self.board} board has no known USB id; pass port=...")
        why = []
        for port in ports:
            try:
                return device.open(self._source(), self.python.__name__, target="fpga", port=port,
                                   board=self.board, bitstream=self.bitstream), None
            except DesignMismatch:
                why.append(f"the board on {port} holds another design")
            except (LinkError, LoaderError, OSError) as exc:
                why.append(f"cannot talk to {port}: {exc}")
            except (ImportError, RuntimeError) as exc:          # a missing tool (pyserial, Verilator, a loader)
                return None, f"a tool is missing: {exc}"
        return None, "; ".join(why)

    def close(self):
        """Close the board (also done at exit); a later call looks for it again."""
        with self._lock:
            dev, self.device, self._tried = self.device, None, False
        if dev:
            dev.close()
        if self._python_device:
            self._python_device.close()
            self._python_device = None

    def __repr__(self):
        return f"<siliconize.hardware {self.python.__name__} on {self.board}>"


def hardware(board: str, port: str | None = None, bitstream: str | Path | None = None):
    """Decorator: calls go to the FPGA board `board` when it holds exactly this design, else to Python (once-only
    notice on stderr).  `port`: the serial port (default: found by the board's USB ids; ``"sim"``: the simulated
    board); `bitstream`: loaded into the FPGA's RAM before the check."""
    def decorate(fn):
        if getattr(_compiling, "depth", 0):
            fn.__siliconize_options__ = dict(getattr(fn, "__siliconize_options__", {}))   # marks it as allowed
            return fn
        return HardwareFunction(fn, board, port, bitstream)

    return decorate
