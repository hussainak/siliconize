# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""pytest plugin: run the same tests against Python, the IR, RTL simulation or a real FPGA.

Registered automatically when siliconize is installed (entry point ``pytest11``); otherwise enable
it with ``pytest -p siliconize.pytest_plugin``.

    def test_add(siliconize_device):
        dev = siliconize_device("examples/add.py")
        assert dev.add(200, 100) == 300

    pytest examples/                                          # target python (default)
    pytest examples/ --siliconize-target sim                      # Verilator RTL simulation
    pytest examples/test_add.py --siliconize-target fpga --siliconize-board <board> \\
           --siliconize-port <serial port> --siliconize-bitstream <bitstream>   # the real board

Paths given to ``siliconize_device`` are resolved against the test file's directory first, then the
current directory.  Devices are opened once per session and shared between tests (a simulator
is built once; a bitstream is loaded once).

On ``fpga`` a board holds one design at a time.  ``--siliconize-bitstream`` may be repeated as
``NAME=PATH`` (NAME = the compiled function) so that each design's tests load their own
bitstream; with a single plain PATH, tests for a second, different design are skipped.  Without
any bitstream the board is assumed to already hold the design under test.  ``--siliconize-port sim``
runs the complete board design (UART wrapper included) in Verilator instead of on hardware.

Before the first call the board must identify the design it holds (its design hash must equal
that of the source under test), so a stale or wrong bitstream fails the test with
:class:`siliconize.host.DesignMismatch` instead of producing bogus mismatches.  ``--siliconize-no-verify``
turns the check off.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from . import device as _device


def pytest_addoption(parser):
    group = parser.getgroup("siliconize")
    group.addoption("--siliconize-target", choices=_device.TARGETS, default="python",
                    help="where siliconize_device runs designs: python (default), ir, sim or fpga")
    group.addoption("--siliconize-port", default=None,
                    help="serial port of the board for --siliconize-target fpga, e.g. /dev/ttyUSB0 or COM3 ('sim': simulated)")
    group.addoption("--siliconize-bitstream", action="append", default=[], metavar="[NAME=]PATH",
                    help="load this bitstream before the fpga tests (repeatable as NAME=PATH per design)")
    group.addoption("--siliconize-board", help="board for --siliconize-target fpga (see siliconize --list-boards)")
    group.addoption("--siliconize-no-verify", action="store_true",
                    help="fpga: run even if the board does not identify the design under test (unsafe)")


def pytest_configure(config):
    if config.getoption("--siliconize-target") == "fpga" and not config.getoption("--siliconize-port"):
        raise pytest.UsageError("--siliconize-target fpga needs --siliconize-port (e.g. /dev/ttyUSB0 or COM3, or 'sim')")
    if config.getoption("--siliconize-target") == "fpga" and not config.getoption("--siliconize-board"):
        raise pytest.UsageError("--siliconize-target fpga needs --siliconize-board (see `python -m siliconize --list-boards`)")


def pytest_report_header(config):
    target = config.getoption("--siliconize-target")
    port = config.getoption("--siliconize-port")
    return f"siliconize target: {target}" + (f" (port {port})" if target == "fpga" else "")


class _Session:
    def __init__(self, config):
        self.target = config.getoption("--siliconize-target")
        self.port = config.getoption("--siliconize-port")
        self.board = config.getoption("--siliconize-board")
        self.verify = not config.getoption("--siliconize-no-verify")
        self.bitstreams: dict[str | None, str] = {}
        for spec in config.getoption("--siliconize-bitstream"):
            name, sep, path = spec.partition("=")
            if sep and not Path(spec).exists():
                self.bitstreams[name] = path
            else:
                self.bitstreams[None] = spec
        self.devices: dict[tuple, _device.Device] = {}
        self.on_board: tuple | None = None      # (path, top) of the design on the real board

    def open(self, source: Path, top: str | None, options: dict):
        key = (str(source), top, tuple(sorted(options.items())))
        if key in self.devices:
            return self.devices[key]
        kwargs = dict(options)
        if self.target == "fpga":
            kwargs.update(port=self.port, board=self.board)
            if not self.verify:
                kwargs["verify"] = False
            if self.port != "sim":
                kwargs["bitstream"] = self._claim_board(source, top)
        dev = _device.open(source, top, target=self.target, **kwargs)
        self.devices[key] = dev
        return dev

    def _claim_board(self, source: Path, top: str | None):
        """Only one design fits on the board: load its bitstream, or skip if we cannot."""
        from .frontend import compile_file

        name = top or compile_file(source, None)[0].name
        design = (str(source), name)
        if self.on_board == design:
            return None
        bit = self.bitstreams.get(name)
        if bit is None and self.on_board is not None and None in self.bitstreams:
            pytest.skip(f"the board holds {self.on_board[1]} (from {self.bitstreams[None]}); "
                        f"pass --siliconize-bitstream {name}=PATH to test {name} too")
        if bit is None:
            bit = self.bitstreams.get(None)
        if self.on_board is not None:     # another design's device holds the port: release it
            for key, dev in list(self.devices.items()):
                if isinstance(dev, _device.FpgaDevice):
                    dev.close()
                    del self.devices[key]
        self.on_board = design
        return bit

    def close(self):
        for dev in self.devices.values():
            dev.close()
        self.devices.clear()


@pytest.fixture(scope="session")
def _siliconize_session(request):
    session = _Session(request.config)
    yield session
    session.close()


@pytest.fixture(scope="session")
def siliconize_target(request) -> str:
    """The target selected with --siliconize-target."""
    return request.config.getoption("--siliconize-target")


@pytest.fixture
def siliconize_device(request, _siliconize_session):
    """Factory: ``siliconize_device(path, top=None, **options)`` -> a :class:`siliconize.device.Device`."""
    here = Path(str(request.node.fspath)).parent

    def opener(source, top: str | None = None, **options):
        path = Path(source)
        if not path.is_absolute():
            path = here / path if (here / path).exists() else Path.cwd() / path
        if not path.exists():
            raise FileNotFoundError(f"siliconize_device: {source} not found next to the test or in {Path.cwd()}")
        if _siliconize_session.target == "sim" or (_siliconize_session.target == "fpga" and _siliconize_session.port == "sim"):
            from .tools import find_verilator

            if find_verilator() is None:
                pytest.skip("Verilator is not installed (pip install verilator)")
        return _siliconize_session.open(path.resolve(), top, options)

    return opener
