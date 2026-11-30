# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Boards as data: what the generic UART-bridge wrapper and the build-flow generators need to know.

A :class:`Board` lists the FPGA (vendor, family, part, package, speed grade), the clock, and
every top-level port of the board wrapper with its package pin(s) and role.  Everything that
is board specific in the generated files comes from here; see docs/BOARDS.md for how to add a
board.

Port roles (exactly one ``clock``, ``uart_rx`` and ``uart_tx``; the rest optional):

``clock``      the oscillator input (``Board.clock_hz``)
``reset``      a reset button (``active_low`` as wired); without one a power-on reset is used
``ready``      an input that must be high for ``Board.ready_cycles`` cycles before the UART
               transmits (the Mojo's ``cclk``: the AVR is ready)
``uart_rx``    serial data into the FPGA (from the USB-UART bridge's TX)
``uart_tx``    serial data out of the FPGA (to the bridge's RX)
``uart_busy``  input, high while the bridge cannot take more bytes (flow control into the PC)
``led``        LEDs (a bus; ``active_low`` as wired), optionally showing the latest result
``hiz``        an output that must never be driven (the wrapper ties it to ``z``)
``unused``     an input the wrapper ignores (declared so its pin is constrained); ``tie`` is the
               value the testbenches drive
``mem_out``    an output to the board's external memory chip (siliconize/boards/sdram.py makes these ports from
               ``Board.memory``; never listed in ``Board.ports``)
``mem_io``     the memory's bidirectional data bus
``gpio``       a free header pin (only made by siliconize/boards/pins.py for the pins of a cycle-level design,
               from ``Board.header``; never listed in ``Board.ports``)
"""

from __future__ import annotations

from dataclasses import dataclass, field

ROLES = ("clock", "reset", "ready", "uart_rx", "uart_tx", "uart_busy", "led", "hiz", "unused", "gpio", "mem_out", "mem_io")


@dataclass(frozen=True)
class Port:
    name: str
    role: str
    pins: tuple[str, ...]                  # package pins, bit 0 first
    iostandard: str | None = None          # None: the board's default
    pull: str | None = None                # "up" / "down" / None
    active_low: bool = False
    tie: int = 0                           # role "unused": value the testbenches drive
    comment: str = ""
    bus: bool | None = None                # declare as [n-1:0] even with one pin (None: if >1 pin)

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"port {self.name}: unknown role {self.role!r}")

    @property
    def width(self) -> int:
        return len(self.pins)

    @property
    def is_bus(self) -> bool:
        return self.width > 1 if self.bus is None else self.bus

    @property
    def direction(self) -> str:
        return "inout" if self.role == "mem_io" else "output" if self.role in ("uart_tx", "led", "hiz", "mem_out") else "input"

    def bits(self):
        """(name in constraints, pin) per bit: name[i] for buses."""
        if not self.is_bus:
            return [(self.name, self.pins[0], None)]
        return [(self.name, p, i) for i, p in enumerate(self.pins)]


@dataclass(frozen=True)
class Memory:
    """A board's external memory (the chip, not a controller): what a controller and a loader need to know.

    ``kind``: ``"sdr_sdram"`` (single data rate SDRAM, controller: siliconize/boards/sdram.py), ``"hyperram"`` or ``"ddr3"``
    (recorded only: no controller).  Timing values are the chip's datasheet minimums in ns (``cas_latency`` in clocks),
    the controller converts them to clock cycles of the board's clock.  ``pins`` maps a signal (``a``, ``ba``, ``dq``,
    ``dqm``, ``cke``, ``cs_n``, ``ras_n``, ``cas_n``, ``we_n``, ``clk``) to the package pins, bit 0 first.
    """
    kind: str
    part: str                              # the chip
    size_bytes: int
    data_width: int
    banks: int = 0
    row_bits: int = 0
    col_bits: int = 0
    cl_tck: tuple[tuple[int, float], ...] = ()   # (CAS latency, shortest clock period in ns it allows), from the datasheet
    datasheet: str = ""                    # URL of the datasheet the values come from
    t_rcd: float = 0.0                     # ns: ACTIVATE to READ/WRITE
    t_rp: float = 0.0                      # PRECHARGE to ACTIVATE
    t_ras: float = 0.0                     # ACTIVATE to PRECHARGE
    t_rfc: float = 0.0                     # AUTO REFRESH to any command
    t_wr: float = 0.0                      # last write data to PRECHARGE
    t_wr_ck: int = 0                       # ... and at least this many clocks
    init_refreshes: int = 2                # AUTO REFRESH commands the power-up sequence needs
    t_init: float = 100_000.0              # power-up wait before the first command
    refresh_ms: float = 64.0               # every row is refreshed within this time ...
    refresh_rows: int = 0                  # ... by this many AUTO REFRESH commands
    iostandard: str | None = None
    pins: dict = field(default_factory=dict)
    sources: tuple[str, ...] = ()
    notes: str = ""

    def cas_latency(self, clock_hz: int) -> int:
        """The smallest CAS latency whose minimum clock period (datasheet) the clock respects."""
        period = 1e9 / clock_hz
        ok = [cl for cl, tck in self.cl_tck if period >= tck - 1e-9]
        if not ok:
            raise ValueError(f"{self.part}: no CAS latency allows a {period:.1f} ns clock")
        return min(ok)

    @property
    def controller(self) -> bool:
        return self.kind == "sdr_sdram" and bool(self.pins)


@dataclass(frozen=True)
class Board:
    name: str                              # registry key, e.g. "icebreaker"
    title: str                             # e.g. "1BitSquared iCEBreaker"
    vendor: str                            # xilinx, lattice, gowin, intel, microchip
    family: str                            # e.g. spartan6, artix7, ice40, ecp5, gw1n, max10
    part: str                              # the vendor's full part number
    clock_hz: int
    ports: tuple[Port, ...]
    baud: int = 115_200
    bridge: str = "USB-UART"               # what sits between the PC and the FPGA's UART pins
    top: str = "siliconize_top"                # module name of the board wrapper
    toolchains: tuple[str, ...] = ()       # build flows, first = default (see siliconize.vendors.flows)
    iostandard: str | None = None          # default I/O standard of the ports
    ready_cycles: int = 1024               # role "ready": cycles high before the UART is used
    fifo_depth: int = 64                   # default FIFO depth (= host credit); FIFOs are LUT/FF RAM
    tx_hiz_until_ready: bool = False       # the TX pin floats until `ready` (shared with the bridge)
    # How the uart_busy line works: "level" = high while the bridge can't take bytes;
    # "toggle_ack" = the bridge toggles it once per byte it accepts and stops toggling when its
    # buffer is nearly full (the Mojo's AVR firmware); the FPGA waits for an edge after each byte.
    busy_mode: str = "level"
    device: dict = field(default_factory=dict)   # toolchain-specific device names (nextpnr etc.)
    synth: str | None = None               # siliconize.tools.SYNTH_TARGETS key for --synth
    loader: str | None = None              # how siliconize loads a bitstream: "mojo", "openfpgaloader:<board name>", or None
    header: tuple[str, ...] = ()           # package pins of the free header I/O, in order: the cycle-level designs'
    #                                        pins ``io0``, ``io1`` ... (siliconize/boards/pins.py)
    sources: tuple[str, ...] = ()          # where the pinout comes from
    notes: str = ""                        # caveats (unconfirmed details, missing hardware tests)
    hardware_tested: bool = False          # has siliconize been run on a real one?
    memory: Memory | None = None           # external memory on the board (None: none; the Mojo V3 has none)
    usb_ids: tuple[tuple[int, int], ...] = ()   # USB (vendor id, product id) of the serial bridge, for port discovery
    #                                        (siliconize.boards.find_ports); () = unknown, then pass the port explicitly

    def __post_init__(self):
        roles = [p.role for p in self.ports]
        for r in ("clock", "uart_rx", "uart_tx"):
            if roles.count(r) != 1:
                raise ValueError(f"board {self.name}: needs exactly one {r} port")
        for r in ("reset", "ready", "uart_busy", "led"):
            if roles.count(r) > 1:
                raise ValueError(f"board {self.name}: at most one {r} port")
        if self.busy_mode not in ("level", "toggle_ack"):
            raise ValueError(f"board {self.name}: busy_mode must be 'level' or 'toggle_ack'")
        if self.tx_hiz_until_ready and "ready" not in roles:
            raise ValueError(f"board {self.name}: tx_hiz_until_ready needs a ready port")
        seen = set()
        for p in self.ports:
            if p.name in seen:
                raise ValueError(f"board {self.name}: duplicate port {p.name}")
            seen.add(p.name)

    def port(self, role: str) -> Port | None:
        for p in self.ports:
            if p.role == role:
                return p
        return None

    def ports_with(self, role: str) -> list[Port]:
        return [p for p in self.ports if p.role == role]

    @property
    def clks_per_bit(self) -> int:
        return round(self.clock_hz / self.baud)

    @property
    def baud_error(self) -> float:
        """Relative error of the generated bit time (the wrapper accepts at most 1%)."""
        return abs(self.clock_hz / self.clks_per_bit - self.baud) / self.baud

    def iostd(self, p: Port) -> str | None:
        return p.iostandard or self.iostandard
