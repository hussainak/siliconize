# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Alchitry / Embedded Micro Mojo V3 (Xilinx Spartan-6 XC6SLX9-2TQG144) - a board description.

The compiled function is wrapped in the generic UART bridge (:mod:`siliconize.boards.bridge`, link
protocol :mod:`siliconize.boards.protocol`) so a PC can use it through the board's USB port: the
on-board ATmega32U4 forwards USB serial to the FPGA at 500 kbaud.

Mojo specifics, all expressed as data below: the AVR signals it is ready by driving ``cclk``
high (the wrapper waits 1024 cycles), every line shared with the AVR (``avr_rx``, the SPI
lines) stays high-Z until then, and ``avr_rx_busy`` pauses the FPGA's transmitter while the
AVR's receive buffer is full.  The low 8 bits of the first result can be shown on the 8 LEDs
(``leds=True``; off by default).

Pinout from the official Mojo base project (mojo.ucf, embmicro/mojo-base-project); tested on
real hardware by the project (docs/HW_RESULTS.md).
"""

from __future__ import annotations

from ..ir import Graph
from . import bridge
from .spec import Board, Port

BOARD = Board(
    name="mojo_v3", title="Mojo V3", vendor="xilinx", family="spartan6", part="xc6slx9-2-tqg144",
    clock_hz=50_000_000, baud=500_000, bridge="ATmega32U4 (Mojo firmware)", top="mojo_top",
    toolchains=("ise",), iostandard="LVTTL", ready_cycles=1024, tx_hiz_until_ready=True,
    # The AVR firmware (embmicro/mojo-arduino) toggles TX_BUSY once per byte it receives and stops
    # toggling above 1000 buffered bytes (it disables RX above 1020); the official avr_interface.v
    # waits for an edge after every byte. Treating it as a level loses bytes under load.
    busy_mode="toggle_ack",
    synth="spartan6", loader="mojo", hardware_tested=True,
    usb_ids=((0x29DD, 0x8001),),         # "Embedded Micro Mojo V3", as the USB bus of the board in the regression lists it
    # The free header I/O, io0.. in this order: the pins the Mojo IO Shield's LEDs (io_led[0..23]) and DIP switches
    # (io_dip[0..23]) use (pin numbers cross-checked against a community project's mojo.ucf; see NOTICE). Not checked on a board by siliconize: identify a pin on
    # the headers by its package pin (Pnn), see docs/BOARDS.md.
    header=("P97", "P98", "P94", "P95", "P92", "P93", "P87", "P88", "P84", "P85", "P82", "P83", "P80", "P81",
            "P11", "P14", "P15", "P16", "P17", "P21", "P22", "P23", "P24", "P26",
            "P120", "P121", "P118", "P119", "P116", "P117", "P114", "P115", "P112", "P111", "P105", "P104",
            "P102", "P101", "P100", "P99", "P79", "P78", "P75", "P74", "P67", "P66", "P58", "P57"),
    sources=("https://github.com/embmicro/mojo-base-project/blob/master/src/mojo.ucf",
             "https://github.com/gralco/FPGA-Elevator-Project (Mojo IO Shield pins, header I/O)"),
    ports=(
        Port("clk", "clock", ("P56",), comment="50 MHz"),
        Port("rst_n", "reset", ("P38",), active_low=True, comment="reset button, active low"),
        Port("cclk", "ready", ("P70",), comment="high once the AVR is ready"),
        Port("led", "led", ("P134", "P133", "P132", "P131", "P127", "P126", "P124", "P123")),
        Port("spi_miso", "hiz", ("P45",)),
        Port("spi_ss", "unused", ("P48",), tie=1),
        Port("spi_mosi", "unused", ("P44",)),
        Port("spi_sck", "unused", ("P43",)),
        Port("spi_channel", "hiz", ("P46", "P61", "P62", "P65")),
        Port("avr_tx", "uart_rx", ("P55",), comment="AVR Tx => FPGA Rx"),
        Port("avr_rx", "uart_tx", ("P59",), comment="AVR Rx <= FPGA Tx"),
        Port("avr_rx_busy", "uart_busy", ("P39",), comment="AVR byte acknowledge (toggles per byte)"),
    ),
)


def write_files(out, graph: Graph, design_file: str, inputs, outputs, leds: bool = False,
                fifo_depth: int | None = None) -> dict:
    """:func:`bridge.write_files` for the Mojo V3 (used by the benchmarks and the tests)."""
    return bridge.write_files(out, graph, BOARD, design_file, inputs, outputs, leds, fifo_depth)
