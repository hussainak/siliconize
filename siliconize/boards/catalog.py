# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Board descriptions beyond the Mojo V3.

Every pin below was copied from the source cited in the board's ``sources`` (the vendor's or
the board project's own constraint files).  None of these boards has been run with siliconize on
real hardware (``hardware_tested=False``): their open-source flows are run to a bitstream by the
test suite, and their wrappers are simulated, but the pin assignments and UART bridges are only
as right as the cited files.  Details we could not confirm are listed in ``notes``.

All of them use the generic bridge at 115200 baud (supported by every USB-UART bridge and
pyserial), no flow-control line (the bridges' FIFOs drain to USB far faster than 115200 baud)
and a power-on reset (buttons are left alone unless they are a dedicated reset).
"""

from __future__ import annotations

from .spec import Board, Port

# `loader="openfpgaloader:<name>"`: the board name openFPGALoader's `-b` takes (see siliconize/boards/openfpgaloader.py).
# `usb_ids`: the USB (vendor, product) of the board's serial bridge, used to find its port. Only the Mojo's is
# read from a real board (see mojo_v3.py); the FTDI ones are the chips' default ids from the FTDI datasheets and
# the boards' schematics, UNVERIFIED on the boards themselves (a board can carry a custom id; then pass the port).
# None of the names has been checked against an installed openFPGALoader (it was not available where this was
# written): they are from its documentation as remembered. Check yours with `openFPGALoader --list-boards`.

ICEBREAKER = Board(
    name="icebreaker", title="1BitSquared iCEBreaker", vendor="lattice", family="ice40", part="iCE40UP5K-SG48",
    clock_hz=12_000_000, bridge="FTDI FT2232H (channel B)", toolchains=("icestorm", "radiant"), fifo_depth=8,
    device={"nextpnr-ice40": ["--up5k", "--package", "sg48"], "yosys": "-dsp",
            "radiant": {"part": "iCE40UP5K-SG48I", "performance": "High-Performance_1.2V"}},
    synth="ice40",
    loader="openfpgaloader:icebreaker", usb_ids=((0x0403, 0x6010),),   # FT2232H, unverified
    sources=("https://github.com/icebreaker-fpga/icebreaker-verilog-examples/blob/main/icebreaker/icebreaker.pcf",
             "https://github.com/litex-hub/litex-boards/blob/master/litex_boards/platforms/icebreaker.py"),
    notes="LEDs are the two on the main board (LEDR_N, LEDG_N; active low). BTN_N is not used as a reset.",
    ports=(
        Port("CLK", "clock", ("35",), comment="12 MHz"),
        Port("RX", "uart_rx", ("6",), comment="FTDI TX => FPGA Rx"),
        Port("TX", "uart_tx", ("9",), comment="FTDI RX <= FPGA Tx"),
        Port("LED_N", "led", ("11", "37"), active_low=True, comment="LEDR_N, LEDG_N"),
    ),
)


def _ulx3s(size: str) -> Board:
    return Board(
        name=f"ulx3s_{size}f", title=f"Radiona ULX3S ({size}F)", vendor="lattice", family="ecp5",
        part=f"LFE5U-{size}F-6BG381C", clock_hz=25_000_000, bridge="FTDI FT231X", iostandard="LVCMOS33",
        toolchains=("trellis", "diamond"),
        device={"nextpnr-ecp5": [f"--{size}k", "--package", "CABGA381", "--speed", "6"],
                "diamond": f"LFE5U-{size}F-6BG381C"},
        synth="ecp5",
    loader="openfpgaloader:ulx3s", usb_ids=((0x0403, 0x6015),),     # FT231X, unverified
        sources=("https://github.com/emard/ulx3s/blob/master/doc/constraints/ulx3s_v20.lpf",),
        notes="Pins from ulx3s_v20.lpf (board revision 3.0.x). The 12F is built as the 25k die by nextpnr, as "
              "the ULX3S project does.",
        ports=(
            Port("clk_25mhz", "clock", ("G2",), comment="25 MHz"),
            Port("ftdi_txd", "uart_rx", ("M1",), pull="up", comment="FTDI TX => FPGA Rx"),
            Port("ftdi_rxd", "uart_tx", ("L4",), pull="up", comment="FTDI RX <= FPGA Tx"),
            Port("led", "led", ("B2", "C2", "C1", "D2", "D1", "E2", "E1", "H3")),
        ),
    )


TANGNANO9K = Board(
    name="tangnano9k", title="Sipeed Tang Nano 9K", vendor="gowin", family="gw1n", part="GW1NR-LV9QN88PC6/I5",
    clock_hz=27_000_000, bridge="BL702 (USB-JTAG/UART)", toolchains=("apicula", "gowin"),
    device={"gowin_part": "GW1NR-LV9QN88PC6/I5", "gowin_family": "GW1N-9C", "gowin_version": "C"},
    synth="gowin",
    loader="openfpgaloader:tangnano9k", usb_ids=((0x0403, 0x6010),),  # BL702 emulating an FT2232, unverified
    sources=("https://wiki.sipeed.com/hardware/zh/tang/Tang-Nano-9K/examples/lushaylabs/2_debugging_uart/"
             "debugging_uart.html",
             "https://github.com/litex-hub/litex-boards/blob/master/litex_boards/platforms/sipeed_tang_nano_9k.py"),
    notes="uart_rx = pin 18 and uart_tx = pin 17 as in both sources' constraint files and code (the Sipeed "
          "page's prose says the opposite). LEDs are on a 1.8 V bank (LVCMOS18), active low.",
    ports=(
        Port("clk", "clock", ("52",), iostandard="LVCMOS33", comment="27 MHz"),
        Port("uart_rx", "uart_rx", ("18",), iostandard="LVCMOS33", comment="BL702 TX => FPGA Rx"),
        Port("uart_tx", "uart_tx", ("17",), iostandard="LVCMOS33", comment="BL702 RX <= FPGA Tx"),
        Port("led", "led", ("10", "11", "13", "14", "15", "16"), iostandard="LVCMOS18", active_low=True),
    ),
)

_XC7 = {"xdc_properties": {"CONFIG_VOLTAGE": "3.3", "CFGBVS": "VCCO"}}

ARTY_A7_35 = Board(
    name="arty_a7_35", title="Digilent Arty A7-35T", vendor="xilinx", family="artix7", part="xc7a35ticsg324-1L",
    clock_hz=100_000_000, bridge="FTDI FT2232HQ", iostandard="LVCMOS33", toolchains=("vivado",),
    device=_XC7, synth="xilinx7", loader="openfpgaloader:arty_a7_35t", usb_ids=((0x0403, 0x6010),),  # FT2232HQ, unverified
    sources=("https://github.com/Digilent/digilent-xdc/blob/master/Arty-A7-35-Master.xdc",
             "https://github.com/litex-hub/litex-boards/blob/master/litex_boards/platforms/digilent_arty.py"),
    notes="ck_rst (C2) is the board's CPU reset button, active low.",
    ports=(
        Port("CLK100MHZ", "clock", ("E3",), comment="100 MHz"),
        Port("ck_rst", "reset", ("C2",), active_low=True, comment="reset button, active low"),
        Port("uart_txd_in", "uart_rx", ("A9",), comment="FTDI TX => FPGA Rx"),
        Port("uart_rxd_out", "uart_tx", ("D10",), comment="FTDI RX <= FPGA Tx"),
        Port("led", "led", ("H5", "J5", "T9", "T10")),
    ),
)

BASYS3 = Board(
    name="basys3", title="Digilent Basys 3", vendor="xilinx", family="artix7", part="xc7a35tcpg236-1",
    clock_hz=100_000_000, bridge="FTDI FT2232HQ", iostandard="LVCMOS33", toolchains=("vivado",),
    device=_XC7, synth="xilinx7", loader="openfpgaloader:basys3", usb_ids=((0x0403, 0x6010),),  # FT2232HQ, unverified
    sources=("https://github.com/Digilent/digilent-xdc/blob/master/Basys-3-Master.xdc",),
    ports=(
        Port("clk", "clock", ("W5",), comment="100 MHz"),
        Port("RsRx", "uart_rx", ("B18",), comment="FTDI TX => FPGA Rx"),
        Port("RsTx", "uart_tx", ("A18",), comment="FTDI RX <= FPGA Tx"),
        Port("led", "led", ("U16", "E19", "U19", "V19", "W18", "U15", "U14", "V14")),
    ),
)

MAX1000 = Board(
    name="max1000", title="Trenz/Arrow MAX1000 (10M08)", vendor="intel", family="max10", part="10M08SAU169C8G",
    clock_hz=12_000_000, bridge="FTDI FT2232H (Arrow USB Blaster + UART)", iostandard="3.3-V LVTTL",
    toolchains=("quartus",), device={"quartus": {"family": "MAX 10"}}, synth=None, loader="openfpgaloader:max1000",
    usb_ids=((0x0403, 0x6010),),  # FT2232H, unverified
    sources=("https://github.com/litex-hub/litex-boards/blob/master/litex_boards/platforms/trenz_max1000.py",
             "Arrow MAX1000 user guide (CLK12M = PIN_H6, LED[0..7] = A8 A9 A11 A10 B10 C9 C10 D8)"),
    notes="UART pins (FPGA Tx = B4, FPGA Rx = A4) are from the LiteX platform only; we could not check them "
          "against Trenz's schematic. LED polarity is not confirmed (assumed active high).",
    ports=(
        Port("CLK12M", "clock", ("H6",), comment="12 MHz"),
        Port("uart_rx", "uart_rx", ("A4",), comment="FTDI TX => FPGA Rx"),
        Port("uart_tx", "uart_tx", ("B4",), comment="FTDI RX <= FPGA Tx"),
        Port("led", "led", ("A8", "A9", "A11", "A10", "B10", "C9", "C10", "D8")),
    ),
)

BOARDS = [ICEBREAKER, *[_ulx3s(s) for s in ("12", "25", "45", "85")], TANGNANO9K, ARTY_A7_35, BASYS3, MAX1000]
