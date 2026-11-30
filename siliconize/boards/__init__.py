# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Board registry: ``siliconize.boards.get("icebreaker")``, ``siliconize.boards.names()``.

Boards are data (:class:`siliconize.boards.spec.Board`); see docs/BOARDS.md for how to add one.
"""

from __future__ import annotations

from .spec import Board, Port  # noqa: F401


def _registry() -> dict[str, Board]:
    from . import catalog, mojo_v3

    return {b.name: b for b in [mojo_v3.BOARD, *catalog.BOARDS]}


def names() -> list[str]:
    return list(_registry())


def get(name: str | Board) -> Board:
    if isinstance(name, Board):
        return name
    reg = _registry()
    if name not in reg:
        raise ValueError(f"unknown board {name!r}; known boards: {', '.join(reg)}")
    return reg[name]


def describe(b: Board) -> str:
    from ..vendors import flows

    tcs = ", ".join(f"{t}{'' if t in flows.TESTED else ' (untested)'}" for t in b.toolchains)
    hw = "run on real hardware" if b.hardware_tested else "not run on real hardware yet"
    return f"{b.name:<12} {b.title} - {b.part}, {b.clock_hz / 1e6:g} MHz, {b.baud} baud via {b.bridge}; " \
           f"flows: {tcs}; {hw}"


def load_bitstream(board: str | Board, bitstream, port: str | None = None, flash: bool = False, progress=None) -> None:
    """Load a bitstream into the board's FPGA with the board's loader: the Mojo's own (serial `port`) or
    openFPGALoader. Volatile (RAM/SRAM) unless `flash`."""
    b = get(board)
    if b.loader == "mojo":
        from . import mojo_loader

        mojo_loader.load(bitstream, port, flash=flash, progress=progress)
        return
    if b.loader and b.loader.startswith("openfpgaloader:"):
        from . import openfpgaloader

        openfpgaloader.load(b.loader.split(":", 1)[1], bitstream, flash=flash)
        return
    raise NotImplementedError(
        f"siliconize has no loader for the {b.title}; load the bitstream with the vendor's programmer or "
        "openFPGALoader / iceprog / ecpprog first, then run without a bitstream (the board's design identity is "
        "still checked)")


def find_ports(board: str | Board) -> list[str]:
    """Serial ports whose USB (vendor, product) id is one of the board's ``usb_ids``, sorted by name.

    Needs pyserial (``ImportError`` without it).  Only those ports are listed, never the others on the machine; a
    board whose ids are unknown (``usb_ids == ()``) has none, so its port must be given explicitly."""
    from serial.tools import list_ports

    ids = set(get(board).usb_ids)
    return sorted(p.device for p in list_ports.comports() if (p.vid, p.pid) in ids)
