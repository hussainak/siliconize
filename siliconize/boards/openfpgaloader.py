# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Load a bitstream with openFPGALoader (https://github.com/trabucayre/openFPGALoader), which knows most boards.

The default is volatile: the bitstream goes to the FPGA's configuration SRAM (``-m``) and is gone at the next
power cycle. Only ``flash=True`` writes the board's flash (``-f``).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from .mojo_loader import LoaderError

INSTALL_HINT = ("install openFPGALoader (your package manager, https://trabucayre.github.io/openFPGALoader/guide/install.html, "
                "or `pip install openfpgaloader-cli`)")


def find() -> str | None:
    """The openFPGALoader executable: the system binary, or the pip package's `openfpgaloader-cli`."""
    for name in ("openFPGALoader", "openfpgaloader-cli"):
        found = shutil.which(name) or (str(p) if (p := Path(sys.executable).parent / name).exists() else None)
        if found:
            return found
    return None


def command(exe: str, board_name: str, bitstream, flash: bool = False) -> list[str]:
    """The command line: SRAM (``-m``) unless `flash`."""
    return [exe, "-b", board_name, "-f" if flash else "-m", str(bitstream)]


def load(board_name: str, bitstream, flash: bool = False) -> None:
    exe = find()
    if exe is None:
        raise LoaderError(f"openFPGALoader not found: {INSTALL_HINT}")
    if not Path(bitstream).exists():
        raise LoaderError(f"bitstream {bitstream} does not exist")
    p = subprocess.run(command(exe, board_name, bitstream, flash), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise LoaderError(f"openFPGALoader failed (exit {p.returncode}):\n{p.stdout.strip()[-1500:]}")
