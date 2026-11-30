# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Generate everything needed to run the RV32I CPU on a board.

    python benchmarks/riscv/build_board.py [PROGRAM [outdir]]     # default: sort_signed, build/riscv

compiles ``rv32i_rom`` with the named test program (see programs.py) as its ROM and writes the
design, the UART wrapper, constraints, ``build_ise.sh``, the board testbench and the host layout
with golden vectors (the program stopped after several cycle bounds; expected values come from
running rv32i.py as Python). The program is a ROM because the wrapper's frame FIFOs would otherwise
hold 130-byte frames, which does not route on the XC6SLX9 (see README.md).
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import programs  # noqa: E402
import rv32i  # noqa: E402

from siliconize.boards import mojo_v3  # noqa: E402
from siliconize.frontend import compile_file  # noqa: E402
from siliconize.testbench import golden_outputs, vector_file  # noqa: E402
from siliconize.verilog import emit_verilog  # noqa: E402

CYCLE_BOUNDS = [1, 3, 20, 100]     # extra runs cut short, besides the program's own bound


def rom_source(words):
    """The text of rv32i.py with its ROM set to `words`."""
    text, n = re.subn(r"^ROM = .*$", f"ROM = {list(words)}", Path(rv32i.__file__).read_text(), flags=re.M)
    assert n == 1
    return text


def main(argv):
    program = {p.name: p for p in programs.PROGRAMS + programs.EXTRA}[argv[1] if len(argv) > 1 else "sort_signed"]
    out = Path(argv[2] if len(argv) > 2 else "build/riscv")
    out.mkdir(parents=True, exist_ok=True)
    (out / "rv32i.py").write_text(rom_source(programs.image(program.source, rv32i.PROG_WORDS)))
    graph, compiler = compile_file(out / "rv32i.py", "rv32i_rom")
    inputs = [(b,) for b in [program.max_cycles, *CYCLE_BOUNDS]]
    outputs = golden_outputs(compiler.module.rv32i_rom, graph, inputs)
    (out / "rv32i_rom.v").write_text(emit_verilog(graph))
    (out / "rv32i_rom_vectors.hex").write_text(vector_file(graph, inputs, outputs))
    files = mojo_v3.write_files(out, graph, "rv32i_rom.v", inputs, outputs)
    print(f"{program.name}: wrote {out}/{files['wrapper']}, {files['script']}, {files['layout']} "
          f"(design hash {files['design_hash']})")
    print(f"next: (cd {out} && ./build_ise.sh) && "
          f"python -m siliconize.host {out}/{files['layout']} --port <port> (after loading the bitstream)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
