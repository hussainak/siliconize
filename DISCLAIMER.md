# Disclaimer

Please read this before generating a design or loading anything onto hardware.

## No warranty

siliconize is provided **"AS IS", without warranty of any kind**, express or implied, including
but not limited to the warranties of merchantability, fitness for a particular purpose and
non-infringement. See the Apache License 2.0 (`LICENSE`), sections 7 and 8, which govern this
software. In no event shall the authors or contributors be liable for any claim, damages or other
liability arising from the use of the software or of anything it generates.

## Generated designs may be wrong

siliconize checks its output against the Python function it came from (RTL simulation, netlist
simulation, and optionally a real board), but **passing verification is not a guarantee** of
correctness. Compilers, synthesis tools and simulators have bugs (a real miscompilation in a vendor
synthesizer was found while building this project), tests cover finite sets of inputs, and a
design that passes on one device, tool version or clock may fail on another. Generated Verilog,
testbenches, constraints, build scripts and bitstreams may be incorrect. Review and test what you
intend to use.

## Hardware: your own risk

Loading a bitstream onto hardware is **at your own risk**. Wrong pin assignments, wrong I/O
standards or voltages, contention on shared pins and faulty constraints can **damage boards,
attached circuits or your computer**. The pin data for each supported board was copied from public
sources and is not verified for every board (see `docs/BOARDS.md`: most boards have never been run
by the project). Check every constraint file against your board's documentation and schematic before
you program it or connect anything to its pins. Use only the loader and programmer procedures
documented by your board's vendor.

## Not for safety-critical use

siliconize and the designs it generates must **not** be used in safety-critical, medical,
automotive, aerospace, nuclear, or life-support applications, or anywhere that a failure could
cause injury, death or serious property or environmental damage. It has not been certified or
qualified for any such use.

## Trademarks

Xilinx, ISE, Spartan, Artix, Vivado, AMD, Intel, Quartus, MAX, Cyclone, Lattice, iCE40, ECP5,
Diamond, Radiant, Gowin, Microchip, PolarFire, Libero, Digilent, Arty, Basys, Alchitry, Mojo,
iCEBreaker, ULX3S, Tang Nano, Sipeed, Trenz, Arrow, and other product and company names are
trademarks or registered trademarks of their respective owners. Their use here only identifies
compatible products. There is **no affiliation with, or endorsement by,** any of these companies
or projects.

## Third-party tools

siliconize does not bundle or redistribute any of the following. They are installed separately by
you and are used under their own licences, which you must accept and comply with. The list
describes what siliconize can call; licences are given for orientation and may change, so check each
project.

| Tool | Used for | Licence (see the project) |
|---|---|---|
| Yosys (also as the `yowasp-yosys` package) | synthesis, netlist simulation models | ISC |
| Verilator | lint and simulation | LGPL-3.0-only or Artistic-2.0 |
| Icarus Verilog | simulation | GPL-2.0-or-later (tool); output is not covered |
| nextpnr, Project IceStorm, Project Trellis, Apycula (as `yowasp-*` and `apycula` packages or native) | open-source place and route and bitstream flows for iCE40, ECP5 and Gowin | ISC / MIT |
| pyserial | serial link to boards | BSD-3-Clause |
| NumPy, scikit-learn | optional inputs and examples | BSD-3-Clause |
| PyTorch, TensorFlow/Keras/TFLite, JAX, ONNX, ONNX Runtime, safetensors, XGBoost, LightGBM | optional model importers | BSD-style, Apache-2.0, MIT (per project) |
| pytest, pytest-xdist, pytest-split, pytest-testmon, pycryptodome | tests | MIT, MIT, MIT, MIT, BSD-2-Clause |
| Xilinx ISE, AMD Vivado, Intel Quartus, Lattice Radiant and Diamond, Gowin EDA, Microchip Libero | optional vendor flows | proprietary, under the vendor's licence agreement |
| AMD Vivado simulation models (`data/verilog/src/unisims`, `glbl.v`) | `--netlist vivado` compiles them with Icarus Verilog at run time; siliconize copies none of them | AMD's licence for the Vivado installation (the free Basic-tier licence covers the Artix-7 35T used here) |
| Intel Quartus simulation models (`eda/sim_lib`) | `--netlist quartus` compiles them with Icarus Verilog at run time; siliconize copies none of them, and adds two pass-through stand-ins for encrypted I/O buffer models | Intel's licence for the Quartus installation |
| Docker images containing vendor tools (the ISE flow can use a community image) | running ISE without a native install | the image's and the vendor's terms; you are responsible for having the right to use them |
| openFPGALoader | loading bitstreams into volatile memory (called by siliconize for boards that use it) | Apache-2.0 |

Generated files may be used under the terms you choose, but the vendor tools' licences may limit what you
can do with their reports and bitstreams.

## Models from untrusted sources

Importing a model file means parsing data produced by someone else. Do so **at your own risk** and
only from sources you trust. siliconize refuses whole-model Python pickles (a pickle can execute
arbitrary code when loaded); weights files such as `.safetensors` are read as data. Framework
libraries that siliconize calls to read other formats have their own security properties.
