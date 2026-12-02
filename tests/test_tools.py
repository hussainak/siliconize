# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.tools: running the external tools."""

from siliconize import tools


def test_verilator_in_a_folder_with_a_space_is_refused_with_the_reason(tmp_path):
    """The pip package's Perl driver splits such a path (macOS: "~/Library/Application Support/..."), giving an obscure
    "Can't exec" error; siliconize reports the cause and the way out instead of running it."""
    exe = tmp_path / "Application Support" / "bin" / "verilator"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\necho ran\n")
    exe.chmod(0o755)
    code, out = tools._run([str(exe), "--version"], tmp_path)
    assert code != 0 and "ran" not in out
    assert "path contains a space" in out and "iverilog" in out
    assert tools.verilator_path_problem(str(tmp_path / "verilator")) is None
