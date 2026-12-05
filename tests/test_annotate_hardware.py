# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""M15.3: ``siliconize.annotate`` adds the bare ``@siliconize.hardware`` decorator (and ``import siliconize``) to the
proposed edits, refuses with the REAL reason (checked before compiling), and sends the rules of a hardware function
with every refusal (docs/SERVICE_PROTOCOL.md)."""

from __future__ import annotations

import pytest

from siliconize.annotate import RULES, propose_signature

from .test_annotate import annotated


@pytest.fixture
def prop(tmp_path):
    def run(text: str, top: str, given=None, **kw):
        path = tmp_path / "prog.py"
        path.write_text(text)
        return propose_signature(path, text, top, given, **kw), path
    return run


def test_the_edits_add_the_bare_hardware_decorator_and_the_module_import(prop):
    text = "def add(a, b):\n    return a + b\n\n\nif __name__ == '__main__':\n    add(1, 2)\n    add(200, 100)\n"
    r, path = prop(text, "add")
    assert r["complete"] and r["decorator"] is True
    new = annotated(r, text, path)
    assert new.startswith("import siliconize\nfrom siliconize import UInt\n\n\n@siliconize.hardware\ndef add(")
    assert "board" not in new and new.count("@siliconize.hardware") == 1
    assert sum(e["newText"].endswith("@siliconize.hardware\n") for e in r["edits"]) == 1     # (one edit at that offset)
    assert r["imports"] == ["UInt"]                  # (the names of the types; the module import is not among them)


def test_the_decorator_is_not_added_twice_and_goes_above_other_decorators(prop):
    done = "import siliconize\n\n\n@siliconize.hardware\ndef f(a, b):\n    return a - b\n\n\nf(1, 2)\n"
    r, _ = prop(done, "f")
    assert r["complete"] and r["decorator"] is False and not any("hardware" in e["newText"] for e in r["edits"])
    called = done.replace("@siliconize.hardware", "@siliconize.hardware(board='mojo_v3')")
    assert prop(called, "f")[0]["decorator"] is False
    text = "import siliconize\n\n\n@siliconize.schedule(clock=50)\ndef f(a, b):\n    return a - b\n\n\nf(1, 2)\nf(20, 3)\n"
    r, path = prop(text, "f")
    new = annotated(r, text, path)                   # (the import is there: only the decorator, and the types)
    assert new.count("import siliconize\n") == 1
    assert "@siliconize.hardware\n@siliconize.schedule(clock=50)\ndef f(a: UInt[5]" in new
    aliased = text.replace("import siliconize", "import siliconize as sz").replace("@siliconize.", "@sz.")
    r, path = prop(aliased, "f")
    assert "import siliconize\n" in annotated(r, aliased, path)      # (the alias does not bind the name `siliconize`)


@pytest.mark.parametrize("source, reason, line", [
    ("def f(a: str) -> int:\n    return len(a)\n", "text, not a number", 1),
    ("def f(a: int, b: bytes) -> int:\n    return a\n", "not a number", 1),
    ("def f(a: int) -> dict:\n    return {}\n", "the result is annotated dict", 1),
    ("def f(a: set[int]) -> int:\n    return 1\n", "annotated set[int]", 1),
    ("def f(a: int) -> int:\n    x = input()\n    return a\n", "input() reads the keyboard", 2),
    ("def f(a: int) -> int:\n    print(a)\n    return a\n", "print() prints", 2),
    ("def f(a: int) -> int:\n    with open('x') as h:\n        return a\n", "open() opens a file", 2),
    ("import time\n\n\ndef f(a: int) -> int:\n    time.sleep(1)\n    return a\n", "uses the time module", 5),
    ("class P:\n    pass\n\n\ndef f(a: P) -> int:\n    return 1\n", "a class of your own", 5),
])
def test_refusals_name_the_real_reason_before_compiling_and_carry_the_rules(prop, source, reason, line):
    r, _ = prop(source, "f")
    assert not r["ok"] and reason in r["reason"] and r["line"] == line, r
    assert r["rules"] == RULES and all(isinstance(x, str) for x in r["rules"])
    assert any("input()" in x for x in r["rules"]) and any("numbers" in x for x in r["rules"])


def test_a_function_without_parameters_is_hardware(prop):
    r, path = prop("def five() -> int:\n    return 5\n", "five")
    assert r["ok"] and r["complete"] and r["params"] == [] and r["return"]["type"] == "UInt[3]"
    assert any("or none" in x for x in RULES)                     # (the rules a refusal carries say so)
    text = "def five():\n    return 5\n"
    r, path = prop(text, "five")
    assert r["ok"] and r["complete"] and r["signature"] == "def five() -> UInt[3]:" and r["decorator"] is True
    assert "@siliconize.hardware\ndef five() -> UInt[3]:" in annotated(r, text, path)


def test_every_refusal_has_rules_also_the_compilers_own(prop):
    r, _ = prop("def f(a: int) -> int:\n    return a +\n", "f")           # a syntax error
    assert not r["ok"] and r["rules"]
    r, _ = prop("def first(s):\n    return s[0]\n\n\nif __name__ == '__main__':\n    first('abc')\n", "first")
    assert not r["ok"] and "str values" in r["reason"] and r["rules"]       # the compiler's reason is kept
    r, _ = prop("def g(a: int) -> int:\n    return (lambda: a)()\n", "g", {"a": {"range": [0, 3]}})
    assert not r["ok"] and r["rules"]


def test_a_guarded_divisor_is_asked_about_not_refused_on_the_placeholder(prop):
    """gcd's `a % b` under `while b != 0`: with the SInt[32] placeholder the divisor is not proven nonzero, with the
    user's 0..255 it is; the questions come first and the answers decide."""
    src = "def gcd(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return a\n"
    r, _ = prop(src, "gcd")
    assert r["ok"] and not r["complete"] and [p["needsInput"] for p in r["params"]] == [True, True]
    r, _ = prop(src, "gcd", given={"a": {"range": [0, 255]}, "b": {"range": [0, 255]}, "return": {"range": [0, 255]}})
    assert r["ok"] and r["complete"] and r["signature"] == "def gcd(a: UInt[8], b: UInt[8]) -> UInt[8]:"
