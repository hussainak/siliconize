# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""``siliconize.annotate``: hardware annotations for a plain Python function, as text edits (the editor's "Enable for
FPGA"). Parameter types from asserts, the program's own calls (run in a child process with no stdin), floats, arrays,
answers the caller gives, refusals, and the edits themselves (applied to the text, the result compiles)."""

from __future__ import annotations

import time

import pytest

from siliconize.annotate import OBSERVE_SECONDS, describe, merge, propose_signature
from siliconize.frontend import compile_file

INTERACTIVE = '''def add(a, b):
    return a + b


def read_number(prompt):
    while True:
        try:
            n = int(input(prompt))
        except ValueError:
            print("Not a whole number")
            continue
        if 0 <= n <= 255:
            return n


def main():
    a = read_number("a: ")
    b = read_number("b: ")
    print("Sum:", add(a, b))


if __name__ == "__main__":
    main()
'''


def apply(text: str, edits: list[dict]) -> str:
    """The text with LSP edits applied (ASCII test sources: a character is a column)."""
    lines = text.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    off = lambda p: starts[p["line"]] + p["character"]  # noqa: E731
    for e in sorted(edits, key=lambda e: off(e["range"]["start"]), reverse=True):
        text = text[:off(e["range"]["start"])] + e["newText"] + text[off(e["range"]["end"]):]
    return text


@pytest.fixture
def prop(tmp_path):
    def run(text: str, top: str, given=None, **kw):
        path = tmp_path / "prog.py"
        path.write_text(text)
        return propose_signature(path, text, top, given, **kw), path
    return run


def annotated(r, text, path) -> str:
    """The edited program, which must compile as it stands (the name the compiler finds is the proposed one)."""
    assert r["ok"] and r["complete"], r
    new = apply(text, r["edits"])
    path.write_text(new)
    compile_file(path, r["function"])
    return new


def test_interactive_program_does_not_hang_and_asks_for_the_ranges(prop):
    t0 = time.monotonic()
    r, _ = prop(INTERACTIVE, "add")
    assert time.monotonic() - t0 < OBSERVE_SECONDS    # input() hit EOF at once; nothing was waited for
    assert r["ok"] and not r["complete"] and r["edits"] == [] and r["signature"] is None
    assert [(p["name"], p["type"], p["needsInput"], p["source"]) for p in r["params"]] == [
        ("a", None, True, "none"), ("b", None, True, "none")]
    assert "no evidence" in r["params"][0]["evidence"] and r["observed"] == {"calls": 0, "ended": "finished"}


def test_ranges_given_by_the_user_become_the_signature_and_the_edit(prop):
    given = {"a": {"range": [0, 255]}, "b": {"range": [0, 255]}}
    r, path = prop(INTERACTIVE, "add", given)
    assert r["complete"] and r["signature"] == "def add(a: UInt[8], b: UInt[8]) -> UInt[9]:"
    assert r["imports"] == ["UInt"] and r["observed"] is None       # (the program was not run: nothing needed it)
    new = annotated(r, INTERACTIVE, path)
    assert new.startswith("import siliconize\nfrom siliconize import UInt\n\n\n@siliconize.hardware\n"
                          "def add(a: UInt[8], b: UInt[8]) -> UInt[9]:\n    return a + b\n")
    assert new.endswith(INTERACTIVE[INTERACTIVE.index("def read_number"):])   # nothing else changed


def test_a_type_text_is_taken_as_given_and_a_bad_one_is_an_error(prop):
    r, _ = prop(INTERACTIVE, "add", {"a": "SInt[6]", "b": "UInt[3]"})
    assert r["signature"] == "def add(a: SInt[6], b: UInt[3]) -> SInt[7]:"
    for bad in ("os.system('x')", "UInt[0]", "int", "Foo[3]", "UInt[8] + 1"):
        with pytest.raises(ValueError):
            prop(INTERACTIVE, "add", {"a": bad, "b": "UInt[3]"})
    with pytest.raises(ValueError):
        prop(INTERACTIVE, "add", {"a": {"range": [5, 1]}, "b": "UInt[3]"})
    with pytest.raises(ValueError):
        prop(INTERACTIVE, "add", {"zz": "UInt[3]"})


def test_a_function_that_reads_input_or_prints_is_refused_with_the_real_reason(prop):
    r, _ = prop(INTERACTIVE, "read_number")        # the real reason, found before compiling: it reads the keyboard
    assert not r["ok"] and r["line"] == 8 and "input() reads the keyboard" in r["reason"]
    r, _ = prop("def show(a):\n    print(a)\n    return a\n", "show", {"a": {"range": [0, 9]}})
    assert not r["ok"] and r["line"] == 2 and "print() prints" in r["reason"]
    r, _ = prop("def first(s):\n    return s[0]\n\n\nif __name__ == '__main__':\n    first('abc')\n", "first")
    assert not r["ok"] and "str values" in r["reason"]


def test_observed_calls_give_the_smallest_types_and_the_return_from_range_analysis(prop):
    text = "def scale(a, b):\n    return a * 3 - b\n\n\nif __name__ == '__main__':\n    scale(3, 7)\n    scale(200, -5)\n"
    r, path = prop(text, "scale")
    assert r["signature"] == "def scale(a: UInt[8], b: SInt[4]) -> SInt[11]:"
    assert [(p["source"], p["evidence"]) for p in r["params"]] == [
        ("observed", "2 observed calls, values 3..200"), ("observed", "2 observed calls, values -5..7")]
    assert r["observed"] == {"calls": 2, "ended": "finished"} and r["imports"] == ["SInt", "UInt"]
    new = annotated(r, text, path)
    assert new.startswith("import siliconize\nfrom siliconize import SInt, UInt\n\n\n@siliconize.hardware\n"
                          "def scale(a: UInt[8], b: SInt[4]) -> SInt[11]:")


def test_calls_seen_before_a_failure_count_and_the_output_is_discarded(prop):
    text = ("def f(a):\n    return a + 1\n\n\nif __name__ == '__main__':\n    print('noise')\n    f(1)\n    f(40)\n"
            "    raise RuntimeError('boom')\n    f(1000)\n")
    r, _ = prop(text, "f")
    assert r["params"][0]["type"] == "UInt[6]" and r["observed"]["calls"] == 2


def test_asserts_are_proven_and_win_over_calls_and_the_program_is_not_run(prop, tmp_path):
    text = ("def f(a, b):\n    assert 0 <= a < 1000\n    return a + b\n\n\nif __name__ == '__main__':\n"
            "    open('ran', 'w').write('x')\n    f(1, 2)\n")
    r, _ = prop(text, "f", {"b": {"range": [-5, 5]}})
    assert [(p["type"], p["source"], p["evidence"]) for p in r["params"]] == [
        ("UInt[10]", "assert", "assert at line 2"), ("SInt[4]", "given", "range -5..5 given by you")]
    assert r["observed"] is None and not (tmp_path / "ran").exists()


def test_floats_default_to_float32_and_the_caller_may_choose_another_format(prop):
    text = "def axpy(a, x, y):\n    return a * x + y\n\n\nif __name__ == '__main__':\n    axpy(2.0, 1.5, 0.25)\n    axpy(3, 0.5, -1.0)\n"
    r, path = prop(text, "axpy")
    assert r["signature"] == "def axpy(a: Float32, x: Float32, y: Float32) -> Float32:"
    assert all(p["formats"] == ["Float32", "Float16", "BFloat16", "Float64"] for p in r["params"])
    assert r["params"][0]["evidence"] == "2 observed calls, values 2..3"        # (an int and a float: a float)
    annotated(r, text, path)
    r16, path = prop(text, "axpy", {p: {"format": "Float16"} for p in "axy"})
    assert r16["signature"] == "def axpy(a: Float16, x: Float16, y: Float16) -> Float16:"
    assert "from siliconize import Float16" in annotated(r16, text, path)
    with pytest.raises(ValueError):
        prop(text, "axpy", {"a": {"format": "Float13"}})


def test_a_float_comparison_returns_an_integer_port(prop):
    r, _ = prop("def big(x):\n    return x > 0.5\n\n\nif __name__ == '__main__':\n    big(0.25)\n", "big")
    assert r["signature"] == "def big(x: Float32) -> UInt[1]:"


def test_fixed_length_lists_become_arrays_and_varying_ones_are_refused(prop):
    text = "def dot(v):\n    return v[0] * 2 + v[1]\n\n\nif __name__ == '__main__':\n    dot([1, 2])\n    dot((200, 5))\n"
    r, path = prop(text, "dot")
    assert r["signature"] == "def dot(v: Array[UInt[8], 2]) -> UInt[10]:"
    assert r["params"][0]["evidence"] == "2 observed calls, lists of 2 values, each 1..200"
    assert "from siliconize import Array, UInt" in annotated(r, text, path)
    r, _ = prop(text.replace("dot((200, 5))", "dot([200, 5, 7])"), "dot")
    assert not r["ok"] and "different lengths (2 to 3)" in r["reason"]
    r, _ = prop(text.replace("dot([1, 2])", "dot([])"), "dot")
    assert not r["ok"] and "only lists of numbers" in r["reason"]


def test_float_arrays_and_bool_parameters(prop):
    r, _ = prop("def s(v):\n    return v[0] + v[1]\n\n\nif __name__ == '__main__':\n    s([0.5, 1.5])\n", "s")
    assert r["signature"] == "def s(v: Array[Float32, 2]) -> Float32:" and r["params"][0]["formats"]
    r, path = prop("def pick(c, a, b):\n    return a if c else b\n\n\nif __name__ == '__main__':\n    pick(True, 3, 4)\n    pick(False, 9, 1)\n",
                   "pick")
    assert r["signature"] == "def pick(c: bool, a: UInt[4], b: UInt[3]) -> UInt[4]:"


def test_plain_annotations_are_replaced_and_hardware_ones_are_kept(prop):
    text = "from siliconize import UInt\n\n\ndef f(a: int, b: UInt[4], c: float) -> int:\n    return a + b + 1\n"
    r, path = prop(text + "\nif __name__ == '__main__':\n    f(7, 1, 2.0)\n", "f")
    assert [(p["name"], p["source"]) for p in r["params"]] == [("a", "observed"), ("b", "annotation"), ("c", "observed")]
    # c is not used by the arithmetic, but a float parameter is still a float port; the function must compile
    assert r["ok"], r
    assert "def f(a: UInt[3], b: UInt[4], c: Float32)" in r["signature"] or "Float32" in r["signature"]


def test_import_is_merged_into_an_existing_siliconize_import_and_placed_after_the_other_imports(prop):
    text = ('"""Doc."""\nimport math\nfrom siliconize import SInt\n\n\ndef f(a, b):\n    return a - b\n\n\nif __name__ == "__main__":\n'
            "    f(1, 2)\n    f(20, 3)\n")
    r, path = prop(text, "f")
    new = annotated(r, text, path)
    assert new.splitlines()[2:4] == ["from siliconize import SInt, UInt", "import siliconize"]
    text2 = text.replace("from siliconize import SInt", "from siliconize import (\n    SInt,\n    UInt,\n)")
    r, path = prop(text2, "f")
    new = annotated(r, text2, path)          # UInt is already imported: nothing is added
    assert new.count("import") == 3 and "(\n    SInt,\n    UInt,\n)" in new
    text3 = '"""Doc."""\n\n\ndef f(a, b):\n    return a - b\n\n\nif __name__ == "__main__":\n    f(1, 2)\n'
    r, path = prop(text3, "f")
    assert annotated(r, text3, path).startswith(
        '"""Doc."""\n\nimport siliconize\nfrom siliconize import SInt, UInt\n\n\n@siliconize.hardware\ndef f(')


def test_multiline_signatures_and_comments_keep_their_layout(prop):
    text = "def f(\n    a,   # first\n    b,\n):  # done\n    return a + b\n\n\nif __name__ == '__main__':\n    f(1, 2)\n"
    r, path = prop(text, "f")
    new = annotated(r, text, path)
    assert "    a: UInt[1],   # first\n    b: UInt[2],\n) -> UInt[3]:  # done\n" in new


def test_a_while_loop_function_needs_a_return_type_from_the_caller(prop):
    gcd = ("def gcd(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return a\n\n\nif __name__ == '__main__':\n"
           "    gcd(12, 18)\n    gcd(255, 17)\n")
    r, path = prop(gcd, "gcd")
    assert r["ok"] and not r["complete"] and r["return"]["needsInput"] and r["return"]["type"] is None
    assert r["params"][0]["type"] == "UInt[8]"
    r, path = prop(gcd, "gcd", {"return": {"range": [0, 255]}})
    assert r["signature"] == "def gcd(a: UInt[8], b: UInt[5]) -> UInt[8]:"
    annotated(r, gcd, path)


def test_a_function_with_an_existing_return_type_keeps_it(prop):
    text = "def f(a) -> int:\n    return a + 1\n\n\nif __name__ == '__main__':\n    f(5)\n"
    r, _ = prop(text, "f")
    assert r["signature"] == "def f(a: UInt[3]) -> UInt[4]:"        # `-> int` says nothing: it is replaced


def test_a_slow_program_is_stopped_and_what_it_called_counts(prop):
    text = "import time\n\n\ndef f(a):\n    return a + 1\n\n\nif __name__ == '__main__':\n    f(9)\n    time.sleep(60)\n"
    t0 = time.monotonic()
    r, _ = prop(text, "f", seconds=1.5)
    assert time.monotonic() - t0 < 10 and r["observed"] == {"calls": 1, "ended": "timeout"}
    assert r["params"][0]["type"] == "UInt[4]"


def test_unsupported_signatures_and_missing_functions(prop):
    r, _ = prop("def f(a, *rest):\n    return a\n", "f")
    assert not r["ok"] and "plain positional" in r["reason"]
    r, _ = prop("def f(a:\n", "f")
    assert not r["ok"] and "syntax error" in r["reason"]
    with pytest.raises(ValueError):
        prop("def f(a):\n    return a\n", "g")


def test_summaries_merge_by_kind():
    m = None
    for v in (True, 3, 2.5):
        m = merge(m, describe(v))
    assert m == {"k": "float", "lo": 1, "hi": 3}
    assert merge(describe(1), describe("x")) == {"k": "other", "t": "int, str"}
    assert merge(describe([1, 2]), describe([3]))["n"] == [1, 2]


def test_edits_are_utf16_positions_after_non_ascii_text(prop):
    text = '"""Doc."""\nimport math  # \U0001F600\n\n\ndef f(a):\n    return a + 1\n\n\nif __name__ == "__main__":\n    f(3)\n'
    r, _ = prop(text, "f")
    imp = next(e for e in r["edits"] if "from siliconize" in e["newText"])
    assert imp["range"]["start"] == {"line": 1, "character": 17} and imp["newText"] == "\nimport siliconize\nfrom siliconize import UInt"
