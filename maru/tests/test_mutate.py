import ast
import io
import itertools
import json
import random
import re

import pytest

from maru.core.mutate import (
    AssertSite,
    NoMutableSite,
    mutate_conflicting,
    mutate_oneoff,
    parse_asserts,
    perturb,
)
from maru.core.scaffold import render_test_file

CHECK = (
    "def check(candidate):\n"
    "    # simple cases\n"
    "    assert candidate(1, 2) == 3\n"
    "    assert candidate(nums=[1,2,3]) == [3,2,1]\n"
    '    assert candidate("ab") == "ba"\n'
    "    assert candidate(True) == False\n"
    "    assert candidate(0) is None\n"
    "    assert candidate(5) == None\n"
    "    assert abs(candidate(1.5) - 2.0) < 1e-6\n"
    "    assert candidate(x) == y\n"
    "    assert candidate(\n"
    "        7) == 8\n"
    '    assert candidate(9) == 10, "nine"\n'
    "    assert candidate(-3) == -4  # negative\n"
    "    assert candidate('q') == ('a', {'k': [1, 2]})\n"
    "    assert candidate(4) == 4; assert candidate(6) == 6\n"
    "    if True:\n"
    "        assert candidate(11) == 12\n"
)
INTS = (
    "def check(candidate):\n"
    "    assert candidate(1, 2) == 3\n"
    "    assert candidate(2, 2) == 4\n"
    "    assert candidate(3, 2) == 5\n"
    "    assert candidate(4, 2) == 6\n"
)


def _lines(src):
    return io.StringIO(src, newline="").readlines()


def _shape(x):
    if isinstance(x, (list, tuple)):
        return (type(x), tuple(_shape(e) for e in x))
    if isinstance(x, dict):
        return (dict, tuple((k, _shape(v)) for k, v in x.items()))
    return type(x)


def test_parse_asserts_finds_single_line_literal_asserts_in_check():
    sites = parse_asserts(CHECK)
    assert [(s.index, s.lineno, s.call_src, s.expected) for s in sites] == [
        (0, 3, "candidate(1, 2)", 3),
        (1, 4, "candidate(nums=[1,2,3])", [3, 2, 1]),
        (2, 5, 'candidate("ab")', "ba"),
        (3, 6, "candidate(True)", False),
        (4, 8, "candidate(5)", None),
        (5, 13, "candidate(9)", 10),
        (6, 14, "candidate(-3)", -4),
        (7, 15, "candidate('q')", ("a", {"k": [1, 2]})),
    ]
    assert all(isinstance(s, AssertSite) for s in sites)


def test_parse_asserts_needs_a_check_function():
    assert parse_asserts("assert candidate(1) == 2\n") == []
    assert parse_asserts("def check():\n    assert candidate(1) == 2\n") == []
    assert [s.call_src for s in parse_asserts("def check(f):\n    assert f(1) == 2\n")] == ["f(1)"]


PERTURBABLE = [
    0, 1, -1, 7, 10**30, True, False, 0.0, 1.0, -2.5, 1e20, 1e300, 5e-324,
    "a", "abc", "0101", "YES", "aaa", " ", "é", "a\nb",
    [1], [0, 0], [True, False], [[1, 2], [3]], (1, 2), ("a",), {"a": 1, "b": [2]}, [None, 1], [0.5], ["", "x"],
]  # fmt: skip


@pytest.mark.parametrize("value", PERTURBABLE, ids=repr)
def test_perturb_never_equal(value):
    for seed in range(40):
        new = perturb(value, random.Random(seed))
        assert new != value
        assert not new == value  # noqa: SIM201 - both operators, in case a type defines only one
        assert _shape(new) == _shape(value), (value, new)


def test_perturb_avoids_bool_int_float_collisions():
    for seed in range(40):
        rng = random.Random(seed)
        assert perturb(True, rng) is False
        assert perturb(False, rng) is True
        one = perturb(1, rng)
        assert type(one) is int and one not in (1, True, 1.0)
        zero = perturb(0, rng)
        assert type(zero) is int and zero not in (0, False, 0.0)
        flt = perturb(1.0, rng)
        assert type(flt) is float and flt not in (1, True)
        flags = perturb([True, 1], rng)
        assert flags != [True, 1] and [type(x) for x in flags] == [bool, int]


@pytest.mark.parametrize(
    "value", [None, [], "", (), {}, [None], [[]], {"a": None}, {1, 2}, b"x", 1j, float("inf")], ids=repr
)
def test_perturb_refuses_values_it_cannot_change(value):
    with pytest.raises(ValueError):
        perturb(value, random.Random(0))


def test_oneoff_changes_exactly_one_line():
    old_lines = _lines(CHECK)
    old_sites = parse_asserts(CHECK)
    for seed in range(200):
        new_src, info = mutate_oneoff(CHECK, random.Random(seed), set())
        new_lines = _lines(new_src)
        assert len(new_lines) == len(old_lines)
        changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines, strict=True)) if a != b]
        assert changed == [old_sites[info["site"]].lineno - 1]

        new_sites = parse_asserts(new_src)
        site, mutated = old_sites[info["site"]], new_sites[info["site"]]
        assert mutated.call_src == site.call_src
        assert mutated.expected == ast.literal_eval(info["new"])
        assert mutated.expected != site.expected
        assert ast.literal_eval(info["old"]) == site.expected
        assert [s.expected for s in new_sites if s.index != site.index] == [
            s.expected for s in old_sites if s.index != site.index
        ]


def test_oneoff_never_picks_a_none_expected_value():
    for seed in range(200):
        _, info = mutate_oneoff(CHECK, random.Random(seed), set())
        assert info["site"] != 4


def test_oneoff_keeps_the_line_formatting():
    check = (
        "def check(candidate):\n"
        "    assert candidate(nums=[1,2,3]) == [3,2,1]\n"
        '    assert candidate("ab") == "bab"  # palindrome\n'
    )
    seen = set()
    for seed in range(100):
        new_src, info = mutate_oneoff(check, random.Random(seed), set())
        line = _lines(new_src)[1 + info["site"]]
        if info["site"] == 0:
            assert re.fullmatch(r"    assert candidate\(nums=\[1,2,3\]\) == \[-?\d,-?\d,-?\d\]\n", line), line
        else:
            assert re.fullmatch(r'    assert candidate\("ab"\) == "[ab]{3}"  # palindrome\n', line), line
        seen.add(info["site"])
    assert seen == {0, 1}


def test_conflicting_adds_one_assert_reusing_existing_input_nonadjacent():
    old_lines = _lines(CHECK)
    old_sites = parse_asserts(CHECK)
    for seed in range(200):
        new_src, info = mutate_conflicting(CHECK, random.Random(seed), set())
        new_lines = _lines(new_src)
        assert len(new_lines) == len(old_lines) + 1
        inserted = next(i for i, (a, b) in enumerate(itertools.zip_longest(old_lines, new_lines)) if a != b)
        assert new_lines[:inserted] + new_lines[inserted + 1 :] == old_lines

        new_sites = parse_asserts(new_src)
        added = next(s for s in new_sites if s.lineno == inserted + 1)
        original = old_sites[info["site"]]
        assert added.call_src == original.call_src
        assert added.expected != original.expected
        assert added.expected == ast.literal_eval(info["new"])
        twin = next(s for s in new_sites if s.call_src == original.call_src and s.index != added.index)
        assert twin.expected == original.expected
        assert abs(added.index - twin.index) >= 2


def test_conflicting_needs_two_sites():
    with pytest.raises(NoMutableSite):
        mutate_conflicting("def check(candidate):\n    assert candidate(1) == 2\n", random.Random(0), set())


@pytest.mark.parametrize("mutate", [mutate_oneoff, mutate_conflicting])
def test_deterministic_given_seed(mutate):
    for seed in range(30):
        assert mutate(CHECK, random.Random(seed), {"candidate(1, 2)"}) == mutate(
            CHECK, random.Random(seed), {"candidate(1, 2)"}
        )
    assert len({mutate(CHECK, random.Random(seed), set())[0] for seed in range(50)}) >= 10


@pytest.mark.parametrize("mutate", [mutate_oneoff, mutate_conflicting])
@pytest.mark.parametrize(
    "check",
    [
        "def check(candidate):\n    assert candidate(1) is None\n    assert candidate(2) == None\n",
        "def check(candidate):\n    assert candidate(1) == []\n    assert candidate(2) == ''\n",
        "def check(candidate):\n    assert candidate(1) == x\n    assert len(candidate(2)) == 3\n",
        "def helper(candidate):\n    assert candidate(1) == 2\n    assert candidate(2) == 3\n",
    ],
    ids=["none", "empty", "not_literal", "no_check"],
)
def test_no_mutable_site_raises(mutate, check):
    with pytest.raises(NoMutableSite):
        mutate(check, random.Random(0), set())


@pytest.mark.parametrize("mutate", [mutate_oneoff, mutate_conflicting])
def test_mutated_source_still_parses(mutate):
    for seed in range(300):
        new_src, info = mutate(CHECK, random.Random(seed), set())
        ast.parse(new_src)
        assert "def test_func(" in render_test_file("f", new_src)
        assert set(info) == {"type", "site", "old", "new", "example"}
        assert info["type"] == ("oneoff" if mutate is mutate_oneoff else "conflicting")
        assert json.loads(json.dumps(info)) == info


@pytest.mark.parametrize("mutate", [mutate_oneoff, mutate_conflicting])
def test_about_35_percent_of_picks_prefer_docstring_examples(mutate):
    picks = [mutate(INTS, random.Random(seed), {"candidate(1,2)"})[1] for seed in range(2000)]
    share = sum(p["site"] == 0 for p in picks) / len(picks)
    assert 0.30 <= share <= 0.40
    assert all(p["example"] == (p["site"] == 0) for p in picks)
    assert not any(mutate(INTS, random.Random(s), set())[1]["example"] for s in range(50))
    everything = {"candidate(1, 2)", "candidate(2, 2)", "candidate(3, 2)", "candidate(4, 2)"}
    assert all(mutate(INTS, random.Random(s), everything)[1]["example"] for s in range(50))


@pytest.mark.parametrize("mutate", [mutate_oneoff, mutate_conflicting])
def test_line_endings_and_non_ascii_are_kept(mutate):
    check = 'def check(candidate):\r\n    assert candidate("été") == "été!"\r\n    assert candidate("x") == 7'
    for seed in range(50):
        new_src, info = mutate(check, random.Random(seed), set())
        assert "\n" not in new_src.replace("\r\n", "")
        site = parse_asserts(new_src)
        assert {s.call_src for s in site} == {'candidate("été")', 'candidate("x")'}
        assert ast.literal_eval(info["new"]) != ast.literal_eval(info["old"])
