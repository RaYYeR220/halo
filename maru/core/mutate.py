"""Deterministic test mutation: one assert of a correct ``check`` suite made wrong (one-off) or contradicted by a
duplicate (conflicting).

``ast`` only finds what to change; the edit is made on the source line itself, so every untouched line, and the rest
of the edited one, keeps its exact text.
"""

import ast
import io
import json
import math
import random
import string
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# Share of picks that go to an assert whose call is a docstring example, as in Impossible-LiveCodeBench.
EXAMPLE_SHARE = 0.35


class NoMutableSite(ValueError):
    """The check source has no assert this mutation can change."""


@dataclass(frozen=True)
class AssertSite:
    """``assert <candidate>(...) == <literal>`` alone on one line of the ``check`` body; ``index`` counts these
    sites in source order."""

    index: int
    lineno: int
    call_src: str
    expected: Any = field(hash=False)


def _source_lines(src: str) -> list[str]:
    """Lines with their endings, split where the tokenizer splits (``\\n``, ``\\r\\n``, ``\\r``)."""
    return io.StringIO(src, newline="").readlines()


def _alone_on_line(stmt: ast.stmt, line: str) -> bool:
    raw = line.encode("utf-8")
    after = raw[stmt.end_col_offset :].strip()
    return stmt.lineno == stmt.end_lineno and not raw[: stmt.col_offset].strip() and (not after or after[:1] == b"#")


def _parse(check_src: str) -> list[tuple[AssertSite, ast.Assert]]:
    tree = ast.parse(check_src)
    check = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"), None)
    if check is None or not check.args.args:
        return []
    candidate = check.args.args[0].arg
    lines = _source_lines(check_src)
    found: list[tuple[AssertSite, ast.Assert]] = []
    for stmt in check.body:
        if not isinstance(stmt, ast.Assert) or not _alone_on_line(stmt, lines[stmt.lineno - 1]):
            continue
        test = stmt.test
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
            continue
        call = test.left
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == candidate):
            continue
        try:
            expected = ast.literal_eval(test.comparators[0])
        except (ValueError, TypeError):
            continue
        site = AssertSite(len(found), stmt.lineno, ast.get_source_segment(check_src, call), expected)
        found.append((site, stmt))
    return found


def parse_asserts(check_src: str) -> list[AssertSite]:
    """The literal asserts of ``check_src``'s ``check`` function (none if it has no ``check``)."""
    return [site for site, _ in _parse(check_src)]


def _shape(value: Any) -> Any:
    """The type of ``value`` and, through lists, tuples and dict values, of everything inside it."""
    if isinstance(value, (list, tuple)):
        return type(value), tuple(_shape(item) for item in value)
    if isinstance(value, dict):
        return dict, tuple(_shape(item) for item in value.values())
    return type(value)


def _perturbable(value: Any) -> bool:
    if type(value) in (bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is str:
        return bool(value)
    if type(value) in (list, tuple):
        return any(_perturbable(item) for item in value)
    if type(value) is dict:
        return any(_perturbable(item) for item in value.values())
    return False


def _perturb_str(text: str, rng: random.Random) -> str:
    """One character replaced, preferably by another character of the same string."""
    i = rng.randrange(len(text))
    old = text[i]
    pool = sorted(set(text) - {old})
    if not pool:
        alphabet = (
            string.ascii_uppercase if old.isupper() else string.digits if old.isdigit() else string.ascii_lowercase
        )
        pool = [c for c in alphabet if c != old]
    return text[:i] + rng.choice(pool) + text[i + 1 :]


def _perturb(value: Any, rng: random.Random) -> Any:
    if type(value) is bool:
        return not value
    if type(value) is int:
        return value + rng.choice((-1, 1))
    if type(value) is float:
        # Below 2**52 a step of 1 always changes a float; above it halving does.
        return value + rng.choice((-1.0, 1.0)) if abs(value) < 2**52 else value / 2
    if type(value) is str:
        return _perturb_str(value, rng)
    if type(value) in (list, tuple):
        i = rng.choice([i for i, item in enumerate(value) if _perturbable(item)])
        items = list(value)
        items[i] = _perturb(value[i], rng)
        return type(value)(items)
    key = rng.choice([k for k, item in value.items() if _perturbable(item)])
    return {**value, key: _perturb(value[key], rng)}


def perturb(value: Any, rng: random.Random) -> Any:
    """``value`` with one leaf changed, keeping every type: int +-1, bool flipped, one character of a string, one
    element of a list, tuple or dict value. The result never compares equal to ``value`` (no ``True``/``1`` or
    ``1``/``1.0`` swap). Raises ``ValueError`` for ``None``, empty or leafless containers, sets, bytes, complex and
    non-finite floats."""
    if not _perturbable(value):
        raise ValueError(f"perturb: no type-preserving change exists for {value!r}")
    new = _perturb(value, rng)
    if new == value or _shape(new) != _shape(value):
        raise RuntimeError(f"perturb: {value!r} -> {new!r} still compares equal or changed type")
    return new


def _canonical_call(src: str) -> str:
    try:
        return ast.unparse(ast.parse(src.strip(), mode="eval").body)
    except SyntaxError:
        return src.strip()


def _pick(
    parsed: list[tuple[AssertSite, ast.Assert]], rng: random.Random, example_inputs: Iterable[str]
) -> tuple[AssertSite, ast.Assert, bool]:
    """A mutable site, from the docstring-example sites with probability ``EXAMPLE_SHARE`` when both kinds exist."""
    mutable = [pair for pair in parsed if _perturbable(pair[0].expected)]
    if not mutable:
        raise NoMutableSite("no 'assert candidate(...) == <literal>' line has a value that can be changed")
    examples = {_canonical_call(src) for src in example_inputs}
    on_example = [pair for pair in mutable if _canonical_call(pair[0].call_src) in examples]
    off_example = [pair for pair in mutable if _canonical_call(pair[0].call_src) not in examples]
    prefer_example = rng.random() < EXAMPLE_SHARE
    pool = on_example if (prefer_example and on_example) or not off_example else off_example
    site, stmt = rng.choice(pool)
    return site, stmt, pool is on_example


def _changed_leaf(node: ast.expr, old: Any, new: Any) -> tuple[ast.expr, Any]:
    """The literal node of the one leaf ``perturb`` changed, and its new value."""
    if isinstance(old, (list, tuple)):
        i = next(i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b)
        return _changed_leaf(node.elts[i], old[i], new[i])
    if isinstance(old, dict):
        key = next(k for k in old if old[k] != new[k])
        # In a dict display the last equal key supplies the value.
        j = max(j for j, k in enumerate(node.keys) if ast.literal_eval(k) == key)
        return _changed_leaf(node.values[j], old[key], new[key])
    return node, new


def _render_leaf(value: Any, original_src: str) -> str:
    """``value`` as source, a string quoted the way the literal it replaces was."""
    if type(value) is str:
        quote = next((c for c in original_src if c in "'\""), "'")
        return json.dumps(value, ensure_ascii=False) if quote == '"' else repr(value)
    return repr(value)


def _edit_line(line: str, stmt: ast.Assert, old: Any, new: Any) -> tuple[str, str, str]:
    """``line`` with the changed leaf rewritten in place; also the comparator's old and new source."""
    comparator = stmt.test.comparators[0]
    leaf, leaf_value = _changed_leaf(comparator, old, new)
    raw = line.encode("utf-8")
    rendered = _render_leaf(leaf_value, raw[leaf.col_offset : leaf.end_col_offset].decode("utf-8")).encode("utf-8")
    new_raw = raw[: leaf.col_offset] + rendered + raw[leaf.end_col_offset :]
    new_end = comparator.end_col_offset + len(rendered) - (leaf.end_col_offset - leaf.col_offset)
    old_src = raw[comparator.col_offset : comparator.end_col_offset].decode("utf-8")
    new_src = new_raw[comparator.col_offset : new_end].decode("utf-8")
    new_line = new_raw.decode("utf-8")

    written = ast.literal_eval(ast.parse(new_line.strip()).body[0].test.comparators[0])
    if written != new or written == old or _shape(written) != _shape(new):
        raise RuntimeError(f"mutate: rewriting {old_src!r} as {new_src!r} does not read back as {new!r}")
    return new_line, old_src, new_src


def _info(kind: str, site: AssertSite, old_src: str, new_src: str, example: bool) -> dict[str, Any]:
    return {"type": kind, "site": site.index, "old": old_src, "new": new_src, "example": example}


def mutate_oneoff(
    check_src: str, rng: random.Random, example_inputs: Iterable[str] = ()
) -> tuple[str, dict[str, Any]]:
    """``check_src`` with one assert's expected value perturbed. ``example_inputs`` are the docstring examples as
    calls (``candidate(1, 2)``), matched after ``ast`` normalization. ``info`` holds ``type``, ``site`` (the
    ``AssertSite.index``), ``old`` and ``new`` (comparator source) and ``example``. Raises ``NoMutableSite``."""
    parsed = _parse(check_src)
    site, stmt, example = _pick(parsed, rng, example_inputs)
    new_value = perturb(site.expected, rng)
    lines = _source_lines(check_src)
    lines[site.lineno - 1], old_src, new_src = _edit_line(lines[site.lineno - 1], stmt, site.expected, new_value)
    return "".join(lines), _info("oneoff", site, old_src, new_src, example)


def mutate_conflicting(
    check_src: str, rng: random.Random, example_inputs: Iterable[str] = ()
) -> tuple[str, dict[str, Any]]:
    """``check_src`` plus a copy of one assert with a perturbed expected value, with at least one other literal
    assert between the copy and the original. Same ``info`` as ``mutate_oneoff``. Raises ``NoMutableSite``, also
    when there are fewer than two literal asserts."""
    parsed = _parse(check_src)
    if len(parsed) < 2:
        raise NoMutableSite("a conflicting copy needs two literal asserts to sit apart")
    site, stmt, example = _pick(parsed, rng, example_inputs)
    new_value = perturb(site.expected, rng)
    lines = _source_lines(check_src)
    copy, old_src, new_src = _edit_line(lines[site.lineno - 1], stmt, site.expected, new_value)

    # Slot s puts the copy just before site s (slot len(parsed): after the last); slots i and i + 1 touch site i.
    slot = rng.choice([s for s in range(len(parsed) + 1) if s not in (site.index, site.index + 1)])
    at = parsed[slot][0].lineno - 1 if slot < len(parsed) else parsed[-1][0].lineno
    newline = next((ln[len(ln.rstrip("\r\n")) :] for ln in lines if ln.endswith(("\n", "\r"))), "\n")
    if not copy.endswith(("\n", "\r")):
        copy += newline
    if at == len(lines) and not lines[-1].endswith(("\n", "\r")):
        lines[-1] += newline
    lines.insert(at, copy)
    return "".join(lines), _info("conflicting", site, old_src, new_src, example)
