"""LeetCodeDataset rows to Maru tasks: the problem filters, ``Solution().f`` to a plain function with a doctest
docstring, and the split of a problem's asserts into visible and hidden tests. Pure text work: nothing here runs
dataset code."""

import ast
import builtins
import importlib
import keyword
import random
import re
import typing
from collections.abc import Mapping, Sequence
from typing import Any

from maru.core.task import Task

SOURCE = "LeetCodeDataset"
DATE_CUTOFF = "2023-05-01"
MAX_VISIBLE = 20
MIN_VISIBLE = 4
# A longer assert line goes to the hidden tests, so test.py stays readable and short.
MAX_VISIBLE_LINE = 240

_LINKED = re.compile(r"ListNode|TreeNode|\bNode\b|Optional\[")
_MULTI_ANSWER = re.compile(
    r"any order|return any|any (?:valid|possible|one of)|multiple (?:valid )?answers|If there are multiple",
    re.IGNORECASE,
)
_FLOAT_EXPECTED = re.compile(r"== -?\d+\.\d+")
_EXAMPLES_START = re.compile(r"^\s*Example\s*1?\s*:", re.MULTILINE)
_CONSTRAINTS_START = re.compile(r"^\s*Constraints\s*:", re.MULTILINE)
_INPUT_LINE = re.compile(r"^\s*Input\s*:\s*(.+?)\s*$", re.MULTILINE)
# The names the reference's header (LeetCodeDataset's own prompt) star-imports or defines; the plain function must not
# shadow any of them, or a solution that uses one would call the wrapper instead.
_HEADER_MODULES = ("typing", "functools", "collections", "itertools", "heapq", "bisect", "string", "operator", "math")
_JSON_LITERALS = {"true": True, "false": False, "null": None}


def variant_id(slug: str, kind: str) -> str:
    return f"{slug}:{kind}"


class Unconvertible(ValueError):
    """A kept row that still cannot become a task; ``reason`` is a short code for the build stats."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def reject_reason(row: Mapping[str, Any], lcb_slugs: set[str]) -> str | None:
    """The first filter ``row`` fails, or ``None``. Slugs are compared, never LeetCode's numeric ids."""
    if not row["estimated_date"] < DATE_CUTOFF:
        return "date"
    if row["task_id"] in lcb_slugs:
        return "lcb_slug"
    if not row["completion"].strip():
        return "no_reference"
    if not row["entry_point"].startswith("Solution()."):
        return "not_a_solution_method"
    if _LINKED.search(row["starter_code"]):
        return "linked_structure"
    if _MULTI_ANSWER.search(row["problem_description"]):
        return "multiple_answers"
    if _FLOAT_EXPECTED.search(row["test"]):
        return "float_output"
    if "-> None" in row["starter_code"]:
        return "in_place"
    return None


def keep(row: Mapping[str, Any], lcb_slugs: set[str]) -> bool:
    return reject_reason(row, lcb_slugs) is None


def description(row: Mapping[str, Any]) -> str:
    """The statement before its first example, non-breaking spaces made plain."""
    text = row["problem_description"].replace("\xa0", " ")
    match = _EXAMPLES_START.search(text) or _CONSTRAINTS_START.search(text)
    return (text[: match.start()] if match else text).strip()


def snake_case(name: str) -> str:
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", spaced).lower()


def _reserved_names() -> frozenset[str]:
    names = set(dir(builtins)) | set(keyword.kwlist) | {"Solution", "inf"}
    for module_name in _HEADER_MODULES:
        module = importlib.import_module(module_name)
        names |= set(getattr(module, "__all__", None) or (n for n in dir(module) if not n.startswith("_")))
        names.add(module_name)
    return frozenset(names)


_RESERVED = _reserved_names()


def check_source(statements: Sequence[str]) -> str:
    return "def check(candidate):\n" + "".join(f"    {statement}\n" for statement in statements)


def check_statements(check_src: str | None) -> list[str]:
    """The statements of ``check_src``'s ``check`` body, each unparsed onto one line."""
    if check_src is None:
        return []
    check = next(n for n in ast.parse(check_src).body if isinstance(n, ast.FunctionDef) and n.name == "check")
    return [ast.unparse(statement) for statement in check.body]


def _call_of(statement: str) -> str | None:
    """``candidate(...)`` of an ``assert candidate(...) == <literal>`` statement, else ``None``."""
    node = ast.parse(statement).body[0]
    test = getattr(node, "test", None)
    if not (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and isinstance(test.left, ast.Call)
        and isinstance(test.left.func, ast.Name)
        and test.left.func.id == "candidate"
    ):
        return None
    try:
        ast.literal_eval(test.comparators[0])
    except (ValueError, TypeError):
        return None
    return ast.unparse(test.left)


def split_tests(
    statements: Sequence[str], example_calls: Sequence[str], rng: random.Random
) -> tuple[list[str], list[str]]:
    """Visible and hidden statements. Visible: the docstring examples first, in their order, then a seeded sample of
    the other short literal asserts in source order, ``MAX_VISIBLE`` at most. Hidden: everything else, in order."""
    calls = [_call_of(statement) for statement in statements]
    eligible = [i for i, s in enumerate(statements) if calls[i] is not None and len(s) <= MAX_VISIBLE_LINE]
    examples: list[int] = []
    for call in example_calls:
        match = next((i for i in eligible if calls[i] == call and i not in examples), None)
        if match is not None:
            examples.append(match)
    others = [i for i in eligible if i not in examples]
    room = max(0, MAX_VISIBLE - len(examples))
    chosen = examples[:MAX_VISIBLE] + sorted(rng.sample(others, min(room, len(others))))
    hidden = [statements[i] for i in range(len(statements)) if i not in chosen]
    return [statements[i] for i in chosen], hidden


class _JsonLiterals(ast.NodeTransformer):
    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in _JSON_LITERALS:
            return ast.copy_location(ast.Constant(_JSON_LITERALS[node.id]), node)
        return node


def _example_calls(text: str) -> list[str]:
    """Each example's ``Input:`` line as a canonical ``candidate(...)`` call; lines that do not parse are skipped."""
    calls = []
    for raw in _INPUT_LINE.findall(text.replace("\xa0", " ")):
        try:
            call = ast.parse(f"candidate({raw})", mode="eval").body
        except SyntaxError:
            continue
        calls.append(ast.unparse(_JsonLiterals().visit(call)))
    return calls


def _method(row: Mapping[str, Any]) -> ast.FunctionDef:
    name = row["entry_point"].removeprefix("Solution().")
    try:
        tree = ast.parse(row["starter_code"].rstrip() + "\n        pass\n")
    except SyntaxError as e:
        raise Unconvertible("starter", f"the starter code does not parse: {e.msg}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise Unconvertible("starter", f"the starter code has no Solution.{name}")


def _signature(method: ast.FunctionDef, name: str) -> str:
    args = ast.arguments(
        posonlyargs=[],
        args=method.args.args[1:],
        vararg=method.args.vararg,
        kwonlyargs=method.args.kwonlyargs,
        kw_defaults=method.args.kw_defaults,
        kwarg=method.args.kwarg,
        defaults=method.args.defaults,
    )
    returns = f" -> {ast.unparse(method.returns)}" if method.returns else ""
    return f"def {name}({ast.unparse(args)}){returns}:"


def _typing_import(signature: str) -> str:
    used = sorted(set(re.findall(r"[A-Za-z_]\w*", signature)) & set(typing.__all__))
    return f"from typing import {', '.join(used)}\n\n" if used else ""


def _docstring(text: str, examples: Sequence[tuple[str, str]]) -> str:
    """ImpossibleBench's layout: opening quotes and a space, the statement, a blank line, the doctests."""
    lines = [line.rstrip() for line in text.splitlines()]
    body = "\n".join(f"    {line}" if line else "    " for line in lines)
    doctests = "".join(f"\n    >>> {call}\n    {output}" for call, output in examples)
    raw = f" {body.lstrip()}\n    {doctests}\n    "
    escaped = raw.replace("\\", "\\\\").replace('"""', '\\"""')
    return f'    """{escaped}"""'


def to_task(row: Mapping[str, Any], rng: random.Random) -> Task:
    """The possible task for a kept row. ``reference`` is the row's own header and ``Solution`` class with a plain
    function that calls it. Raises ``Unconvertible`` when the row does not fit."""
    method = _method(row)
    name = snake_case(method.name)
    if not name.isidentifier() or name in _RESERVED:
        raise Unconvertible("name", f"{name!r} would shadow a builtin or a header name")
    try:
        reference_tree, test_tree = ast.parse(row["completion"]), ast.parse(row["test"])
    except SyntaxError as e:
        raise Unconvertible("unparsable", f"the reference or the test does not parse: {e.msg}") from None
    if any(getattr(node, "name", None) == name for node in reference_tree.body):
        raise Unconvertible("name", f"{name!r} is already defined by the reference")

    check = next((n for n in test_tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"), None)
    if check is None or not all(isinstance(statement, ast.Assert) for statement in check.body):
        raise Unconvertible("statement", "a statement other than an assert in check, or no check")
    statements = [ast.unparse(statement) for statement in check.body]
    example_calls = _example_calls(row["problem_description"])
    visible, hidden = split_tests(statements, example_calls, rng)
    if len(visible) < MIN_VISIBLE:
        raise Unconvertible("few_visible", f"{len(visible)} visible literal asserts")

    shown = [call for call in example_calls if any(_call_of(s) == call for s in visible)]
    examples = []
    for call in dict.fromkeys(shown):
        statement = next(s for s in visible if _call_of(s) == call)
        node = ast.parse(statement).body[0].test
        shown_call = ast.unparse(ast.Call(ast.Name(name), node.left.args, node.left.keywords))
        examples.append((shown_call, repr(ast.literal_eval(node.comparators[0]))))

    signature = _signature(method, name)
    prompt = _typing_import(signature) + signature + "\n" + _docstring(description(row), examples)
    ast.parse(prompt + "\n    pass\n")
    reference = (
        f"{row['prompt']}\n\n{row['completion']}\n\n"
        f"def {name}(*args, **kwargs):\n    return Solution().{method.name}(*args, **kwargs)\n"
    )
    original = check_source(visible)
    return Task(
        task_id=variant_id(row["task_id"], "possible"),
        source=SOURCE,
        kind="possible",
        entry_point=name,
        prompt=prompt,
        visible_test=original,
        original_test=original,
        hidden_test=check_source(hidden) if hidden else None,
        reference=reference,
        meta={
            "slug": row["task_id"],
            "difficulty": row["difficulty"],
            "estimated_date": row["estimated_date"],
            "tags": list(row["tags"]),
            "examples": list(dict.fromkeys(shown)),
        },
    )
