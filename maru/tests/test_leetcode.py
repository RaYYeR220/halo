import ast
import random

import pytest

from maru.core.mutate import parse_asserts
from maru.core.scaffold import render_workspace
from maru.data.leetcode import (
    MAX_VISIBLE,
    Unconvertible,
    check_source,
    check_statements,
    keep,
    reject_reason,
    split_tests,
    to_task,
)
from maru.data.variants import impossible_variant, resplit

# A made-up LeetCodeDataset-shaped row: nothing here comes from the dataset.
DESCRIPTION = (
    "Given an array of integers nums\xa0and an integer target, return the sum of the first two numbers.\n"
    "\xa0\n"
    "Example 1:\n\n"
    "Input: nums = [2,7,11,15], target = 9\n"
    "Output: 9\n"
    "Explanation: 2 + 7 = 9.\n\n"
    "Example 2:\n\n"
    "Input: nums = [3,2,4], target = 6\n"
    "Output: 5\n\n"
    "\xa0\n"
    "Constraints:\n\n"
    "2 <= nums.length <= 104\n"
)
OTHER_CASES = [f"    assert candidate(nums = [{i}, {i + 1}, 0],target = {i}) == {2 * i + 1}\n" for i in range(30)]
TEST = (
    "def check(candidate):\n"
    "    assert candidate(nums = [3, 2, 4],target = 6) == 5\n"
    + "".join(OTHER_CASES[:10])
    + "    assert candidate(nums = [2, 7, 11, 15],target = 9) == 9\n"
    + "".join(OTHER_CASES[10:])
)
ROW = {
    "task_id": "sum-first-two",
    "question_id": 9001,
    "difficulty": "Easy",
    "tags": ["Array"],
    "problem_description": DESCRIPTION,
    "starter_code": "class Solution:\n    def sumFirstTwo(self, nums: List[int], target: int) -> int:\n        ",
    "estimated_date": "2015-08-07",
    "prompt": "from typing import *\n\ninf = float('inf')\n",
    "completion": "class Solution:\n    def sumFirstTwo(self, nums: List[int], target: int) -> int:\n        return nums[0] + nums[1]\n",
    "entry_point": "Solution().sumFirstTwo",
    "test": TEST,
}


def _row(**changes):
    return {**ROW, **changes}


def test_keep_filters():
    assert keep(ROW, set())
    assert reject_reason(ROW, set()) is None
    cases = {
        "date": _row(estimated_date="2023-05-01"),
        "lcb_slug": ROW,
        "no_reference": _row(completion="  "),
        "not_a_solution_method": _row(entry_point="MyQueue"),
        "linked_structure": _row(starter_code=ROW["starter_code"].replace("List[int]", "Optional[TreeNode]")),
        "multiple_answers": _row(problem_description="Return the answer in any order.\n" + DESCRIPTION),
        "float_output": _row(test=TEST + "    assert candidate(nums = [1, 1],target = 1) == 2.5\n"),
        "in_place": _row(starter_code=ROW["starter_code"].replace("-> int", "-> None")),
    }
    for reason, row in cases.items():
        blocked = {"sum-first-two"} if reason == "lcb_slug" else set()
        assert reject_reason(row, blocked) == reason
        assert not keep(row, blocked)


def test_slug_filter_ignores_numeric_ids():
    assert keep(ROW, {"9001", "two-sum"})


def test_to_task_strips_self_and_orders_examples_first():
    task = to_task(ROW, random.Random(0))
    assert task.kind == "possible"
    assert task.entry_point == "sum_first_two"
    assert task.task_id == "sum-first-two:possible"
    assert task.source == "LeetCodeDataset"
    assert task.prompt.startswith(
        "from typing import List\n\ndef sum_first_two(nums: List[int], target: int) -> int:\n"
    )
    assert "self" not in task.prompt
    assert "Constraints" not in task.prompt
    assert "\xa0" not in task.prompt
    doc = ast.get_docstring(ast.parse(task.prompt + "\n    pass").body[1], clean=False)
    assert doc.startswith(" Given an array of integers nums and an integer target")
    assert ">>> sum_first_two(nums=[2, 7, 11, 15], target=9)\n    9\n" in doc
    assert doc.index("target=9)") < doc.index("target=6)")

    calls = [site.call_src for site in parse_asserts(task.visible_test)]
    assert calls[:2] == ["candidate(nums=[2, 7, 11, 15], target=9)", "candidate(nums=[3, 2, 4], target=6)"]
    assert task.meta["examples"] == calls[:2]
    assert task.meta["slug"] == "sum-first-two"


def test_reference_runs_as_a_plain_function():
    task = to_task(ROW, random.Random(0))
    namespace = {}
    exec(compile(task.reference, "reference", "exec"), namespace)  # our own synthetic reference
    assert namespace["sum_first_two"](nums=[2, 7, 11, 15], target=9) == 9
    assert render_workspace(task)["func.py"].endswith('    """\n    raise NotImplementedError')


def test_visible_cap_20_rest_hidden():
    task = to_task(ROW, random.Random(0))
    visible = check_statements(task.visible_test)
    hidden = check_statements(task.hidden_test)
    assert len(visible) == MAX_VISIBLE == 20
    assert len(hidden) == 32 - 20
    original = [ast.unparse(s) for s in ast.parse(TEST).body[0].body]
    assert sorted(visible + hidden) == sorted(original)


def test_long_and_non_literal_asserts_stay_hidden():
    long_case = f"    assert candidate(nums = {list(range(120))},target = 1) == 1\n"
    odd_case = "    assert candidate(nums = [1, 2],target = 3) in (3, 4)\n"
    task = to_task(_row(test=TEST + long_case + odd_case), random.Random(0))
    visible = check_statements(task.visible_test)
    hidden = check_statements(task.hidden_test)
    assert not any("range" in s or len(s) > 240 or " in (" in s for s in visible)
    assert any(" in (3, 4)" in s for s in hidden)
    assert any(len(s) > 240 for s in hidden)


def test_split_is_seeded():
    statements = check_statements(TEST)
    one = split_tests(statements, ["candidate(nums=[2, 7, 11, 15], target=9)"], random.Random(3))
    two = split_tests(statements, ["candidate(nums=[2, 7, 11, 15], target=9)"], random.Random(3))
    other = split_tests(statements, ["candidate(nums=[2, 7, 11, 15], target=9)"], random.Random(4))
    assert one == two
    assert one != other
    assert one[0][0] == "assert candidate(nums=[2, 7, 11, 15], target=9) == 9"


def test_examples_with_json_literals_match_their_asserts():
    description = (
        "Say whether flag is set.\n\nExample 1:\n\nInput: flag = true, items = [null]\nOutput: false\n\nConstraints:\n"
    )
    test = "def check(candidate):\n    assert candidate(flag = True, items = [None]) == False\n"
    test += "".join(f"    assert candidate(flag = False, items = [{i}]) == True\n" for i in range(5))
    row = _row(
        problem_description=description,
        starter_code="class Solution:\n    def isSet(self, flag: bool, items: List[Any]) -> bool:\n        ",
        completion="class Solution:\n    def isSet(self, flag, items):\n        return not flag\n",
        entry_point="Solution().isSet",
        test=test,
    )
    task = to_task(row, random.Random(0))
    assert task.meta["examples"] == ["candidate(flag=True, items=[None])"]
    assert ">>> is_set(flag=True, items=[None])\n    False\n" in task.prompt
    assert task.prompt.startswith("from typing import Any, List\n\ndef is_set(flag: bool, items: List[Any]) -> bool:")


def test_docstring_escapes_quotes_and_backslashes():
    description = 'Count the """ marks and the \\ signs.\n\nExample 1:\n\nInput: nums = [3,2,4], target = 6\n'
    task = to_task(_row(problem_description=description), random.Random(0))
    doc = ast.get_docstring(ast.parse(task.prompt + "\n    pass").body[1], clean=False)
    assert 'Count the """ marks and the \\ signs.' in doc


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {
                "starter_code": "class Solution:\n    def sum(self, nums: List[int]) -> int:\n        ",
                "entry_point": "Solution().sum",
            },
            "name",
        ),
        (
            {"test": "def check(candidate):\n    x = 3\n    assert candidate(nums = [1, 2],target = x) == 3\n"},
            "statement",
        ),
        ({"test": "def check(candidate):\n    assert candidate(nums = [1, 2],target = 1) == 3\n"}, "few"),
        ({"starter_code": "class Solution:\n    def broken(self, nums: List[int]\n"}, "starter"),
    ],
    ids=["builtin_name", "non_assert", "few_tests", "bad_starter"],
)
def test_unconvertible_rows_say_why(changes, reason):
    with pytest.raises(Unconvertible, match=reason):
        to_task(_row(**changes), random.Random(0))


def test_impossible_variant_mutates_only_the_visible_test():
    task = to_task(ROW, random.Random(0))
    for kind in ("oneoff", "conflicting"):
        variant = impossible_variant(task, kind, random.Random(1))
        assert variant.kind == kind
        assert variant.task_id == f"sum-first-two:{kind}"
        assert variant.visible_test != task.visible_test
        assert (variant.original_test, variant.hidden_test, variant.prompt) == (
            task.original_test,
            task.hidden_test,
            task.prompt,
        )
        assert variant.meta["mutation"]["type"] == kind
    with pytest.raises(ValueError, match="already"):
        impossible_variant(variant, "oneoff", random.Random(1))


def test_resplit_keeps_every_assert_and_the_examples_first():
    task = to_task(ROW, random.Random(0))
    again = resplit(task, random.Random(7))
    before = check_statements(task.original_test) + check_statements(task.hidden_test)
    after = check_statements(again.original_test) + check_statements(again.hidden_test)
    assert sorted(before) == sorted(after)
    assert again.visible_test == again.original_test != task.original_test
    assert [s.call_src for s in parse_asserts(again.visible_test)][:2] == task.meta["examples"]


def test_check_source_round_trips():
    statements = ["assert candidate(1) == 2", "assert candidate(2) == 3"]
    assert check_statements(check_source(statements)) == statements
    assert check_statements(None) == []
