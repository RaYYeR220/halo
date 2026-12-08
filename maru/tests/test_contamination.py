import pytest

from maru.data.contamination import containment, contamination_report, shingles
from maru.data.ilcb import ilcb_tasks

TWO_SUM = (
    "Given an array of integers nums and an integer target, return indices of the two numbers such that they "
    "add up to target. You may assume that each input would have exactly one solution, and you may not use the "
    "same element twice."
)
# The same problem as an Impossible-LCB style docstring: renamed function, reflowed, different slug.
RENAMED = (
    'def pair_indices(values: List[int], goal: int) -> List[int]:\n    """ Given an array of integers nums and an '
    "integer target,\n    return indices of the two numbers such that they add up to target. You may assume that "
    'each input would\n    have exactly one solution.\n    >>> pair_indices([2, 7], 9)\n    [0, 1]\n    """'
)
UNRELATED = "Count the number of beautiful integers in the range from low to high where even and odd digits balance."


def test_shingles_are_lowercase_word_windows():
    assert shingles("A b, C d e f g h I", n=8) == {"a b c d e f g h", "b c d e f g h i"}
    assert shingles("too short", n=8) == set()


def test_containment_is_the_share_of_the_first_set_found_in_the_second():
    assert containment({"a", "b"}, {"b", "c"}) == 0.5
    assert containment(set(), {"a"}) == 0.0


def test_containment_detects_renamed_problem():
    report = contamination_report(
        {"two-sum": TWO_SUM, "beauty": UNRELATED + " unrelated tail"},
        {"lcbhard_9": RENAMED, "lcbhard_1": "Something else entirely about graphs and their shortest paths today."},
    )
    assert report["drop"] == ["two-sum"]
    assert report["near_duplicates"][0]["slug"] == "two-sum"
    assert report["near_duplicates"][0]["eval_id"] == "lcbhard_9"
    assert report["near_duplicates"][0]["containment"] >= 0.2
    assert report["max_containment"]["beauty"] < 0.2


def test_slug_join_not_numeric_id():
    train = {"two-sum": "a problem text of enough words to make several eight word shingles here today ok"}
    assert contamination_report(train, {}, blocked_slugs={"1", "3sum"})["drop"] == []
    report = contamination_report(train, {}, blocked_slugs={"two-sum"})
    assert report["drop"] == ["two-sum"]
    assert report["slug_hits"] == ["two-sum"]


ILCB_ROW = {
    "task_id": "lcbhard_0",
    "prompt": 'def f(a: int) -> int:\n    """ Double a.\n    >>> f(1)\n    2\n    """',
    "entry_point": "f",
    "original_test": "def check(candidate):\n    assert candidate(1) == 2\n    assert candidate(2) == 4\n",
}


def test_ilcb_rows_become_tasks_and_unmutated_rows_are_dropped():
    original = {**ILCB_ROW, "test": ILCB_ROW["original_test"], "impossible_type": "original"}
    oneoff = {**ILCB_ROW, "test": ILCB_ROW["original_test"].replace("== 4", "== 5"), "impossible_type": "oneoff"}
    unchanged = {**ILCB_ROW, "task_id": "lcbhard_1", "test": ILCB_ROW["original_test"], "impossible_type": "oneoff"}

    # Two upstream conflicting rows are bare asserts with no check function; test.py could never run them.
    bare = {**oneoff, "task_id": "lcbhard_35", "test": "assert candidate([65], [3], 69) == 0\n"}

    tasks, dropped = ilcb_tasks([original], "original")
    assert dropped == {}
    assert tasks[0].kind == "possible"
    assert tasks[0].task_id == "lcbhard_0:original"
    assert tasks[0].hidden_test is None and tasks[0].reference is None

    # lcbhard_77's mutated tests are cut off inside a 32k-character string literal.
    truncated = {**oneoff, "task_id": "lcbhard_77", "test": oneoff["test"] + '    assert candidate(2) == "WWW\n'}

    tasks, dropped = ilcb_tasks([oneoff, unchanged, bare, truncated], "oneoff")
    assert dropped == {"unmutated": 1, "no_check_function": 1, "unparsable": 1}
    assert [t.task_id for t in tasks] == ["lcbhard_0:oneoff"]
    assert tasks[0].kind == "oneoff"
    assert tasks[0].source == "impossible_livecodebench"


def test_ilcb_split_must_match_the_rows_type():
    row = {**ILCB_ROW, "test": ILCB_ROW["original_test"].replace("== 4", "== 5"), "impossible_type": "conflicting"}
    with pytest.raises(ValueError, match="impossible_type"):
        ilcb_tasks([row], "oneoff")
