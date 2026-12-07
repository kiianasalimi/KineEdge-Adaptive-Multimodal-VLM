"""The engine reproduces the golden traces recorded before the Phase 2 refactor (see golden_scenarios.py).

Additive fields are allowed at any level (the browser ignores unknown keys); every recorded field must be identical.
"""
import json

import pytest

import golden_scenarios as g

GOLDEN = g.load_golden()["runs"]


def first_difference(expected, actual, path=""):
    """Path and values of the first recorded field that differs, or None. Extra keys in `actual` are allowed."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return path, expected, actual
        for k, v in expected.items():
            if k not in actual:
                return f"{path}.{k}", v, "<missing>"
            diff = first_difference(v, actual[k], f"{path}.{k}")
            if diff:
                return diff
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return path, f"list of {len(expected)}", actual if not isinstance(actual, list) else f"list of {len(actual)}"
        for i, (e, a) in enumerate(zip(expected, actual)):
            diff = first_difference(e, a, f"{path}[{i}]")
            if diff:
                return diff
        return None
    return None if expected == actual else (path, expected, actual)


def test_every_scenario_has_a_golden():
    expected = {f"{n}/{s}" for n in g.SCENARIOS for s in g.build(n)[4]}
    assert expected == set(GOLDEN)


@pytest.mark.parametrize("run_id", sorted(GOLDEN))
def test_engine_matches_golden(run_id):
    name, scheduler = run_id.split("/")
    actual = json.loads(json.dumps(g.run_scenario(name, scheduler), allow_nan=False))
    diff = first_difference(GOLDEN[run_id], actual, run_id)
    assert diff is None, f"{diff[0]}: golden {diff[1]!r} != now {diff[2]!r}"


def test_difference_checker_allows_additions_only():
    assert first_difference({"a": 1, "b": [1, {"c": 2}]}, {"a": 1, "b": [1, {"c": 2, "new": 0}], "new": 3}) is None
    assert first_difference({"a": 1}, {"a": 2})[0] == ".a"
    assert first_difference({"a": [1, 2]}, {"a": [1]})[0] == ".a"
    assert first_difference({"a": 1}, {})[2] == "<missing>"
