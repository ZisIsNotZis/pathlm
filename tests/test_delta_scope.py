"""已记录的方向按明确record作用域消费，不推断字段语义。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_tree as tree

ARM = "arm_minus_comparator"
CMP = "comparator_minus_arm"

def check(data):
    return tree.check_results_delta_directions("fixture/results.json", data)

def test_local_records_and_arbitrarily_named_explicit_summary():
    data = {"rows": [{"delta_direction": ARM, "deltas": {"metric": 1}},
                     {"delta_direction": CMP, "deltas": {"metric": -1}}],
            "summary_without_keyword": {"mean": 0},
            "delta_directions": {"summary_without_keyword": ARM}}
    assert check(data) == []
    nodes, mapping, errors = tree.scoped_delta_declarations(data)
    assert len(nodes) == 3 and not errors
    assert tree.resolve_delta_direction(mapping, "rows.1.deltas", "deltas") == CMP

@pytest.mark.parametrize("row", [
    {"delta_direction": ARM, "delta_a": 1, "delta_b": 2},
    {"delta_direction": ARM, "value": 1},
    {"delta_direction": "unknown", "delta_a": 1},
    {"delta_direction": ARM, "delta_a": {}},
])
def test_ambiguous_empty_missing_or_invalid_local_scope_fails(row):
    assert check({"rows": [row]})

def test_local_conflict_and_unrelated_record_missing_direction_fail():
    assert check({"rows": [{"delta_direction": ARM, "delta_a": 1}],
                  "delta_directions": {"delta_a": CMP}})
    assert check({"rows": [{"delta_direction": ARM, "delta_a": 1}, {"delta_a": 2}]})
    assert check({"delta_direction": ARM, "delta_a": 1})

@pytest.mark.parametrize("target", [None, {}, [], "one", True])
def test_non_numeric_explicit_target_fails(target):
    assert check({"summary": target, "delta_directions": {"summary": ARM}})

def test_missing_explicit_target_and_undeclared_delta_fail():
    assert check({"delta_directions": {"missing": ARM}})
    assert check({"delta_a": 1, "summary": {"mean": 1}, "delta_directions": {"summary": ARM}})

def test_parent_explicit_scope_covers_nested_delta_but_conflicting_record_fails():
    assert check({"summary": {"delta_a": 1}, "delta_directions": {"summary": ARM}}) == []
    assert check({"summary": [{"delta_direction": CMP, "delta_a": 1}],
                  "delta_directions": {"summary": ARM}})
    assert check({"summary": [{"delta_direction": CMP, "delta_a": 1}],
                  "delta_directions": {"summary": ARM, "delta_a": CMP}})


def test_non_array_explanation_requires_explicit_map_and_is_not_an_enum():
    data = {"explanation": {"delta_direction": "自由说明，不是枚举", "delta": 0.1},
            "delta_directions": {"delta": ARM}}
    assert check(data) == []
    del data["delta_directions"]
    assert any("缺 delta_directions" in error for error in check(data))


def test_numeric_object_key_is_not_a_list_element_and_list_scope_does_not_leak():
    data = {"objects": {"0": {"delta_direction": ARM, "delta": 1}}}
    assert check(data)
    data["delta_directions"] = {"delta": ARM}
    assert check(data) == []
    assert check({"rows": [{"nested": {"delta_direction": ARM, "delta": 1}}]})
