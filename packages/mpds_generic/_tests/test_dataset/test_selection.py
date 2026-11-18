import pytest

from mpds_generic.dataset.protocol import Selection, compose_selections
from mpds_generic.primitives.interval import Interval


@pytest.mark.parametrize(("subscript", "expected"), [
    (slice(0, 9), [{"a": 100, "b": 200}, {"a": 102}, {"b": 205}]),
    (slice(None, 2), [{"a": 100, "b": 200}]),
    (slice(5, None), [{"b": 205}, {"a": 109, "b": 209}]),
    ([9, 0, 9], [{"a": 100, "b": 200}, {"a": 109, "b": 209}]),
    ([], []),
    ((slice(None), []), []),
])
def test_selection_returns_only_requested_rows(dataset, subscript, expected):
    assert dataset[subscript].to_list() == expected


def test_nested_views_intersect_both_constraints(dataset):
    selected = dataset[Interval(0, 5), ["a"]][Interval(2, 9)]
    assert selected.to_list() == [{"a": 102}]
    assert selected.spec["columns"] == {"a": {"type": "object"}}
    assert dataset[Interval(0, 2)][Interval(5, 9)].to_list() == []
    assert dataset[Interval(0, 9), ["a"]][Interval(0, 9), ["b"]].to_list() == []


@pytest.mark.parametrize("subscript", [1, (0, "missing"), (2, ["a", "b"])])
def test_missing_rows_or_requested_values_raise(dataset, subscript):
    with pytest.raises(KeyError):
        dataset[subscript]


def test_unbounded_slice_of_empty_view_is_empty(dataset):
    assert dataset[[]][:].to_list() == []


@pytest.mark.parametrize(("left", "right", "expected"), [
    (Interval(0, 2), Interval(2, 4, (False, True)), []),
    (Interval(0, 2), [3, 2, 0], [0, 2]),
    ([0, 2, 4], Interval(1, 4, (True, False)), [2]),
    ([4, 2, 2], [2, 0], [2]),
])
def test_composed_selections_keep_only_common_coordinates(left, right, expected):
    selected = compose_selections(Selection(left), Selection(right))
    assert [coord for coord in range(5) if selected.contains(coord)] == expected
