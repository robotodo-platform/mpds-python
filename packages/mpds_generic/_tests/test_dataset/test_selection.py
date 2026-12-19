# SPDX-License-Identifier: Apache-2.0
import pytest

from mpds_generic.dataset.protocol import Selection, compose_selections
from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA
from mpds_generic.errors import ColumnNotFoundError
from mpds_generic.dataset.protocol import DatasetSample, DatasetSpec


@pytest.mark.parametrize(("subscript", "expected"), [
    (slice(0, 9), [{"a": 100, "b": 200}, {"a": 102}, {"b": 205}]),
    (slice(None, 2), [{"a": 100, "b": 200}]),
    (slice(5, None), [{"b": 205}, {"a": 109, "b": 209}]),
    ([0, 9], [{"a": 100, "b": 200}, {"a": 109, "b": 209}]),
    ([], []),
    ((slice(None), []), []),
])
def test_selection_returns_only_requested_rows(dataset, subscript, expected):
    assert dataset[subscript].to_list() == expected


def test_nested_views_intersect_both_constraints(dataset):
    selected = dataset[Interval(0, 5), ["a"]][Interval(2, 9)]
    assert selected.to_list() == [{"a": 102}]
    assert dataset[Interval(0, 2)][Interval(5, 9)].to_list() == []
    with pytest.raises(ColumnNotFoundError):
        dataset[Interval(0, 9), ["a"]][Interval(0, 9), ["b"]]


@pytest.mark.parametrize("subscript", [(0, "missing"), (0, ["a", "missing"]),
                                       (slice(None), "missing"), ([0, 1], ["missing"])])
def test_unknown_columns_raise_at_selection(dataset, subscript):
    with pytest.raises(ColumnNotFoundError):
        dataset[subscript]


def test_sparse_alignment(dataset_type):
    ds = dataset_type([DatasetSample(1, "a", 10), DatasetSample(1, "b", 20),
                       DatasetSample(3, "a", 30), DatasetSample(5, "b", 50)],
                      spec=DatasetSpec(coords={"type": "object"}, columns={
                          key: {"type": "object"} for key in ("a", "b", "c")}))
    assert ds[1] == {"a": 10, "b": 20}
    assert ds[2] is NA
    assert ds[3] == {"a": 30}
    assert ds[2, "a"] is NA
    assert ds[1, "c"] is NA
    assert ds[3, ["a", "b"]] == {"a": 30, "b": NA}
    assert ds[2, ["a", "b"]] == {"a": NA, "b": NA}
    assert ds[2, []] == {}
    assert ds[1:5, ["a", "b"]].to_list() == [{"a": 10, "b": 20}, {"a": 30, "b": NA}]
    assert ds[1:5, "c"].to_list() == []
    assert ds[:, ["a", "b"]][3] == {"a": 30, "b": NA}
    assert list(ds[:, ["a", "b"]][:, ["b", "a"]][1]) == ["b", "a"]
    view = ds[[1, 2, 3]]
    assert view.to_list() == [{"a": 10, "b": 20}, NA, {"a": 30}]
    assert view[:, "a"].to_list() == [10, NA, 30]
    assert view[:, "b"].to_list() == [20, NA, NA]
    assert view[:, "c"].to_list() == [NA, NA, NA]
    assert view[:, []].to_list() == [{}, {}, {}]
    assert ds[[1, 2, 3], ["c"]].to_list() == [{"c": NA}] * 3
    assert ds[1:4][[1, 2, 3, 5]].coords.to_list() == [1, 2, 3]
    assert view[2:].coords.to_list() == [2, 3]
    assert view[:3].coords.to_list() == [1, 2]
    assert view[[4, 5]].to_list() == []
    assert ds[[1, 3]].interpolate("nearest")[[2], "a"].to_list() in ([10], [30])
    assert ds[[1, 3]].interpolate("nearest")[1:4][[2], "a"].coords.to_list() == [2]
    with pytest.raises(TypeError):
        ds[1, "a", "b"]
    with pytest.raises(NotImplementedError):
        ds[::2]
    assert ds[[]].to_list() == []
    assert ds[1:1].to_list() == []
    assert view.count() == {"a": 2, "b": 1, "c": 0}
    assert view.shape == (3, 3)
    assert view[:, "a"].count() == 2
    assert view[:, "a"].coords.count() == 3
    assert view.to_dict() == {"a": [10, NA, 30], "b": [20, NA, NA], "c": [NA] * 3}
    assert ds.to_dict() == {"a": [10, 30], "b": [20, 50], "c": []}


def test_explicit_domain_does_not_query_samples(dataset, monkeypatch):
    view = dataset[[1, 3, 5]]
    column = view[:, "a"]

    def unexpected_query(*args, **kwargs):
        pytest.fail("explicit coordinate domain requires no sample query")

    for name in ("__mpdataset_read__", "__mpdataset_read_coords__",
                 "__mpdataset_min_coord__", "__mpdataset_max_coord__", "__mpdataset_count__"):
        monkeypatch.setattr(type(dataset), name, unexpected_query)
    assert view.coords.to_list() == [1, 3, 5]
    assert view.coords.min() == 1
    assert view.coords.max() == 5
    assert column.coords.count() == 3
    assert view[2:].coords.to_list() == [3, 5]
    assert view[:4].coords.to_list() == [1, 3]


def test_unbounded_slice_of_empty_view_is_empty(dataset):
    assert dataset[[]][:].to_list() == []


def test_unbounded_slice_does_not_query_sample_bounds(dataset, monkeypatch):
    def unexpected_query(*args, **kwargs):
        pytest.fail("unbounded slice must not query sample bounds")

    monkeypatch.setattr(type(dataset), "__mpdataset_min_coord__", unexpected_query)
    monkeypatch.setattr(type(dataset), "__mpdataset_max_coord__", unexpected_query)
    assert dataset[:].to_list() == dataset.to_list()
    assert dataset[:, "a"].to_list() == [100, 102, 109]
    assert dataset[[0, 9]][:].to_list() == dataset[[0, 9]].to_list()
    assert dataset[2:].coords.to_list() == [2, 5, 9]
    assert dataset[:5].coords.to_list() == [0, 2]


@pytest.mark.parametrize(("left", "right", "expected"), [
    (Interval(0, 2), Interval(2, 4, (False, True)), []),
    (Interval(0, 2), [3, 2, 0], [0, 2]),
    ([0, 2, 4], Interval(1, 4, (True, False)), [2]),
    ([4, 2, 2], [2, 0], [2]),
])
def test_composed_selections_keep_only_common_coordinates(left, right, expected):
    selected = compose_selections(Selection(left), Selection(right))
    assert [coord for coord in range(5) if selected.contains(coord)] == expected
