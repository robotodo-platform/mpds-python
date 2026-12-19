# SPDX-License-Identifier: Apache-2.0
from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA
from mpds_generic.dataset.protocol import DatasetSample


def test_sparse_shape_counts_and_index(dataset):
    assert dataset.shape == (4, 2)
    assert list(dataset.coords) == [0, 2, 5, 9]
    assert dataset.coords.min() == 0
    assert dataset.coords.max() == 9
    assert not hasattr(dataset.coords, "range")
    column = dataset[:, "a"]
    assert column.count() == 3
    assert list(column.coords) == [0, 2, 9]
    assert column.coords.min() == 0
    assert column.coords.max() == 9

def test_coords_construction_does_not_read_coordinates(dataset, monkeypatch):
    def unexpected_read(*args, **kwargs):
        raise AssertionError("constructing an index must not read dataset metadata or samples")

    column = dataset[Interval(0, 9), "a"]
    with monkeypatch.context() as patch:
        for name in ("__mpdataset_min_coord__", "__mpdataset_max_coord__", "__mpdataset_count__",
                     "__mpdataset_read_coords__", "__mpdataset_read__"):
            patch.setattr(type(dataset), name, unexpected_read)
        assert dataset.coords is dataset.coords
        assert column.coords is column.coords

    assert dataset.coords.min() == 0
    assert dataset.coords.max() == 9
    assert list(column.coords) == [0, 2, 9]



def test_empty_dataset_attributes(dataset_type):
    empty = dataset_type.open([])
    assert empty.shape == (0, 0)
    assert empty.coords.to_list() == []
    assert empty.coords.min() is NA
    assert empty.coords.max() is NA


def test_row_iteration_merges_per_column_ordered_streams(dataset_type):
    dataset = dataset_type.open([
        DatasetSample(0, "a", 10),
        DatasetSample(2, "a", 12),
        DatasetSample(0, "b", 20),
        DatasetSample(5, "b", 25),
        DatasetSample(9, "a", 19),
        DatasetSample(9, "b", 29),
    ])

    assert list(dataset.enumerate()) == [
        (0, {"a": 10, "b": 20}),
        (2, {"a": 12}),
        (5, {"b": 25}),
        (9, {"a": 19, "b": 29}),
    ]
