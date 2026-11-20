# SPDX-License-Identifier: Apache-2.0
from mpds_generic.primitives.interval import Interval


def test_sparse_shape_counts_and_index(dataset):
    assert dataset.shape == (4, 2)
    assert list(dataset.index) == [0, 2, 5, 9]
    assert dataset.index.range == Interval(0, 9)
    column = dataset[:, "a"]
    assert column.count() == 3
    assert list(column.index) == [0, 2, 9]
    assert column.index.range == Interval(0, 9)



def test_empty_dataset_attributes(dataset_type):
    empty = dataset_type.open([])
    assert empty.shape == (0, 0)
    assert empty.index.to_list() == []
    assert empty.index.range.is_empty
