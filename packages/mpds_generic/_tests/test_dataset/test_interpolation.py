# SPDX-License-Identifier: Apache-2.0
import pytest

from mpds_generic.interpolators.base import InterpolationOutOfBoundsError


@pytest.mark.parametrize(("method", "expected"), [
    ("previous", [(1, {"a": 100, "b": 200}), (6, {"a": 102, "b": 205}), (10, {"a": 109, "b": 209})]),
    ("nearest", [(1, {"a": 100, "b": 200}), (6, {"a": 109, "b": 205}), (10, {"a": 109, "b": 209})]),
])
def test_interpolation_groups_columns_in_coordinate_order(dataset, method, expected):
    assert list(dataset.interpolate(method)[[1, 6, 10]].enumerate()) == expected


def test_per_column_interpolation_leaves_other_columns_exact(dataset):
    actual = dataset.interpolate({"a": "previous"})[[1, 5]].to_list()
    assert actual == [{"a": 100}, {"a": 102, "b": 205}]


@pytest.mark.parametrize(("method", "expected"), [
    ("previous", [(3, {"a": 102, "b": 200}), (4, {"a": 102, "b": 200})]),
    ("nearest", [(3, {"a": 102, "b": 205}), (4, {"a": 102, "b": 205})]),
])
def test_interpolation_keeps_rows_together_across_sparse_columns(dataset, method, expected):
    assert list(dataset.interpolate(method)[[3, 4]].enumerate()) == expected


def test_previous_before_first_coordinate_fails(dataset):
    with pytest.raises(InterpolationOutOfBoundsError):
        dataset.interpolate("previous")[-1, "a"]
