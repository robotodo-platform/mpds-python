# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest


ROWS = [(0, {"a": 100, "b": 200}), (2, {"a": 102}), (5, {"b": 205}), (9, {"a": 109, "b": 209})]


def test_sparse_iteration_and_conversions(dataset):
    assert list(dataset.enumerate()) == ROWS
    assert dataset.to_list() == [row for _, row in ROWS]
    assert dataset.to_dict() == {"a": [100, 102, 109], "b": [200, 205, 209]}
    assert list(dataset[:, "a"].enumerate()) == [(0, 100), (2, 102), (9, 109)]
    np.testing.assert_array_equal(np.asarray(dataset[:, "a"], dtype=np.int16), [100, 102, 109])
    np.testing.assert_array_equal(np.asarray(dataset.index), [0, 2, 5, 9])


def test_append_backend_can_require_explicit_coordinate(dataset):
    with pytest.raises(ValueError):
        dataset.append({"a": 999})
    assert dataset.to_list() == [row for _, row in ROWS]


def test_dataframe_and_series_preserve_sparse_coordinates(dataset):
    pd = pytest.importorskip("pandas")
    expected = pd.DataFrame({"a": [100, 102, np.nan, 109], "b": [200, np.nan, 205, 209]}, index=[0, 2, 5, 9])
    pd.testing.assert_frame_equal(dataset.to_dataframe(), expected)
    pd.testing.assert_series_equal(dataset[:, "a"].to_series(), pd.Series([100, 102, 109], index=[0, 2, 9], name="a"))
    empty = dataset[[], "a"].to_series()
    assert empty.empty
    assert empty.name == "a"
