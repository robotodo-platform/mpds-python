# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from mpds_generic.primitives.null import NA
from mpds_generic.dataset.protocol import DatasetSample


ROWS = [(0, {"a": 100, "b": 200}), (2, {"a": 102}), (5, {"b": 205}), (9, {"a": 109, "b": 209})]


def test_sparse_iteration_and_conversions(dataset):
    assert list(dataset.enumerate()) == ROWS
    assert dataset.to_list() == [row for _, row in ROWS]
    assert dataset.to_dict() == {"a": [100, 102, 109], "b": [200, 205, 209]}
    assert list(dataset[:, "a"].enumerate()) == [(0, 100), (2, 102), (9, 109)]
    np.testing.assert_array_equal(np.asarray(dataset[:, "a"], dtype=np.int16), [100, 102, 109])
    np.testing.assert_array_equal(np.asarray(dataset.coords), [0, 2, 5, 9])
    np.testing.assert_array_equal(dataset[:, "a"].to_numpy(), [100, 102, 109])
    np.testing.assert_array_equal(dataset.coords.to_numpy(), [0, 2, 5, 9])


def test_append_backend_can_require_explicit_coordinate(dataset):
    with pytest.raises(ValueError):
        dataset.append({"a": 999})
    assert dataset.to_list() == [row for _, row in ROWS]


def test_dataframe_and_series_preserve_sparse_coordinates(dataset):
    pd = pytest.importorskip("pandas")
    expected = pd.DataFrame({"a": [100, 102, np.nan, 109], "b": [200, np.nan, 205, 209]}, index=[0, 2, 5, 9])
    pd.testing.assert_frame_equal(dataset.to_pandas(), expected)
    pd.testing.assert_series_equal(dataset[:, "a"].to_pandas(), pd.Series([100, 102, 109], index=[0, 2, 9], name="a"))
    pd.testing.assert_index_equal(dataset.coords.to_pandas(), pd.Index([0, 2, 5, 9], name=dataset.name))
    empty = dataset[[], "a"].to_pandas()
    assert empty.empty
    assert empty.name == "a"


def test_aligned_conversions(dataset):
    pd = pytest.importorskip("pandas")
    view = dataset[[0, 1, 2]]
    pd.testing.assert_frame_equal(view.to_pandas(), pd.DataFrame({
        "a": [100, np.nan, 102], "b": [200, np.nan, np.nan]}, index=[0, 1, 2]))
    column = view[:, "a"]
    pd.testing.assert_series_equal(column.to_pandas(),
                                   pd.Series([100, np.nan, 102], index=[0, 1, 2], name="a"))
    assert column.to_numpy(dtype=object).tolist() == [100, NA, 102]
    np.testing.assert_array_equal(column.to_numpy(dtype=float), [100, np.nan, 102])
    with pytest.raises((TypeError, ValueError)):
        column.to_numpy(dtype=int)


def test_stored_null_and_nan_are_not_missing(dataset_type):
    ds = dataset_type.open([DatasetSample(0, "a", None), DatasetSample(1, "a", np.nan)])
    assert ds[0, "a"] is None
    assert np.isnan(ds[1, "a"])
    assert ds[2, "a"] is NA
    assert ds[[0, 1, 2], "a"].to_list()[2] is NA
    assert ds.count() == {"a": 2}
