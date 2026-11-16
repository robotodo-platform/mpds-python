# SPDX-License-Identifier: Apache-2.0

import abc
import collections
import contextlib
import fractions
import hashlib
import io
import json
from typing import Type, TypeVar, Generic
from typing_extensions import NamedTuple, Sentinel

import numpy
import pytest
import more_itertools

from mpds_generic.dataset.base import BaseMPDataset, MPDatasetColumn, MPMetadata
from mpds_generic.dataset.dummy import DummyMPDataset
from mpds_generic.primitives.interval import Interval
# TODO
from mpds_generic._tests.test_dataset.test_base.conftest import Datapoint


class TestManipulation(abc.ABC):
    @pytest.fixture
    def MPDatasetImpl(self) -> Type[BaseMPDataset]:
        return DummyMPDataset

    @pytest.fixture
    def test_append(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
        datapoints_interleaved,
    ):
        with MPDatasetImpl.create(resource, metadata=metadata) as dataset:
            for timestamp, data in datapoints_interleaved:
                dataset.append(time=timestamp, data=data)
        yield resource

    # TODO
    @pytest.mark.xfail
    def test_append_error(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
    ):
        with MPDatasetImpl.create(resource, metadata=metadata) as dataset:
            # TODO
            # with pytest.raises(NotImplementedError):
            #     dataset.append(time=0, data={})
            ...
        raise NotImplementedError

    def test_enumerate(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        test_append: contextlib.AbstractContextManager[io.BytesIO | str],
        datapoints: dict[str, list[Datapoint]],
    ):
        with (
            test_append as resource,
            MPDatasetImpl.open(resource) as dataset,
        ):
            datapoints_actual = collections.defaultdict(list)

            for timestamp, data in dataset.enumerate():
                for feature_key, feature_data in data.items():
                    datapoints_actual[feature_key].append(Datapoint(timestamp=timestamp, data=feature_data))

            assert dict(datapoints_actual) == datapoints

    def test___iter__(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        test_append: contextlib.AbstractContextManager[io.BytesIO | str],
        datapoints,
    ):
        with (
            test_append as resource,
            MPDatasetImpl.open(resource) as dataset,
        ):
            datapoints_actual = collections.defaultdict(list)

            for data in dataset:
                for feature_key, feature_data in data.items():
                    datapoints_actual[feature_key].append(Datapoint(data=feature_data))

            assert dict(datapoints_actual) == {
                k: [Datapoint(data=dp.data) for dp in v]
                for k, v in datapoints.items()
            }

    @pytest.fixture
    def curated_resource(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
    ):
        resource = io.BytesIO()
        with MPDatasetImpl.create(resource, metadata={
            "features": {
                "a": {"type": "application/json", "time_base": 1},
                "b": {"type": "application/json", "time_base": 1},
            }
        }) as dataset:
            dataset.append(time=0, data={"a": 100, "b": 200})
            dataset.append(time=2, data={"a": 102})
            dataset.append(time=5, data={"b": 205})
            dataset.append(time=9, data={"a": 109, "b": 209})
        return resource
    
    @pytest.mark.parametrize(
        "subscript, expected",
        [
            pytest.param(0, {"a": 100, "b": 200}, id="row"),
            pytest.param(2, {"a": 102}, id="sparse-row"),
            pytest.param((0, ["b"]), {"b": 200}, id="row-subset"),
            pytest.param((0, ["a", "b"]), {"a": 100, "b": 200}, id="row-all-keys"),
            pytest.param((2, ["a", "b"]), {"a": 102}, id="sparse-row-subset"),
            pytest.param((0, []), {}, id="row-empty-keys"),
            pytest.param((9, "a"), 109, id="scalar-a"),
            pytest.param((0, "b"), 200, id="scalar-b"),
        ],
    )
    def test___getitem__(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        curated_resource: contextlib.AbstractContextManager[io.BytesIO | str],
        subscript,
        expected,
    ):
        with (
            curated_resource as resource,
            MPDatasetImpl.open(resource) as dataset,
        ):
            result = dataset[subscript]
            assert type(result) is type(expected)
            assert result == expected

    @pytest.mark.parametrize(
        "coords, expected",
        [
            pytest.param(slice(2, 9), [(2, {"a": 102}), (5, {"b": 205})], id="slice"),
            pytest.param([2, 9], [(2, {"a": 102}), (9, {"a": 109, "b": 209})], id="points"),
            pytest.param(Interval(2, 9), [(2, {"a": 102}), (5, {"b": 205}), (9, {"a": 109, "b": 209})], id="closed-interval"),
            pytest.param(Interval(2, 9, inclusive=(False, False)), [(5, {"b": 205})], id="open-interval"),
            pytest.param(slice(None), [(0, {"a": 100, "b": 200}), (2, {"a": 102}), (5, {"b": 205}), (9, {"a": 109, "b": 209})], id="full-slice"),
            pytest.param(slice(None, 2), [(0, {"a": 100, "b": 200})], id="slice-no-start"),
            pytest.param(slice(9, None), [(9, {"a": 109, "b": 209})], id="slice-no-stop"),
            pytest.param([], [], id="empty-points"),
            pytest.param(slice(3, 5), [], id="empty-slice"),
            pytest.param(Interval(3, 4), [], id="empty-interval"),
        ],
    )
    def test___getitem___lazy(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        curated_resource: contextlib.AbstractContextManager[io.BytesIO | str],
        coords,
        expected,
    ):
        with (
            curated_resource as resource,
            MPDatasetImpl.open(resource) as dataset,
        ):
            view = dataset[coords]
            assert isinstance(view, MPDatasetImpl)
            assert view.metadata == dataset.metadata
            assert list(view.enumerate()) == expected

            for keys in (["a"], ["b"], ["a", "b"], []):
                view = dataset[coords, keys]
                assert isinstance(view, MPDatasetImpl)
                assert view.metadata["features"] == {
                    key: dataset.metadata["features"][key] for key in keys
                }
                expected_rows = [
                    (time, {key: row[key] for key in keys if key in row})
                    for time, row in expected
                    if any(key in row for key in keys)
                ]
                assert list(view.enumerate()) == expected_rows

            for key in ("a", "b"):
                column = dataset[coords, key]
                assert isinstance(column, MPDatasetColumn)
                assert column.name == key
                assert list(column.enumerate()) == [
                    (time, row[key]) for time, row in expected if key in row
                ]

    @pytest.mark.parametrize(
        "subscript, error",
        [
            pytest.param(1, KeyError, id="missing-coord"),
            pytest.param((3, "a"), KeyError, id="missing-coord-key"),
            pytest.param((3, ["a"]), KeyError, id="missing-coord-keys"),
            pytest.param((0, "missing"), KeyError, id="coord-missing-key"),
            pytest.param((0, ["missing"]), KeyError, id="coord-missing-keys"),
        ],
    )
    def test___getitem___error(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        curated_resource: contextlib.AbstractContextManager[io.BytesIO | str],
        subscript,
        error,
    ):
        with (
            curated_resource as resource,
            MPDatasetImpl.open(resource) as dataset,
        ):
            with pytest.raises(error):
                dataset[subscript]

    @pytest.mark.parametrize(
        "subscript, error",
        [
            pytest.param(([0, 2], "missing"), KeyError, id="points-missing-key"),
            pytest.param(([0, 2], ["missing"]), KeyError, id="points-missing-keys"),
            pytest.param((slice(0, 9), "missing"), KeyError, id="slice-missing-key"),
            pytest.param((slice(0, 9), ["missing"]), KeyError, id="slice-missing-keys"),
            pytest.param((Interval(0, 9), "missing"), KeyError, id="interval-missing-key"),
            pytest.param((Interval(0, 9), ["missing"]), KeyError, id="interval-missing-keys"),
        ],
    )
    def test___getitem___lazy_error(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        curated_resource: contextlib.AbstractContextManager[io.BytesIO | str],
        subscript,
        error,
    ):
        with (
            curated_resource as resource,
            MPDatasetImpl.open(resource) as dataset,
        ):
            with pytest.raises(error):
                result = dataset[subscript]
                list(result.enumerate())
