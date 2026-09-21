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

from mpds_generic._tests._utils.random import random_utf8_string
from mpds_generic._tests._utils.fingerprint import compute_data_fingerprint
from mpds_generic._tests._utils.mapping import flatten_mapping, get_mappings_common_by_key

from mpds_generic.dataset.base import BaseMPDataset
from mpds_generic.dataset.proto import MPMetadata
from mpds_generic.primitives.interval import Interval


_T = TypeVar("_T")
_Missing = Sentinel("_Missing")


class Datapoint(NamedTuple, Generic[_T]):
    timestamp: int | float | fractions.Fraction | _Missing = _Missing
    data: _T | _Missing = _Missing
    lossless: bool = True

    @property
    def fingerprint(self):
        # TODO
        return None

        if not self.lossless:
            return self.timestamp

        data_fingerprint = compute_data_fingerprint(self.data)
        return (self.timestamp, data_fingerprint)
    
    def __hash__(self):
        return hash(self.fingerprint)
    
    def __eq__(self, other: "Datapoint"):
        if not self.lossless or not other.lossless:
            return self.timestamp == other.timestamp
        return self.fingerprint == other.fingerprint
    
    def __repr__(self):
        return f"<{self.__class__.__qualname__} {self.timestamp} {self.fingerprint}>"


class BaseTestMPDataset(abc.ABC):
    @pytest.fixture
    @abc.abstractmethod
    def MPDatasetImpl(self) -> Type[BaseMPDataset]:
        ...

    @pytest.fixture
    def resource(self):
        return io.BytesIO()
    
    @pytest.fixture
    def metadata(self):
        return {
            "features": {
                "sample_image": {
                    "type": "video/*",
                    "time_base": "1/69",
                    "lossless": False,
                },
                "sample_json": {
                    "type": "application/json",
                    "time_base": "1/420",
                    random_utf8_string(1024): random_utf8_string(1024),
                    "lossless": True,
                },
                "sample_tensor": {
                    "type": "application/vnd.mpds.arraycodec",
                    "lossless": True,
                },
            },
            random_utf8_string(1024): random_utf8_string(1024),
            random_utf8_string(1024): {random_utf8_string(1024): [random_utf8_string(1024)]},
        }

    @pytest.fixture
    def datapoints(self, metadata: MPMetadata):
        return {
            "sample_image": list(
                Datapoint(
                    fractions.Fraction(metadata["features"]["sample_image"]["time_base"]) * i, 
                    numpy.empty((16, 24, 3), dtype=numpy.uint8),
                )
                for i in range(11, 26)
            ),
            "sample_json": list(
                Datapoint(
                    fractions.Fraction(metadata["features"]["sample_json"]["time_base"]) * i,
                    {"foo": "bar"},
                )
                for i in range(69, 96)
            ),
            "sample_tensor": list(
                Datapoint(
                    i,
                    numpy.empty((16, )),
                )
                for i in range(42, 69)
            ),
        }

    def test_create_open(
        self, 
        MPDatasetImpl: Type[BaseMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
    ):
        with MPDatasetImpl.create(resource, metadata=metadata):
            pass
            
        with MPDatasetImpl.open(resource):
            pass

    def test_name(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
    ):
        with MPDatasetImpl.create(resource, metadata=metadata) as dataset:
            dataset.name
            
        with MPDatasetImpl.open(resource):
            dataset.name

    def test_metadata(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
    ):
        def _assert_metadata_equal(
            metadata: MPMetadata,
            expected_metadata: MPMetadata,
        ):
            fingerprint = flatten_mapping(metadata)
            expected_fingerprint = flatten_mapping(expected_metadata)
            fingerprint, expected_fingerprint = get_mappings_common_by_key(
                fingerprint, 
                expected_fingerprint,
            )
            assert fingerprint == expected_fingerprint

        with MPDatasetImpl.create(
            resource,
            metadata=metadata,
        ) as dataset:
            _assert_metadata_equal(dataset.metadata, expected_metadata=metadata)

        with MPDatasetImpl.open(resource) as dataset:
            _assert_metadata_equal(dataset.metadata, expected_metadata=metadata)

    def test_shape(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        test_append: contextlib.AbstractContextManager[io.BytesIO | str],
        metadata: MPMetadata,
        timestamps: list[int | float | fractions.Fraction],
    ):
        with (
            test_append as resource,
            MPDatasetImpl.open(resource) as dataset,
        ):
            assert dataset.shape == (len(timestamps), len(metadata["features"]))

    @pytest.fixture
    def test_append(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
        datapoints: dict[str, list[Datapoint]],
    ):
        with MPDatasetImpl.create(resource, metadata=metadata) as dataset:
            def _make_append_args(feature_key: str, feature_datapoints: list[Datapoint]):
                for datapoint in feature_datapoints:
                    yield datapoint.timestamp, {feature_key: datapoint.data}
            datapoints_interleaved = more_itertools.interleave_randomly(*(
                _make_append_args(feature_key, feature_datapoints)
                for feature_key, feature_datapoints in datapoints.items()
            ))
            for timestamp, data in datapoints_interleaved:
                dataset.append(time=timestamp, data=data)
        yield resource

    # TODO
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
        ...

    def test_count(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        test_append: contextlib.AbstractContextManager[io.BytesIO | str],
        datapoints: dict[str, list[Datapoint]],
    ):
        with (
            test_append as resource,
            MPDatasetImpl.open(resource) as dataset,
        ):
            count_actual = dataset.count()

            count = {
                feature_key: len(datapoints[feature_key])
                for feature_key in datapoints.keys()
            }

            assert count_actual == count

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
        datapoints: dict[str, list[Datapoint]],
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
            
    def test___getitem__(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        test_append: contextlib.AbstractContextManager[io.BytesIO | str],
        datapoints: dict[str, list[Datapoint]],
    ):
        ...

    @pytest.fixture
    def timestamps(
        self,
        datapoints: dict[str, list[Datapoint]],
    ):
        timestamps = set()
        
        for datapoint_list in datapoints.values():
            for datapoint in datapoint_list:
                timestamps.add(datapoint.timestamp)

        return sorted(set(timestamps))

    # class TestMPDataset__getitem__: ...

    class TestMPDatasetTimeline:
        def test_name(
            self,
            MPDatasetImpl: Type[BaseMPDataset],
            test_append: contextlib.AbstractContextManager[io.BytesIO | str],
        ):
            with (
                test_append as resource,
                MPDatasetImpl.open(resource) as dataset,
            ):
                dataset.timeline.name

        def test_range(
            self,
            MPDatasetImpl: Type[BaseMPDataset],
            test_append: contextlib.AbstractContextManager[io.BytesIO | str],
            timestamps: list[int | float | fractions.Fraction],
        ):
            with (
                test_append as resource,
                MPDatasetImpl.open(resource) as dataset,
            ):
                # TODO equality check??
                range = Interval(begin=timestamps[0], end=timestamps[-1], inclusive=(True, True))
                assert dataset.timeline.range.contains(range)

        def test_count(
            self,
            MPDatasetImpl: Type[BaseMPDataset],
            test_append: contextlib.AbstractContextManager[io.BytesIO | str],
            timestamps: list[int | float | fractions.Fraction],
        ):
            with (
                test_append as resource,
                MPDatasetImpl.open(resource) as dataset,
            ):
                assert dataset.timeline.count() == len(timestamps)

        def test___iter__(
            self,
            MPDatasetImpl: Type[BaseMPDataset],
            test_append: contextlib.AbstractContextManager[io.BytesIO | str],
            timestamps: list[int | float | fractions.Fraction],
        ):
            with (
                test_append as resource,
                MPDatasetImpl.open(resource) as dataset,
            ):
                assert list(dataset.timeline) == timestamps        
