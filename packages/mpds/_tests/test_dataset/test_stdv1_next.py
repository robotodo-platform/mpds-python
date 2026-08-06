# SPDX-License-Identifier: Apache-2.0

import collections
import fractions
import hashlib
import io
import json
from typing import Type, TypeVar, Generic, Any
from typing_extensions import NamedTuple

import numpy
import pytest
import more_itertools
from mpds.dataset.base import MPMetadata, ProtoMPDataset


_T = TypeVar("_T")


def _array_fingerprint(value: Any) -> tuple[str, tuple[int, ...], str, str]:
    array = numpy.asarray(value)

    if array.dtype.hasobject:
        raise TypeError(
            "Object-dtype arrays cannot be fingerprinted from their raw bytes "
            "because those bytes may contain process-specific object pointers."
        )

    # C-order canonicalizes views with different strides but identical values.
    payload = array.tobytes(order="C")
    digest = hashlib.blake2b(payload, digest_size=32).hexdigest()

    return (
        "array",
        array.shape,
        array.dtype.str,
        digest,
    )


def _data_fingerprint(value: Any) -> Any:
    # Explicitly detect array protocols so scalars such as integers are not
    # accidentally converted into zero-dimensional arrays.
    if (
        isinstance(value, numpy.ndarray)
        or hasattr(value, "__array__")
        or hasattr(value, "__array_interface__")
        or hasattr(value, "__array_struct__")
    ):
        return _array_fingerprint(value)

    try:
        serialized = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Cannot construct a stable fingerprint for {type(value).__qualname__}"
        ) from exc

    return ("json", serialized)


class Datapoint(NamedTuple, Generic[_T]):
    timestamp: int | float | fractions.Fraction
    data: _T
    lossless: bool = True

    @property
    def fingerprint(self):
        if not self.lossless:
            return self.timestamp

        data_fingerprint = _data_fingerprint(self.data)
        return (self.timestamp, data_fingerprint)
    
    def __hash__(self):
        return hash(self.fingerprint)
    
    def __eq__(self, other: "Datapoint"):
        if not self.lossless or not other.lossless:
            return self.timestamp == other.timestamp
        return self.fingerprint == other.fingerprint
    
    def __repr__(self):
        return f"<{self.__class__.__qualname__} {self.timestamp} {self.fingerprint}>"


class ProtoTestMPDataset:
    @pytest.fixture
    def MPDatasetImpl(self):
        raise NotImplementedError
    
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
        MPDatasetImpl: Type[ProtoMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
    ):
        with MPDatasetImpl.create(resource, metadata=metadata):
            pass
            
        with MPDatasetImpl.open(resource):
            pass

    def test_metadata(
        self,
        MPDatasetImpl: Type[ProtoMPDataset],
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

    def test_select(
        self,
        MPDatasetImpl: Type[ProtoMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
    ):
        ...

    @pytest.fixture
    def test_append(
        self,
        MPDatasetImpl: Type[ProtoMPDataset],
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
        return resource        

    def test_append_traverse(
        self,
        test_append: io.BytesIO | str,
        MPDatasetImpl: Type[ProtoMPDataset],
        metadata: MPMetadata,
        datapoints: dict[str, list[Datapoint]],
    ):
        resource = test_append

        readback_datapoints = collections.defaultdict[str, list[Datapoint]](list)

        with MPDatasetImpl.open(resource) as dataset:
            for timestamp, feature_key, feature_data in dataset.traverse():
                assert timestamp is not None
                readback_datapoints[feature_key].append(
                    Datapoint(
                        timestamp, 
                        feature_data, 
                        lossless=metadata["features"][feature_key].get("lossless", False),
                    )
                )

        assert readback_datapoints == datapoints

    def test_append_count(
        self,
        test_append: io.BytesIO | str,
        MPDatasetImpl: Type[ProtoMPDataset],
        datapoints: dict[str, list[Datapoint]],
    ):
        resource = test_append

        with MPDatasetImpl.open(resource) as dataset:
            count = dataset.count()

            expected_count = {
                feature_key: len(datapoints[feature_key])
                for feature_key in datapoints.keys()
            }

            assert count == expected_count

    def test_append_timeline(
        self,
        test_append: io.BytesIO | str,
        MPDatasetImpl: Type[ProtoMPDataset],
        datapoints: dict[str, list[Datapoint]],
    ):
        resource = test_append

        with MPDatasetImpl.open(resource) as dataset:           
            expected_timestamps = sorted(set(
                datapoint.timestamp
                for _, datapoints in datapoints.items()
                for datapoint in datapoints
            ))

            dataset.timeline.name

            assert list(dataset.timeline) == expected_timestamps

            assert dataset.timeline.count() == len(expected_timestamps)

            # TODO
            dataset.timeline.range

            assert dataset.timeline.begin == expected_timestamps[0]

            # TODO
            dataset.timeline.end


# TODO mv
from mpds.dataset.stdv1 import MPDataset


class TestMPDataset(ProtoTestMPDataset):
    @pytest.fixture
    def MPDatasetImpl(self):
        return MPDataset
    


# TODO mv _utils
from collections.abc import Mapping
from typing import Any


def flatten_mapping(
    mapping: Mapping[str, Any],
    prefix: tuple[str, ...] = (),
) -> dict[tuple[str, ...], Any]:
    flattened: dict[tuple[str, ...], Any] = {}

    for key, value in mapping.items():
        path = (*prefix, key)

        if isinstance(value, Mapping):
            flattened.update(flatten_mapping(value, path))
        else:
            flattened[path] = value

    return flattened


def get_mappings_common_by_key(
    left: Mapping,
    right: Mapping,
):
    left_flat = flatten_mapping(left)
    right_flat = flatten_mapping(right)
    common_keys = left_flat.keys() & right_flat.keys()

    return (
        {key: left_flat[key] for key in common_keys},
        {key: right_flat[key] for key in common_keys},
    )


import random


def random_utf8_string(
    length: int = 1,
    *,
    rng: random.Random | None = None,
) -> str:
    rng = rng or random.Random()

    result = []

    while len(result) < length:
        codepoint = rng.randint(0, 0x10FFFF)

        if 0xD800 <= codepoint <= 0xDFFF:
            continue

        result.append(chr(codepoint))

    return "".join(result)