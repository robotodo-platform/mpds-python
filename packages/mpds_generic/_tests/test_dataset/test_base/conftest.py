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
    

@pytest.fixture
def resource():
    return io.BytesIO()


@pytest.fixture
def metadata():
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
def datapoints(metadata: MPMetadata):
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


@pytest.fixture
def datapoints_interleaved(datapoints: dict[str, list[Datapoint]]):
    def _make_append_args(feature_key: str, feature_datapoints: list[Datapoint]):
        for datapoint in feature_datapoints:
            yield datapoint.timestamp, {feature_key: datapoint.data}
    datapoints_interleaved = more_itertools.interleave_randomly(*(
        _make_append_args(feature_key, feature_datapoints)
        for feature_key, feature_datapoints in datapoints.items()
    ))
    return datapoints_interleaved


@pytest.fixture
def timestamps(
    datapoints: dict[str, list[Datapoint]],
):
    timestamps = set()
    
    for datapoint_list in datapoints.values():
        for datapoint in datapoint_list:
            timestamps.add(datapoint.timestamp)

    return sorted(set(timestamps))