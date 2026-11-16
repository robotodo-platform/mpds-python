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

from mpds_generic.dataset.base import BaseMPDataset, MPMetadata
from mpds_generic.dataset.dummy import DummyMPDataset
from mpds_generic._tests._utils.random import random_utf8_string
from mpds_generic._tests._utils.fingerprint import compute_data_fingerprint
from mpds_generic._tests._utils.mapping import flatten_mapping, get_mappings_common_by_key


class TestAttributes(abc.ABC):
    @pytest.fixture
    def MPDatasetImpl(self) -> Type[BaseMPDataset]:
        return DummyMPDataset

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

    @pytest.mark.xfail
    def test_metadata_error(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
    ):
        # TODO
        raise NotImplementedError

    @pytest.fixture
    def prepopulated_dataset(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        resource: io.BytesIO | str,
        metadata: MPMetadata,
        datapoints_interleaved: ...,
    ):
        with MPDatasetImpl.create(resource, metadata=metadata) as dataset:
            for timestamp, data in datapoints_interleaved:
                dataset.append(time=timestamp, data=data)
            yield dataset

    def test_shape(
        self,
        prepopulated_dataset: BaseMPDataset,
        metadata: MPMetadata,
        timestamps: list[int | float | fractions.Fraction],
    ):
        with prepopulated_dataset as dataset:
            assert dataset.shape == (len(timestamps), len(metadata["features"]))

    def test_count(
        self,
        prepopulated_dataset: BaseMPDataset,
        datapoints: ...,
    ):
        with prepopulated_dataset as dataset:
            count_actual = dataset.count()
            count = {
                feature_key: len(datapoints[feature_key])
                for feature_key in datapoints.keys()
            }
            assert count_actual == count