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


class TestLifecycle(abc.ABC):
    @pytest.fixture
    def MPDatasetImpl(self) -> Type[BaseMPDataset]:
        return DummyMPDataset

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
