# SPDX-License-Identifier: Apache-2.0

import abc
import io
from fractions import Fraction
from typing import Type

import pytest

from mpds_generic.dataset.base import BaseMPDataset
from mpds_generic.dataset.dummy import DummyMPDataset
from mpds_generic.dataset.proto import MPDatum, Selection
from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA


class TestProtoMPDataset(abc.ABC):
    @pytest.fixture
    def MPDatasetImpl(self) -> Type[BaseMPDataset]:
        return DummyMPDataset

    @pytest.fixture
    def curated_resource(self, MPDatasetImpl):
        with io.BytesIO() as resource:
            with MPDatasetImpl.create(resource, metadata={
                "features": {
                    key: {"type": "application/json", "time_base": 1}
                    for key in ("a", "b")
                },
            }) as dataset:
                dataset.__mpdataset_write__([
                    MPDatum(0, "a", 100),
                    MPDatum(0, "b", 200),
                    MPDatum(2, "a", 102),
                    MPDatum(5, "b", 205),
                ])
            yield resource

    @pytest.mark.parametrize("include_value", [True, False])
    @pytest.mark.parametrize("selection, expected", [
        (None, [(0, "a", 100), (0, "b", 200), (2, "a", 102), (5, "b", 205)]),
        (Selection(), [(0, "a", 100), (0, "b", 200), (2, "a", 102), (5, "b", 205)]),
        (Selection(keys=["a"]), [(0, "a", 100), (2, "a", 102)]),
        (Selection(coords=[0, 5]), [(0, "a", 100), (0, "b", 200), (5, "b", 205)]),
        pytest.param(
            Selection(coords=Interval(0, 5, inclusive=(True, True))),
            [(0, "a", 100), (0, "b", 200), (2, "a", 102), (5, "b", 205)],
            id="interval-closed",
        ),
        pytest.param(
            Selection(coords=Interval(0, 5, inclusive=(True, False))),
            [(0, "a", 100), (0, "b", 200), (2, "a", 102)],
            id="interval-left-closed",
        ),
        pytest.param(
            Selection(coords=Interval(0, 5, inclusive=(False, True))),
            [(2, "a", 102), (5, "b", 205)],
            id="interval-right-closed",
        ),
        pytest.param(
            Selection(coords=Interval(0, 5, inclusive=(False, False))),
            [(2, "a", 102)],
            id="interval-open",
        ),
        pytest.param(
            Selection(coords=Interval(Fraction(1, 2), Fraction(5, 2))),
            [(2, "a", 102)],
            id="interval-fractional",
        ),
        pytest.param(
            Selection(coords=Interval(0, 0, inclusive=(False, False))),
            [],
            id="interval-empty",
        ),
        pytest.param(
            Selection(coords=Interval(2, 2, inclusive=(True, True))),
            [(2, "a", 102)],
            id="interval-single-point",
        ),
        (Selection(coords=[2], keys=["a", "b"]), [(2, "a", 102)]),
        (Selection(coords=[2], keys=["b"]), []),
        (Selection(coords=[3]), []),
        (Selection(coords=[]), []),
        (Selection(keys=[]), []),
    ])
    def test_read(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        curated_resource,
        selection,
        expected,
        include_value,
    ):
        with MPDatasetImpl.open(curated_resource) as dataset:
            result = list(dataset.__mpdataset_read__(
                selection=selection, include_value=include_value,
            ))
        assert all(isinstance(datum, MPDatum) for datum in result)
        assert sorted((datum.coord, datum.key) for datum in result) == [
            (coord, key) for coord, key, _ in expected
        ]
        if include_value:
            assert sorted(
                (datum.coord, datum.key, datum.value) for datum in result
            ) == expected
        else:
            assert all(datum.value is NA for datum in result)

    @pytest.mark.parametrize("keys", [["missing"], ["a", "missing"]])
    def test_read_error(
        self,
        MPDatasetImpl: Type[BaseMPDataset],
        curated_resource,
        keys,
    ):
        with MPDatasetImpl.open(curated_resource) as dataset:
            with pytest.raises(KeyError):
                list(dataset.__mpdataset_read__(Selection(keys=keys)))

    @pytest.mark.parametrize("selection, expected", [
        (None, {"a": 2, "b": 2}),
        pytest.param(
            Selection(coords=Interval(0, 5, inclusive=(False, True))),
            {"a": 1, "b": 1},
            id="interval-right-closed",
        ),
        pytest.param(
            Selection(coords=Interval(0, 5, inclusive=(False, False))),
            {"a": 1, "b": 0},
            id="interval-open",
        ),
        pytest.param(
            Selection(coords=Interval(Fraction(1, 2), Fraction(5, 2))),
            {"a": 1, "b": 0},
            id="interval-fractional",
        ),
        pytest.param(
            Selection(coords=Interval(0, 0, inclusive=(False, False))),
            {"a": 0, "b": 0},
            id="interval-empty",
        ),
        pytest.param(
            Selection(coords=Interval(2, 2, inclusive=(True, True))),
            {"a": 1, "b": 0},
            id="interval-single-point",
        ),
    ])
    def test_count(self, MPDatasetImpl, curated_resource, selection, expected):
        with MPDatasetImpl.open(curated_resource) as dataset:
            assert dataset.__mpdataset_count__(selection=selection) == expected
