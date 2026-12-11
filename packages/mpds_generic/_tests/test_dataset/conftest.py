# SPDX-License-Identifier: Apache-2.0
from collections.abc import Iterable, Mapping
from typing import Any

import pytest
from typing_extensions import Self

from mpds_generic.dataset.base import BaseDataset, Transform
from mpds_generic.dataset.protocol import (
    Coord, Key, Value, DatasetSample, DatasetSpec, Selection, compose_selections,
)
from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA


class MemoryDataset(BaseDataset[Coord, Key, Value]):
    def __init__(self, samples: Iterable[DatasetSample[Coord, Key, Value]], *,
                 selection: Selection[Coord, Key] | None = None,
                 transform: Transform[Coord, Key, Value] | None = None,
                 spec: DatasetSpec[Key] | None = None) -> None:
        self._samples = list(samples)
        self._selection = selection
        self._transform = transform
        self._spec = spec if spec is not None else {
            "coords": {"type": "object"},
            "columns": {sample.key: {"type": "object"} for sample in self._samples},
        }

    @property
    def __mpdataset_name__(self) -> str:
        return "memory"

    @classmethod
    def create(cls, resource: Any, spec: DatasetSpec[Key]) -> Self:
        return cls([], spec=spec)

    @classmethod
    def open(cls, resource: Iterable[DatasetSample[Coord, Key, Value]]) -> Self:
        return cls(resource)

    @property
    def __mpdataset_spec__(self) -> DatasetSpec[Key]:
        selected = compose_selections(self._selection)
        return {**self._spec, "columns": {
            key: spec for key, spec in self._spec["columns"].items()
            if selected.keys is None or key in selected.keys
        }}

    def __mpdataset_read__(self, selection: Selection[Coord, Key] | None = None,
                           sort_coord: bool = False
                           ) -> Iterable[DatasetSample[Coord, Key, Value]]:
        selected = compose_selections(self._selection, selection)
        stream = (sample for sample in self._samples
                  if selected.keys is None or sample.key in selected.keys)
        if self._transform is not None:
            stream = self._transform(selected, stream)
        result = (sample for sample in stream if selected.contains(sample.coord, [sample.key]))
        return sorted(result, key=lambda sample: sample.coord) if sort_coord else result

    def __mpdataset_count__(self, selection: Selection[Coord, Key] | None = None
                            ) -> Mapping[Key, int]:
        selected = compose_selections(self._selection, selection)
        counts = {key: 0 for key in self.spec["columns"]
                  if selected.keys is None or key in selected.keys}
        for sample in self.__mpdataset_read__(selection):
            counts[sample.key] += 1
        return counts

    def __mpdataset_get_coord_range__(self, selection: Selection[Coord, Key] | None = None
                                      ) -> Mapping[Key, Interval[Coord]]:
        ranges = {}
        for sample in self.__mpdataset_read__(selection):
            previous = ranges.get(sample.key)
            ranges[sample.key] = Interval(
                min(previous.begin, sample.coord) if previous else sample.coord,
                max(previous.end, sample.coord) if previous else sample.coord,
            )
        return ranges

    def __mpdataset_view__(self, selection: Selection[Coord, Key] | None = None,
                           transform: Transform[Coord, Key, Value] | None = None) -> Self:
        return type(self)(self._samples, spec=self._spec,
                          selection=compose_selections(self._selection, selection),
                          transform=transform if transform is not None else self._transform)

    def __mpdataset_write__(self, coord: Coord | NA, values: Mapping[Key, Value]) -> None:
        if coord is NA:
            raise ValueError("MemoryDataset requires an explicit coordinate")
        self._samples.extend(DatasetSample(coord, key, value) for key, value in values.items())
        self._samples.sort(key=lambda sample: sample.coord)

    def __mpdataset_finalize__(self) -> None:
        pass


@pytest.fixture
def dataset_type():
    return MemoryDataset


@pytest.fixture
def dataset(dataset_type):
    return dataset_type.open([
        DatasetSample(0, "a", 100), DatasetSample(0, "b", 200),
        DatasetSample(2, "a", 102), DatasetSample(5, "b", 205),
        DatasetSample(9, "a", 109), DatasetSample(9, "b", 209),
    ])
