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
                 spec: DatasetSpec[Key] | None = None, source=None) -> None:
        super().__init__(source=source, selection=selection, transform=transform)
        self._samples = list(samples) if source is None else source._samples
        self._spec = spec if spec is not None else DatasetSpec(
            coords={"type": "object"},
            columns={sample.key: {"type": "object"} for sample in self._samples},
        )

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
        selected = self._effective_selection()
        return DatasetSpec(
            version=self._spec.version,
            coords=self._spec.coords,
            columns={
                key: self._spec.columns[key]
                for key in (self._spec.columns if selected.keys is None else selected.keys)
                if key in self._spec.columns
            },
            raw_fields=self._spec.raw_fields,
        )

    def __mpdataset_read__(self, selection: Selection[Coord, Key] | None = None,
                           group_coord: bool = False
                           ) -> Iterable[DatasetSample[Coord, Key, Value]]:
        selected = compose_selections(self._selection, selection)
        if self._source is not None:
            if self._transform is None:
                return self._source.__mpdataset_read__(selected, group_coord)
            stream = self._source.__mpdataset_read__(Selection(keys=selected.keys))
            if selected.coords is not None and not isinstance(selected.coords, Interval):
                selected = Selection(sorted(set(selected.coords)), selected.keys)
            stream = self._transform(selected, stream)
        else:
            stream = self._samples
        result = (sample for sample in stream if selected.contains(sample.coord, [sample.key]))
        return sorted(result, key=lambda sample: sample.coord) if group_coord else result

    def __mpdataset_count__(self, selection: Selection[Coord, Key] | None = None
                            ) -> Mapping[Key, int]:
        selected = compose_selections(self._selection, selection)
        counts = {key: 0 for key in self.spec.columns
                  if selected.keys is None or key in selected.keys}
        for sample in self.__mpdataset_read__(selection):
            counts[sample.key] += 1
        return counts

    def __mpdataset_min_coord__(self, selection: Selection[Coord, Key] | None = None
                                ) -> Mapping[Key, Coord]:
        mins = {}
        for sample in self.__mpdataset_read__(selection):
            previous = mins.get(sample.key)
            if previous is None or sample.coord < previous:
                mins[sample.key] = sample.coord
        return mins

    def __mpdataset_max_coord__(self, selection: Selection[Coord, Key] | None = None
                                ) -> Mapping[Key, Coord]:
        maxs = {}
        for sample in self.__mpdataset_read__(selection):
            previous = maxs.get(sample.key)
            if previous is None or sample.coord > previous:
                maxs[sample.key] = sample.coord
        return maxs

    def __mpdataset_view__(self, selection: Selection[Coord, Key] | None = None,
                           transform: Transform[Coord, Key, Value] | None = None) -> Self:
        return type(self)(self._samples, spec=self._spec, source=self,
                          selection=selection, transform=transform)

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
