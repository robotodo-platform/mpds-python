from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from typing import Any
from uuid import UUID

import pytest
from typing_extensions import Self

from mpds_generic.dataset.base import BaseDataset, DatasetColumn, DatasetIndex, Transform
from mpds_generic.dataset.protocol import (
    Coord, Key, Value, DatasetProtocol, DatasetSample, DatasetSpec, Selection,
    compose_selections,
)
from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA


class _MemoryDataset(BaseDataset[Coord, Key, Value]):
    def __init__(self, samples: Iterable[DatasetSample[Coord, Key, Value]], *,
                 selection: Selection[Coord, Key] | None = None,
                 transform: Transform[Coord, Key, Value] | None = None,
                 spec: DatasetSpec[Key] | None = None) -> None:
        self._samples = list(samples)
        self._selection = selection
        self._transform = transform
        self._spec = spec if spec is not None else {
            "index": {"type": "object"},
            "columns": {sample.key: {"type": "object"} for sample in self._samples},
        }
        self.__mpdataset_name__ = "memory"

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

    def __mpdataset_read__(self, selection: Selection[Coord, Key] | None = None
                           ) -> Iterable[DatasetSample[Coord, Key, Value]]:
        selected = compose_selections(self._selection, selection)
        stream = (sample for sample in self._samples
                  if selected.keys is None or sample.key in selected.keys)
        if self._transform is not None:
            stream = self._transform(selected, stream)
        return (sample for sample in stream if selected.contains(sample.coord, [sample.key]))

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

    def __mpdataset_write__(self, coord: Coord, values: Mapping[Key, Value]) -> None:
        self._samples.extend(DatasetSample(coord, key, value) for key, value in values.items())
        self._samples.sort(key=lambda sample: sample.coord)

    def __mpdataset_finalize__(self) -> None:
        pass


class _Feature(Enum):
    FIRST = "first"
    SECOND = "second"


@dataclass
class _Payload:
    items: list[int]


_START = datetime(2026, 1, 1)


@pytest.mark.parametrize(("coords", "requested"), [
    ([-1, 1, 3], [0, 2]),
    ([-1.25, 1.25, 3.25], [0.0, 2.5]),
    ([Fraction(-1, 3), Fraction(1, 3), Fraction(1)], [Fraction(0), Fraction(2, 3)]),
    ([Decimal("-1.1"), Decimal("1.1"), Decimal("3.3")], [Decimal(0), Decimal("2.2")]),
    ([_START + timedelta(days=i) for i in (0, 2, 4)],
     [_START + timedelta(days=i) for i in (1, 3)]),
    (["a", "c", "e"], ["b", "d"]),
])
@pytest.mark.parametrize("keys", [
    (7, 29),
    (_Feature.FIRST, _Feature.SECOND),
    (("sensor", 1), ("sensor", 2)),
    (UUID(int=1), UUID(int=2)),
])
def test_generic_dataset_preserves_coordinate_key_and_value_types(coords, requested, keys):
    values = [_Payload([i]) for i in range(6)]
    samples = [DatasetSample(coord, key, values[2 * i + j])
               for i, coord in enumerate(coords) for j, key in enumerate(keys)]
    dataset = _MemoryDataset.open(samples)
    assert dataset[coords[0], keys[0]] is values[0]
    assert list(dataset.spec["columns"]) == list(keys)
    assert dataset.count() == {key: 3 for key in keys}
    assert dataset.timeline.to_list() == coords
    assert dataset.to_dict() == {key: values[j::2] for j, key in enumerate(keys)}
    assert list(dataset.enumerate())[1] == (coords[1], dict(zip(keys, values[2:4])))
    assert all(not hasattr(sample, "column") for sample in dataset.__mpdataset_read__())

    view = dataset[Interval(coords[0], coords[2]), [keys[1]]]
    assert list(view.spec["columns"]) == [keys[1]]
    assert view[[coords[1]]].to_list() == [{keys[1]: values[3]}]
    column = dataset[Interval(coords[0], coords[2]), keys[0]]
    assert isinstance(column, DatasetColumn)
    assert list(column) == values[::2]

    interpolated = dataset.interpolate("previous")
    selected = list(interpolated.__mpdataset_read__(Selection(requested, [keys[0]])))
    assert [sample.coord for sample in selected] == requested
    assert [sample.key for sample in selected] == [keys[0], keys[0]]
    assert selected[0].value is values[0]
    assert selected[1].value is values[2]
    assert all(sample.value is NA for sample in dataset._read_selection(include_value=False))

    writer = _MemoryDataset.create(None, dataset.spec)
    writer.append({keys[0]: values[0]}, time=coords[0])
    assert writer[coords[0], keys[0]] is values[0]


def test_original_generic_parameters_are_preserved():
    assert Selection.__parameters__ == (Coord, Key)
    assert DatasetSpec.__parameters__ == (Key,)
    for cls in (DatasetSample, DatasetProtocol, BaseDataset, DatasetColumn, DatasetIndex):
        assert cls.__parameters__ == (Coord, Key, Value)
