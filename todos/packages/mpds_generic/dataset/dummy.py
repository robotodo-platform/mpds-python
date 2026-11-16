# SPDX-License-Identifier: Apache-2.0

import copy
import dataclasses
import fractions
from typing import IO, Any, ClassVar, Iterable

from mpds_generic.dataset.base import BaseMPDataset
from mpds_generic.dataset.proto import (
    Coord, Key, Value, MPDatum, MPMetadata, Selection, Transform,
)
from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA


@dataclasses.dataclass
class _Data:
    metadata: MPMetadata
    datums: list[MPDatum] = dataclasses.field(default_factory=list)


class DummyMPDataset(BaseMPDataset[Coord, Key, Value]):
    _resources: ClassVar[dict[str | IO, _Data]] = {}

    @classmethod
    def create(
        cls,
        resource: str | IO,
        metadata: MPMetadata[Key],
    ):
        data = _Data(metadata=copy.deepcopy(metadata))
        cls._resources[resource] = data
        return cls(_name=resource, _data=data)

    @classmethod
    def open(cls, resource: str | IO):
        data = cls._resources[resource]
        return cls(_name=resource, _data=data)

    def __init__(
        self,
        _name: Any,
        _data: _Data,
    ):
        self._name = _name
        self._data = _data

    @property
    def __mpdataset_name__(self):
        return self._name

    @property
    def __mpdataset_metadata__(self):
        return self._data.metadata

    def __mpdataset_view__(
        self,
        selection: Selection[Coord, Key] | None = None,
        transform: Transform[Coord, Key, Value] | None = None,
    ):
        datums = self.__mpdataset_read__(selection=selection)
        if transform is not None:
            datums = transform(selection, datums)

        metadata = self._data.metadata
        if selection is not None:
            metadata = {
                **self._data.metadata,
                "features": {
                    key: feature
                    for key, feature in self._data.metadata["features"].items()
                    if selection.keys is None or key in selection.keys
                },
            }

        return self.__class__(
            _name=self._name,
            _data=_Data(metadata=metadata, datums=list(datums)),
        )

    def __mpdataset_count__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ):
        view = self.__mpdataset_view__(selection=selection)
        counts = {key: 0 for key in view.__mpdataset_metadata__["features"]}
        for datum in view.__mpdataset_read__(include_value=False):
            counts[datum.key] += 1
        return counts

    def __mpdataset_get_coord_range__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ):
        ranges = {}
        for datum in self.__mpdataset_read__(selection, include_value=False):
            if datum.key not in ranges:
                ranges[datum.key] = Interval(datum.coord, datum.coord)
            else:
                previous = ranges[datum.key]
                ranges[datum.key] = Interval(
                    min(previous.begin, datum.coord),
                    max(previous.end, datum.coord),
                )
        return ranges

    def __mpdataset_read__(
        self,
        selection: Selection[Coord, Key] | None = None,
        include_value: bool = True,
    ):
        if selection is not None and selection.keys is not None:
            if (
                missing_keys := (
                    set(selection.keys) 
                    - set(self.__mpdataset_metadata__["features"].keys())
                )
            ):
                raise KeyError(*missing_keys)
        for datum in sorted(self._data.datums, key=lambda datum: datum.coord):
            # TODO FIXME keep order?????
            if selection is None or selection.contains(datum.coord, [datum.key]):
                yield MPDatum(
                    datum.coord, datum.key, datum.value if include_value else NA,
                )

    def __mpdataset_write__(
        self,
        datums: Iterable[MPDatum[Coord, Key, Value]],
    ) -> None:
        features = self.__mpdataset_metadata__["features"]
        for datum in datums:
            feature = features[datum.key]
            coord = datum.coord
            if coord is NA:
                previous = next(
                    (item.coord for item in reversed(self._data.datums)
                     if item.key == datum.key),
                    None,
                )
                coord = (
                    0 if previous is None else
                    previous + fractions.Fraction(
                        feature.get("time_base", "1/1000000"),
                    )
                )
            self._data.datums.append(MPDatum(coord, datum.key, datum.value))

    def __mpdataset_finalize__(self) -> None:
        pass
