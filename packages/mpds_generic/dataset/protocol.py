# SPDX-License-Identifier: Apache-2.0
"""Structural Dataset contract and typed MPDS V2 schema representation."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, Protocol, TypeAlias, TypeVar

from typing_extensions import NotRequired, TypedDict

from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA


Coord = TypeVar("Coord")
Key = TypeVar("Key")
Value = TypeVar("Value")

CoordSelection: TypeAlias = Interval[Coord] | Sequence[Coord] | None


@dataclass(frozen=True, slots=True)
class Selection(Generic[Coord, Key]):
    """Coordinate and key constraints for a dataset selection."""

    coords: CoordSelection[Coord] = None
    keys: Sequence[Key] | None = None

    def contains(self, coord: Coord, keys: Sequence[Key] | None = None) -> bool:
        if keys is not None and self.keys is not None:
            if any(key not in self.keys for key in keys):
                return False
        if self.coords is None:
            return True
        if isinstance(self.coords, Interval):
            return self.coords.contains(coord)
        return coord in self.coords

    @property
    def left(self) -> Coord | None:
        if self.coords is None:
            return None
        if isinstance(self.coords, Interval):
            return self.coords.begin
        return min(self.coords, default=None)

    def is_left_of_or_at(self, coord: Coord) -> bool:
        if self.coords is None:
            return False
        if isinstance(self.coords, Interval):
            return self.coords.end <= coord
        return not self.coords or max(self.coords) <= coord


def compose_selections(*selections: Selection[Coord, Key] | None) -> Selection[Coord, Key]:
    """Intersect selections without materializing samples."""
    coords: CoordSelection[Coord] = None
    keys: Sequence[Key] | None = None
    for selection in selections:
        if selection is None:
            continue
        if selection.coords is not None:
            other = selection.coords
            if coords is None:
                coords = other
            elif isinstance(coords, Interval) and isinstance(other, Interval):
                coords = Interval.intersect(coords, other)
            elif isinstance(coords, Interval):
                coords = [coord for coord in other if coords.contains(coord)]
            elif isinstance(other, Interval):
                coords = [coord for coord in coords if other.contains(coord)]
            else:
                coords = sorted(set(coords).intersection(other))
        if selection.keys is not None:
            if keys is None:
                keys = tuple(selection.keys)
            else:
                keys = tuple(key for key in keys if key in selection.keys)
    return Selection(coords, keys)


ScalarType: TypeAlias = Literal[
    "bool", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float32", "float64", "fraction", "string", "bytes", "object",
]


class _ScalarSpec(TypedDict):
    type: ScalarType


class _TensorSpec(TypedDict):
    type: Literal["tensor"]
    shape: NotRequired[list[int]]
    dtype: NotRequired[Literal[
        "bool", "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64",
        "float32", "float64", "fraction", "string", "bytes",
    ]]


class _ImageSpec(TypedDict):
    type: Literal["image"]
    shape: NotRequired[list[int]]
    format: NotRequired[Literal["gray", "rgb24", "yuv420p", "nv12"]]


_ValueSpec: TypeAlias = _ScalarSpec | _TensorSpec | _ImageSpec


_IndexSpec: TypeAlias = _ScalarSpec


class DatasetSpec(TypedDict, Generic[Key]):
    version: NotRequired[str]
    index: _IndexSpec
    columns: dict[Key, _ValueSpec]


@dataclass(frozen=True, slots=True)
class DatasetSample(Generic[Coord, Key, Value]):
    """Concrete sample shared by native datasets and generic transformations."""

    coord: Coord
    key: Key
    value: Value


class DatasetProtocol(Protocol[Coord, Key, Value]):
    @property
    def __mpdataset_spec__(self) -> DatasetSpec[Key]: ...

    def __mpdataset_count__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ) -> Mapping[Key, int]: ...

    def __mpdataset_get_coord_range__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ) -> Mapping[Key, Interval[Coord]]: ...

    def __mpdataset_read__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ) -> Iterable[DatasetSample[Coord, Key, Value]]:
        """Read samples in coordinate order within each selected column.

        Ordering between different columns is unspecified.
        """
        ...

    def __mpdataset_read_coords__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ) -> Iterable[tuple[Coord, Key]]: ...

    def __mpdataset_write__(
        self,
        coord: Coord | NA,
        values: Mapping[Key, Value],
    ) -> None: ...

    def __mpdataset_finalize__(self) -> None: ...
