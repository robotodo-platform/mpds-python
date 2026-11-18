# SPDX-License-Identifier: Apache-2.0
"""Structural Dataset contract and typed MPDS V2 schema representation."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, Protocol, TypeAlias, TypeVar

from typing_extensions import NotRequired, TypedDict

from mpds_generic.primitives.interval import Interval


Coord = TypeVar("Coord")
Value = TypeVar("Value")
Key: TypeAlias = str

CoordSelection: TypeAlias = Interval[Coord] | Sequence[Coord] | None


@dataclass(frozen=True, slots=True)
class Selection(Generic[Coord]):
    """Coordinate and column constraints for a dataset selection."""

    coords: CoordSelection[Coord] = None
    columns: Sequence[str] | None = None

    def contains(self, coord: Coord, columns: Sequence[str] | None = None) -> bool:
        if columns is not None and self.columns is not None:
            if any(column not in self.columns for column in columns):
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


def compose_selections(*selections: Selection | None) -> Selection:
    """Intersect selections without materializing samples."""
    coords = None
    columns = None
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
        if selection.columns is not None:
            if columns is None:
                columns = tuple(selection.columns)
            else:
                columns = tuple(column for column in columns
                                if column in selection.columns)
    return Selection(coords, columns)


ScalarType: TypeAlias = Literal[
    "bool", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float32", "float64", "fraction", "string", "bytes", "object",
]


class _SpecFields(TypedDict, total=False):
    user_data: Any


class _ScalarSpec(_SpecFields):
    type: ScalarType


class _TensorSpec(_SpecFields):
    type: Literal["tensor"]
    shape: NotRequired[list[int]]
    dtype: NotRequired[ScalarType]


class _ImageSpec(_SpecFields):
    type: Literal["image"]
    shape: NotRequired[list[int]]
    format: NotRequired[Literal["gray", "rgb24", "yuv420p", "nv12"]]


_ValueSpec: TypeAlias = _ScalarSpec | _TensorSpec | _ImageSpec


class DatasetSpecV2(TypedDict):
    version: NotRequired[str]
    index: _ValueSpec
    columns: dict[str, _ValueSpec]
    user_data: NotRequired[Any]


class DatasetSampleProtocol(Protocol[Coord, Value]):
    @property
    def coord(self) -> Coord: ...

    @property
    def column(self) -> Key: ...

    @property
    def value(self) -> Value: ...


@dataclass(frozen=True, slots=True)
class DatasetSample(Generic[Coord, Value]):
    """Concrete sample shared by native datasets and generic transformations."""

    coord: Coord
    column: Key
    value: Value


class DatasetProtocol(Protocol[Coord, Value]):
    @property
    def __mpdataset_spec__(self) -> DatasetSpecV2: ...

    def __mpdataset_count__(
        self,
        selection: Selection[Coord] | None = None,
    ) -> Mapping[str, int]: ...

    def __mpdataset_get_coord_range__(
        self,
        selection: Selection[Coord] | None = None,
    ) -> Mapping[str, Interval[Coord]]: ...

    def __mpdataset_read__(
        self,
        selection: Selection[Coord] | None = None,
    ) -> Iterable[DatasetSampleProtocol[Coord, Value]]: ...

    def __mpdataset_write__(
        self,
        coord: Coord,
        values: Mapping[str, Value],
    ) -> None: ...

    def __mpdataset_finalize__(self) -> None: ...
