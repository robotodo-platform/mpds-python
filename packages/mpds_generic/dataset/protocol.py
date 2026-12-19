# SPDX-License-Identifier: Apache-2.0
"""Structural Dataset contract and typed MPDS V2 schema representation."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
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
    r"""
    A coordinate and column-key filter for a dataset operation.
    """

    coords: CoordSelection[Coord] = None
    r"""
    The selected coordinate interval or explicit coordinate points.
    ``None`` selects every coordinate.
    """
    keys: Sequence[Key] | None = None
    r"""
    The selected column keys. ``None`` selects every column.
    """

    def contains(self, coord: Coord, keys: Sequence[Key] | None = None) -> bool:
        r"""
        Return whether a coordinate and optional column keys are selected.

        :param coord:
            The coordinate to query.
        :param keys:
            Column keys to query. Omitting this argument performs only the
            coordinate check.
        :returns:
            Whether the query satisfies this selection.
        """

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
        r"""
        The lower boundary or earliest selected coordinate, if available.
        ``None`` if not applicable.
        """

        if self.coords is None:
            return None
        if isinstance(self.coords, Interval):
            return self.coords.begin
        return min(self.coords, default=None)

    def is_left_of_or_at(self, coord: Coord) -> bool:
        r"""
        Check whether this selection lies left of or at a coordinate.

        :param coord:
            The coordinate to compare with the selection's rightmost boundary.
        :returns:
            Whether the selection has no coordinates beyond the given coordinate.
        """

        if self.coords is None:
            return False
        if isinstance(self.coords, Interval):
            return self.coords.end is not None and self.coords.end <= coord
        return not self.coords or max(self.coords) <= coord


def compose_selections(*selections: Selection[Coord, Key] | None) -> Selection[Coord, Key]:
    r"""
    Intersect multiple selections into a single selection.

    :param selections:
        The selections to intersect. ``None`` imposes no constraint.
    :returns:
        A new selection that is the intersection of the input selections.
    """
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
                keys = tuple(key for key in selection.keys if key in keys)
    return Selection(coords, keys)


ScalarType: TypeAlias = Literal[
    "bool", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float32", "float64", "fraction", "string", "bytes", "object",
]


class _ScalarSpec(TypedDict):
    r"""
    Schema of a scalar or object value.
    """

    type: ScalarType
    r"""
    Logical datatype of the value, independent of its encoding.
    """


class _TensorSpec(TypedDict):
    r"""
    Schema of a tensor value.
    """

    type: Literal["tensor"]
    r"""
    Logical datatype, ``"tensor"``.
    """
    shape: NotRequired[list[int]]
    r"""
    Required tensor shape. If unspecified, the shape is unconstrained.
    """
    dtype: NotRequired[ScalarType]
    r"""
    Required element datatype. If unspecified, the datatype is unconstrained.
    """


class _ImageSpec(TypedDict):
    r"""
    Schema of an image value.
    """

    type: Literal["image"]
    r"""
    Logical datatype, ``"image"``.
    """
    shape: NotRequired[list[int]]
    r"""
    Required image shape. If unspecified, the shape is unconstrained.
    """
    format: NotRequired[Literal["gray", "rgb24", "yuv420p", "nv12"]]
    r"""
    Required pixel format. If unspecified, the format is unconstrained.
    """


_ValueSpec: TypeAlias = _ScalarSpec | _TensorSpec | _ImageSpec


_CoordsSpec: TypeAlias = _ScalarSpec


@dataclass(slots=True)
class DatasetSpec(Generic[Key]):
    r"""
    Schema of a Motion-Picture Dataset (MPDS).
    """

    version: str = "2.0.0"
    r"""
    Semantic version string identifying the dataset format.
    """
    coords: _CoordsSpec = field(default_factory=lambda: {"type": "fraction"})
    r"""
    Definition of the coordinate datatype.
    """
    columns: dict[Key, _ValueSpec] = field(default_factory=dict)
    r"""
    Mapping from column keys to their logical datatype definitions.
    """
    raw_fields: dict[str, Any] | None = None
    r"""
    Original parsed file metadata, when retained by the parser.
    """


@dataclass(frozen=True, slots=True)
class DatasetSample(Generic[Coord, Key, Value]):
    r"""
    A single sample in a dataset column.
    """

    coord: Coord
    r"""
    Coordinate of the sample.
    """
    key: Key
    r"""
    Column key of the sample.
    """
    value: Value
    r"""
    Value of the sample.
    """


class DatasetProtocol(Protocol[Coord, Key, Value]):
    r"""
    Structural interface for dataset implementations.

    A concrete implementation may support only a subset of the operations.
    Unsupported operations should raise :class:`~mpds_generic.errors.UnsupportedError`.
    """

    @property
    def __mpdataset_name__(self) -> Any:
        r"""
        Name identifying the dataset, or ``None`` if unavailable.
        """

        ...

    @property
    def __mpdataset_spec__(self) -> DatasetSpec[Key]:
        r"""
        Schema of the dataset, including the selected column definitions.
        """

        ...

    def __mpdataset_count__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ) -> Mapping[Key, int]:
        r"""
        Count samples in each selected column.

        :param selection:
            Optional coordinate and column constraints. If unspecified,
            count all samples exposed by the dataset.
        :returns:
            A mapping of selected column keys to sample counts, including
            zero for declared empty columns.
        :raises UnsupportedError:
            If the dataset does not support counting.
        """

        ...

    def __mpdataset_min_coord__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ) -> Mapping[Key, Coord]:
        r"""
        Retrieve the minimum coordinate of each selected column.

        :param selection:
            Optional coordinate and column constraints. If unspecified,
            consider all samples exposed by the dataset.
        :returns:
            A mapping of column keys to their minimum selected coordinate.
            Columns with no selected samples are omitted.
        :raises UnsupportedError:
            If the dataset does not support minimum coordinate queries.
        """

        ...

    def __mpdataset_max_coord__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ) -> Mapping[Key, Coord]:
        r"""
        Retrieve the maximum coordinate of each selected column.

        :param selection:
            Optional coordinate and column constraints. If unspecified,
            consider all samples exposed by the dataset.
        :returns:
            A mapping of column keys to their maximum selected coordinate.
            Columns with no selected samples are omitted.
        :raises UnsupportedError:
            If the dataset does not support maximum coordinate queries.
        """

        ...

    def __mpdataset_read__(
        self,
        selection: Selection[Coord, Key] | None = None,
        group_coord: bool = False,
    ) -> Iterable[DatasetSample[Coord, Key, Value]]:
        r"""
        Read samples from the dataset.

        :param selection:
            Optional coordinate and column constraints. If unspecified,
            read all samples exposed by the dataset.
        :param group_coord:
            Whether to group samples by coordinate in ascending coordinate
            order. Otherwise, order between columns is unspecified.
        :returns:
            An iterable of :class:`DatasetSample` objects. Missing alignment
            placeholders are not emitted.
        :raises UnsupportedError:
            If the dataset does not support reading.
        """

        ...

    def __mpdataset_read_coords__(
        self,
        selection: Selection[Coord, Key] | None = None,
    ) -> Iterable[tuple[Coord, Key]]:
        r"""
        Read coordinates and column keys without returning sample values.

        :param selection:
            Optional coordinate and column constraints. If unspecified,
            read all samples exposed by the dataset.
        :returns:
            An iterable of ``(coord, key)`` tuples, one per selected sample.
        :raises UnsupportedError:
            If the dataset does not support reading.
        """

        ...

    def __mpdataset_write__(
        self,
        coord: Coord | NA,
        values: Mapping[Key, Value],
    ) -> None:
        r"""
        Write samples to the dataset.

        :param coord:
            Coordinate of the samples, or :data:`~mpds_generic.primitives.null.NA` for automatic coordinate
            assignment if supported by the implementation.
        :param values:
            Mapping of column keys to sample values. Omitted columns
            are not written.
        :raises UnsupportedError:
            If the dataset does not support writing.
        """

        ...

    def __mpdataset_finalize__(self) -> None:
        r"""
        Finalize the dataset and release associated resources.
        """

        ...
