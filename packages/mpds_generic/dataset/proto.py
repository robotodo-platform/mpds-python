# SPDX-License-Identifier: Apache-2.0

import abc
import fractions
import dataclasses
from typing import IO, Any, ClassVar, Iterable, Generic, Iterator, Mapping, TypeVar, overload, Protocol, Iterable, TypeVar, Generic, Sequence
from typing_extensions import NotRequired, Sentinel, TypedDict, Self

from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA


Coord = TypeVar("Coord")
Key = TypeVar("Key")
Value = TypeVar("Value")


@dataclasses.dataclass(slots=True)
class MPDatum(Generic[Coord, Key, Value]):
    coord: Coord | NA = NA
    key: Key | NA = NA
    value: Value | NA = NA


class ProtoMPDataset(Protocol[Coord, Key, Value]):   
    @classmethod
    def create(
        cls,
        resource: str | IO,
        metadata: "MPMetadata[Key]",
    ) -> Self:
        ...

    @classmethod
    def open(
        cls,
        resource: str | IO,
    ) -> Self:
        ...

    @property
    def __mpdataset_name__(self) -> Any:
        ...

    @property
    def __mpdataset_metadata__(self) -> "MPMetadata[Key]":
        ...

    def __mpdataset_view__(
        self,
        selection: "Selection[Coord, Key] | None" = None,
        transform: "Transform[Coord, Key, Value] | None" = None,
    ) -> Self:
        ...

    def __mpdataset_count__(
        self,
        selection: "Selection[Coord, Key] | None" = None,
    ) -> Mapping[Key, int]:
        ...

    def __mpdataset_get_coord_range__(
        self,
        selection: "Selection[Coord, Key] | None" = None,
    ) -> Mapping[Key, Interval[Coord]]:
        ...

    def __mpdataset_read__(
        self,
        selection: "Selection[Coord, Key] | None" = None,
        include_value: bool = True,
    ) -> Iterable["MPDatum[Coord, Key, Value]"]:
        r"""
        Read data.

        :param selection: The selection criteria for the data to be read.
        :param include_value: Whether to include the value in the returned data.
        :return: An iterable of `MPDatum` objects matching the selection criteria.
        :raises KeyError: If a requested coordinate or key is not found in the dataset.
        """

        ...

    def __mpdataset_write__(
        self,
        datums: Iterable["MPDatum[Coord, Key, Value]"],
    ) -> None:
        ...

    def __mpdataset_finalize__(self) -> None:
        ...


class MPMetadata(TypedDict, Generic[Key], extra_items=Any):
    r"""
    Motion-Picture Dataset (MPDS) metadata.
    TODO link to standard
    """

    version: NotRequired[str]
    r"""
    Semantic version string. 
    TODO link to standard
    """
    features: dict[Key, "MPFeatureMetadata"]
    r"""
    Mapping from feature keys to their corresponding metadata. 
    TODO link to standard
    """


class MPFeatureMetadata(TypedDict, extra_items=Any):
    r"""
    Metadata of a feature in Motion-Picture Dataset (MPDS).
    TODO link to standard
    """

    type: str
    r"""
    Type of the feature, which determines 
    how the data of the feature is encoded and decoded.
    TODO link to standard
    """

    time_base: NotRequired[str | int | float]
    r"""
    Time base of the feature. 
    The time base is the smallest representable timestamp step for
    the feature. If unspecified, `"1/1000000"`.

    The following formats are supported:
    - Integer or float: interpreted as is (e.g. ``0.01``).
    - String: interpreted as string representation 
        of an integer, a float, or a fraction (e.g. ``"0.01"``, ``"1/100"``).

    TODO link to standard
    """

    index: NotRequired[int]
    r"""
    Index of the feature, which MAY correspond
    to the stream/track index in the underlying container.
    TODO link to standard
    """

    lossless: NotRequired[bool]
    r"""
    Whether or not the feature is encoded without any loss of information.
    TODO link to standard
    """


@dataclasses.dataclass(slots=True)
class Selection(Generic[Coord, Key]):
    r"""
    A coordinate and feature-key filter for a dataset operation.
    """

    coords: Sequence[Coord] | Interval[Coord] | None = None
    r"""
    The selected coordinate interval or explicit coordinate points. 
    ``None`` selects every coordinate.
    """

    keys: Sequence[Key] | None = None
    r"""
    The selected feature keys. ``None`` selects every key.
    """

    def contains(
        self,
        coord: Coord,
        keys: Sequence[Key] | None = None,
    ) -> bool:
        r"""
        Return whether a coordinate and optional feature keys are selected.

        :param coord:
            The coordinate to query.
        :param keys:
            Feature keys to query. Omitting this argument performs only the
            coordinate check.
        :returns:
            Whether the query satisfies this selection.
        """

        if keys is not None and self.keys is not None:
            if any(key not in self.keys for key in keys):
                return False

        match self.coords:
            case None:
                return True
            case Interval() as interval:
                return interval.contains(coord)
            case _ as points:
                return coord in points

    @property
    def left(self) -> Coord | None:
        r"""
        The earliest selected coordinate, if exists.
        ``None`` if not applicable.
        """

        match self.coords:
            case None:
                return None
            case Interval() as interval:
                return interval.begin
            case _ as points:
                return min(points, default=None)

    def is_left_of_or_at(self, coord: Coord) -> bool:
        r"""
        Check whether this selection lies left of ``coord``.

        :param coord:
            The coordinate to compare with the selection's rightmost boundary.
        :returns:
            If ``coord`` is beyond every selected coordinate 
            or equal to the rightmost selected coordinate.
        """

        match self.coords:
            case None:
                return False
            case Interval() as interval:
                return interval.end <= coord
            case _ as points:
                return not points or max(points) <= coord


def compose_selections(*selections: "Selection[Coord, Key] | None") -> "Selection[Coord, Key]":
    r"""
    Intersect multiple selections into a single selection.

    :param selections:
        The selections to intersect.
    :returns:
        A new selection that is the intersection of the input selections.
    """

    coords: Sequence[Coord] | Interval[Coord] | None = None
    keys: Sequence[Key] | None = None

    for selection in selections:
        if selection is None:
            continue

        if selection.coords is not None:
            if coords is None:
                coords = selection.coords
            else:
                # TODO impl
                # coords = Interval.intersect(coords, selection.coords)
                raise NotImplementedError
        if selection.keys is not None:
            if keys is None:
                keys = selection.keys
            else:
                keys = list(set(keys) & set(selection.keys))

    return Selection(coords=coords, keys=keys)


class Transform(Protocol[Coord, Key, Value]):
    def __call__(
        self, 
        selection: Selection[Coord, Key] | None,
        datum_stream: Iterable["MPDatum[Coord, Key, Value]"],
    ) -> Iterable["MPDatum[Coord, Key, Value]"]:
        ...


class ComposedTransform(Transform[Coord, Key, Value]):
    def __init__(self, transforms: Sequence[Transform[Coord, Key, Value] | None]):
        self._transforms = transforms

    def __call__(
        self, 
        selection: Selection[Coord, Key] | None,
        datum_stream: Iterable["MPDatum[Coord, Key, Value]"],
    ) -> Iterable["MPDatum[Coord, Key, Value]"]:
        for transform in reversed(self._transforms):
            if transform is None:
                continue
            datum_stream = transform(selection, datum_stream)
        return datum_stream


def compose_transforms(*transforms: "Transform[Coord, Key, Value] | None") -> "Transform[Coord, Key, Value]":
    r"""
    Compose multiple transforms into a single transform.

    :param transforms:
        The transforms to compose.
    :returns:
        A new transform that is the composition of the input transforms.
    """

    return ComposedTransform(transforms)
