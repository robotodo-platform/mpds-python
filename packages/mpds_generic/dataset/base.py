# SPDX-License-Identifier: Apache-2.0

import abc
from functools import cached_property
from heapq import merge
from typing import Callable

from mpds_generic.dataset.protocol import (
    Coord, Key, Value, DatasetProtocol, DatasetSample, DatasetSpec,
    Selection,
)
from typing import Any, Generic, IO, TypeAlias
from typing_extensions import Self, overload
from collections.abc import Mapping, Iterable, Iterator, Sequence

import numpy

from mpds_generic._utils.imports import check_imports
from mpds_generic.errors import UnsupportedOperationError
from mpds_generic.primitives.null import NA
from mpds_generic.primitives.interval import Interval
from mpds_generic.display import ViewableMixin
from mpds_generic.interpolators.default import InterpolatorSpec, resolve_interpolator, BaseInterpolator
from mpds_generic.interpolators.base import Missing


Transform: TypeAlias = Callable[
    [
        Selection[Coord, Key] | None,
        Iterable[DatasetSample[Coord, Key, Value | Missing]],
    ],
    Iterable[DatasetSample[Coord, Key, Value | Missing]],
]

class BaseDataset(DatasetProtocol[Coord, Key, Value], ViewableMixin, abc.ABC):
    @classmethod
    @abc.abstractmethod
    def create(cls, resource: Any, spec: DatasetSpec[Key]) -> Self:
        """Create an implementation-backed dataset."""

    @classmethod
    @abc.abstractmethod
    def open(cls, resource: Any) -> Self:
        """Open an implementation-backed dataset."""

    @abc.abstractmethod
    def __mpdataset_view__(self, selection: Selection[Coord, Key] | None = None,
                           transform: Transform[Coord, Key, Value] | None = None) -> Self:
        """Create a lazy view of this dataset."""

    def _read_selection(self, selection=None):
        yield from self.__mpdataset_read__(selection)

    def __mpdataset_read_coords__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Iterable[tuple[Coord, Key]]:
        """Read selected coordinate/key pairs; backends may avoid value reads."""
        return (
            (sample.coord, sample.key)
            for sample in self.__mpdataset_read__(selection)
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.__mpdataset_finalize__()

    def close(self):
        self.__mpdataset_finalize__()

    def _selection_bounds(self):
        ranges = tuple(self.__mpdataset_get_coord_range__().values())
        if not ranges:
            return None
        return min(item.begin for item in ranges), max(item.end for item in ranges)

    @property
    def name(self):
        return self.__mpdataset_name__

    @property
    def spec(self) -> DatasetSpec[Key]:
        return self.__mpdataset_spec__

    @cached_property
    def index(self) -> "DatasetIndex[Coord, Key, Value]":
        self.__mpdataset_get_coord_range__()
        return DatasetIndex(
            dataset=self,
            name=self.name,
        )

    @property
    def shape(self):
        r"""
        The shape of the dataset in ``(row, column)`` order.
        """

        try:
            num_rows = self.index.count()
        except UnsupportedOperationError:
            num_rows = NA
        num_columns = len(self.spec["columns"])
        return (num_rows, num_columns)

    def append(
        self,
        data: Mapping[Key, Value],
        time: Coord | NA | None = NA,
    ) -> None:
        r"""
        Append data to this dataset.

        :param data:
            A mapping of feature keys to feature data.

        :param time:
            The coordinate of the datum. If omitted (or None), the backend
            determines the coordinate, if automatic coordinates are supported.

        :raises UnsupportedOperationError:
            If the dataset does not support appending (e.g. a read-only dataset).
        """

        self.__mpdataset_write__(NA if time is None else time, dict(data))

    def count(self):
        return self.__mpdataset_count__()

    # TODO impl
    # def extend(self, data):
    #     raise NotImplementedError

    def enumerate(self) -> Iterator[
        tuple[
            Coord,
            dict[Key, Value],
        ]
    ]:
        r"""
        Iterate over the timestamps and the datums in this dataset.

        :raises UnsupportedOperationError:
            If the dataset does not support iteration (e.g. a write-only dataset).
        :returns:
            An iterable of `(timestamp, data)` tuples,
            where `timestamp` is the time of the datum
            and `data` is a mapping of feature keys to feature data.
        """

        # Sample streams are ordered within each column, not across columns.
        # Merge the per-column streams here because row iteration groups equal
        # coordinates and therefore needs a global coordinate order.
        streams = [
            self.__mpdataset_read__(Selection(keys=[key]))
            for key in self.spec["columns"]
        ]
        missing = object()
        previous = missing
        row = {}
        for datum in merge(*streams, key=lambda sample: sample.coord):
            if previous is not missing and datum.coord != previous:
                yield previous, row
                row = {}
            previous = datum.coord
            row[datum.key] = datum.value
        if previous is not missing:
            yield previous, row

    def __iter__(self):
        r"""
        Iterate over the datums in this dataset.

        :raises UnsupportedOperationError:
            If the dataset does not support iteration (e.g. a write-only dataset).
        :returns:
            An iterable of datums, where each datum is a mapping of feature keys to feature data.
        """

        for _, data in self.enumerate():
            yield data

    _CoordRangeLike: TypeAlias = "list[Coord] | Interval[Coord] | slice[Coord | None]"

    @overload
    def __getitem__(self, subscript: _CoordRangeLike) -> Self:
        ...

    @overload
    def __getitem__(self, subscript: tuple[_CoordRangeLike, list[Key]]) -> Self:
        ...

    @overload
    def __getitem__(self, subscript: tuple[_CoordRangeLike, Key]) -> "DatasetColumn[Coord, Key, Value]":
        ...

    @overload
    def __getitem__(self, subscript: Coord) -> dict[Key, Value]:
        ...

    @overload
    def __getitem__(self, subscript: tuple[Coord, list[Key]]) -> dict[Key, Value]:
        ...

    @overload
    def __getitem__(self, subscript: tuple[Coord, Key]) -> Value:
        ...

    def __getitem__(self, subscript):
        r"""
        Select and/or retrieve data from this dataset.

        :param subscript:
            The expression used to select and/or retrieve data.

            Can be one of the following:

            - ``dataset[begin:end]``: Select a time range.
            - ``dataset[begin:end, feature]``: Select a time range and a subset of features or a single feature.
            - ``dataset[time]``: Retrieve a datum at a specific time.
            - ``dataset[time, feature]``: Retrieve a datum at a specific time
                for a subset of features or a single feature.

        :returns:
            The selected dataset view, data sequence, or feature data, depending on :param:`subscript`.
        """

        def _resolve_coord_selection(
            x: "list[Coord] | Interval[Coord] | slice[Coord]",
        ):
            match x:
                case list() as _list:
                    return _list

                case Interval() as _interval:
                    return _interval

                case slice() as _slice:
                    if _slice.step is not None:
                        # TODO implement
                        raise NotImplementedError("Step is not implemented for time slicing, yet", _slice)

                    bounds = (
                        self._selection_bounds()
                        if _slice.start is None or _slice.stop is None
                        else (_slice.start, _slice.stop)
                    )
                    if bounds is None:
                        return []
                    return Interval(
                        begin=_slice.start if _slice.start is not None else bounds[0],
                        end=_slice.stop if _slice.stop is not None else bounds[1],
                        inclusive=(True, _slice.stop is None),
                    )

                case _unknown:
                    raise ValueError(_unknown)

        match subscript:
            case list() | Interval() | slice() as _time_interval_or_slice:
                return self.__mpdataset_view__(
                    selection=Selection(
                        coords=_resolve_coord_selection(_time_interval_or_slice)
                    ),
                )

            case list() | Interval() | slice() as _time_interval_or_slice, list() as _feature_keys:
                return self.__mpdataset_view__(
                    selection=Selection(
                        coords=_resolve_coord_selection(_time_interval_or_slice),
                        keys=_feature_keys,
                    ),
                )

            case list() | Interval() | slice() as _time_interval_or_slice, _feature_key:
                return DatasetColumn(
                    dataset=self,
                    selection=Selection(
                        coords=_resolve_coord_selection(_time_interval_or_slice),
                        keys=[_feature_key],
                    ),
                    name=_feature_key,
                )

            case _time, list() as _feature_keys:
                result = {
                    _datum.key: _datum.value
                    for _datum in self._read_selection(
                        selection=Selection(
                            coords=[_time],
                            keys=_feature_keys,
                        ),
                    )
                }
                if (missing_keys := set(_feature_keys) - set(result.keys())):
                    raise KeyError(*missing_keys)
                return result

            case _time, _feature_key:
                for _datum in self._read_selection(
                    selection=Selection(
                        coords=[_time],
                        keys=[_feature_key],
                    ),
                ):
                    return _datum.value
                raise KeyError(_time, _feature_key)

            case _time:
                result = {
                    _datum.key: _datum.value
                    for _datum in self._read_selection(
                        selection=Selection(
                            coords=[_time],
                        ),
                    )
                }
                if not result:
                    raise KeyError(_time)
                return result

    def interpolate(self, method: InterpolatorSpec | Mapping[Key, InterpolatorSpec]) -> Self:
        r"""
        Create a view of this dataset with interpolation applied to the data.

        :param method:
            The interpolation method to use. Can be one of the following:

            - A single interpolation method, which is applied to all columns.
            - A mapping of column keys to interpolation methods, which allows
              different columns to use different interpolation methods.

        :returns:
            The interpolated view of the dataset.
        """

        def _create_interpolator(
            key: Key,
            requested_coords: Sequence[Coord],
        ):
            match method:
                case Mapping():
                    spec = method.get(key, None)
                case _ as spec:
                    spec = spec
            if spec is None:
                return None
            return resolve_interpolator(spec)(requested_coords)

        def _interpolation_transform(
            selection: Selection[Coord, Key] | None,
            datum_stream: Iterable[DatasetSample[Coord, Key, Value]],
        ) -> Iterable[DatasetSample[Coord, Key, Value]]:
            if selection is None:
                yield from datum_stream
                return

            match selection.coords:
                case Interval() | None:
                    yield from datum_stream
                    return
                case _ as requested_coords:
                    requested_coords = requested_coords

            interpolators: dict[Key, BaseInterpolator | None] = dict()

            for datum in datum_stream:
                if datum.key not in interpolators:
                    interpolators[datum.key] = _create_interpolator(datum.key, requested_coords)

                interpolator = interpolators[datum.key]
                if interpolator is None:
                    yield datum
                    continue

                interpolator.push(datum.coord, datum.value)
                for coord, value in interpolator.drain():
                    yield DatasetSample(
                        coord=coord,
                        key=datum.key,
                        value=value,
                    )

            for key, interpolator in interpolators.items():
                if interpolator is None:
                    continue

                interpolator.finish()
                for coord, value in interpolator.drain():
                    yield DatasetSample(
                        coord=coord,
                        key=key,
                        value=value,
                    )

        def _ordered_interpolation_transform(
            selection: Selection[Coord, Key] | None,
            datum_stream: Iterable[DatasetSample[Coord, Key, Value]],
        ) -> Iterable[DatasetSample[Coord, Key, Value]]:
            result = _interpolation_transform(selection, datum_stream)
            if selection is None or selection.coords is None or isinstance(selection.coords, Interval):
                return result
            return sorted(
                (datum for datum in result if selection.contains(datum.coord, [datum.key])),
                key=lambda datum: datum.coord,
            )

        return self.__mpdataset_view__(transform=_ordered_interpolation_transform)

    def to_dict(self):
        r"""
        Convert the dataset to a mapping of feature keys to data sequences.

        Data points are collected in traversal order. Timestamps are not
        included in the result; use :meth:`traverse` or :meth:`to_dataframe`
        when timestamps are required.

        :returns:
            A mapping from each encountered feature key to a list of its data
            points.
        :raises UnsupportedOperationError:
            If the dataset does not support traversal.
        """

        result_by_feature: dict[Key, list[Value]] = dict()

        for datum in self.__mpdataset_read__():
            if datum.key not in result_by_feature:
                result_by_feature[datum.key] = []
            result_by_feature[datum.key].append(datum.value)

        return result_by_feature

    def to_list(self):
        r"""
        Convert the dataset to a list of datums.

        Each item is a mapping of feature keys to feature data, equivalent to
        materializing :meth:`__iter__`. The timestamps are not included.

        :returns:
            A list of datum mappings in timestamp order.
        :raises UnsupportedOperationError:
            If the dataset does not support iteration.
        """

        return list(self)

    # TODO impl
    def to_ndarray(self, dtype=None, copy=None):
        r"""
        Convert the dataset to a NumPy array.

        :param dtype:
            Optional NumPy data type for the returned array.
        :param copy:
            Whether the returned array must be a copy. ``None`` leaves the
            copy behavior to the implementation.
        :returns:
            A NumPy array representing the datums in this dataset.
        :raises UnsupportedOperationError:
            If this dataset implementation cannot be converted to a NumPy
            array.
        """

        raise NotImplementedError

    def __array__(self, dtype=None, copy=None):
        return self.to_ndarray(dtype=dtype, copy=copy)

    def to_dataframe(self):
        r"""
        Convert the dataset to a pandas DataFrame.

        The result has one row per timestamp and one column per feature key.
        Its cells contain the corresponding feature data. Timestamps that do
        not contain a value for a feature are represented as missing values.

        :returns:
            A pandas DataFrame indexed by timestamp and with feature keys as
            columns.
        :raises OptionalImportError:
            If pandas is not installed.
        :raises UnsupportedOperationError:
            If the dataset does not support traversal.
        """

        with check_imports(["pandas"]):
            import pandas

        return (
            pandas.DataFrame.from_records(
                ((datum.coord, datum.key, datum.value) for datum in self.__mpdataset_read__()),
                columns=["timestamp", "feature_key", "feature_data"],
            )
            .pivot(
                index="timestamp",
                columns="feature_key",
                values="feature_data",
            )
            .rename_axis(index=None, columns=None)
        )

    def __repr__(self):
        return f"<{self.__class__.__qualname__} {repr(self.name) if self.name is not None else hex(id(self))}>"

    def show(self, **viewer_kwds):
        r"""
        Present a viewer for this dataset.

        :param viewer_kwds:
            Keyword arguments to pass to the viewer constructor.
        :returns:
            A viewer for this dataset.
        """

        from mpds_generic.dataset.viewers.default import DatasetViewer

        return DatasetViewer(self, **viewer_kwds)


class DatasetColumn(Generic[Coord, Key, Value], ViewableMixin):
    def __init__(
        self,
        dataset: BaseDataset[Coord, Key, Value],
        selection: Selection[Coord, Key] | None = None,
        name: Any | None = None,
    ):
        self._dataset = dataset
        self._selection = selection
        self._name = name

    @property
    def name(self):
        return self._name

    @cached_property
    def index(self) -> "DatasetIndex[Coord, Key, Value]":
        self._dataset.__mpdataset_get_coord_range__(self._selection)
        return DatasetIndex(
            dataset=self._dataset,
            selection=self._selection,
            name=self.name,
        )

    def count(self):
        return sum(
            self._dataset
            .__mpdataset_count__(self._selection)
            .values()
        )

    # @overload
    # def __getitem__(self, subscript: "Interval[TimeLike] | slice[TimeLike | None]") -> Self:
    #     ...

    # @overload
    # def __getitem__(self, subscript: TimeLike) -> Value:
    #     ...

    # # TODO impl
    # def __getitem__(self, subscript):
    #     raise NotImplementedError

    def enumerate(self):
        for datum in self._dataset._read_selection(selection=self._selection):
            yield datum.coord, datum.value

    def __iter__(self):
        for datum in self._dataset._read_selection(selection=self._selection):
            yield datum.value

    def to_list(self):
        r"""
        Convert this data sequence to a list.

        :returns:
            A list of data points in sequence order. Timestamps are not
            included.
        :raises UnsupportedOperationError:
            If the sequence does not support iteration.
        """

        return list(self)

    def to_ndarray(self, dtype=None, copy=None):
        r"""
        Convert this data sequence to a NumPy array.

        :param dtype:
            Optional NumPy data type for the returned array.
        :param copy:
            Whether to copy the data. When ``None``, a copy is made.
        :returns:
            A NumPy array containing the data points in sequence order.
        :raises UnsupportedOperationError:
            If the sequence does not support iteration.
        """

        return numpy.array(
            list(self),
            dtype=dtype,
            copy=copy if copy is not None else True,
        )

    def __array__(self, dtype=None, copy=None):
        return self.to_ndarray(dtype=dtype, copy=copy)

    def __dlpack__(self, **dlpack_kwds):
        return self.__array__().__dlpack__(**dlpack_kwds)

    def __dlpack_device__(self):
        # TODO HACK (device_type, device_id): device_type is always CPU for now
        # TODO seealso https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.array.__dlpack_device__.html
        return (1, 0)

    def to_series(self):
        r"""
        Convert this data sequence to a pandas Series.

        The Series index contains the timestamps returned by :meth:`enumerate`
        and its name is the sequence name.

        :returns:
            A pandas Series indexed by timestamp.
        :raises OptionalImportError:
            If pandas is not installed.
        :raises UnsupportedOperationError:
            If the sequence does not support enumeration.
        """

        with check_imports(["pandas"]):
            import pandas
        index, values = tuple(zip(*self.enumerate())) or ([], [])
        return pandas.Series(
            data=values,
            index=index,
            name=self.name,
        )

    def __repr__(self):
        return f"<{self.__class__.__qualname__} {repr(self.name) if self.name is not None else hex(id(self))}>"

    def show(self, **viewer_kwds):
        from mpds_generic.dataset.viewers.default import DatasetColumnViewer

        return DatasetColumnViewer(self, **viewer_kwds)

        
class DatasetIndex(Generic[Coord, Key, Value], ViewableMixin):
    def __init__(
        self,
        dataset: BaseDataset[Coord, Key, Value],
        selection: Selection[Coord, Key] | None = None,
        name: Any | None = None,
    ):
        self._dataset = dataset
        self._selection = selection
        self._name = name

    @property
    def name(self):
        return self._name

    @property
    def range(self):
        ranges = self._dataset.__mpdataset_get_coord_range__(
            self._selection,
        ).values()
        if not ranges:
            return Interval(float("nan"), float("nan"), inclusive=(True, False))
        return Interval.enclose(*ranges)

    @cached_property
    def _coords(self):
        coords = set()
        for coord, _ in self._dataset.__mpdataset_read_coords__(
            self._selection
        ):
            coords.add(coord)
        return sorted(coords)

    def count(self):
        return len(self._coords)

    def __len__(self):
        return self._coords.__len__()

    def __iter__(self):
        return self._coords.__iter__()

    def to_list(self):
        return list(self)

    def to_ndarray(self, dtype=None, copy=None):
        return numpy.array(
            list(self),
            dtype=dtype,
            copy=copy if copy is not None else True,
        )

    def __array__(self, dtype=None, copy=None):
        return self.to_ndarray(dtype=dtype, copy=copy)

    def __dlpack__(self, **dlpack_kwds):
        return self.__array__().__dlpack__(**dlpack_kwds)

    def __dlpack_device__(self):
        # TODO HACK (device_type, device_id): device_type is always CPU for now
        # TODO seealso https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.array.__dlpack_device__.html
        return (1, 0)

    def to_index(self):
        with check_imports(["pandas"]):
            import pandas
        return pandas.Index(self.to_ndarray(), name=self.name)

    def __repr__(self):
        return f"""<{self.__class__.__qualname__} {repr(self.name) if self.name is not None else hex(id(self))} {self.range.math_repr()}>"""

    def show(self, **viewer_kwds):
        from mpds_generic.dataset.viewers.default import DatasetIndexViewer

        return DatasetIndexViewer(self, **viewer_kwds)
