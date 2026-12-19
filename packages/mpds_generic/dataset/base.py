# SPDX-License-Identifier: Apache-2.0

import abc
from functools import cached_property
from typing import Any, Callable, Generic, IO, TypeAlias

from mpds_generic.dataset.protocol import (
    Coord, Key, Value, DatasetProtocol, DatasetSample, DatasetSpec,
    Selection, compose_selections,
)
from typing_extensions import Self, overload
from collections.abc import Mapping, Iterable, Iterator, Sequence

import numpy

from mpds_generic._utils.imports import check_imports
from mpds_generic.errors import UnsupportedError, ColumnNotFoundError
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

def _align_coords(coords, entries):
    entries = iter(entries)
    entry = next(entries, None)
    for coord in sorted(set(coords)):
        while entry is not None and entry[0] < coord:
            entry = next(entries, None)
        if entry is not None and entry[0] == coord:
            yield coord, entry[1]
            entry = next(entries, None)
        else:
            yield coord, NA


class BaseDataset(DatasetProtocol[Coord, Key, Value], ViewableMixin, abc.ABC):
    r"""
    Abstract interface for datasets and dataset views.

    A dataset consists of named columns of samples, each with a coordinate
    and a value. Columns may have different coordinate domains.

    A concrete implementation may support only a subset of the operations.
    Unsupported operations should raise :class:`UnsupportedError`.
    """

    def __init__(self, *, source=None, selection=None, transform=None):
        r"""
        Initialize a dataset or a view of another dataset.

        :param source:
            Source dataset, or ``None`` for a root dataset.
        :param selection:
            Coordinate and column constraints on the source. ``None`` leaves
            the source selection unchanged.
        :param transform:
            Optional sample transformation applied by the view.
        """
        self._source = source
        self._selection = selection
        self._transform = transform

    def _effective_selection(self, selection=None):
        selected = compose_selections(self._selection, selection)
        if self._source is None:
            return selected
        if self._transform is not None and selected.coords is not None and not isinstance(selected.coords, Interval):
            # Interpolation targets need not belong to the source domain.
            parent = self._source._effective_selection()
            return compose_selections(Selection(keys=parent.keys), selected)
        return self._source._effective_selection(selected)

    @classmethod
    @abc.abstractmethod
    def create(
        cls,
        resource: Any,
        spec: DatasetSpec[Key],
    ) -> Self:
        r"""
        Create a new dataset.

        :param resource:
            Resource referencing the underlying storage, for example a path
            or an in-memory buffer. Supported resources depend on the
            concrete implementation.
        :param spec:
            :class:`DatasetSpec` describing the coordinate and column types.
        :raises UnsupportedError:
            If creation is not supported for the given resource or schema.
        :returns:
            The created dataset.
        """

        ...

    @classmethod
    @abc.abstractmethod
    def open(
        cls,
        resource: Any,
    ) -> Self:
        r"""
        Open an existing dataset.

        :param resource:
            Resource referencing the underlying dataset. See :meth:`create`
            for examples of resource types.
        :raises UnsupportedError:
            If opening the given dataset is not supported.
        :returns:
            The opened dataset.
        """

        ...

    @abc.abstractmethod
    def __mpdataset_view__(
        self,
        selection: Selection[Coord, Key] | None = None,
        transform: Transform[Coord, Key, Value] | None = None,
    ) -> Self:
        r"""
        Create a lazy view of this dataset.

        :param selection:
            Optional coordinate and column constraints. If unspecified,
            retain the existing selection.
        :param transform:
            Optional transformation of selected samples. The callable receives
            the requested selection and a sample iterable and returns an
            iterable of samples.
        :returns:
            A dataset view exposing the selected and/or transformed samples.
        """

        ...

    def __mpdataset_read_coords__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Iterable[tuple[Coord, Key]]:
        r"""
        Read coordinates and column keys without returning sample values.

        :param selection:
            Optional coordinate and column constraints. If unspecified,
            read all samples exposed by this dataset.
        :raises UnsupportedError:
            If the dataset does not support reading.
        :returns:
            An iterable of ``(coord, key)`` tuples, one per selected sample.

        Implementations may override this method to avoid decoding values.
        """
        return (
            (sample.coord, sample.key)
            for sample in self.__mpdataset_read__(selection)
        )


    def __enter__(self):
        r"""
        Enter the dataset context.

        :returns:
            This dataset.
        """
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        r"""
        Finalize the dataset when leaving its context.

        :param exc_type:
            Type of the exception raised in the context, or ``None``.
        :param exc_value:
            Exception raised in the context, or ``None``.
        :param traceback:
            Traceback of the exception, or ``None``.

        An exception raised inside the context is not suppressed.
        """
        try:
            self.__mpdataset_finalize__()
        except Exception:
            if exc_type is None:
                raise

    def close(self):
        r"""
        Finalize this dataset and release associated resources.
        """
        self.__mpdataset_finalize__()

    @property
    def name(self):
        r"""
        Name of the dataset for identification, or ``None`` if unavailable.
        The name is not guaranteed to be unique.
        """
        return self.__mpdataset_name__

    @property
    def spec(self) -> DatasetSpec[Key]:
        r"""
        Schema of this dataset, including coordinate and column types.

        A column selection exposes the corresponding column definitions.
        """
        return self.__mpdataset_spec__

    @cached_property
    def coords(self) -> "DatasetCoords[Coord, Key, Value]":
        r"""
        Coordinate view of this dataset.

        Explicit coordinate selections include coordinates at which no
        samples exist.
        """
        return DatasetCoords(
            dataset=self,
            name=self.name,
        )

    @property
    def shape(self):
        r"""
        The shape of the dataset in ``(row, column)`` order.

        The row count is the number of coordinates, or :data:`~mpds_generic.primitives.null.NA` if
        counting coordinates is unsupported. The column count includes
        declared empty columns.
        """

        try:
            num_rows = self.coords.count()
        except UnsupportedError:
            num_rows = NA
        num_columns = len(self.spec.columns)
        return (num_rows, num_columns)

    def append(
        self,
        data: Mapping[Key, Value],
        coord: Coord | NA | None = NA,
    ) -> None:
        r"""
        Append data to this dataset.

        :param data:
            A mapping of column keys to sample values. Columns may be
            omitted to write samples independently.

        :param coord:
            The coordinate of the samples. If omitted, :data:`~mpds_generic.primitives.null.NA` or ``None``,
            the backend determines the coordinate, if automatic coordinates
            are supported.

        :raises UnsupportedError:
            If the dataset does not support appending (e.g. a read-only dataset).
        """

        self.__mpdataset_write__(NA if coord is None else coord, dict(data))

    def count(self):
        r"""
        Count the samples in each selected column.

        :returns:
            A mapping of column keys to sample counts, including zero for
            declared empty columns. Missing alignment values do not count as
            samples.
        :raises UnsupportedError:
            If the dataset does not support counting.
        """
        return self.__mpdataset_count__()

    # TODO impl
    # def extend(self, data):
    #     raise NotImplementedError

    def enumerate(self) -> Iterator[
        tuple[
            Coord,
            dict[Key, Value | NA] | NA,
        ]
    ]:
        r"""
        Iterate over coordinates and rows in this dataset.

        :raises UnsupportedError:
            If the dataset does not support iteration (e.g. a write-only dataset).
        :returns:
            An iterator of `(coord, row)` tuples in coordinate order.
            Explicit coordinate lists include missing rows as NA. Explicit
            column lists include every requested key, using NA for absent values.
        """

        selection = self._effective_selection()
        keys = selection.keys
        rows = self._enumerate_samples()
        if selection.coords is not None and not isinstance(selection.coords, Interval):
            rows = _align_coords(selection.coords, rows)
        for coord, row in rows:
            if keys is not None:
                row = {key: row.get(key, NA) if row is not NA else NA for key in keys}
            yield coord, row

    def _enumerate_samples(self):
        missing = object()
        previous = missing
        row = {}
        for sample in self.__mpdataset_read__(group_coord=True):
            if previous is not missing and sample.coord != previous:
                yield previous, row
                row = {}
            previous = sample.coord
            row[sample.key] = sample.value
        if previous is not missing:
            yield previous, row

    def __iter__(self):
        r"""
        Iterate over the rows in this dataset.

        :raises UnsupportedError:
            If the dataset does not support iteration (e.g. a write-only dataset).
        :returns:
            An iterator of rows in coordinate order, including NA for missing rows.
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
    def __getitem__(self, subscript: Coord) -> dict[Key, Value | NA] | NA:
        ...

    @overload
    def __getitem__(self, subscript: tuple[Coord, list[Key]]) -> dict[Key, Value | NA]:
        ...

    @overload
    def __getitem__(self, subscript: tuple[Coord, Key]) -> Value | NA:
        ...

    def __getitem__(self, subscript):
        r"""
        Select and/or retrieve data from this dataset.

        :param subscript:
            The expression used to select and/or retrieve data.

            Can be one of the following:

            - ``dataset[begin:end]``: Select a half-open coordinate range.
              Either endpoint may be omitted. An :class:`Interval` may
              also be used to specify endpoint inclusivity.
            - ``dataset[[coord1, coord2, ...]]``: Align to explicit coordinates.
            - ``dataset[begin:end, key]``: Select a column view.
            - ``dataset[begin:end, [key1, key2]]``: Select a dataset view
              containing the specified columns. Coordinate lists and
              intervals may also be used with column selectors.
            - ``dataset[coord]``: Retrieve a row at a specific coordinate.
            - ``dataset[coord, key]``: Retrieve a value at a specific coordinate.
            - ``dataset[coord, [key1, key2]]``: Retrieve a row containing
              the specified keys.

        :returns:
            A lazy dataset or column view for a range or coordinate list;
            a row or value for a single coordinate.
        :raises ColumnNotFoundError:
            If a requested column is not declared in this dataset.
        :raises NotImplementedError:
            If a slice step is specified.

        Ranges select existing coordinates. Explicit coordinate lists retain
        requested coordinates within the parent selection. Without explicit
        columns, rows contain only available samples, and an absent row is
        :data:`~mpds_generic.primitives.null.NA`. Missing values in a column selection are represented by
        :data:`~mpds_generic.primitives.null.NA`, distinct from stored ``None``. Explicit column lists
        include every requested key. Discrete alignment is guaranteed for
        ascending, unique coordinates; other orders and repeated coordinates
        have unspecified behavior.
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
                        raise NotImplementedError("Step is not implemented for coordinate slicing, yet", _slice)

                    if _slice.start is None and _slice.stop is None:
                        return None

                    return Interval(
                        begin=_slice.start,
                        end=_slice.stop,
                        inclusive=(True, False),
                    )

                case _unknown:
                    raise TypeError(_unknown)

        def _resolve_keys(keys):
            if not keys:
                return ()
            columns = self.spec.columns
            for key in keys:
                if key not in columns:
                    raise ColumnNotFoundError(key)
            return tuple(dict.fromkeys(keys))

        match subscript:
            case list() | Interval() | slice() as _coord_selection:
                return self.__mpdataset_view__(
                    selection=Selection(
                        coords=_resolve_coord_selection(_coord_selection)
                    ),
                )

            case list() | Interval() | slice() as _coord_selection, list() as _keys:
                return self.__mpdataset_view__(
                    selection=Selection(
                        coords=_resolve_coord_selection(_coord_selection),
                        keys=_resolve_keys(_keys),
                    ),
                )

            case list() | Interval() | slice() as _coord_selection, _key:
                return DatasetColumn(
                    dataset=self,
                    selection=Selection(
                        coords=_resolve_coord_selection(_coord_selection),
                        keys=_resolve_keys([_key]),
                    ),
                    name=_key,
                )

            case _coord, list() as _keys:
                _keys = _resolve_keys(_keys)
                result = {
                    _sample.key: _sample.value
                    for _sample in self.__mpdataset_read__(
                        selection=Selection(
                            coords=[_coord],
                            keys=_keys,
                        ),
                    )
                }
                return {key: result.get(key, NA) for key in _keys}

            case _coord, _key:
                _resolve_keys([_key])
                for _sample in self.__mpdataset_read__(
                    selection=Selection(
                        coords=[_coord],
                        keys=[_key],
                    ),
                ):
                    return _sample.value
                return NA

            case tuple():
                raise TypeError("expected a coordinate or a coordinate/column pair")

            case _coord:
                result = {
                    _sample.key: _sample.value
                    for _sample in self.__mpdataset_read__(
                        selection=Selection(
                            coords=[_coord],
                        ),
                    )
                }
                keys = self._effective_selection().keys
                if keys is not None:
                    return {key: result.get(key, NA) for key in keys}
                return result if result else NA

    def interpolate(self, method: InterpolatorSpec | Mapping[Key, InterpolatorSpec]) -> Self:
        r"""
        Create a view of this dataset with interpolation applied to the data.

        Interpolation is applied when explicit target coordinates are selected,
        for example ``dataset.interpolate("nearest")[[1, 2, 3]]``.

        :param method:
            The interpolation method to use. Can be one of the following:

            - A single interpolation method, which is applied to all columns.
              Built-in methods are ``"nearest"`` and ``"previous"``.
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
            sample_stream: Iterable[DatasetSample[Coord, Key, Value]],
        ) -> Iterable[DatasetSample[Coord, Key, Value]]:
            if selection is None:
                yield from sample_stream
                return

            match selection.coords:
                case Interval() | None:
                    yield from sample_stream
                    return
                case _ as requested_coords:
                    requested_coords = requested_coords

            interpolators: dict[Key, BaseInterpolator | None] = dict()

            for sample in sample_stream:
                if sample.key not in interpolators:
                    interpolators[sample.key] = _create_interpolator(sample.key, requested_coords)

                interpolator = interpolators[sample.key]
                if interpolator is None:
                    yield sample
                    continue

                interpolator.push(sample.coord, sample.value)
                for coord, value in interpolator.drain():
                    yield DatasetSample(
                        coord=coord,
                        key=sample.key,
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
            sample_stream: Iterable[DatasetSample[Coord, Key, Value]],
        ) -> Iterable[DatasetSample[Coord, Key, Value]]:
            result = _interpolation_transform(selection, sample_stream)
            if selection is None or selection.coords is None or isinstance(selection.coords, Interval):
                return result
            return sorted(
                (sample for sample in result if selection.contains(sample.coord, [sample.key])),
                key=lambda sample: sample.coord,
            )

        return self.__mpdataset_view__(transform=_ordered_interpolation_transform)

    def to_dict(self):
        r"""
        Convert the dataset to a mapping of column keys to value lists.

        Discrete selections align every column to the requested coordinates,
        inserting :data:`~mpds_generic.primitives.null.NA` for missing samples. Other selections collect each column
        independently. Coordinates are not included.

        :returns:
            A mapping from each declared selected column key to a list of values.
        :raises UnsupportedError:
            If the dataset does not support iteration.
        """

        result_by_key = {key: [] for key in self.spec.columns}
        selection = self._effective_selection()
        if selection.coords is not None and not isinstance(selection.coords, Interval):
            for _, row in self.enumerate():
                for key, values in result_by_key.items():
                    values.append(row.get(key, NA) if row is not NA else NA)
            return result_by_key

        for sample in self.__mpdataset_read__():
            result_by_key[sample.key].append(sample.value)

        return result_by_key

    def to_list(self):
        r"""
        Convert the dataset to a list of rows.

        Equivalent to materializing :meth:`__iter__`. Missing rows and values
        are represented by :data:`~mpds_generic.primitives.null.NA` as appropriate. Coordinates are not
        included; use :meth:`enumerate` to retrieve coordinates with rows.

        :returns:
            A list of rows in coordinate order.
        :raises UnsupportedError:
            If the dataset does not support iteration.
        """

        return list(self)

    # TODO impl
    def to_numpy(self, dtype=None, copy=None):
        r"""
        Convert the dataset to a NumPy array (not yet implemented).

        :param dtype:
            Optional NumPy data type for the returned array.
        :param copy:
            Whether the returned array must be a copy. ``None`` leaves the
            copy behavior to the implementation.
        :returns:
            A NumPy array representing the rows in this dataset.
        :raises NotImplementedError:
            Dataset-wide NumPy conversion is not yet supported.
        """

        raise NotImplementedError

    def __array__(self, dtype=None, copy=None):
        r"""
        Convert to a NumPy array using :meth:`to_numpy`.

        :param dtype:
            Optional NumPy data type for the returned array.
        :param copy:
            Whether the returned array must be a copy. See :meth:`to_numpy`.
        :returns:
            A NumPy array.
        :raises NotImplementedError:
            Dataset-wide NumPy conversion is not yet supported.
        """
        return self.to_numpy(dtype=dtype, copy=copy)

    def to_pandas(self):
        r"""
        Convert the dataset to a pandas DataFrame.

        The result has one row per effective coordinate and one column per declared selected key.
        Absent samples are represented as missing values.

        :returns:
            A pandas DataFrame indexed by coordinate, with column keys as columns.
        :raises OptionalImportError:
            If pandas is not installed.
        :raises UnsupportedError:
            If the dataset does not support traversal.
        """

        with check_imports(["pandas"]):
            import pandas

        frame = (
            pandas.DataFrame.from_records(
                ((sample.coord, sample.key, sample.value) for sample in self.__mpdataset_read__()),
                columns=["coord", "key", "value"],
            )
            .pivot(
                index="coord",
                columns="key",
                values="value",
            )
            .rename_axis(index=None, columns=None)
        )
        coords = self._effective_selection().coords
        return frame.reindex(
            index=sorted(set(coords)) if coords is not None and not isinstance(coords, Interval) else frame.index,
            columns=self.spec.columns,
        )

    def __repr__(self):
        r"""
        Return a string representation of this dataset.
        """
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
    r"""
    View of a single dataset column.

    The view exposes the selected sample values and their coordinates. Explicit
    coordinate lists retain missing samples as :data:`~mpds_generic.primitives.null.NA`.
    """

    def __init__(
        self,
        dataset: BaseDataset[Coord, Key, Value],
        selection: Selection[Coord, Key] | None = None,
        name: Any | None = None,
    ):
        r"""
        Initialize a column view.

        :param dataset:
            Dataset from which to retrieve samples.
        :param selection:
            Optional coordinate and column constraints on the dataset.
        :param name:
            Name of the view, or ``None`` if unspecified.
        """
        self._dataset = dataset
        self._selection = selection
        self._name = name

    @property
    def name(self):
        r"""
        Name of this column.
        """
        return self._name

    @cached_property
    def coords(self) -> "DatasetCoords[Coord, Key, Value]":
        r"""
        Coordinate view of this column, including explicitly selected
        coordinates with missing values.
        """
        return DatasetCoords(
            dataset=self._dataset,
            selection=self._selection,
            name=self.name,
        )

    def count(self):
        r"""
        Count the samples in this column.

        :returns:
            The sample count, excluding missing alignment values.
        """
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
        r"""
        Iterate over coordinates and values in this column.

        :returns:
            An iterator of ``(coord, value)`` tuples in coordinate order.
            Explicit coordinate selections include :data:`~mpds_generic.primitives.null.NA` for absent samples.
        """
        selected = self._dataset._effective_selection(self._selection)
        samples = (
            (sample.coord, sample.value)
            for sample in self._dataset.__mpdataset_read__(selection=self._selection)
        )
        if selected.coords is not None and not isinstance(selected.coords, Interval):
            yield from _align_coords(selected.coords, samples)
        else:
            yield from samples

    def __iter__(self):
        r"""
        Iterate over the values in this column, without coordinates.
        """
        for _, value in self.enumerate():
            yield value

    def to_list(self):
        r"""
        Convert this column to a list.

        :returns:
            A list of values in column order. Coordinates are not
            included.
        :raises UnsupportedError:
            If the column does not support iteration.
        """

        return list(self)

    def to_numpy(self, dtype=None, copy=None):
        r"""
        Convert this column to a NumPy array.

        Missing values remain :data:`~mpds_generic.primitives.null.NA` in object arrays. When a floating-point
        dtype is explicitly requested, missing values are converted to NaN.

        :param dtype:
            Optional NumPy data type for the returned array.
        :param copy:
            Whether to copy the data. When ``None``, a copy is made.
        :returns:
            A NumPy array containing the values in column order.
        :raises UnsupportedError:
            If the column does not support iteration.
        """

        values = list(self)
        if dtype is not None and numpy.dtype(dtype).kind == "f":
            values = [numpy.nan if value is NA else value for value in values]
        return numpy.array(
            values,
            dtype=dtype,
            copy=copy if copy is not None else True,
        )

    def __array__(self, dtype=None, copy=None):
        r"""
        Convert to a NumPy array using :meth:`to_numpy`.

        :param dtype:
            Optional NumPy data type for the returned array.
        :param copy:
            Whether the returned array must be a copy. See :meth:`to_numpy`.
        :returns:
            A NumPy array.
        """
        return self.to_numpy(dtype=dtype, copy=copy)

    def __dlpack__(self, **dlpack_kwds):
        r"""
        Export this column through the DLPack array protocol.

        :param dlpack_kwds:
            Keyword arguments passed to the NumPy array's DLPack export method.
        :returns:
            A DLPack capsule representing the converted array.
        """
        return self.__array__().__dlpack__(**dlpack_kwds)

    def __dlpack_device__(self):
        r"""
        Return the DLPack device of the converted array.

        :returns:
            A ``(device_type, device_id)`` tuple identifying the CPU device.
        """
        # TODO HACK (device_type, device_id): device_type is always CPU for now
        # TODO seealso https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.array.__dlpack_device__.html
        return (1, 0)

    def to_pandas(self):
        r"""
        Convert this column to a pandas Series.

        The Series index contains the coordinates returned by :meth:`enumerate`
        and its name is the column key. Missing values are represented using
        pandas-compatible missing values.

        :returns:
            A pandas Series indexed by coordinate.
        :raises OptionalImportError:
            If pandas is not installed.
        :raises UnsupportedError:
            If the column does not support enumeration.
        """

        with check_imports(["pandas"]):
            import pandas
        index, values = tuple(zip(*self.enumerate())) or ([], [])
        return pandas.Series(
            data=[numpy.nan if value is NA else value for value in values],
            index=index,
            name=self.name,
        )

    def __repr__(self):
        r"""
        Return a string representation of this column.
        """
        return f"<{self.__class__.__qualname__} {repr(self.name) if self.name is not None else hex(id(self))}>"

    def show(self, **viewer_kwds):
        r"""
        Present a viewer for this column.

        :param viewer_kwds:
            Keyword arguments to pass to the viewer constructor.
        :returns:
            A viewer for this column.
        """
        from mpds_generic.dataset.viewers.default import DatasetColumnViewer

        return DatasetColumnViewer(self, **viewer_kwds)

        
class DatasetCoords(Generic[Coord, Key, Value], ViewableMixin):
    r"""
    View of the coordinates exposed by a dataset or column.

    Coordinates are distinct and ascending. An explicit coordinate selection
    includes requested coordinates even when no samples exist there.
    """

    def __init__(
        self,
        dataset: BaseDataset[Coord, Key, Value],
        selection: Selection[Coord, Key] | None = None,
        name: Any | None = None,
    ):
        r"""
        Initialize a coordinate view.

        :param dataset:
            Dataset from which to retrieve coordinates.
        :param selection:
            Optional coordinate and column constraints on the dataset.
        :param name:
            Name of the view, or ``None`` if unspecified.
        """
        self._dataset = dataset
        self._selection = selection
        self._name = name

    @property
    def name(self):
        r"""
        Name of the associated dataset or column.
        """
        return self._name

    def min(self) -> Coord | NA:
        r"""
        Minimum coordinate in this view, or :data:`~mpds_generic.primitives.null.NA` if empty.
        """
        coords = self._dataset._effective_selection(self._selection).coords
        if coords is not None and not isinstance(coords, Interval):
            if not coords:
                return NA
            return min(coords)
        mins = self._dataset.__mpdataset_min_coord__(self._selection).values()
        if not mins:
            return NA
        return min(mins)

    def max(self) -> Coord | NA:
        r"""
        Maximum coordinate in this view, or :data:`~mpds_generic.primitives.null.NA` if empty.
        """
        coords = self._dataset._effective_selection(self._selection).coords
        if coords is not None and not isinstance(coords, Interval):
            if not coords:
                return NA
            return max(coords)
        maxs = self._dataset.__mpdataset_max_coord__(self._selection).values()
        if not maxs:
            return NA
        return max(maxs)

    @cached_property
    def _coords(self):
        selected = self._dataset._effective_selection(self._selection)
        if selected.coords is not None and not isinstance(selected.coords, Interval):
            return sorted(set(selected.coords))
        coords = set()
        for coord, _ in self._dataset.__mpdataset_read_coords__(
            self._selection
        ):
            coords.add(coord)
        return sorted(coords)

    def count(self):
        r"""
        Count the distinct coordinates in this view.

        :returns:
            The number of coordinates, including explicitly selected coordinates
            with no samples.
        """
        return len(self._coords)

    def __len__(self):
        r"""
        Return the number of coordinates.
        """
        return self._coords.__len__()

    def __iter__(self):
        r"""
        Iterate over the distinct coordinates in ascending order.
        """
        return self._coords.__iter__()

    def to_list(self):
        r"""
        Convert this coordinate view to a list.

        :returns:
            A list of coordinates in ascending order.
        """
        return list(self)

    def to_numpy(self, dtype=None, copy=None):
        r"""
        Convert this coordinate view to a NumPy array.

        :param dtype:
            Optional NumPy data type for the returned array.
        :param copy:
            Whether to copy the data. When ``None``, a copy is made.
        :returns:
            A NumPy array containing the coordinates in ascending order.
        """
        return numpy.array(
            list(self),
            dtype=dtype,
            copy=copy if copy is not None else True,
        )

    def __array__(self, dtype=None, copy=None):
        r"""
        Convert to a NumPy array using :meth:`to_numpy`.

        :param dtype:
            Optional NumPy data type for the returned array.
        :param copy:
            Whether the returned array must be a copy. See :meth:`to_numpy`.
        :returns:
            A NumPy array.
        """
        return self.to_numpy(dtype=dtype, copy=copy)

    def __dlpack__(self, **dlpack_kwds):
        r"""
        Export this coordinate view through the DLPack array protocol.

        :param dlpack_kwds:
            Keyword arguments passed to the NumPy array's DLPack export method.
        :returns:
            A DLPack capsule representing the converted array.
        """
        return self.__array__().__dlpack__(**dlpack_kwds)

    def __dlpack_device__(self):
        r"""
        Return the DLPack device of the converted array.

        :returns:
            A ``(device_type, device_id)`` tuple identifying the CPU device.
        """
        # TODO HACK (device_type, device_id): device_type is always CPU for now
        # TODO seealso https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.array.__dlpack_device__.html
        return (1, 0)

    def to_pandas(self):
        r"""
        Convert this coordinate view to a pandas Index.

        :returns:
            A pandas Index containing the coordinates, with the name of this view.
        :raises OptionalImportError:
            If pandas is not installed.
        """
        with check_imports(["pandas"]):
            import pandas
        return pandas.Index(self.to_numpy(), name=self.name)

    def __repr__(self):
        r"""
        Return a string representation of this coordinate view.
        """
        return f"""<{self.__class__.__qualname__} {repr(self.name) if self.name is not None else hex(id(self))} {self.range.math_repr()}>"""

    def show(self, **viewer_kwds):
        r"""
        Present a viewer for this coordinate view.

        :param viewer_kwds:
            Keyword arguments to pass to the viewer constructor.
        :returns:
            A viewer for this coordinate view.
        """
        from mpds_generic.dataset.viewers.default import DatasetCoordsViewer

        return DatasetCoordsViewer(self, **viewer_kwds)
