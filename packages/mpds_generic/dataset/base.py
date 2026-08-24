# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping, Iterable, Iterator, Sequence
from typing import Any, Generic
from typing_extensions import Self, overload

import numpy
import sortedcontainers

# TODO mv mpds_generic
from mpds._utils.imports import check_imports
from mpds_generic.dataset.proto import Coord, Selection, Key, Value, MPDatum, ProtoMPDataset
from mpds_generic.interpolators.default import InterpolatorSpec, resolve_interpolator, BaseInterpolator
from mpds_generic.primitives.interval import Interval


class BaseMPDataset(ProtoMPDataset[Coord, Key, Value]):
    r"""
    TODO doc
    """

    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        self.__mpdataset_finalize__()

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

        :raises MPUnsupportedOperationError:
            If the dataset does not support iteration (e.g. a write-only dataset).
        :returns:
            An iterable of `(timestamp, data)` tuples,
            where `timestamp` is the time of the datum
            and `data` is a mapping of feature keys to feature data.
        """

        results_pending: "Mapping[Coord, dict[Key, Value]]" = sortedcontainers.SortedDict()

        for datum in self.__mpdataset_read__():
            feature_time = datum.coord
            feature_key = datum.key
            feature_data = datum.value

            result = results_pending.setdefault(feature_time, {})
            result[feature_key] = feature_data
            while len(results_pending) > 0:
                earliest_time, earliest_item = results_pending.peekitem(0)
                # TODO FIXME queue may grow indefinitely!!!!! release frames early
                if earliest_item.keys() == self.__mpdataset_metadata__["features"].keys():
                    _result = results_pending.pop(earliest_time)
                    assert _result is not None, "Impossible"
                    yield earliest_time, _result
                else:
                    break

        # NOTE drain pending frames
        while len(results_pending) > 0:
            earliest_time, earliest_item = results_pending.popitem(0)
            yield earliest_time, earliest_item

    def __iter__(self):
        r"""
        Iterate over the datums in this dataset.

        :raises MPUnsupportedOperationError:
            If the dataset does not support iteration (e.g. a write-only dataset).
        :returns:
            An iterable of datums, where each datum is a mapping of feature keys to feature data.
        """

        for _, data in self.enumerate():
            yield data
    
    @overload
    def __getitem__(self, subscript: "Interval[Coord] | slice[Coord | None]") -> Self:
        ...

    @overload
    def __getitem__(self, subscript: "tuple[Interval[Coord] | slice[Coord | None], list[Key]]") -> Self:
        ...

    @overload
    def __getitem__(self, subscript: "tuple[Interval[Coord] | slice[Coord | None], Key]") -> "MPDatasetColumn[Coord, Key, Value]":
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

            Can be in one of the following forms:

            - ``dataset[begin:end]``: Select a time range.
            - ``dataset[begin:end, feature]``: Select a time range and a subset of features or a single feature.
            - ``dataset[time]``: Retrieve a datum at a specific time.
            - ``dataset[time, feature]``: Retrieve a datum at a specific time
                for a subset of features or a single feature.

        :returns:
            The selected dataset view, data sequence, or feature data, depending on :param:`subscript`.
        """

        def _ensure_interval(
            interval_or_slice: "Interval[Coord] | slice[Coord]",
        ):
            match interval_or_slice:
                case Interval() as _interval:
                    return _interval

                case slice() as _slice:
                    if _slice.step is not None:
                        # TODO implement
                        raise NotImplementedError("Step is not implemented for time slicing, yet", _slice)

                    # TODO
                    return Interval(
                        begin=_slice.start if _slice.start is not None else float("-inf"),
                        end=_slice.stop if _slice.stop is not None else float("+inf"),
                        inclusive=(True, False),
                    )

                case _unknown:
                    raise ValueError(_unknown)

        match subscript:
            case Interval() | slice() as _time_interval_or_slice:
                return self.__mpdataset_view__(
                    selection=Selection(
                        coords=_ensure_interval(_time_interval_or_slice)
                    ),
                )
            
            case Interval() | slice() as _time_interval_or_slice, list() as _feature_keys:
                return self.__mpdataset_view__(
                    selection=Selection(
                        coords=_ensure_interval(_time_interval_or_slice),
                        keys=_feature_keys,
                    ),
                )
            
            case Interval() | slice() as _time_interval_or_slice, _feature_key:
                return MPDatasetColumn(
                    dataset=self,
                    selection=Selection(
                        coords=_ensure_interval(_time_interval_or_slice),
                        keys=[_feature_key],
                    ),
                    name=_feature_key,
                )
            
            case _time, list() as _feature_keys:
                return {
                    _datum.key: _datum.value
                    for _datum in self.__mpdataset_read__(
                        selection=Selection(
                            coords=[_time],
                            keys=_feature_keys,
                        ),
                    )
                }
            
            case _time, _feature_key:
                for _datum in self.__mpdataset_read__(
                    selection=Selection(
                        coords=[_time],
                        keys=[_feature_key],
                    ),
                ):
                    return _datum.value
                raise IndexError("Time out of range", _time)
            
            case _time:
                return {
                    _datum.key: _datum.value
                    for _datum in self.__mpdataset_read__(
                        selection=Selection(
                            coords=[_time],
                        ),
                    )                    
                }

    def interpolate(self, method: InterpolatorSpec | Mapping[Key, InterpolatorSpec]):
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
            datum_stream: Iterable[MPDatum[Coord, Key, Value]],
        ) -> Iterable[MPDatum[Coord, Key, Value]]:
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
                    yield MPDatum(
                        coord=coord,
                        key=datum.key,
                        value=value,
                    )

            for key, interpolator in interpolators.items():
                if interpolator is None:
                    continue

                interpolator.finish()
                for coord, value in interpolator.drain():
                    yield MPDatum(
                        coord=coord,
                        key=key,
                        value=value,
                    )

        return self.__mpdataset_view__(
            transform=_interpolation_transform,
        )

    def close(self):
        self.__mpdataset_finalize__()


class MPDatasetColumn(Generic[Coord, Key, Value]):
    def __init__(
        self,
        dataset: BaseMPDataset[Coord, Key, Value],
        selection: Selection[Coord, Key] | None = None,
        name: Any | None = None,
    ):
        self._dataset = dataset
        self._selection = selection
        self._name = name

    @property
    def name(self):
        return self._name

    # @property
    # @abc.abstractmethod
    # def timeline(self) -> "ProtoMPDataTimeline":
    #     ...

    def count(self):
        return sum(
            self._dataset
            .__mpdataset_count__(selection=self._selection)
            .values()
        )

    # @overload
    # def __getitem__(self, subscript: "Interval[MPTimeLike] | slice[MPTimeLike | None]") -> Self:
    #     ...

    # @overload
    # def __getitem__(self, subscript: MPTimeLike) -> MPFeatureDataT:
    #     ...

    # # TODO impl
    # def __getitem__(self, subscript):
    #     raise NotImplementedError

    def enumerate(self):
        for datum in self._dataset.__mpdataset_read__(selection=self._selection):
            yield datum.coord, datum.value

    def __iter__(self):
        for datum in self._dataset.__mpdataset_read__(selection=self._selection):
            yield datum.value

    def to_list(self):
        r"""
        Convert this data sequence to a list.

        :returns:
            A list of data points in sequence order. Timestamps are not
            included.
        :raises MPUnsupportedOperationError:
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
        :raises MPUnsupportedOperationError:
            If the sequence does not support iteration.
        """

        return numpy.array(
            list(self),
            dtype=dtype,
            copy=copy if copy is not None else True,
        )
    
    def __array__(self, dtype=None, copy=None):
        return self.to_ndarray(dtype=dtype, copy=copy)
    
    def to_series(self):
        r"""
        Convert this data sequence to a pandas Series.

        The Series index contains the timestamps returned by :meth:`enumerate`
        and its name is the sequence name.

        :returns:
            A pandas Series indexed by timestamp.
        :raises OptionalImportError:
            If pandas is not installed.
        :raises MPUnsupportedOperationError:
            If the sequence does not support enumeration.
        """

        with check_imports(["pandas"]):
            import pandas
        index, values = zip(*self.enumerate())
        return pandas.Series(
            data=values,
            index=index,
            # name=self.name,
        )

    def __dlpack__(self, **dlpack_kwds):
        return self.__array__().__dlpack__(**dlpack_kwds)
    
    def __dlpack_device__(self):
        # TODO HACK (device_type, device_id): device_type is always CPU for now
        # TODO seealso https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.array.__dlpack_device__.html
        return (1, 0)

    # def __repr__(self):
    #     return f"<{self.__class__.__qualname__} {repr(self.name) if self.name is not None else hex(id(self))}>"

    # def show(self, **viewer_kwds):
    #     from mpds.viewers.default import MPDataSequenceViewer

    #     return MPDataSequenceViewer(self, **viewer_kwds)