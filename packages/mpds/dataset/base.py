# SPDX-License-Identifier: Apache-2.0

import abc
import fractions
from typing import IO, Any, Iterable, Generic, Iterator, Mapping, TypeVar, overload
from typing_extensions import NotRequired, TypedDict, Self

import numpy
from sortedcontainers import SortedDict

from mpds._utils.interval import Interval
from mpds._utils.imports import check_imports
from mpds.viewers.base import ViewableMixin


MPTimeLike = int | float | fractions.Fraction
r"""
All types that can represent time.
Designed to be used for the time and duration parameters 
in :obj:`MPDataset` and related classes.
"""


MPFeatureKeyT = TypeVar("MPFeatureKeyT", bound=str)
r"""
TODO doc
"""


MPFeatureDataT = TypeVar("MPFeatureDataT")
r"""
TODO doc
"""


class MPMetadata(TypedDict, Generic[MPFeatureKeyT], extra_items=Any):
    r"""
    Motion-Picture Dataset (MPDS) metadata.
    TODO link to standard
    """

    version: NotRequired[str]
    r"""
    Semantic version string. 
    TODO link to standard
    """
    features: dict[MPFeatureKeyT, "MPFeatureMetadata"]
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


class ProtoMPDataset(
    ViewableMixin,
    Generic[MPFeatureKeyT, MPFeatureDataT], 
    abc.ABC,
):
    r"""
    Abstract interface for Motion-Picture Dataset (MPDS).

    This interface defines the public dataset operations shared by readable,
    writable, and read-write dataset implementations.

    A concrete implementation MAY support only a subset of the operations.
    Unsupported operations SHOULD raise :class:`MPUnsupportedOperationError`.
    """

    @classmethod
    @abc.abstractmethod
    def create(
        cls,
        resource: str | IO,
        metadata: MPMetadata[MPFeatureKeyT],
    ) -> "ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT]":
        r"""
        Create a new dataset.

        :param resource:
            URL, path, or buffer referencing the underlying storage resource
            of the dataset to open, e.g. ``"some/path/to/dataset.mpds"``
            or ``io.BytesIO()``.
        :param metadata:
            :class:`MPMetadata` describing the dataset, 
            including feature keys and feature types.         
        :raises MPUnsupportedOperationError:
            If the dataset cannot be created with the given resource or metadata.
        :returns:
            The created dataset.
        """

        ...

    @classmethod
    @abc.abstractmethod
    def open(
        cls,
        resource: str | IO,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
    ) -> "ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT]":
        r"""
        Open an existing dataset.

        :param resource:
            Path, URL, or buffer referencing the underlying dataset resource.
            See :meth:`create` for examples.
        :param feature_keys:
            Optional subset of feature keys to expose. If unspecified, all
            features are exposed.
        :raises MPUnsupportedOperationError:
            If the dataset is not supported.
        :returns:
            The opened dataset.
        """

        ...

    @abc.abstractmethod
    def close(self) -> None:
        r"""
        Finalize the dataset and release associated resources.

        :raises MPInvalidStateError:
            If the dataset is already closed or in an invalid state.
        """

        ...

    @property
    @abc.abstractmethod
    def name(self) -> Any:
        r"""
        Name of the dataset for simple identification. 
        The name is not guaranteed to be unique.
        """

        ...

    @property
    @abc.abstractmethod
    def metadata(self) -> MPMetadata[MPFeatureKeyT]:
        r"""
        Metadata of this dataset.

        The metadata includes the MPDS version and feature definitions.
        A selected dataset view may return metadata containing only the
        selected features.
        """

        ...

    @property
    @abc.abstractmethod
    def timeline(self) -> "ProtoMPDataTimeline":
        r"""
        Timeline of this dataset.
        The timeline describes the temporal extent of datums exposed by this view.
        """

        ...

    @abc.abstractmethod
    def select(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        time_range: Interval | None = None,
    ) -> Self:
        r"""
        Select a subset of features from this dataset.

        :param feature_keys:
            Feature keys to select. If unspecified, all features are selected.
        :param time_range:
            Time range to select. If unspecified, all time ranges are selected.            
        :returns:
            A dataset view exposing the selected features and time range.
        """

        ...

    @abc.abstractmethod
    def count(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        time_range: Interval | None = None,
    ) -> dict[MPFeatureKeyT, int]:
        r"""
        Count the number of data points per feature in this dataset.

        :param feature_keys:
            Optional subset of feature keys to count. If unspecified, all features are counted.
        :param time_range:
            Optional time range to count. If unspecified, returns the total.
        :returns:
            A mapping of feature keys to counts.
        :raises MPUnsupportedOperationError:
            If the dataset does not support counting.
        """

        ...

    @abc.abstractmethod
    def append(
        self, 
        data: Mapping[MPFeatureKeyT, MPFeatureDataT], 
        time: Interval[MPTimeLike] | MPTimeLike | None = None,
    ) -> None:
        r"""
        Append a datum to this dataset.

        :param data:
            A mapping of feature keys to feature data.

        :param time:
            The time of the datum. Can be one of the following:

            - A single timestamp.
            - An :class:`Interval` representing a time range.
            - ``None`` or unprovided, in which case the timestamp automatically
            advances to the next timestamp after the last appended datum based on 
            the declared feature time bases in the metadata.

        :raises MPUnsupportedOperationError:
            If the dataset does not support appending (e.g. a read-only dataset).
        """

        ...

    @abc.abstractmethod
    def traverse(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        time_range: Interval | None = None,
        include_time: bool = True,
        # TODO
        # mode: Literal["continuous", "discrete"] = "continuous",
    ) -> Iterator[
        tuple[
            MPTimeLike | None, 
            MPFeatureKeyT, 
            MPFeatureDataT,
        ]
    ]:
        r"""
        Traverse the dataset, yielding every data point (a cell in the tabular structure).

        :param feature_keys:
            Optional subset of feature keys to traverse. If unspecified, all features are traversed.
        :param time_range:
            Optional time range to traverse. If unspecified, all time ranges are traversed.
        :param include_time:
            Whether to include the time range of each datum in the yielded tuples.
        :raises MPUnsupportedOperationError:
            If the dataset does not support traversal (e.g. a write-only dataset).
        :returns:
            An iterable of `(timestamp, feature_key, feature_data)` tuples,
            where `timestamp` is the time of the datum, 
            `feature_key` is the feature key, 
            and `feature_data` is the feature data.
        """

        ...

    # TODO impl
    def extend(self, data):
        raise NotImplementedError

    def enumerate(self) -> Iterator[
        tuple[
            MPTimeLike, 
            dict[MPFeatureKeyT, MPFeatureDataT],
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

        results_pending: "Mapping[MPTimeLike, dict[MPFeatureKeyT, MPFeatureDataT]]" = SortedDict()

        for feature_time, feature_key, feature_data in self.traverse():
            result = results_pending.setdefault(feature_time, {})
            result[feature_key] = feature_data
            while len(results_pending) > 0:
                earliest_time, earliest_item = results_pending.peekitem(0)
                # TODO FIXME queue may grow indefinitely!!!!! release frames early
                if earliest_item.keys() == self.metadata["features"].keys():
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
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @overload
    def __getitem__(self, subscript: "Interval[MPTimeLike] | slice[MPTimeLike | None]") -> Self:
        ...

    @overload
    def __getitem__(self, subscript: "tuple[Interval[MPTimeLike] | slice[MPTimeLike | None], list[MPFeatureKeyT]]") -> Self:
        ...

    @overload
    def __getitem__(self, subscript: "tuple[Interval[MPTimeLike] | slice[MPTimeLike | None], MPFeatureKeyT]") -> "MPDatasetDataSequence[MPFeatureDataT]":
        ...

    @overload
    def __getitem__(self, subscript: MPTimeLike) -> dict[MPFeatureKeyT, MPFeatureDataT]:
        ...

    @overload
    def __getitem__(self, subscript: tuple[MPTimeLike, list[MPFeatureKeyT]]) -> dict[MPFeatureKeyT, MPFeatureDataT]:
        ...

    @overload
    def __getitem__(self, subscript: tuple[MPTimeLike, MPFeatureKeyT]) -> MPFeatureDataT:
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
            interval_or_slice: "Interval[MPTimeLike] | slice[MPTimeLike]",
        ):
            match interval_or_slice:
                case Interval() as _interval:
                    return _interval

                case slice() as _slice:
                    if _slice.step is not None:
                        # TODO implement
                        raise NotImplementedError("Step is not implemented for time slicing, yet", _slice)

                    return Interval(
                        begin=_slice.start if _slice.start is not None else float("-inf"),
                        end=_slice.stop if _slice.stop is not None else float("+inf"),
                        inclusive=(True, False),
                    )

                case _unknown:
                    raise ValueError(_unknown)

        match subscript:
            case Interval() | slice() as _time_interval_or_slice:
                return self.select(
                    time_range=_ensure_interval(_time_interval_or_slice),
                )
            
            case Interval() | slice() as _time_interval_or_slice, list() as _feature_keys:
                return self.select(
                    feature_keys=_feature_keys,
                    time_range=_ensure_interval(_time_interval_or_slice),
                )
            
            case Interval() | slice() as _time_interval_or_slice, _feature_key:
                return MPDatasetDataSequence(
                    self, 
                    feature_key=_feature_key, 
                    time_range=_ensure_interval(_time_interval_or_slice),
                )
            
            case _time, list() as _feature_keys:
                return {
                    _feature_key: _feature_value
                    for _, _feature_key, _feature_value in self.traverse(
                        feature_keys=_feature_keys,
                        time_range=Interval(begin=_time, end=_time, inclusive=(True, True)),
                    )                    
                }
            
            case _time, _feature_key:
                for _, _, _feature_value in self.traverse(
                    feature_keys=[_feature_key],
                    time_range=Interval(begin=_time, end=_time, inclusive=(True, True)),
                ):
                    return _feature_value
                raise IndexError("Time out of range", _time)
            
            case _time:
                return {
                    _feature_key: _feature_value
                    for _, _feature_key, _feature_value in self.traverse(
                        time_range=Interval(begin=_time, end=_time, inclusive=(True, True)),
                    )                    
                }
            
    # TODO
    def resample(self):
        from mpds.resamplers.default import MPDatasetResampler

        return MPDatasetResampler(self)

    def to_dict(self):
        r"""
        Convert the dataset to a mapping of feature keys to data sequences.

        Data points are collected in traversal order. Timestamps are not
        included in the result; use :meth:`traverse` or :meth:`to_dataframe`
        when timestamps are required.

        :returns:
            A mapping from each encountered feature key to a list of its data
            points.
        :raises MPUnsupportedOperationError:
            If the dataset does not support traversal.
        """

        result_by_feature: dict[MPFeatureKeyT, list[MPFeatureDataT]] = dict()

        for _, _feature_key, _feature_value in self.traverse(include_time=False):
            if _feature_key not in result_by_feature:
                result_by_feature[_feature_key] = []
            result_by_feature[_feature_key].append(_feature_value)

        return result_by_feature
    
    def to_list(self):
        r"""
        Convert the dataset to a list of datums.

        Each item is a mapping of feature keys to feature data, equivalent to
        materializing :meth:`__iter__`. The timestamps are not included.

        :returns:
            A list of datum mappings in timestamp order.
        :raises MPUnsupportedOperationError:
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
        :raises MPUnsupportedOperationError:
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
        :raises MPUnsupportedOperationError:
            If the dataset does not support traversal.
        """

        with check_imports(["pandas"]):
            import pandas

        return (
            pandas.DataFrame.from_records(
                self.traverse(include_time=True),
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

        from mpds.viewers.default import MPDatasetViewer

        return MPDatasetViewer(self, **viewer_kwds)


class ProtoMPDataSequence(ViewableMixin, Generic[MPFeatureDataT], abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> Any:
        ...

    @property
    @abc.abstractmethod
    def timeline(self) -> "ProtoMPDataTimeline":
        ...

    @abc.abstractmethod
    def enumerate(self) -> Iterator[tuple[MPTimeLike, MPFeatureDataT]]:
        ...

    @abc.abstractmethod
    def count(self) -> int:
        ...

    @overload
    def __getitem__(self, subscript: "Interval[MPTimeLike] | slice[MPTimeLike | None]") -> Self:
        ...

    @overload
    def __getitem__(self, subscript: MPTimeLike) -> MPFeatureDataT:
        ...

    # TODO impl
    def __getitem__(self, subscript):
        # TODO
        raise NotImplementedError

    def __iter__(self):
        for _, data in self.enumerate():
            yield data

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
        index, values = tuple(zip(*self.enumerate())) or ([], [])
        return pandas.Series(
            data=values,
            index=index,
            name=self.name,
        )

    def __dlpack__(self, **dlpack_kwds):
        return self.__array__().__dlpack__(**dlpack_kwds)
    
    def __dlpack_device__(self):
        # TODO HACK (device_type, device_id): device_type is always CPU for now
        # TODO seealso https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.array.__dlpack_device__.html
        return (1, 0)

    def __repr__(self):
        return f"<{self.__class__.__qualname__} {repr(self.name) if self.name is not None else hex(id(self))}>"

    def show(self, **viewer_kwds):
        from mpds.viewers.default import MPDataSequenceViewer

        return MPDataSequenceViewer(self, **viewer_kwds)


class ProtoMPDataTimeline(ViewableMixin, abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> Any:
        ...

    @property
    @abc.abstractmethod
    def range(self) -> Interval:
        ...

    @abc.abstractmethod
    def count(self) -> int:
        ...

    @abc.abstractmethod
    def __iter__(self) -> Iterator[MPTimeLike]:
        ...

    @property
    def begin(self) -> MPTimeLike:
        return self.range.begin
    
    @property
    def end(self) -> MPTimeLike:
        return self.range.end

    def __repr__(self):
        return f"""<{self.__class__.__qualname__} {repr(self.name) if self.name is not None else hex(id(self))} {self.range.math_repr()}>"""

    def show(self, **viewer_kwds):
        from mpds.viewers.default import MPDataTimelineViewer

        return MPDataTimelineViewer(self, **viewer_kwds)


class MPDatasetDataSequence(ProtoMPDataSequence[MPFeatureDataT]): 
    def __init__(
        self,
        dataset: ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT],
        feature_key: MPFeatureKeyT,
        time_range: Interval[MPTimeLike] | None = None,
    ):
        self._dataset = dataset
        self._feature_key = feature_key
        self._time_range = time_range

    @property
    def name(self):
        return self._feature_key

    @property
    def timeline(self):
        return MPDatasetDataSequenceTimeline(
            dataset=self._dataset,
            feature_key=self._feature_key,
            time_range=self._time_range,
        )

    def count(self):
        return self._dataset.count(
            feature_keys=[self._feature_key],
            time_range=self._time_range,
        )[self._feature_key]

    def enumerate(self):
        for _time_interval, _, _feature_value in self._dataset.traverse(
            feature_keys=[self._feature_key],
            time_range=self._time_range,
        ):
            yield _time_interval, _feature_value

    def __iter__(self):
        for _, _, _feature_value in self._dataset.traverse(
            feature_keys=[self._feature_key],
            time_range=self._time_range,
            include_time=False,
        ):
            yield _feature_value


class MPDatasetDataSequenceTimeline(ProtoMPDataTimeline):
    def __init__(
        self,
        dataset: ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT],
        feature_key: MPFeatureKeyT,
        time_range: Interval[MPTimeLike] | None = None,
    ):
        self._name = feature_key
        self._dataset = dataset.select(
            feature_keys=[feature_key],
            time_range=time_range,
        )

    @property
    def name(self):
        return self._name

    @property
    def range(self):
        return self._dataset.timeline.range

    def __iter__(self):
        return self._dataset.timeline.__iter__()
    
    def count(self):
        return self._dataset.timeline.count()
