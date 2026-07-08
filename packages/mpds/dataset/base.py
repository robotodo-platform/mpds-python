# SPDX-License-Identifier: Apache-2.0

import abc
import fractions
from typing import IO, Any, Iterable, Generic, Iterator, Mapping, TypeVar, overload
from typing_extensions import NotRequired, TypedDict, Unpack, Self

import numpy
from sortedcontainers import SortedDict

from mpds.errors import MPUnsupportedOperationError
from mpds._utils.interval import Interval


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
        Count the number of data points for each feature in this dataset.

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

        results_pending: "Mapping[Interval[MPTimeLike], dict[MPFeatureKeyT, MPFeatureDataT]]" = SortedDict()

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
            earliest_time, earliest_item = results_pending.popitem()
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

    def __del__(self):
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
            
    def __repr__(self):
        return f"<{self.__class__.__name__} {repr(self.name) if self.name is not None else hex(id(self))}>"

    def resample(self):
        return MPDatasetResampler(self)

    def show(self):
        return MPDatasetViewer(self)

    def to_dict(self):
        result_by_feature: dict[MPFeatureKeyT, list[MPFeatureDataT]] = dict()

        for _, _feature_key, _feature_value in self.traverse(include_time=False):
            if _feature_key not in result_by_feature:
                result_by_feature[_feature_key] = []
            result_by_feature[_feature_key].append(_feature_value)

        return result_by_feature
    
    def to_list(self):
        return list(self)


class ProtoMPDataSequence(Generic[MPFeatureDataT], abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> Any:
        ...

    @property
    @abc.abstractmethod
    def timeline(self) -> "ProtoMPDataTimeline":
        ...

    @abc.abstractmethod
    def enumerate(self) -> Iterator[tuple[Interval[MPTimeLike], MPFeatureDataT]]:
        ...

    @abc.abstractmethod
    def count(self) -> int:
        ...

    def __iter__(self):
        for _, data in self.enumerate():
            yield data

    def __repr__(self):
        return f"<{self.__class__.__name__} {repr(self.name) if self.name is not None else hex(id(self))}>"

    def show(self):
        return MPDataSequenceViewer(self)

    def to_list(self):
        return list(self)
    
    def __array__(self, dtype=None, copy=None):
        return numpy.array(
            list(self),
            dtype=dtype,
            copy=copy if copy is not None else True,
        )

    def __dlpack__(self, **dlpack_kwds):
        return self.__array__().__dlpack__(**dlpack_kwds)
    
    def __dlpack_device__(self):
        # TODO HACK (device_type, device_id): device_type is always CPU for now
        # TODO seealso https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.array.__dlpack_device__.html
        return (1, 0)


class ProtoMPDataTimeline(abc.ABC):
    @property
    @abc.abstractmethod
    def range(self) -> Interval:
        ...

    @property
    @abc.abstractmethod
    def timestamps(self) -> Iterable[MPTimeLike]:
        ...

    @property
    def begin(self) -> MPTimeLike:
        return self.range.begin
    
    @property
    def end(self) -> MPTimeLike:
        return self.range.end

    def __repr__(self):
        return f"""<{self.__class__.__name__} {self.range.math_repr()}>"""


class MPDataSequenceViewer:
    class Options(TypedDict, total=False):
        display_max_rows: NotRequired[int | None]

    def __init__(
        self, 
        data_sequence: ProtoMPDataSequence,
        options: Options | None = None,
        **options_kwds: Unpack[Options]
    ):
        self._data_sequence = data_sequence
        self._options = MPDataSequenceViewer.Options({
            **(options or {}),
            **options_kwds,
        })

    def __rich__(self):
        # TODO
        import rich.table
        import rich.text

        try: num_rows = self._data_sequence.count()
        except MPUnsupportedOperationError:
            num_rows = "?"

        rendered_table = rich.table.Table(
            title=self._data_sequence.name,
            title_justify="left",
            caption=f"Shape: {num_rows} rows",
            caption_justify="left",
            show_header=False,
        )

        rendered_table.add_column()
        rendered_table.add_column()

        _display_rows = 0
        _display_max_rows = self._options.get("display_max_rows", 10)

        for time_interval, data in self._data_sequence.enumerate():
            rendered_table.add_row(
                rich.text.Text(str(time_interval)),
                rich.text.Text(str(data)),
            )

            if _display_max_rows is not None:
                _display_rows += 1
                if _display_rows >= _display_max_rows:
                    rendered_table.add_row(
                        rich.text.Text("..."),
                        rich.text.Text("..."),
                    )
                    break

        return rendered_table
    
    def __str__(self):
        return _rich_render_to_string(self.__rich__())
        
    def __repr__(self):
        return self.__str__()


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
        self._dataset = dataset.select(
            feature_keys=[feature_key],
            time_range=time_range,
        )

    @property
    def range(self):
        return self._dataset.timeline.range

    @property
    def timestamps(self):
        return self._dataset.timeline.timestamps


class MPDatasetResampler:
    def __init__(self, dataset: ProtoMPDataset):
        self._dataset = dataset

    # TODO
    ...


class MPDatasetViewer:
    class Options(TypedDict, total=False):
        display_max_rows: NotRequired[int | None]
        display_max_columns: NotRequired[int | None]

    def __init__(
        self, 
        dataset: ProtoMPDataset,
        options: Options | None = None,
        **options_kwds: Unpack[Options]
    ):
        self._dataset = dataset
        self._options = MPDatasetViewer.Options({
            **(options or {}),
            **options_kwds,
        })

    def __rich__(self):
        # TODO
        import rich.table
        import rich.text

        try: num_rows = max(self._dataset.count().values())
        except MPUnsupportedOperationError:
            num_rows = "?"
        num_columns = len(self._dataset.metadata["features"])

        feature_keys = self._dataset.metadata["features"].keys()

        # TODO include shape?
        rendered_table = rich.table.Table(
            title=self._dataset.name,
            title_justify="left",
            caption=f"Shape: ({num_rows} rows, {num_columns} columns)",
            caption_justify="left",
        )

        rendered_table.add_column()
        for feature_key in feature_keys:
            rendered_table.add_column(rich.text.Text(feature_key), no_wrap=True)

        _display_rows = 0
        _display_max_rows = self._options.get("display_max_rows", 10)

        for timestamp, data in self._dataset.enumerate():
            rendered_table.add_row(
                rich.text.Text(str(timestamp)),
                *[
                    rich.text.Text(str(data.get(feature_key, None))) 
                    if data.get(feature_key, None) is not None else None
                    for feature_key in feature_keys
                ]
            )

            if _display_max_rows is not None:
                _display_rows += 1
                if _display_rows >= _display_max_rows:
                    rendered_table.add_row(
                        rich.text.Text("..."),
                        *[
                            rich.text.Text("...")
                            for _ in feature_keys
                        ]
                    )
                    break

        return rendered_table
    
    def __str__(self):
        return _rich_render_to_string(self.__rich__())
        
    def __repr__(self):
        return self.__str__()
    
    # TODO impl jupyter interactive display

    # TODO later: .serve("http://localhost:8080") to serve a web-based viewer
    # TODO later: .save("some/path/to/viewer.html") to save a static HTML viewer
    # TODO later: .save("some/path/to/viewer.svg") to save a static SVG viewer etc


# TODO mv
def _rich_render_to_string(renderable) -> str:
    import rich.console

    console = rich.console.Console(
        force_terminal=False, 
        force_jupyter=False,
        force_interactive=False,
    )
    with console.capture() as capture:
        console.print(renderable)
    return capture.get()