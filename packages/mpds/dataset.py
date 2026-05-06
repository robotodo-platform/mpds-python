# SPDX-License-Identifier: Apache-2.0

import os
import fractions
import copy
import json
import warnings
import collections
import functools
import logging
from types import MappingProxyType
from typing import IO, Any, Iterable, TypeVar, Generic, Callable, cast

try:
    from typing_extensions import NotRequired, TypedDict
except ImportError:  # Python > 3.10
    from typing import NotRequired, TypedDict

import av
import av.frame
import av.stream
import av.container
import av.codec
# TODO
# import av.codec.context
import bidict
import semver
from mpds.handlers.base import ProtoHandler, UnsupportedType
from mpds.handlers.default import handler
from mpds.device import mp_use_device
from mpds._utils.interval import Interval, Segment, SegmentSet
from mpds._utils.av import (
    av_ensure_codec_log_level,
    av_is_video_format_equal,
    av_get_time_range,
    av_sample_frames,
)


logger = logging.getLogger(__name__)
if logger.isEnabledFor(logging.INFO):
    logger.info("Logging enabled")


MPTimeLike = int | float | fractions.Fraction
r"""
All types that can represent time in seconds.
Designed to be used for the time and duration parameters 
in :obj:`MPDataset` and related classes.
"""


MPFeatureKeyT = TypeVar("MPFeatureKeyT", bound=str)
MPFeatureDataT = TypeVar("MPFeatureDataT")


mp_std_version = "1.0.0"


class MPMetadata(TypedDict, Generic[MPFeatureKeyT]):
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


class MPFeatureMetadata(TypedDict):
    r"""
    Metadata of a feature in Motion-Picture Dataset (MPDS).
    TODO link to standard
    """

    index: NotRequired[int]
    r"""
    Index of the feature, which corresponds 
    to the stream index in the underlying container.
    TODO link to standard
    """
    type: str
    r"""
    Type of the feature, which determines 
    how the data of the feature is encoded and decoded.
    TODO link to standard
    """
    # TODO
    # timestep: str


class _MPMetadataHandler:
    @classmethod
    def load(cls, metadata_encoded: str | bytes, validate: bool = True):
        metadata = MPMetadata(json.loads(metadata_encoded))
        if validate:
            cls.validate(metadata=metadata)
        return metadata

    @classmethod
    def save(cls, metadata: MPMetadata, validate: bool = True):
        if validate:
            cls.validate(metadata=metadata)
        return json.dumps(metadata)

    @classmethod
    def validate(cls, metadata: MPMetadata):
        version = metadata.get("version", None)
        if version is not None:
            if semver.Version.parse(version).major > semver.Version.parse(
                mp_std_version
            ).major:
                raise RuntimeError(f"Unsupported MPDS version: {version}")


class MPDataset(Generic[MPFeatureKeyT, MPFeatureDataT]):
    r"""
    Motion-Picture Dataset (MPDS) implementation.
    """

    _logger: logging.Logger = logging.getLogger(
        f"{__name__}.MPDataset"
    )

    default_handler = handler
    r"""
    The default handler used for 
    encoding and decoding feature data in the dataset.
    """

    @classmethod
    def create(
        cls,
        resource: str | IO,
        metadata: MPMetadata,
        handler: ProtoHandler = default_handler,
        # TODO deprecate this and rename to timestep instead? or use timestep in metadata?
        time_base: MPTimeLike | dict[MPFeatureKeyT, MPTimeLike] | None = None,
        _codec_overrides: Callable[
            [av.container.Container, str, dict], tuple[str, dict]
        ]
        | None = None,
        _logger: logging.Logger | None = None,
    ):
        r"""
        Create the dataset.

        :param resource:
            URL, path, or buffer referencing the underlying storage resource
            of the dataset to open (e.g. ``"some/path/to/dataset.mpds"``, ``io.BytesIO()``).
        :param metadata:
            Metadata describing the dataset, including the features and their types.
            TODO doc
        :param time_base:
            Time base(s) of the dataset (Unit: seconds),
            which determines the timing accuracy of the frames in the dataset;
            If unspecified, the default time base of the handler and codec will be used.
            For example, if the times passed to :obj:`add` are all multiples
            of 1/30, then a time base of 1/30 is sufficient to represent
            the timing of the frames without loss of accuracy.
        :param handler:
            Handler to use for encoding and decoding feature data;
            If unspecified, the default handler :obj:`default_handler` is used.
        :param _codec_overrides:
            Internal parameter for overriding the resolved codec and options.
            Use only when codec resolution needs to be customized (e.g. for hardware acceleration).
        :param _logger:
            Logger to use for logging messages.
        :returns:
            The created dataset.
        """

        # TODO custom resource handler for non-file resources (e.g. in-memory buffers, cloud storage, git, etc.)

        container = av.open(
            resource,
            mode="w",
            format="mp4",
            options={
                "movflags": "+use_metadata_tags",
            },
            hwaccel=mp_use_device._hwaccel,
        )

        metadata = copy.deepcopy(metadata)

        metadata.setdefault("version", str(mp_std_version))
        for feature_key, feature in metadata["features"].items():
            stream_time_base = None
            match time_base:
                case dict():
                    stream_time_base = time_base.get(feature_key, None)
                case _:
                    stream_time_base = time_base

            match handler.resolve_codec(
                data_type=feature["type"],
                container=container,
            ):
                case None, options:
                    codec_name = "bin_data"
                    if _codec_overrides is not None:
                        codec_name, options = _codec_overrides(
                            container, codec_name, options
                        )
                    stream = container.add_data_stream(
                        codec_name=codec_name,
                        options=options,
                    )

                case codec_name, options:
                    rate = (
                        1 / stream_time_base
                        if stream_time_base is not None
                        else None
                    )
                    match rate:
                        case float():
                            if not float(rate).is_integer():
                                warnings.warn(
                                    f"Rate {rate} derived from time base "
                                    f"{stream_time_base} for feature {feature_key} is not rational. "
                                    f"Playback timing accuracy may suffer"
                                )
                            rate = int(round(rate))
                    if _codec_overrides is not None:
                        codec_name, options = _codec_overrides(
                            container, codec_name, options
                        )
                    stream = container.add_stream(
                        codec_name=codec_name,
                        # TODO NOTE this only serves as a hint to the player
                        rate=rate,
                        options=options,
                    )

                case UnsupportedType():
                    raise RuntimeError(
                        f"Feature {feature_key!r} does not have a supported handler: {feature}"
                    )

                case unknown:
                    raise ValueError(
                        f"Invalid resolved codec and options: {unknown}"
                    )

            if stream_time_base is not None:
                stream.time_base = stream_time_base
                if stream.codec_context is not None:
                    stream.codec_context.time_base = stream_time_base

            # NOTE valid stream.id starts from 1; stream.index is unreliable
            stream.id = stream.index + 1
            feature["index"] = stream.index

        container.metadata["mpds_metadata"] = _MPMetadataHandler.save(metadata)

        for stream in container.streams:
            av_ensure_codec_log_level(stream)
            # TODO necesito? frame duration seems already incld
            if stream.codec_context is not None:
                # stream.codec_context.flags |= av.codec.context.Flags.frame_duration
                pass

        return cls(
            _av_container=container,
            _handler=handler,
            _autoclose=True,
            _logger=_logger,
        )

    @classmethod
    def open(
        cls,
        resource: str | IO,
        handler: ProtoHandler = default_handler,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        _logger: logging.Logger | None = None,
    ):
        r"""
        Open an existing dataset.

        :param resource:
            URL, path, or buffer referencing the underlying storage resource
            of the dataset to open (e.g. ``"some/path/to/dataset.mpds"``, ``io.BytesIO()``).
        :param handler:
            Handler to use for encoding and decoding feature data.
            The default handler :obj:`default_handler` if unspecified.
        :param feature_keys:
            Keys of the features (:obj:`metadata["features"]`) to select.
            If unspecified, all features are selected.
        :param _logger:
            Logger to use for logging messages.
        :returns:
            The opened dataset.
        """

        container = av.open(
            resource,
            mode="r",
            format="mp4",
            hwaccel=mp_use_device._hwaccel,
        )

        for stream in container.streams:
            av_ensure_codec_log_level(stream)

            if stream.codec_context is None:
                continue
            stream.codec_context.thread_type = "AUTO"
            match mp_use_device._num_threads:
                case None:
                    pass
                case "auto":
                    stream.codec_context.thread_count = 0
                case "max":
                    stream.codec_context.thread_count = os.cpu_count() or 1
                case num_threads:
                    stream.codec_context.thread_count = num_threads

        return cls(
            _av_container=container,
            _handler=handler,
            _feature_keys=feature_keys,
            _autoclose=True,
            _logger=_logger,
        )

    def __init__(
        self,
        _av_container: av.container.Container,
        _handler: ProtoHandler = handler,
        _feature_keys: Iterable[MPFeatureKeyT] | None = None,
        _autoclose: bool = False,
        _logger: logging.Logger | None = None,
    ):
        self._av_container = _av_container
        self._handler = _handler
        self._feature_keys = (
            set(_feature_keys) if _feature_keys is not None else None
        )
        # NOTE this option is needed because pyav's container does not close automatically
        self._autoclose = _autoclose
        if _logger is not None:
            self._logger = _logger

    def __del__(self):
        if self._autoclose:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def select(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
    ):
        r"""
        Select a subset of features from this dataset.

        :param feature_keys:
            Keys of the features (:obj:`metadata["features"]`) to select.
            If unspecified, all features are selected.
        :returns:
            A dataset view with the selected features.
        """

        return self.__class__(
            _av_container=self._av_container,
            _handler=self._handler,
            _feature_keys=feature_keys,
        )

    def close(self):
        r"""
        Close the opened/created dataset
        and release any resources associated with it.
        Oftentimes this is necessary to finalize
        the writing of the dataset (and make it available for reading).
        """

        container = self._av_container
        match container:
            case av.container.OutputContainer():
                for stream in container.streams:
                    match stream:
                        case av.VideoStream() | av.AudioStream():
                            container.mux(stream.encode())
                        case av.stream.DataStream():
                            continue
                container.close()
            case av.container.InputContainer():
                container.close()
            case unknown:
                raise ValueError(f"Impossible: {unknown}")

    @functools.cached_property
    def metadata(self) -> MPMetadata:
        r"""
        Read-only metadata of this dataset.
        """

        value = _MPMetadataHandler.load(
            self._av_container.metadata["mpds_metadata"]
        )
        return cast(
            MPMetadata,
            MappingProxyType(
                {
                    **value,
                    "features": {
                        feature_key: feature
                        for feature_key, feature in value["features"].items()
                        if (
                            feature_key in self._feature_keys
                            if self._feature_keys is not None
                            else True
                        )
                    },
                }
            ),
        )

    @functools.cached_property
    def _av_streams(self):
        result = dict[MPFeatureKeyT, av.stream.Stream]()

        for stream in self._av_container.streams:
            feature_index = stream.index if stream.id <= 0 else stream.id - 1
            for feature_key, feature in self.metadata["features"].items():
                assert "index" in feature
                if feature["index"] == feature_index:
                    result[feature_key] = stream

        return bidict.bidict(result)

    @property
    def time_bases(self):
        r"""
        The time base of each feature in this dataset (Unit: seconds).
        Time base refers to the smallest time step
        that can be represented accurately in the dataset.
        """

        metadata = self.metadata

        result = dict[MPFeatureKeyT, fractions.Fraction]()
        for feature_key, feature in metadata["features"].items():
            index = feature["index"]
            stream = self._av_container.streams[index]
            match stream:
                case av.VideoStream() | av.AudioStream():
                    if stream.base_rate is None:
                        raise NotImplementedError(
                            f"Querying time bases on a half-written dataset "
                            f"with video/audio features is not supported, yet: "
                            f"{self._av_container}"
                        )
                    result[feature_key] = (
                        1 / stream.base_rate
                        if stream.base_rate is not None
                        else stream.time_base
                    )
                case av.stream.DataStream():
                    result[feature_key] = stream.time_base

        return result

    @property
    def counts(self):
        r"""
        The number of data points of each feature in this dataset.
        """

        metadata = self.metadata

        result = dict[MPFeatureKeyT, int]()
        for feature_key, feature in metadata["features"].items():
            index = feature["index"]
            stream = self._av_container.streams[index]
            match stream:
                case (
                    av.VideoStream() | av.AudioStream() | av.stream.DataStream()
                ):
                    result[feature_key] = stream.frames

        return result

    @property
    def duration(self):
        r"""
        Duration of this dataset (Unit: seconds).
        """

        container = self._av_container
        match container:
            case av.container.InputContainer():
                if container.duration is None:
                    return None
                # TODO FIXME this is wrong
                return fractions.Fraction(container.duration, av.time_base)
            case av.container.OutputContainer():
                raise NotImplementedError(
                    f"Duration is not available on the created dataset "
                    f"because the underlying container is write-only: {container!r}"
                )
            case unknown:
                raise ValueError(f"Impossible: {unknown}")

    def add(
        self,
        data: dict[MPFeatureKeyT, MPFeatureDataT],
        # TODO
        time: MPTimeLike | None = None,
        # duration: MPTimeLike | dict[MPFeatureKeyT, MPTimeLike] | None = None,        
    ):
        r"""
        Add one frame to this dataset.

        TODO examples

        :param time:
            Time in which the frame appears (Unit: seconds).
            TODO If unspecified, the time of the frame will be determined.
        :param data:
            Data to add, mapping feature keys in
            :obj:`self.metadata["features"]` to their corresponding data.
        :raises ValueError:
            If any feature key in ``data`` is not present in the dataset metadata.
        :raises NotImplementedError:
            If the dataset is opened in read-only mode,
            or if any feature in ``data`` does not have a supported handler.
        """

        def _compute_pts(time, time_base, warn_division: bool = True):
            pts = time / time_base
            if warn_division:
                if not float(pts).is_integer():
                    warnings.warn(
                        f"Time {time} not divisible by time base {time_base}, "
                        f"timing accuracy may suffer: {pts}. "
                        f"Create a new dataset with a compatible time base"
                    )
            return int(round(pts))

        # TODO mv av_write_frames
        container = self._av_container
        assert isinstance(container, av.container.OutputContainer), (
            f"{container}: Writing data mid reading is not supported. "
            f"Create a new dataset using {self.__class__.create} "
            f"and transfer the frames manually"
        )

        if (
            feature_keys_unknown := data.keys()
            - self.metadata["features"].keys()
        ):
            raise ValueError(
                f"""Features {set(feature_keys_unknown)!r} not known in metadata: """
                f"""{set(self.metadata["features"].keys())}"""
            )
        
        todos = list[tuple[av.stream.Stream, av.Packet | av.frame.Frame]]()
        
        for feature_key, feature_value in data.items():
            feature_metadata = self.metadata["features"][feature_key]

            if feature_key not in self._av_streams:
                raise ValueError(f"Impossible: {feature_key}")

            stream = self._av_streams[feature_key]
            if stream.time_base is None:
                # TODO is this a sane default?
                stream.time_base = fractions.Fraction(1, 1_000_000)

            if stream.codec_context is not None:
                # TODO should we do this mid encoding??
                if stream.codec_context.time_base is None:
                    stream.codec_context.time_base = stream.time_base

            feature_value_encoded = self._handler.save(
                feature_value,
                data_type=feature_metadata["type"],
            )
            match feature_value_encoded:
                case av.Packet() as packet:
                    assert isinstance(stream, av.stream.DataStream), stream
                    packet.stream = stream
                    if time is not None:
                        packet.pts = _compute_pts(
                            time, time_base=stream.time_base
                        )
                        # NOTE dts must be specified or else deprecation warnings may result
                        packet.dts = packet.pts
                    # TODO customizable
                    # NOTE duration required for last packet to be included
                    packet.duration = _compute_pts(
                        1, time_base=stream.time_base
                    )
                    if self._logger.isEnabledFor(logging.DEBUG):
                        self._logger.debug(
                            f"{stream}: Adding data frame: {packet}"
                        )                    
                    todos.append((stream, packet))

                case av.VideoFrame() as frame:
                    assert isinstance(stream, av.VideoStream), stream
                    if not av_is_video_format_equal(
                        stream.format, frame.format
                    ):
                        if stream.codec.video_formats is not None:
                            format_best, _ = av.codec.find_best_pix_fmt_of_list(
                                stream.codec.video_formats,
                                src_pix_fmt=frame.format,
                                has_alpha=False,
                            )
                            if format_best is None:
                                raise NotImplementedError("TODO")
                            # NOTE width and height are not filled by find_best_pix_fmt_of_list
                            stream.format = av.VideoFormat(
                                name=format_best.name,
                                width=frame.width,
                                height=frame.height,
                            )
                            if self._logger.isEnabledFor(logging.DEBUG):
                                self._logger.debug(
                                    f"{stream}: Inferred best format for stream from frame {frame}: {stream.format}"
                                )
                    # TODO
                    if time is not None:
                        frame.pts = _compute_pts(
                            time, time_base=stream.codec_context.time_base
                        )
                    # TODO customizable
                    frame.duration = _compute_pts(
                        1, time_base=stream.codec_context.time_base
                    )
                    frame_compat = frame.reformat(format=stream.format)
                    if self._logger.isEnabledFor(logging.DEBUG):
                        self._logger.debug(
                            f"{stream}: Adding video frame: {frame_compat}"
                        )                    
                    todos.append((stream, frame_compat))

                case av.AudioFrame() as frame:
                    assert isinstance(stream, av.AudioStream), stream
                    # TODO
                    if time is not None:
                        frame.pts = _compute_pts(
                            time, time_base=stream.codec_context.time_base
                        )
                    # TODO customizable
                    frame.duration = _compute_pts(
                        1, time_base=stream.codec_context.time_base
                    )
                    if self._logger.isEnabledFor(logging.DEBUG):
                        self._logger.debug(
                            f"{stream}: Adding audio frame: {frame}"
                        )                    
                    todos.append((stream, frame))

                case UnsupportedType() as error:
                    raise NotImplementedError(
                        f"Feature {feature_key!r} does not have a supported handler: {error}"
                    )
                
                case unknown:
                    raise ValueError(
                        f"Invalid encoded data {unknown!r}, "
                        f"must be of type: {av.Packet, av.VideoFrame, av.AudioFrame}"
                    )
                
        # NOTE BUG seealso https://github.com/PyAV-Org/PyAV/issues/2232
        for stream, packet_or_frame in todos:
            match packet_or_frame:
                case av.Packet() as _packet:
                    _packet.stream = stream
                    container.mux(_packet)
                case av.VideoFrame() as _frame:
                    assert isinstance(stream, av.VideoStream), stream
                    container.mux(stream.encode(_frame))                    
                case av.AudioFrame() as _frame:
                    assert isinstance(stream, av.AudioStream), stream
                    container.mux(stream.encode(_frame))

    def _compute_time_range(self):
        return Interval.enclose(*(
            av_get_time_range(stream)
            for stream in self._av_streams.values()
        ))

    def _compute_interval(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        if duration is None:
            duration = float("+inf")
        if time is None:
            time_range = self._compute_time_range()
            time = time_range.begin
        return Interval(time, time + duration, inclusive=inclusive)

    def _iter_frames(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
        # TODO typing
        mode: ... = "continuous",
    ):
        assert isinstance(self._av_container, av.container.InputContainer), (
            f"AV container opened as write-only: {self._av_container!r}"
        )

        interval = self._compute_interval(
            time=time,
            duration=duration,
            inclusive=inclusive,
        )

        for frame_interval, frames_per_stream in av_sample_frames(
            container=self._av_container,
            streams=self._av_streams.values(),
            interval=interval,
            mode=mode,
        ):        
            frame_data = dict[MPFeatureKeyT, Any]()
            for stream, frame in frames_per_stream.items():
                feature_key = self._av_streams.inverse[stream]
                feature = self.metadata["features"][feature_key]
                feature_data = self._handler.load(
                    frame, data_type=feature["type"]
                )
                frame_data[feature_key] = feature_data
            yield frame_interval, frame_data

    def _iter_frames_maybe_cached(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        if self.cache._enabled:
            return self.cache._iter_frames_cached(
                time=time,
                duration=duration,
                inclusive=inclusive,
            )
        return self._iter_frames(
            time=time,
            duration=duration,
            inclusive=inclusive,
        )

    def items(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        r"""
        Iterate over frames from this dataset in time range `[time, time + duration)`.

        :param time:
            Time at which to get the frame(s) (Unit: seconds).
            TODO If unspecified, read from the beginning of the dataset.
        :param duration:
            Duration of the frame(s) to get (Unit: seconds).
            TODO If unspecified, read until the end of the dataset.
        :returns:
            A generator of (time, data) pairs, where time maps feature keys to the corresponding
            times of the returned frames, and data maps feature keys to the corresponding data.
        """

        for frame_interval, frames_per_feature in self._iter_frames_maybe_cached(
            time=time,
            duration=duration,
            inclusive=inclusive,
        ):
            # TODO FIXME what if frame_interval is half open?
            frame_time = frame_interval.begin
            yield frame_time, frames_per_feature

    def get(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        r"""
        Get one or more frames from this dataset in time range `[time, time + duration)`.

        :param time:
            Time at which to get the frame(s) (Unit: seconds).
            TODO If unspecified, read from the beginning of the dataset.
        :param duration:
            Duration of the frame(s) to get (Unit: seconds).
            TODO If unspecified, read until the end of the dataset.
        :returns:
            A tuple of two dicts: (time, data), where data maps feature keys to
            the corresponding data, and time maps feature keys to the corresponding
            times of the returned frames.
        """

        frames_by_feature = collections.defaultdict(dict)
        features = self.metadata["features"]

        for frame_interval, frames_per_feature in self._iter_frames_maybe_cached(
            time=time,
            duration=duration,
            inclusive=inclusive,
        ):
            # TODO FIXME what if frame_interval is half open?
            frame_time = frame_interval.begin

            for feature_key, frame in frames_per_feature.items():
                frames_by_feature[feature_key][frame_time] = frame

        time_result = {
            feature_key: [
                frame_time
                for frame_time in frames_by_feature[feature_key].keys()
            ]
            for feature_key, _ in features.items()
        }

        data_result = {
            # TODO use self._handler.load_many instead
            feature_key: [
                frame for frame in frames_by_feature[feature_key].values()
            ]
            for feature_key, _ in features.items()
        }

        return time_result, data_result

    @functools.cached_property
    def cache(self):
        r"""
        Cache for this dataset.
        """

        return MPDatasetCacheContext(_dataset=self)


class MPDatasetCacheContext(Generic[MPFeatureKeyT, MPFeatureDataT]):
    r"""
    Cache context for :obj:`MPDataset`, which can be used to cache frames in memory
    for faster subsequent access.
    """

    _logger: logging.Logger = logging.getLogger(
        f"{__name__}.MPDatasetCacheContext"
    )

    def __init__(
        self,
        _dataset: MPDataset[MPFeatureKeyT, MPFeatureDataT],
        _logger: logging.Logger | None = None,
    ):
        self._enabled = False
        self._dataset = _dataset
        if _logger is not None:
            self._logger = _logger

    @functools.cached_property
    def _cached_segments(self):
        return SegmentSet[
            tuple[MPTimeLike, dict[MPFeatureKeyT, MPFeatureDataT]]
        ]()

    @property
    def enabled(self):
        r"""
        Whether the cache is enabled.
        If enabled, calling :obj:`fetch` will fetch frames into the cache.
        """

        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        self._enabled = value

    def _iter_frames_cached(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        if not self._enabled:
            return self._dataset._iter_frames(time=time, duration=duration)
        
        def segment_factory(segment_interval: Interval):
            if self._logger.isEnabledFor(logging.INFO):
                self._logger.info(
                    f"{self}: Cache missing for interval {segment_interval}, cached intervals: "
                    f"{[_segment.interval for _segment in self._cached_segments]}"
                )

            def key_func(x):
                frame_interval, _ = x
                return frame_interval

            return Segment(
                frames=[
                    (frame_interval, frame_data)
                    # TODO FIXME do not overproduce frames
                    for frame_interval, frame_data in self._dataset._iter_frames(
                        time=segment_interval.begin,
                        duration=segment_interval.end - segment_interval.begin,
                        inclusive=segment_interval.inclusive,
                        # TODO
                        # mode="discrete",
                    )
                ],
                frames_is_sorted=True,
                key_func=key_func,
                # NOTE last resort when segment has no data
                interval=segment_interval,
            )

        interval = self._dataset._compute_interval(
            time=time,
            duration=duration,
            inclusive=inclusive,
        )
        interval = interval.intersect(
            self._dataset._compute_time_range()
        )

        segments = self._cached_segments.setdefault(
            interval,
            default_factory=segment_factory,
        )

        return (
            (frame_interval, frame_data)
            for segment in segments
            for frame_interval, frame_data in segment
        )

    def fetch(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        r"""
        Fetch frames from this dataset in time range `[time, time + duration)`
        into the cache and return an iterator of data in the time range.
        If the cache is not enabled, this method simply returns the data
        without caching.

        :param time:
            Time at which to fetch the frame(s) (Unit: seconds).
            TODO If unspecified, fetch from the beginning of the dataset.
        :param duration:
            Duration of the frame(s) to fetch (Unit: seconds).
            TODO If unspecified, fetch until the end of the dataset.
        :returns:
            TODO A generator of (time, data) pairs.
        """

        # TODO return (interval, data) directly??
        return (
            (frame_interval.begin, frame_data)
            for frame_interval, frame_data 
            in self._iter_frames_cached(
                time=time,
                duration=duration,
                inclusive=inclusive,
            )
        )

    def evict(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        r"""
        Evict frames from the cache in time range `[time, time + duration)`.

        :param time:
            Time at which to evict the frame(s) (Unit: seconds).
            TODO If unspecified, evict from the beginning of the cache.
        :param duration:
            Duration of the frame(s) to evict (Unit: seconds).
            TODO If unspecified, evict until the end of the cache.
        """

        begin_normalized = time if time is not None else float("-inf")
        end_normalized = (
            time + duration
            if time is not None and duration is not None
            else float("+inf")
        )

        self._cached_segments.delete(
            Interval(
                begin=begin_normalized,
                end=end_normalized,
                inclusive=inclusive,
            )
        )
