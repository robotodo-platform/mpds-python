# SPDX-License-Identifier: Apache-2.0

import abc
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

import av
import av.frame
import av.stream
import av.container
import av.codec
# TODO
# import av.codec.context
import bidict
import semver
from mpds.dataset.base import (
    mp_std_version,
    MPTimeLike,
    MPFeatureKeyT,
    MPFeatureDataT,
    MPMetadata,
    MPFeatureMetadata,
    ProtoMPDataset,
)
from mpds.device import mp_use_device
from mpds.handlers.base import ProtoMPHandler, UnsupportedType
from mpds.handlers.default import handler
from mpds._utils.interval import Interval, Segment, SegmentSet
from mpds._utils.queue import CompletionQueue
from mpds._utils.av import (
    av_get_stream_mappings,
    av_compute_frame_time,
    av_get_stream_time_range,
    av_ensure_codec_log_level,
    AVReader, 
    AVWriter,
)


# TODO
# logger = logging.getLogger(__name__)
# if logger.isEnabledFor(logging.INFO):
#     logger.info("Logging enabled")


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
            
    @classmethod
    def select(
        cls, 
        metadata: MPMetadata,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
    ):
        if feature_keys is None:
            return metadata

        return MPMetadata({       
            **metadata,
            "features": {
                feature_key: feature
                for feature_key, feature in metadata["features"].items()
                if feature_key in feature_keys
            },
        })


class MPDataset(
    Generic[MPFeatureKeyT, MPFeatureDataT],
    ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT],
):
    default_handler = handler

    @classmethod
    def create(
        cls,
        resource: str | IO,
        metadata: MPMetadata,
        handler: ProtoMPHandler = default_handler,
        # TODO deprecate this and rename to timestep instead? or use timestep in metadata?
        time_base: MPTimeLike | dict[MPFeatureKeyT, MPTimeLike] | None = None,
        _codec_overrides: Callable[
            [av.container.Container, str, dict], tuple[str, dict]
        ]
        | None = None,
        # TODO
        # _logger: logging.Logger | None = None,
    ):
        _writer = AVWriter.create(
            resource, 
            format="mp4", 
            options={
                "movflags": (
                    "+use_metadata_tags"
                ),
            },
            # TODO
            hwaccel=mp_use_device._hwaccel,
            # TODO intercept+allow customization
            # io_open=...,
        )

        # TODO use _writer.container?
        container = _writer._container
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
                        # NOTE this only serves as a hint to the player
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

        # TODO mv
        for stream in container.streams:
            av_ensure_codec_log_level(stream)
        #     # TODO necesito? frame duration seems already incld
        #     if stream.codec_context is not None:
        #         # stream.codec_context.flags |= av.codec.context.Flags.frame_duration
        #         pass

        return cls(
            _reader_or_writer=_writer,
            _handler=handler,
            # _feature_keys=feature_keys,
            # TODO
            _autoclose=True,
        )

    @classmethod
    def open(
        cls,
        resource: str | IO,
        handler: ProtoMPHandler = default_handler,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        # _logger: logging.Logger | None = None,
    ):
        _reader = AVReader.open(
            resource, 
            format="mp4",
            # TODO
            hwaccel=mp_use_device._hwaccel,
        )

        return cls(
            _reader_or_writer=_reader,
            _handler=handler,
            _feature_keys=feature_keys,
            # TODO
            _autoclose=True,
        )

    def __init__(
        self,
        _reader_or_writer: AVReader | AVWriter,
        _handler: ProtoMPHandler = default_handler,
        _feature_keys: Iterable[MPFeatureKeyT] | None = None,
        # TODO no longer necessary with AVReader/AVWriter gc??
        _autoclose: bool = False,
    ):
        self._reader_or_writer = _reader_or_writer
        self._handler = _handler
        self._feature_keys = _feature_keys
        self._autoclose = _autoclose

    # TODO FIXME cache
    @property
    def metadata(self):
        metadata = _MPMetadataHandler.load(
            self._reader_or_writer.metadata["mpds_metadata"]
        )
        return _MPMetadataHandler.select(
            metadata, 
            feature_keys=self._feature_keys,
        )
    
    # TODO deprecate: use metadata["features"]["some_feature"]["time_base"]
    @property
    def time_bases(self):
        if not isinstance(self._reader_or_writer, AVReader):
            # TODO
            raise NotImplementedError

        reader = self._reader_or_writer
        with reader._container_pool.open_shared() as av_container:
            metadata = self.metadata

            result = dict[MPFeatureKeyT, fractions.Fraction]()
            for feature_key, feature in metadata["features"].items():
                index = feature["index"]
                # TODO FIXME find by id!!!
                stream = av_container.streams[index]
                match stream:
                    case av.VideoStream() | av.AudioStream():
                        if stream.base_rate is None:
                            raise NotImplementedError(
                                f"Querying time bases on a half-written dataset "
                                f"with video/audio features is not supported, yet"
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
        if not isinstance(self._reader_or_writer, AVReader):
            # TODO
            raise NotImplementedError

        reader = self._reader_or_writer
        with reader._container_pool.open_shared() as av_container:

            metadata = self.metadata

            result = dict[MPFeatureKeyT, int]()
            for feature_key, feature in metadata["features"].items():
                index = feature["index"]
                # TODO FIXME find by id!!!!
                stream = av_container.streams[index]
                match stream:
                    case (
                        av.VideoStream() | av.AudioStream() | av.stream.DataStream()
                    ):
                        result[feature_key] = stream.frames

        return result

    # TODO deprecate: mv to time_range: Interval
    @property
    def duration(self):
        if not isinstance(self._reader_or_writer, AVReader):
            # TODO
            raise NotImplementedError

        reader = self._reader_or_writer
        with reader._container_pool.open_shared() as av_container:
            if av_container.duration is None:
                return None
            # TODO FIXME this is inaccurate??
            return fractions.Fraction(av_container.duration, av.time_base)

    # TODO FIXME locking in py311
    @functools.cached_property
    def _stream_keys(self):
        result = dict[MPFeatureKeyT, int]()
        for feature_key, feature in self.metadata["features"].items():
            assert "index" in feature
            stream_key = feature["index"]
            result[feature_key] = stream_key
        return bidict.bidict(result)

    def select(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
    ):
        return self.__class__(
            _reader_or_writer=self._reader_or_writer,
            _handler=self._handler,
            _feature_keys=feature_keys,
        )

    # TODO refactor: move business logic to AVWriter!!!!!
    def add(
        self,
        data: dict[MPFeatureKeyT, MPFeatureDataT],
        # TODO
        time: MPTimeLike | None = None,
        # duration: MPTimeLike | dict[MPFeatureKeyT, MPTimeLike] | None = None,        
    ):
        if not isinstance(self._reader_or_writer, AVWriter):
            # TODO
            raise NotImplementedError

        writer = self._reader_or_writer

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

        if (
            feature_keys_unknown 
            := data.keys() - self.metadata["features"].keys()
        ):
            raise ValueError(
                f"""Features {set(feature_keys_unknown)!r} not known in metadata: """
                f"""{set(self.metadata["features"].keys())}"""
            )
        
        # TODO mv logic to AVWriter!!!!
        av_streams = av_get_stream_mappings(writer._container)
                
        for feature_key, feature_value in data.items():
            feature_metadata = self.metadata["features"][feature_key]

            # TODO AVWriter should use stream id
            stream = av_streams[self._stream_keys[feature_key]]

            # TODO mv AVWriter!!!!!
            if stream.time_base is None:
                # TODO is this a sane default?
                stream.time_base = fractions.Fraction(1, 1_000_000)

            # TODO mv AVWriter!!!!!
            if stream.codec_context is not None:
                # TODO FIXME DO NOT DO THIS mid encoding!!!!!
                if stream.codec_context.time_base is None:
                    stream.codec_context.time_base = stream.time_base

            feature_value_encoded = self._handler.save(
                feature_value,
                data_type=feature_metadata["type"],
            )
            match feature_value_encoded:
                case av.Packet() as packet:
                    assert isinstance(stream, av.stream.DataStream), stream
                    packet.time_base = stream.time_base
                    if time is not None:
                        packet.pts = _compute_pts(
                            time, time_base=packet.time_base
                        )
                        # NOTE dts must be specified or else deprecation warnings may result
                        packet.dts = packet.pts
                    # TODO customizable
                    # NOTE duration required for last packet to be included
                    packet.duration = _compute_pts(
                        1, time_base=packet.time_base
                    )
                    # if self._logger.isEnabledFor(logging.DEBUG):
                    #     self._logger.debug(
                    #         f"{stream}: Adding data frame: {packet}"
                    #     )                    
                    writer.push(stream, packet)

                case av.VideoFrame() as frame:
                    assert isinstance(stream, av.VideoStream), stream
                    frame.time_base = stream.codec_context.time_base
                    # TODO
                    if time is not None:
                        frame.pts = _compute_pts(
                            time, time_base=frame.time_base
                        )
                    # TODO customizable
                    frame.duration = _compute_pts(
                        1, time_base=frame.time_base
                    )
                    # if self._logger.isEnabledFor(logging.DEBUG):
                    #     self._logger.debug(
                    #         f"{stream}: Adding video frame: {frame}"
                    #     )                    
                    writer.push(stream, frame)

                case av.AudioFrame() as frame:
                    assert isinstance(stream, av.AudioStream), stream
                    frame.time_base = stream.codec_context.time_base
                    # TODO
                    if time is not None:
                        frame.pts = _compute_pts(
                            time, time_base=frame.time_base
                        )
                    # TODO customizable
                    frame.duration = _compute_pts(
                        1, time_base=frame.time_base
                    )
                    # if self._logger.isEnabledFor(logging.DEBUG):
                    #     self._logger.debug(
                    #         f"{stream}: Adding audio frame: {frame}"
                    #     )                    
                    writer.push(stream, frame)

                case UnsupportedType() as error:
                    raise NotImplementedError(
                        f"Feature {feature_key!r} does not have a supported handler: {error}"
                    )
                
                case unknown:
                    raise ValueError(
                        f"Invalid encoded data {unknown!r}, "
                        f"must be of type: {av.Packet, av.VideoFrame, av.AudioFrame}"
                    )

    # TODO FIXME perf
    def _compute_time_range(self):
        if not isinstance(self._reader_or_writer, AVReader):
            # TODO
            raise NotImplementedError

        reader = self._reader_or_writer

        # TODO make readable
        # TODO use public method of reader!!!!!
        with reader._container_pool.open_shared() as container:
            return Interval.enclose(*(
                av_get_stream_time_range(
                    reader._container_pool.streams[stream_key](container)
                )
                for stream_key in self._stream_keys.values()
            ))

    def _compute_interval(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        # TODO
        if duration is None:
            duration = float("+inf")
        if time is None:
            # TODO 
            time_range = self._compute_time_range()
            time = time_range.begin
            # TODO
            assert time is not None
        return Interval(time, time + duration, inclusive=inclusive)

    def _iter_data(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        if not isinstance(self._reader_or_writer, AVReader):
            # TODO
            raise NotImplementedError

        reader = self._reader_or_writer

        # TODO perf
        metadata = self.metadata
        
        time_range = self._compute_interval(
            time=time,
            duration=duration,
            inclusive=inclusive,
        )        
        for stream_key, frame in reader.iter_frames(
            stream_keys=self._stream_keys.values(),
            time_range=time_range,
        ):
            feature_key = self._stream_keys.inverse[stream_key]
            feature = metadata["features"][feature_key]
            feature_data = self._handler.load(
                frame, data_type=feature["type"]
            )
            assert not isinstance(feature_data, UnsupportedType)
            feature_time = av_compute_frame_time(frame)
            yield feature_key, (feature_time, feature_data)

    def get(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        feature_times = dict[MPFeatureKeyT, list[MPTimeLike]]({
            feature_key: list()
            for feature_key in self._stream_keys.keys()
        })
        feature_datas = dict[MPFeatureKeyT, list[MPFeatureDataT]]({
            feature_key: list()
            for feature_key in self._stream_keys.keys()
        })

        for feature_key, (feature_time, feature_data) in self._iter_data(
            time=time,
            duration=duration,
            inclusive=inclusive,
        ):
            feature_times[feature_key].append(feature_time)
            feature_datas[feature_key].append(feature_data)

        return feature_times, feature_datas
    
    def items(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        results_pending = CompletionQueue[
            MPTimeLike, 
            dict[MPFeatureKeyT, MPFeatureDataT],
        ](
            default_factory=dict,
        )

        for feature_key, (feature_time, feature_data) in self._iter_data(
            time=time,
            duration=duration,
            inclusive=inclusive,
        ):
            results_pending[feature_time][feature_key] = feature_data
            while len(results_pending) > 0:
                # TODO FIXME queue may grow indefinitely!!!!! release frames early
                _result = results_pending.pop(
                    done_func=lambda _, pending_data, self=self: (
                        pending_data.keys() == self.metadata["features"].keys()
                    ),
                )
                if _result is None:
                    break
                yield _result

        # NOTE drain pending frames
        while len(results_pending) > 0:
            _result = results_pending.pop()
            assert _result is not None, "Impossible"
            yield _result

    # TODO deprecate
    @functools.cached_property
    def cache(self):
        return MPDatasetCacheContext(_dataset=self)
    
    def close(self):
        if not self._autoclose:
            return
        self._reader_or_writer.close()


# TODO deprecate
class MPDatasetCacheContext(Generic[MPFeatureKeyT, MPFeatureDataT]):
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

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        self._enabled = value

    def fetch(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        return ()

    def evict(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        # TODO FIXME
        return