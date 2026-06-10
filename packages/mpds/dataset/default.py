# SPDX-License-Identifier: Apache-2.0

import abc
import os
import fractions
import copy
import json
import threading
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
from mpds._utils.cache import cached_property
from mpds._utils.interval import Interval, Segment, SegmentSet
from mpds._utils.queue import CompletionQueue
from mpds._utils.av import (
    av_compute_frame_pts_timestamp,
    av_ensure_codec_log_level,
    AVReader, 
    AVWriter,
)


# TODO
# logger = logging.getLogger(__name__)
# if logger.isEnabledFor(logging.INFO):
#     logger.info("Logging enabled")


mp_std_version = "1.0.0"
r"""
TODO doc
"""


class _MPMetadataHandler:
    @classmethod
    def load(cls, metadata_encoded: str | bytes, validate: bool = True):
        metadata = MPMetadata(json.loads(metadata_encoded))
        if validate:
            cls.validate(metadata=metadata)
        return metadata

    @classmethod
    def save(cls, metadata: MPMetadata[MPFeatureKeyT], validate: bool = True):
        if validate:
            cls.validate(metadata=metadata)
        return json.dumps(metadata)

    @classmethod
    def validate(cls, metadata: MPMetadata[MPFeatureKeyT]):
        version = metadata.get("version", None)
        if version is not None:
            if semver.Version.parse(version).major > semver.Version.parse(
                mp_std_version
            ).major:
                raise RuntimeError(f"Unsupported MPDS version: {version}")
            
    @classmethod
    def select(
        cls, 
        metadata: MPMetadata[MPFeatureKeyT],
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
        metadata: MPMetadata[MPFeatureKeyT],
        handler: ProtoMPHandler = default_handler,
        # TODO deprecate this and use timestep in metadata?
        time_base: MPTimeLike | dict[MPFeatureKeyT, MPTimeLike] | None = None,
        _codec_overrides: Callable[
            [av.container.Container, str, dict], tuple[str, dict]
        ]
        | None = None,
        # TODO
        # _logger: logging.Logger | None = None,
    ):
        # TODO
        _container_ready = threading.Event()

        def _container_init_callback(container: av.container.OutputContainer):
            metadata_normalized = copy.deepcopy(metadata)

            metadata_normalized.setdefault("version", str(mp_std_version))
            for feature_key, feature in metadata_normalized["features"].items():
                stream_time_base = None
                match time_base:
                    case dict():
                        stream_time_base = time_base.get(feature_key, None)
                    case _:
                        stream_time_base = time_base

                if stream_time_base is None:
                    stream_time_base = fractions.Fraction(1, 1_000_000)

                if isinstance(stream_time_base, float):
                    warnings.warn(
                        f"Time base {stream_time_base} for feature {feature_key} is a float. "
                        f"Converting to a fraction for internal use, unintended precision loss may occur."
                    )
                stream_time_base = fractions.Fraction(stream_time_base)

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
                        rate = 1 / stream_time_base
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

                stream.time_base = stream_time_base
                if stream.codec_context is not None:
                    stream.codec_context.time_base = stream_time_base

                # NOTE valid stream.id starts from 1; stream.index is unreliable
                stream.id = stream.index + 1
                feature["index"] = stream.index

            container.metadata["mpds_metadata"] = _MPMetadataHandler.save(metadata_normalized)

            _container_ready.set()

            # TODO mv
            for stream in container.streams:
                av_ensure_codec_log_level(stream)
                if stream.codec_context is not None:
                    # TODO NOTE currently unused
                    stream.codec_context.flags |= av.codec.context.Flags.frame_duration

        def _stream_init_callback(stream: av.stream.Stream, frame: av.frame.Frame | av.Packet):
            match stream:
                case av.VideoStream():
                    assert isinstance(frame, av.VideoFrame)
                    stream.format = av.VideoFormat(
                        name=stream.format.name,
                        width=frame.width,
                        height=frame.height,
                    )

                case av.AudioStream():
                    raise NotImplementedError

        _writer = AVWriter.open(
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
        _writer.container_init_callback = _container_init_callback
        _writer.stream_init_callback = _stream_init_callback

        _writer.start()
        _container_ready.wait()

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

    # TODO doesnt make sense when mutable??
    @cached_property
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

    @cached_property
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
    
    @property
    def _writer(self):
        if not isinstance(self._reader_or_writer, AVWriter):
            # TODO
            raise NotImplementedError

        return self._reader_or_writer

    def add(
        self,
        data: dict[MPFeatureKeyT, MPFeatureDataT],
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
    ):
        # TODO impl
        if duration is not None:
            raise NotImplementedError

        if (
            feature_keys_unknown 
            := data.keys() - self.metadata["features"].keys()
        ):
            raise ValueError(
                f"""Features {set(feature_keys_unknown)!r} not known in metadata: """
                f"""{set(self.metadata["features"].keys())}"""
            )
        
        # TODO ensure increasing timestamp

        for feature_key, feature_value in data.items():
            feature_metadata = self.metadata["features"][feature_key]
            maybe_frame = self._handler.save(
                feature_value,
                data_type=feature_metadata["type"],
            )

            match maybe_frame:
                case UnsupportedType() as error:
                    raise NotImplementedError(
                        f"Feature {feature_key!r} does not have a supported handler: {error}"
                    )
                
                case _ as frame:
                    stream_key = self._stream_keys[feature_key]
                    self._writer.add_frame(
                        stream_key, 
                        frame,
                        time_s=time,
                        # TODO FIXME do not hardcode this!!!!
                        duration_s=1,
                    )

    @property
    def _reader(self):
        if not isinstance(self._reader_or_writer, AVReader):
            # TODO
            raise NotImplementedError
        
        return self._reader_or_writer

    def _compute_interval(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        if time is None:
            time_range = self._reader.get_time_range(
                self._stream_keys.values()
            )
            time = time_range.begin
            # TODO
            assert time is not None        

        if duration is None:
            duration = float("+inf")

        return Interval(time, time + duration, inclusive=inclusive)

    def _iter_data(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        reader = self._reader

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
            feature_time = av_compute_frame_pts_timestamp(frame)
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

    # TODO deprecate?
    @cached_property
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