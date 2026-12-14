# SPDX-License-Identifier: Apache-2.0

import abc
import os
import fractions
import copy
import json
import pathlib
import threading
import warnings
import collections
import concurrent.futures
import functools
import logging
import math
from typing import IO, Any, Iterable, Mapping, TypeVar, Generic, Callable, cast

import av
import av.frame
import av.stream
import av.container
import av.codec
import av.logging
import bidict
import semver
from mpds.errors import MPUnsupportedOperationError, MPInvalidStateError
from mpds.dataset.base import (
    MPTimeLike,
    MPFeatureKeyT,
    MPFeatureDataT,
    MPMetadata,
    MPFeatureMetadata,
    ProtoMPDataset,
    ProtoMPDataTimeline,
)
from mpds.device import mp_use_device
from mpds.handlers.base import ProtoMPHandler
from mpds.handlers.default import mp_create_handler
from mpds.options import mp_set_options
from mpds._utils.cache import cached_property
from mpds._utils.interval import Interval, Segment, SegmentSet
from mpds._utils.queue import CompletionQueue
from mpds._utils.av import (
    av_find_stream_by_key,
    av_compute_frame_pts_begin,
    av_ensure_codec_log_level,
    AVReader, 
    AVWriter,
)


# TODO
# logger = logging.getLogger(__name__)
# if logger.isEnabledFor(logging.INFO):
#     logger.info("Logging enabled")


_MP_STD_VERSION = "1.1.0"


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
                _MP_STD_VERSION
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


def _mp_av_debug_setup():
    _options = mp_set_options._current.get()
    if not _options.get("debug", False):
        # TODO FIXME fix lock contention: https://github.com/PyAV-Org/PyAV/issues/2276
        av.logging.set_level(None)
    else:
        av.logging.set_level(av.logging.DEBUG)


class MPDataset(
    Generic[MPFeatureKeyT, MPFeatureDataT],
    ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT],
):
    # TODO rm?
    # default_handler = handler

    @classmethod
    def create(
        cls,
        resource: str | pathlib.Path | IO,
        metadata: MPMetadata[MPFeatureKeyT],
        # TODO better way to handle this
        # handler: ProtoMPHandler = default_handler,
        # TODO deprecate
        time_base: MPTimeLike | dict[MPFeatureKeyT, MPTimeLike] | None = None,
        # TODO
        # _logger: logging.Logger | None = None,
    ):
        metadata = copy.deepcopy(metadata)
        # TODO BEGIN deprecate
        if time_base is not None:
            warnings.warn(
                FutureWarning(
                    f"{cls}:{resource}: "
                    f"The `time_base` parameter of {MPDataset.create} is deprecated "
                    f"and will be removed in v0.2.0. "
                    f"Please specify time base per feature in the metadata instead: {time_base}"
                )
            )
            for feature_key, feature_metadata in metadata["features"].items():
                match time_base:
                    case dict():
                        if feature_key not in time_base:
                            continue
                        feature_metadata["time_base"] = str(time_base[feature_key])
                    case _:
                        feature_metadata["time_base"] = str(time_base)
        # TODO END deprecate

        _container_ready = concurrent.futures.Future()

        _feature_handlers: dict[MPFeatureKeyT, ProtoMPHandler] = dict()
        _feature_handlers_by_stream: dict[av.stream.Stream, ProtoMPHandler] = dict()

        _mp_av_debug_setup()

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

        def _container_init_callback(container: av.container.OutputContainer):
            metadata.setdefault("version", str(_MP_STD_VERSION))
            for feature_key, feature_metadata in metadata["features"].items():
                feature_time_base = feature_metadata.setdefault("time_base", "1/1000000")
                if isinstance(feature_time_base, float):
                    warnings.warn(
                        f"{cls}:{resource}:{feature_key}: "
                        f"Time base {feature_time_base} is a float. "
                        f"Unintended precision loss may occur"                
                    )

                handler = mp_create_handler(feature_metadata)
                _feature_handlers[feature_key] = handler

                # TODO mv _stream_init_callback!!!!
                stream = handler.create_av_stream(container=container)
                _feature_handlers_by_stream[stream] = handler

                av_ensure_codec_log_level(stream)
                mp_use_device._configure_stream(stream)
                if stream.codec_context is not None:
                    # TODO NOTE currently unused by mp4??
                    stream.codec_context.flags |= av.codec.context.Flags.frame_duration

                # TODO mv logic to avwriter?? avwriter.add_stream() -> <stream_id>
                # NOTE valid stream.id starts from 1; stream.index is unreliable
                stream.id = stream.index + 1
                feature_metadata["index"] = stream.index

            _stream_time_bases = (
                stream.codec_context.time_base 
                if stream.codec_context is not None else 
                stream.time_base 
                for stream in container.streams
            )
            _common_timescale = math.lcm(*(
                time_base.denominator 
                for time_base in _stream_time_bases 
                if time_base is not None
            ))
            container.options["movie_timescale"] = str(_common_timescale)

            # TODO better way to handle this?
            # TODO NOTE defer until all streams are initialized
            container.metadata["mpds_metadata"] = _MPMetadataHandler.save(metadata)
            def _container_start_muxing_callback(container: ...):
                container.metadata["mpds_metadata"] = _MPMetadataHandler.save(metadata)
            _writer.container_start_muxing_callback = _container_start_muxing_callback

            _container_ready.set_result(None)

        _writer.container_init_callback = _container_init_callback

        def _stream_init_callback(stream: av.stream.Stream, frame: av.frame.Frame | av.Packet | None):
            feature_handler = _feature_handlers_by_stream[stream]
            return feature_handler.init_av_stream(stream, frame)

        _writer.stream_init_callback = _stream_init_callback

        # TODO
        # _writer.add_container_callback()

        concurrent.futures.wait(
            [_writer.start(), _container_ready],
            return_when=concurrent.futures.FIRST_COMPLETED,
        )

        def _feature_handler_factory(
            dataset: "MPDataset", 
            feature_key: MPFeatureKeyT,
        ):
            _writer.start()
            # TODO wait for feature_key to be set instead!!!!
            return _feature_handlers[feature_key]

        return cls(
            _reader_or_writer=_writer,
            _reader_or_writer_autoclose=True,
            _feature_handler_factory=_feature_handler_factory,
            # _feature_keys=feature_keys,
            _name=resource,
        )

    @classmethod
    def open(
        cls,
        resource: str | pathlib.Path | IO,
        # TODO better way to handle this
        # handler: ProtoMPHandler = default_handler,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        # _logger: logging.Logger | None = None,
    ):
        _mp_av_debug_setup()

        _reader = AVReader.open(
            resource, 
            format="mp4",
            # TODO
            hwaccel=mp_use_device._hwaccel,
        )

        def _container_callback(container: av.container.InputContainer):
            for stream in container.streams:
                av_ensure_codec_log_level(stream)
                mp_use_device._configure_stream(stream)

        _reader.add_container_callback(_container_callback)

        return cls(
            _reader_or_writer=_reader,
            _reader_or_writer_autoclose=True,
            _feature_keys=feature_keys,
            _name=resource,
        )

    def __init__(
        self,
        _reader_or_writer: AVReader | AVWriter,
        _reader_or_writer_autoclose: bool = False,
        _feature_handler_factory: Callable[["MPDataset", MPFeatureKeyT], ProtoMPHandler] | None = None,
        _feature_keys: Iterable[MPFeatureKeyT] | None = None,
        _time_range: Interval[MPTimeLike] | None = None,
        _name: Any | None = None,
    ):
        self._reader_or_writer = _reader_or_writer
        self._reader_or_writer_autoclose = _reader_or_writer_autoclose

        if _feature_handler_factory is None:
            _feature_handlers: dict[MPFeatureKeyT, ProtoMPHandler] = dict()
            def _default_feature_handler_factory(
                dataset: "MPDataset", 
                feature_key: MPFeatureKeyT,
            ):
                if feature_key in _feature_handlers.keys():
                    return _feature_handlers[feature_key]
                return _feature_handlers.setdefault(
                    feature_key,
                    mp_create_handler(dataset.metadata["features"][feature_key])
                )
            _feature_handler_factory = _default_feature_handler_factory

        self._feature_handler_factory = _feature_handler_factory
        self._feature_keys = _feature_keys
        self._time_range = _time_range
        self._name = _name

    def close(self):
        if not self._reader_or_writer_autoclose:
            return
        self._reader_or_writer.close()

    @property
    def name(self):
        return self._name

    # TODO do not cache until finalized??
    @cached_property
    def metadata(self):
        metadata = _MPMetadataHandler.load(
            self._reader_or_writer.metadata["mpds_metadata"]
        )
        return _MPMetadataHandler.select(
            metadata, 
            feature_keys=self._feature_keys,
        )
    
    @cached_property
    def timeline(self):
        return MPDatasetTimeline(self)
    
    def select(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        time_range: Interval[MPTimeLike] | None = None,
    ):
        return self.__class__(
            _reader_or_writer=self._reader_or_writer,
            _feature_handler_factory=self._feature_handler_factory,
            _feature_keys=feature_keys,
            _time_range=time_range,
            _name=self._name,
        )

    def count(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        time_range: Interval[MPTimeLike] | None = None,
    ):
        if not isinstance(self._reader_or_writer, AVReader):
            # TODO impl!!!!!
            raise NotImplementedError

        reader = self._reader_or_writer

        stream_keys = bidict.bidict({
            feature_key: self._stream_keys[feature_key]
            for feature_key in (
                feature_keys & self._stream_keys.keys()
                if feature_keys is not None else 
                self._stream_keys.keys()
            )
        })
        if self._time_range is not None:
            time_range = (
                Interval.intersect(self._time_range, time_range)
                if time_range is not None else
                self._time_range
            )

        return {
            stream_keys.inverse[stream_key]: frame_count
            for stream_key, frame_count in reader.count_frames(
                stream_keys=stream_keys.values(),
                time_range=time_range,
            ).items()
        }
    
    @cached_property
    def _stream_keys(self):
        result = dict[MPFeatureKeyT, int]()
        for feature_key, feature in self.metadata["features"].items():
            assert "index" in feature
            stream_key = feature["index"]
            result[feature_key] = stream_key
        return bidict.bidict(result)
    
    def append(
        self, 
        data: Mapping[MPFeatureKeyT, MPFeatureDataT], 
        time: Interval[MPTimeLike] | MPTimeLike | None = None,
    ):
        def _compute_pts_safe(
            time: MPTimeLike,
            time_base: MPTimeLike,
        ):
            pts = time / time_base
            # TODO FIXME warn only when user specified
            if True:
                if not float(pts).is_integer():
                    warnings.warn(
                        f"Time {time} not divisible by time base {time_base}, "
                        f"timing accuracy may suffer: {pts}"
                    )
            return int(round(pts))    

        if not isinstance(self._reader_or_writer, AVWriter):
            raise MPUnsupportedOperationError(self)

        writer = self._reader_or_writer

        # TODO better way to impl this?
        # if (
        #     feature_keys_unknown 
        #     := data.keys() - self.metadata["features"].keys()
        # ):
        #     raise ValueError(
        #         f"""Features {set(feature_keys_unknown)!r} not known in metadata: """
        #         f"""{set(self.metadata["features"].keys())}"""
        #     )
        
        # TODO ensure increasing timestamp

        for feature_key, feature_value in data.items():
            stream_key = self._stream_keys[feature_key]

            def frame_factory(
                stream: av.stream.Stream, 
                suggested_pts: int | None,
                feature_key: ... = feature_key,
                feature_value: ... = feature_value,
                time: Interval[MPTimeLike] | MPTimeLike | None = time,
            ):
                feature_handler = self._feature_handler_factory(self, feature_key)
                frame = feature_handler.save(feature_value)

                # TODO refactor: next:
                # feature_handler.configure(self._writer, feature_value, stream_key=stream_key)

                match frame:
                    case av.Packet() as _packet:
                        assert stream.time_base is not None
                        _packet.time_base = stream.time_base                
                    case av.frame.Frame() as _frame:
                        _frame.time_base = stream.codec_context.time_base
                    
                match time:
                    case None:
                        # TODO default to 0 when pts is None??
                        frame.pts = suggested_pts if suggested_pts is not None else 0
                        frame.duration = 1                                    

                    case Interval() as _time_interval:
                        if _time_interval.inclusive != (True, False):
                            raise MPUnsupportedOperationError(_time_interval)
                        assert frame.time_base is not None
                        frame.pts = _compute_pts_safe(_time_interval.begin, frame.time_base)
                        frame.duration = _compute_pts_safe(
                            _time_interval.end - _time_interval.begin, frame.time_base
                        )
                    
                    case _ as _timestamp:
                        assert frame.time_base is not None
                        frame.pts = _compute_pts_safe(_timestamp, frame.time_base)
                        frame.duration = 1

                return frame

            writer.add_frame(
                stream_key, 
                frame_factory=frame_factory,
            )

    def traverse(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        time_range: Interval | None = None,
        include_time: bool = True,
    ):
        if not isinstance(self._reader_or_writer, AVReader):
            raise MPUnsupportedOperationError(self)
        
        reader = self._reader_or_writer

        if self._time_range is not None:
            time_range = (
                Interval.intersect(self._time_range, time_range)
                if time_range is not None else
                self._time_range
            )

        def transform(frame: AVReader.Frame):
            timestamp = None

            if include_time:
                assert frame.av_frame.pts is not None
                assert frame.av_frame.time_base is not None
                timestamp = frame.av_frame.pts * frame.av_frame.time_base

            stream_key = frame.stream_key

            feature_key = self._stream_keys.inverse[stream_key]
            feature_handler = self._feature_handler_factory(self, feature_key)
            feature_data = feature_handler.load(frame.av_frame)

            return timestamp, feature_key, feature_data

        yield from reader.iter_frames(
            stream_keys=(
                [self._stream_keys[key] for key in feature_keys] 
                if feature_keys is not None else 
                self._stream_keys.values()
            ),
            time_range=time_range,
            # TODO FIXME do not incl as its inaccurate
            # include_time=include_time,
            include_time=False,
            transform=transform,
        )
    
    # TODO DEPRECATE BEGIN everything below ###################################

    @property
    def _writer(self):
        if not isinstance(self._reader_or_writer, AVWriter):
            raise MPUnsupportedOperationError(self)

        return self._reader_or_writer

    # TODO DEPRECATE
    @property
    def time_bases(self):
        warnings.warn(
            FutureWarning(
                f"{self}: "
                f"The `time_bases` property of {self} is deprecated "
                f"and will be removed in v0.2.0. "
                f"Replace with `.metadata['features'][<feature_key>]['time_base']` instead"
            )
        )

        if not isinstance(self._reader_or_writer, AVReader):
            # TODO
            raise NotImplementedError

        reader = self._reader_or_writer
        with reader._container_pool.open_shared() as av_container:
            metadata = self.metadata

            result = dict[MPFeatureKeyT, fractions.Fraction]()
            for default_index, (feature_key, feature_metadata) in enumerate(metadata["features"].items()):
                time_base = feature_metadata.get("time_base", None)
                if time_base is not None:
                    result[feature_key] = fractions.Fraction(time_base)
                    continue
                index = feature_metadata.get("index", default_index)
                stream = av_find_stream_by_key(av_container, stream_key=index)
                match stream:
                    case av.VideoStream() | av.AudioStream():
                        if stream.base_rate is None:
                            # TODO implement
                            raise NotImplementedError(
                                f"Querying time bases on a half-written dataset "
                                f"with video/audio features is not supported, yet"
                            )
                        assert stream.time_base is not None
                        result[feature_key] = (
                            1 / stream.base_rate
                            if stream.base_rate is not None
                            else stream.time_base
                        )
                    case av.stream.DataStream():
                        assert stream.time_base is not None
                        result[feature_key] = stream.time_base

        return result

    # TODO DEPRECATE
    @property
    def counts(self):
        warnings.warn(
            FutureWarning(
                f"{self}: "
                f"The `counts` property of {self} is deprecated "
                f"and will be removed in v0.2.0. "
                f"Replace with `.count()` instead"
            )
        )

        return self.count()

    @property
    def duration(self):
        warnings.warn(
            FutureWarning(
                f"{self}: "
                f"The `duration` property of {self} is deprecated "
                f"and will be removed in v0.2.0. "
                f"Replace with `.timeline.range` instead"
            )
        )

        if not isinstance(self._reader_or_writer, AVReader):
            # TODO
            raise NotImplementedError

        reader = self._reader_or_writer
        with reader._container_pool.open_shared() as av_container:
            if av_container.duration is None:
                return None
            # TODO FIXME this is inaccurate??
            return fractions.Fraction(av_container.duration, av.time_base)

    def add(
        self,
        data: dict[MPFeatureKeyT, MPFeatureDataT],
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
    ):
        warnings.warn(
            FutureWarning(
                f"{self}: "
                f"The `add` method of {self} is deprecated "
                f"and will be removed in v0.2.0. "
                f"Replace with `.append()` instead"
            )
        )        

        # TODO impl
        if duration is not None:
            raise NotImplementedError

        self.append(data=data, time=time)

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

        interval = Interval(time, time + duration, inclusive=inclusive)
        if self._time_range is not None:
            interval = Interval.intersect(interval, self._time_range)
        return interval

    def _iter_data(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        reader = self._reader
        
        time_range = self._compute_interval(
            time=time,
            duration=duration,
            inclusive=inclusive,
        )        
        for frame in reader.iter_frames(
            stream_keys=self._stream_keys.values(),
            time_range=time_range,
        ):
            stream_key = frame.stream_key
            data = frame.av_frame
            
            feature_key = self._stream_keys.inverse[stream_key]
            feature_handler = self._feature_handler_factory(self, feature_key)
            feature_data = feature_handler.load(data)

            feature_time = av_compute_frame_pts_begin(data)
            yield feature_key, (feature_time, feature_data)

    def get(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ):
        warnings.warn(
            FutureWarning(
                f"{self}: "
                f"The `get` method of {self} is deprecated "
                f"and will be removed in v0.2.0. "
                f"Replace with `.to_dict()` instead"
            )
        )        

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
        warnings.warn(
            FutureWarning(
                f"{self}: "
                f"The `items` method of {self} is deprecated "
                f"and will be removed in v0.2.0. "
                f"Replace with `.enumerate()` instead"
            )
        )        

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
        warnings.warn(
            FutureWarning(
                f"{self}: "
                f"The `cache` property of {self} is deprecated "
                f"and will be removed in v0.2.0. "
                f"No replacement is currently available"
            )
        )        

        return MPDatasetCacheContext(_dataset=self)
    # TODO DEPRECATE END everything above ###################################
    

class MPDatasetTimeline(ProtoMPDataTimeline):
    def __init__(self, dataset: MPDataset):
        self._dataset = dataset

    @property
    def name(self):
        return self._dataset.name

    @property
    def range(self):
        if not isinstance(self._dataset._reader_or_writer, AVReader):
            # TODO implement
            raise NotImplementedError

        reader = self._dataset._reader_or_writer
        
        time_range = reader.get_time_range(self._dataset._stream_keys.values())
        if time_range is None:
            return Interval(float("nan"), float("nan"), inclusive=(True, False))
        if self._dataset._time_range is not None:
            time_range = Interval.intersect(time_range, self._dataset._time_range)
        return time_range
    
    @property
    def _timestamps(self):
        if not isinstance(self._dataset._reader_or_writer, AVReader):
            # TODO implement
            raise NotImplementedError

        reader = self._dataset._reader_or_writer

        return sorted(set(
            timestamp
            for _, timestamp in reader.iter_timestamps(
                stream_keys=self._dataset._stream_keys.values(),
                time_range=self._dataset._time_range,
            )
        ))

    def __iter__(self):
        yield from self._timestamps

    def count(self):
        return len(self._timestamps)


# TODO DEPRECATE begin
class MPDatasetCacheContext(Generic[MPFeatureKeyT, MPFeatureDataT]):
    _logger: logging.Logger = logging.getLogger(
        f"{__name__}.MPDatasetCacheContext"
    )

    def __init__(
        self,
        _dataset: MPDataset[MPFeatureKeyT, MPFeatureDataT],
        _logger: logging.Logger | None = None,
    ):
        warnings.warn(
            FutureWarning(
                f"{self}: "
                f"Caching is deprecated "
                f"and will be removed in v0.2.0. "
                f"No replacement is currently available"
            )
        )        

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
        return
# TODO DEPRECATE end
