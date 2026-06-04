# SPDX-License-Identifier: Apache-2.0

import os
import fractions
import warnings
import logging
import time
import functools
import io
import itertools
import contextlib
import collections
import functools
import threading
import concurrent.futures
from typing import Callable, Collection, TypeVar, Generic, Iterable

import av
import av.codec
import av.container
import av.error
import av.stream
import av.frame
import av.logging
import more_itertools
from mpds._utils.interval import Interval
from mpds._utils.queue import CompletionQueue
from mpds._utils.concurrency import concurrent_iter
from mpds.device import mp_use_device


AVTimeLike = int | float | fractions.Fraction


_AVContainerT = TypeVar(
    "_AVContainerT", 
    av.container.InputContainer, 
    av.container.OutputContainer,
)


def av_ensure_codec_log_level(
    stream: av.stream.Stream,
    log_level: int | None = None,
):
    if log_level is None:
        log_level = av.logging.get_level()
    
    if log_level is None:
        log_level = av.logging.PANIC

    match stream:
        case av.VideoStream():
            match stream.codec.name:
                case "libsvtav1":
                    svt_log_level: int = -2
                    if log_level >= av.logging.PANIC:
                        svt_log_level = -2
                    if log_level >= av.logging.FATAL:
                        svt_log_level = 0
                    if log_level >= av.logging.ERROR:
                        svt_log_level = 1
                    if log_level >= av.logging.WARNING:
                        svt_log_level = 2
                    if log_level >= av.logging.INFO:
                        svt_log_level = 3
                    if log_level >= av.logging.DEBUG:
                        svt_log_level = 4                       
                    os.environ.setdefault("SVT_LOG", str(svt_log_level))

                case "libx264" | "libx265" as codec_name:
                    x26x_log_level: str = "none"
                    if log_level >= av.logging.PANIC:
                        x26x_log_level = "none"
                    if log_level >= av.logging.ERROR:
                        x26x_log_level = "error"
                    if log_level >= av.logging.WARNING:
                        x26x_log_level = "warning"
                    if log_level >= av.logging.INFO:
                        x26x_log_level = "info"
                    if log_level >= av.logging.DEBUG:
                        x26x_log_level = "debug"
                    match codec_name:
                        # NOTE libx264 linked with av doesn't seem to take log-level
                        # case "libx264":
                        #     x264_params_l = [f"log-level={x26x_log_level}"]
                        #     if stream.options.get("x264-params"):
                        #         x264_params_l.append(stream.options.get("x264-params"))
                        #     stream.options["x264-params"] = str.join(":", x264_params_l)
                        case "libx265":
                            x265_params_l = [f"log-level={x26x_log_level}"]
                            if stream.options.get("x265-params"):
                                x265_params_l.append(
                                    stream.options.get("x265-params")
                                )
                            stream.options["x265-params"] = str.join(
                                ":", x265_params_l
                            )


def av_is_frame_timed(frame: av.Packet | av.frame.Frame):
    return (
        frame.pts is not None
    )


def av_compute_frame_time(frame: av.Packet | av.frame.Frame):
    assert frame.pts is not None, frame
    assert frame.time_base is not None, frame
    return frame.pts * frame.time_base


# TODO NOTE inaccurate
def av_compute_frame_duration(frame: av.Packet | av.frame.Frame):
    assert frame.duration is not None, frame
    assert frame.time_base is not None, frame
    return frame.duration * frame.time_base


def av_compute_stream_start_time(stream: av.stream.Stream):
    assert stream.start_time is not None
    assert stream.time_base is not None
    return stream.start_time * stream.time_base


def av_compute_stream_end_time(stream: av.stream.Stream):
    assert stream.start_time is not None
    assert stream.duration is not None
    assert stream.time_base is not None
    return (stream.start_time + stream.duration) * stream.time_base


def av_get_stream_mappings(
    container: av.container.Container,
):
    _result = dict[int, av.stream.Stream]()
    _av_container = container
    for _av_stream in _av_container.streams:
        # NOTE stream id if present or else stream index
        _stream_id = (
            _av_stream.index 
            if _av_stream.id <= 0 else 
            _av_stream.id - 1
        )
        _result[_stream_id] = _av_stream
    return _result


def av_find_stream_by_key(
    container: av.container.Container,
    stream_key: int,
):
    return av_get_stream_mappings(container).get(stream_key, None)


# TODO autoclose when __del__
class AVContainerPool(Generic[_AVContainerT]):
    # TODO typing
    def __init__(
        self, 
        # TODO allow factory
        resource: ..., 
        max_containers: int | None = None, 
        **options,
    ):
        match resource:
            case str():
                pass

            case io.BytesIO() as _bytes_io:
                resource = lambda _bytes_io=_bytes_io: io.BytesIO(_bytes_io.getbuffer())

            case _:
                # NOTE restrict to one container if resource is file like
                if max_containers is None:
                    max_containers = 1
                if max_containers > 1:
                    raise ValueError(
                        "File-like resource does not support concurrent access. "
                        "max_containers must be 1 or None."
                    )        

        def _container_factory(resource=resource, options=options):
            match resource:
                case _resource_factory if callable(resource):
                    resource = _resource_factory()
            # TODO FIXME fix lock contention: https://github.com/PyAV-Org/PyAV/issues/2276
            av.logging.set_level(None)
            container = av.open(resource, **options)
            for stream in container.streams:
                # av_ensure_codec_log_level(stream)
                # TODO rm !!!!!!!!!!!!!
                if stream.codec_context is not None:
                    stream.codec_context.thread_type = "AUTO"
                    stream.codec_context.thread_count = 1                    
                    # stream.codec_context.thread_type = "SLICE"
                    # stream.codec_context.thread_count = os.cpu_count() or 1                    
                    # stream.codec_context.thread_type = "FRAME"
                    pass
            return container
        
        self._container_factory = _container_factory

        self._semaphore = (
            threading.BoundedSemaphore(max_containers) 
            if max_containers is not None else 
            contextlib.nullcontext()
        )
        self._containers_unused = list[_AVContainerT]()
        self._containers_in_use = set[_AVContainerT]()

    # TODO deprecate
    # TODO FIXME investigate lock contention of cached_property
    # @functools.cached_property
    @property
    # TODO FIXME functools.cache prevents gc
    # @functools.cache
    def streams(self):
        result = dict[int, Callable[[_AVContainerT], av.stream.Stream]]()

        with self.open_shared() as av_container:
            stream_keys = av_get_stream_mappings(av_container).keys()
        for stream_key in stream_keys:
            def _stream_getter(
                container: _AVContainerT,
                stream_key: int = stream_key,
            ):
                stream_mappings = av_get_stream_mappings(container)
                return stream_mappings[stream_key]
            result[stream_key] = _stream_getter

        return result

    @contextlib.contextmanager
    def open(self):
        with self._semaphore:
            # TODO auto cleanup
            # TODO FIXME prevent oom unbounded growth!!!!
            # TODO wait if no free slots
            if len(self._containers_unused) == 0:
                self._containers_unused.append(
                    self._container_factory()
                )
            container = self._containers_unused.pop()
            self._containers_in_use.add(container)
            # print("TODO rm a", self._semaphore)
            try:
                yield container
            finally:
                # print("TODO rm", self._semaphore)
                self._containers_in_use.discard(container)
                self._containers_unused.append(container)

    @contextlib.contextmanager
    def open_shared(self):
        containers_available = itertools.chain(
            self._containers_unused,
            self._containers_in_use,
        )

        container = next(containers_available, None)
        if container is None:
            container = self._container_factory()
            self._containers_unused.append(container)

        yield container
    
    def close(self):
        # TODO FIXME containers do not autoclose so do it here
        # raise NotImplementedError
        ...


def av_is_video_format_equal(format0: av.VideoFormat, format1: av.VideoFormat):
    return all(
        (
            format0.name == format1.name,
            format0.width == format1.width,
            format0.height == format1.height,
        )
    )


# TODO context mgmt
class AVWriter:
    @classmethod
    def create(
        cls,
        resource: ..., 
        **options,
    ):
        container = av.open(
            resource,
            mode="w",
            **options,
        )
        return cls(container, container_is_configurable=True, autoclose=True)

    def __init__(
        self, 
        container: av.container.OutputContainer,
        container_is_configurable: bool | None = None,
        autoclose: bool = False,
    ):
        self._container = container
        self.__container_is_configurable = container_is_configurable
        self._autoclose = autoclose

    @property
    def _container_is_configurable(self):
        # TODO read from container
        # TODO seealso: https://github.com/PyAV-Org/PyAV/issues/2254
        if self.__container_is_configurable is None:
            return True
        return self.__container_is_configurable
    
    def _mux_frame_group(
        self,
        frame_group: dict[av.stream.Stream, av.Packet | av.frame.Frame],
    ):
        container = self._container
        for stream, packet_or_frame in frame_group.items():
            # TODO read from container instead
            self.__container_is_configurable = False
            match packet_or_frame:
                case av.Packet() as _packet:
                    _packet.stream = stream
                    container.mux(_packet)
                case av.VideoFrame() as _frame:
                    assert isinstance(stream, av.VideoStream), stream
                    _frame_compat = _frame.reformat(format=stream.format)
                    container.mux(stream.encode(_frame_compat))                    
                case av.AudioFrame() as _frame:
                    assert isinstance(stream, av.AudioStream), stream
                    container.mux(stream.encode(_frame))

    # TODO FIXME delegate to external callback - e.g. VideoHandler .init_stream .configure_stream
    def _configure_stream_from_template(
        self,
        stream: av.stream.Stream,
        sample_frame: av.Packet | av.frame.Frame,
    ):
        match stream:
            case av.VideoStream():
                assert isinstance(sample_frame, av.VideoFrame)
                if av_is_video_format_equal(
                    stream.format, sample_frame.format
                ):
                    return
                stream.format = av.VideoFormat(
                    name=stream.format.name,
                    width=sample_frame.width,
                    height=sample_frame.height,
                )
                if stream.codec.video_formats is None:
                    return
                # TODO FIXME make optional
                if False:
                    format_best, _ = av.codec.find_best_pix_fmt_of_list(
                        stream.codec.video_formats,
                        # TODO FIXME make overridable via config
                        src_pix_fmt=sample_frame.format,
                        # TODO FIXME check this
                        has_alpha=False,
                    )
                    if format_best is None:
                        raise NotImplementedError("TODO")
                    # NOTE width and height are not filled by find_best_pix_fmt_of_list
                    stream.format = av.VideoFormat(
                        # TODO FIXME make optional
                        name=format_best.name,
                        width=sample_frame.width,
                        height=sample_frame.height,
                    )
                    # TODO logging

            case av.AudioStream():
                # TODO
                pass
    
    @functools.cached_property
    def _pending_frame_groups(self):
        return CompletionQueue[
            AVTimeLike, 
            dict[av.stream.Stream, av.Packet | av.frame.Frame]
        ](default_factory=dict)
    
    @property
    def metadata(self):
        return self._container.metadata

    def push(
        self,
        stream: av.stream.Stream,
        packet_or_frame: av.Packet | av.frame.Frame,
        autocommit: bool = True,
    ):
        assert packet_or_frame.pts is not None, packet_or_frame
        assert packet_or_frame.time_base is not None, packet_or_frame
        self._pending_frame_groups[
            packet_or_frame.pts
            * packet_or_frame.time_base        
        ][stream] = packet_or_frame
        if autocommit:
            self.commit()

    def commit(self):
        def _done_func(
            _frame_time: AVTimeLike, 
            _frame_group: dict[av.stream.Stream, av.Packet | av.frame.Frame],
        ):
            return _frame_group.keys() == set(self._container.streams)
        
        while len(self._pending_frame_groups) > 0:
            _result = self._pending_frame_groups.pop(done_func=_done_func)
            if _result is None:
                break
            _, _frame_group = _result
            if self._container_is_configurable:
                for _stream, _packet_or_frame in _frame_group.items():
                    self._configure_stream_from_template(
                        stream=_stream,
                        sample_frame=_packet_or_frame,
                    )
            self._mux_frame_group(_frame_group)

    def close(self):
        while len(self._pending_frame_groups) > 0:
            _result = self._pending_frame_groups.pop()
            assert _result is not None, "Impossible"
            _, _frame_group = _result
            self._mux_frame_group(_frame_group)

        # TODO does this belong here??
        for stream in self._container.streams:
            match stream:
                case av.VideoStream() | av.AudioStream():
                    self._container.mux(stream.encode())
                case av.stream.DataStream():
                    continue

        if not self._autoclose:
            return
        
        self._container.close()


def av_decode_packet(
    packet: av.Packet,
    _retry_interval_secs: float | None = 0.1,
    _retry_interval_secs_max: float = 1.0,
):
    _retry_num_attempts: int = 0
    while True:
        try:
            return packet.decode()
        except av.error.BlockingIOError as error:
            warnings.warn(
                f"Packet decoding not available, retrying: {error}"
            )
            # TODO
            # is_debug = logger.isEnabledFor(logging.DEBUG)
            # if is_debug:
            #     logging.debug(
            #         f"{packet}: "
            #         f"Packet decoding not available, retrying attempt {_retry_num_attempts}",
            #         exc_info=is_debug,
            #     )
            if _retry_interval_secs is not None:
                time.sleep(
                    min(
                        _retry_interval_secs * _retry_num_attempts,
                        _retry_interval_secs_max,
                    )
                )
            _retry_num_attempts += 1
            continue
        except av.error.EOFError:
            return []
        

def av_iter_frames(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
):
    if streams is None:
        streams = container.streams

    for packet in container.demux(*streams):
        stream = packet.stream
        # NOTE allow streams to be dynamically filtered
        if stream not in streams:
            continue
        match stream:
            case av.VideoStream() | av.AudioStream():         
                for frame in av_decode_packet(packet):
                    assert isinstance(frame, (av.VideoFrame, av.AudioFrame)), frame
                    yield stream, frame
            case av.stream.DataStream():
                yield stream, packet


def av_get_stream_time_range(stream: av.stream.Stream):
    assert stream.time_base is not None
    assert stream.start_time is not None
    assert stream.duration is not None
    return Interval(
        begin=stream.start_time * stream.time_base,
        end=(stream.start_time + stream.duration) * stream.time_base,
        inclusive=(True, True),
    )


def av_guess_stream_nominal_rate(stream: av.stream.Stream):
    match stream:
        case av.VideoStream():
            assert stream.guessed_rate is not None
            return 1 / stream.guessed_rate
        case av.AudioStream():
            raise NotImplementedError("TODO")
        case _:
            assert stream.time_base is not None
            return stream.time_base


def av_seek_and_decode_stream_since_pts(
    container: av.container.InputContainer,
    stream: av.stream.Stream,
    pts: AVTimeLike | None = None,
):
    pts_normalized = None
    seek_pts_offset = 0

    if pts is not None:
        # TODO
        assert stream.start_time is not None
        pts_normalized = max(pts, stream.start_time)

    # TODO max reseek attempts
    while True:
        should_reseek = False

        if pts_normalized is not None:
            container.seek(
                int(pts_normalized + seek_pts_offset), 
                stream=stream,
                backward=True,
                any_frame=False,
            )

        is_first_frame_seen = True
        for _, frame in av_iter_frames(
            container,
            streams=[stream],
        ):
            if frame.pts is None:
                continue

            if not is_first_frame_seen:
                is_first_frame_seen = True

                if pts_normalized is not None:
                    _pts_overshoot = frame.pts - pts_normalized
                    if _pts_overshoot > 0:
                        # TODO rm !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
                        # print("TODO rm reseek", stream, f"{float(frame.pts * frame.time_base)} - {float(pts * frame.time_base)}", _pts_overshoot)
                        # print(
                        #     "TODO rm reseek", 
                        #     _av_stream, 
                        #     (
                        #         float(_av_stream.start_time * _av_stream.time_base), 
                        #         float(_av_stream.duration * _av_stream.time_base), 
                        #     ),
                        #     f"{float(_av_frame_time)} - {float(_time_normalized)} = {float(_time_overshoot)}",
                        # )
                        #
                        # is_probing = True
                        # TODO should _time_overshoot be used at all?? may overestimate
                        # seek_offset -= max(
                        #     _time_overshoot,
                        #     av_guess_stream_nominal_rate(_av_stream)
                        # )
                        # TODO
                        assert stream.time_base is not None
                        should_reseek = True
                        seek_pts_offset -= av_guess_stream_nominal_rate(stream) / stream.time_base
                        break

            yield frame

        if not should_reseek:
            break


# TODO allow use_intrinsic_durations=True
def av_seek_and_decode_stream_in_pts_range(
    container: av.container.InputContainer,
    stream: av.stream.Stream,
    pts_range: Interval | None = None,
):
    # TODO better way to handle this? raise key error?? default=...?
    # if stream_key not in container.streams.keys():
    #     return

    def _iter_frames():
        for frame in av_seek_and_decode_stream_since_pts(
            container=container,
            stream=stream,
            pts=pts_range.begin if pts_range is not None else None,
        ):
            if pts_range is not None:
                # TODO perf: estimate minimal frame duration
                if pts_range.is_left_of(frame.pts): 
                    break
            yield frame

    for frame_curr, frame_next in itertools.pairwise(
        itertools.chain(
            _iter_frames(),
            [None],
        )        
    ):
        assert frame_curr is not None
        if pts_range is not None:
            frame_interval_curr = (
                Interval(
                    begin=frame_curr.pts,
                    end=frame_next.pts,
                    inclusive=(True, False),
                )
                if frame_next is not None else
                Interval(
                    begin=frame_curr.pts,
                    # TODO FIXME check none
                    end=stream.start_time + stream.duration,
                    inclusive=(True, True),
                )
            )
            if not pts_range.intersects(frame_interval_curr):
                continue
        yield frame_curr


# TODO better name
# TODO return futures 
def av_container_pool_iter_frames(
    container_pool: AVContainerPool[av.container.InputContainer],
    time_range: Interval | None = None,
    stream_keys: Collection[int] | None = None,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
):
    # TODO remove dep on streams
    if stream_keys is None:
        stream_keys = container_pool.streams.keys()

    def _iter_frames(stream_key: int):
        with container_pool.open() as container:
            stream = av_find_stream_by_key(container, stream_key=stream_key)
            # TODO better way to handle this??
            if stream is None:
                return
            pts_range = None
            if time_range is not None:
                assert stream.time_base is not None
                # TODO round to int?
                pts_range = Interval(
                    begin=time_range.begin / stream.time_base,
                    end=time_range.end / stream.time_base,
                    inclusive=time_range.inclusive,
                )
            for frame in av_seek_and_decode_stream_in_pts_range(
                container, 
                stream=stream,
                pts_range=pts_range,
            ):
                yield stream_key, frame
    
    if executor is None:
        executor = concurrent.futures.ThreadPoolExecutor()

    yield from more_itertools.interleave_longest(*(
        # NOTE concurrency is required for interleaving 
        # because _iter_frames may lock to obtain exclusive access
        concurrent_iter(
            lambda stream_key=stream_key: 
                _iter_frames(stream_key), 
            executor=executor,
        )
        for stream_key in stream_keys
    ))


# TODO context mgmt
class AVReader:
    default_executor = concurrent.futures.ThreadPoolExecutor()

    # TODO allow custom executor
    @classmethod
    def open(
        cls,
        resource: ..., 
        max_containers: int | None = None, 
        **options,
    ):
        container_pool = AVContainerPool[av.container.InputContainer](
            resource=resource, 
            max_containers=max_containers, 
            mode="r",
            **options,
        )
        return cls(container_pool, autoclose=True)

    def __init__(
        self, 
        container_pool: AVContainerPool[av.container.InputContainer],
        executor: concurrent.futures.ThreadPoolExecutor = default_executor,
        autoclose: bool = False,
    ):
        self._container_pool = container_pool
        self._executor = executor
        self._autoclose = autoclose

    # TODO FIXME perf: cache?
    @property
    def metadata(self):
        with self._container_pool.open_shared() as container:
            return container.metadata
    
    # TODO FIXME perf: cache?
    @property
    def stream_keys(self):
        with self._container_pool.open_shared() as container:
            return av_get_stream_mappings(container=container).keys()
    
    def get_time_range(
        self,
        stream_keys: Collection[int] | None = None,
    ):
        # TODO
        raise NotImplementedError

    def iter_frames(
        self,
        stream_keys: Collection[int] | None = None,
        time_range: Interval | None = None,
    ):
        # TODO FIXME
        if time_range is None:
            raise NotImplementedError
        yield from av_container_pool_iter_frames(
            container_pool=self._container_pool,
            stream_keys=stream_keys,
            time_range=time_range,
            executor=self._executor,
        )

    def close(self):
        if not self._autoclose:
            return
        # TODO wait for pending tasks
        # self._executor.shutdown()
        self._container_pool.close()
        # TODO FIXME implement
        ...