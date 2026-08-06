# SPDX-License-Identifier: Apache-2.0

import os
import fractions
from typing_extensions import Literal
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
import queue
import dataclasses
import enum
import pathlib
from typing import IO, Any, Callable, Collection, NamedTuple, TypeVar, Generic, Iterable, cast

import av
import av.codec
import av.container
import av.error
import av.stream
import av.frame
import av.logging
import bidict
import more_itertools
from mpds._utils.cache import cached_property
from mpds._utils.interval import Interval
from mpds._utils.queue import CompletionQueue, ClosableQueue, QueueClosed
from mpds._utils.concurrency import concurrent_iter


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
                    # NOTE seealso: https://gitlab.com/AOMediaCodec/SVT-AV1/-/blob/v4.1.0/Source/API/EbSvtAv1Enc.h#L993-1000
                    svt_log_level: int = 0
                    if log_level >= av.logging.PANIC:
                        svt_log_level = 0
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
                            if "x265-params" in stream.options:
                                x265_params_l.extend([
                                    p
                                    for p in str(stream.options["x265-params"]).split(":")
                                    if p
                                ])
                            stream.options["x265-params"] = ":".join(x265_params_l)


# TODO deprecate
def av_compute_frame_pts_begin(frame: av.Packet | av.frame.Frame):
    assert frame.pts is not None, frame
    assert frame.time_base is not None, frame
    return frame.pts * frame.time_base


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


# NOTE seealso: https://github.com/PyAV-Org/PyAV/issues/2307
class AVInterpolation(enum.IntFlag):
    # behavior flags
    STRICT = 1 << 11
    PRINT_INFO = 1 << 12
    FULL_CHR_H_INT = 1 << 13
    FULL_CHR_H_INP = 1 << 14
    ACCURATE_RND = 1 << 18
    BITEXACT = 1 << 19
    UNSTABLE = 1 << 20

    # deprecated flags
    DIRECT_BGR = 1 << 15
    ERROR_DIFFUSION = 1 << 23

    # scaler selection; only one should be active
    FAST_BILINEAR = 1 << 0
    BILINEAR = 1 << 1
    BICUBIC = 1 << 2
    X = 1 << 3
    POINT = 1 << 4
    AREA = 1 << 5
    BICUBLIN = 1 << 6
    GAUSS = 1 << 7
    SINC = 1 << 8
    LANCZOS = 1 << 9
    SPLINE = 1 << 10


# NOTE seealso: https://github.com/PyAV-Org/PyAV/issues/2300
class AVFormatLoss(enum.IntFlag):
    RESOLUTION = 0x0001          # FF_LOSS_RESOLUTION
    DEPTH = 0x0002               # FF_LOSS_DEPTH
    COLORSPACE = 0x0004          # FF_LOSS_COLORSPACE
    ALPHA = 0x0008               # FF_LOSS_ALPHA
    COLORQUANT = 0x0010          # FF_LOSS_COLORQUANT
    CHROMA = 0x0020              # FF_LOSS_CHROMA
    EXCESS_RESOLUTION = 0x0040   # FF_LOSS_EXCESS_RESOLUTION
    EXCESS_DEPTH = 0x0080        # FF_LOSS_EXCESS_DEPTH


class AVContainerPool(Generic[_AVContainerT]):
    def __init__(
        self,
        resource: str | pathlib.Path | IO | Callable[[], _AVContainerT],
        max_containers: int | None = None,
        **options,
    ):
        match resource:
            case str() | pathlib.Path() as _path:
                def _container_factory():
                    return av.open(str(_path), **options)

            case _user_container_factory if callable(resource):
                def _container_factory():
                    return _user_container_factory(**options)

            case _ as _file:
                # A single file object cannot independently back multiple
                # AV containers.
                if max_containers is None:
                    max_containers = 1
                elif max_containers != 1:
                    raise ValueError(
                        "File-like resource does not support concurrent access. "
                        "max_containers must be 1 or None."
                    )

                def _container_factory():
                    return av.open(_file, **options)

        if max_containers is not None and max_containers <= 0:
            raise ValueError("max_containers must be positive or None")

        self._container_factory = _container_factory
        self._max_containers = max_containers

        self._pool_state_changed = threading.Condition()
        self._closed = False

        self._containers_unused: list[_AVContainerT] = []
        self._container_refs: dict[_AVContainerT, int] = {}

        # Reservations for containers currently being created outside
        # _pool_state_changed.
        self._containers_creating = 0

        self._container_callbacks: set[
            Callable[[_AVContainerT], None]
        ] = set()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _borrow_container(self, *, shared: bool) -> _AVContainerT:
        while True:
            with self._pool_state_changed:
                if self._closed:
                    raise RuntimeError(f"{self!r}: container pool closed")

                # Prefer an idle container.
                if self._containers_unused:
                    container = self._containers_unused.pop()
                    self._container_refs[container] = 1
                    return container

                # Shared users may reuse an already borrowed container.
                if shared and self._container_refs:
                    container = next(iter(self._container_refs))
                    self._container_refs[container] += 1
                    return container

                num_containers = (
                    len(self._container_refs)
                    + len(self._containers_unused)
                    + self._containers_creating
                )

                if (
                    self._max_containers is None
                    or num_containers < self._max_containers
                ):
                    # Reserve capacity before dropping the lock.
                    self._containers_creating += 1
                    callbacks = tuple(self._container_callbacks)
                    break

                self._pool_state_changed.wait()

        # Potentially expensive operation: don't hold pool lock.
        try:
            container = self._container_factory()

            try:
                for callback in callbacks:
                    callback(container)
            except:
                container.close()
                raise

        except:
            with self._pool_state_changed:
                self._containers_creating -= 1
                self._pool_state_changed.notify_all()
            raise

        with self._pool_state_changed:
            self._containers_creating -= 1

            if self._closed:
                self._pool_state_changed.notify_all()
                close_container = True
            else:
                self._container_refs[container] = 1
                self._pool_state_changed.notify_all()
                close_container = False

        if close_container:
            container.close()
            raise RuntimeError(f"{self!r}: container pool closed")

        return container

    def _return_container(self, container: _AVContainerT) -> None:
        with self._pool_state_changed:
            ref_count = self._container_refs.get(container)

            if ref_count is None:
                return

            if ref_count > 1:
                self._container_refs[container] = ref_count - 1
                return

            del self._container_refs[container]
            self._containers_unused.append(container)
            self._pool_state_changed.notify_all()

    @property
    def callbacks(self):
        return self._container_callbacks

    @contextlib.contextmanager
    def open(self):
        container = self._borrow_container(shared=False)
        try:
            yield container
        finally:
            self._return_container(container)

    @contextlib.contextmanager
    def open_shared(self):
        container = self._borrow_container(shared=True)
        try:
            yield container
        finally:
            self._return_container(container)

    def close(self):
        with self._pool_state_changed:
            if self._closed:
                return

            self._closed = True

            # Wake callers blocked waiting for capacity so they can observe
            # _closed and fail.
            self._pool_state_changed.notify_all()

            while self._container_refs or self._containers_creating:
                self._pool_state_changed.wait()

            containers = self._containers_unused
            self._containers_unused = []

        for container in containers:
            container.close()


class AVWriter:
    default_executor = concurrent.futures.ThreadPoolExecutor()

    # TODO allow custom executor
    @classmethod
    def open(
        cls,
        resource: str | pathlib.Path | IO | Callable[[], av.container.OutputContainer], 
        **options,
    ):
        container_pool = AVContainerPool[av.container.OutputContainer](
            resource=resource, 
            max_containers=1, 
            mode="w",
            **options,
        )
        return cls(
            container_pool, 
            container_pool_autoclose=True,
        )

    def __init__(
        self, 
        container_pool: AVContainerPool[av.container.OutputContainer],
        container_pool_autoclose: bool = False,
        executor: concurrent.futures.ThreadPoolExecutor = default_executor,
    ):
        # TODO
        # self._should_start_muxing = threading.Event()

        self.container_init_callback: Callable[[av.container.OutputContainer], None] | None = None
        self.stream_init_callback: Callable[[av.stream.Stream, av.frame.Frame | av.Packet | None], bool] | None = None
        self.container_start_muxing_callback: Callable[[av.container.OutputContainer], None] | None = None

        self._config_queue: ClosableQueue[tuple[int, Callable[[av.stream.Stream, int | None], av.frame.Frame | av.Packet]]] = ClosableQueue()
        self._mux_queue: ClosableQueue[tuple[int, Callable[[av.stream.Stream, int | None], av.frame.Frame | av.Packet]]] = ClosableQueue()

        self._container_pool = container_pool
        self._container_pool_autoclose = container_pool_autoclose

        def _worker():
            with self._container_pool.open() as container:
                if self.container_init_callback is not None:
                    self.container_init_callback(container)

                stream_mappings = av_get_stream_mappings(container)

                streams_to_configure = set[av.stream.Stream](stream_mappings.values())
                for stream in list(streams_to_configure):
                    if self.stream_init_callback is not None:
                        if self.stream_init_callback(stream, None):
                            streams_to_configure.discard(stream)
                        
                while True:
                    # TODO warn when streams not configured after n frames?

                    if len(streams_to_configure) == 0:
                        self._config_queue.close(immediate=True)

                    try:
                        stream_key, frame_factory = self._config_queue.get()
                    except QueueClosed:
                        break

                    stream = stream_mappings[stream_key]
                    if stream not in streams_to_configure:
                        continue
                    if self.stream_init_callback is not None:
                        if self.stream_init_callback(stream, frame_factory(stream, None)):
                            streams_to_configure.discard(stream)

                if self.container_start_muxing_callback is not None:
                    self.container_start_muxing_callback(container)

                pts_by_stream = collections.defaultdict[av.stream.Stream, int | None](lambda: None)

                while True:
                    try:
                        stream_key, frame_factory = self._mux_queue.get()
                    except QueueClosed:
                        break

                    stream = stream_mappings[stream_key]
                    frame = frame_factory(stream, pts_by_stream[stream])

                    # TODO check None
                    pts_by_stream[stream] = frame.pts + frame.duration

                    match frame:
                        case av.Packet() as _packet:
                            _packet.stream = stream
                            if _packet.dts is None:
                                # NOTE this gets rid of the deprecation warning
                                _packet.dts = _packet.pts
                            container.mux(_packet)

                        case av.VideoFrame() as _vframe:
                            assert isinstance(stream, av.VideoStream), stream
                            # TODO warn when loss
                            # TODO interpolation flags: bitexact
                            # TODO FIXME threads, again
                            _frame_compat = _vframe.reformat(
                                format=stream.format, 
                                # TODO enable only when lossless??
                                # interpolation=AVInterpolation.BITEXACT | AVInterpolation.ACCURATE_RND | AVInterpolation.FULL_CHR_H_INT | AVInterpolation.FULL_CHR_H_INP,
                                threads=1,
                            )
                            container.mux(stream.encode(_frame_compat))
                            
                        case av.AudioFrame() as _aframe:
                            assert isinstance(stream, av.AudioStream), stream
                            container.mux(stream.encode(_aframe))

                        case _ as _unknown:
                            raise ValueError(f"Unknown frame type: {type(_unknown)}")

                # TODO does this belong here??
                for stream in container.streams:
                    match stream:
                        case av.VideoStream() | av.AudioStream():
                            container.mux(stream.encode())

                # NOTE make sure container is finalized even if no frames were muxed
                container.start_encoding()

        _future = None

        def _ensure_worker(autostart: bool = True):
            nonlocal _future
            if autostart and _future is None:
                _future = executor.submit(_worker)
            if _future is not None and _future.done():
                _future.result()
            return _future

        self._ensure_worker = _ensure_worker

    def __enter__(self):
        return self
    
    def __exit__(self, *_):
        self.close()

    # TODO better lifecycle mgmt - save when .close()?
    @property
    def metadata(self):
        with self._container_pool.open_shared() as container:
            return container.metadata
    
    @property
    def stream_keys(self):
        with self._container_pool.open_shared() as container:
            return av_get_stream_mappings(container=container).keys()
        
    def start(self):
        future = self._ensure_worker(autostart=True)
        assert future is not None
        return future

    # TODO refactor: implement this
    def add_stream(
        self, 
        stream_key: int | None = None,
        # callback: ... | None = None,
    ):
        self._ensure_worker()
        if stream_key is None:
            raise NotImplementedError
        raise NotImplementedError

    def add_frame(
        self,
        stream_key: int,
        frame_factory: Callable[[av.stream.Stream, int | None], av.frame.Frame | av.Packet],
    ):
        self._ensure_worker()
        try:
            if not self._config_queue.is_closed:
                self._config_queue.put((stream_key, frame_factory))
        except QueueClosed:
            pass
        self._mux_queue.put((stream_key, frame_factory))

    def close(self):
        future = self._ensure_worker(autostart=False)
        if future is not None:
            # NOTE closing queues will signal writer to finish and exit
            self._config_queue.close(immediate=False)
            self._mux_queue.close(immediate=False)
            # NOTE wait for writer to finish
            future.result()            
        if self._container_pool_autoclose:
            self._container_pool.close()


def av_container_iter_frames(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
):
    def _decode_until_success(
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

    if streams is None:
        streams = container.streams

    for packet in container.demux(*streams):
        stream = packet.stream
        # NOTE allow streams to be dynamically filtered
        if stream not in streams:
            continue
        match stream:
            case av.VideoStream() | av.AudioStream():         
                for frame in _decode_until_success(packet):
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
        inclusive=(True, False),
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


def av_container_iter_frames_in_stream_since_pts(
    container: av.container.InputContainer,
    stream: av.stream.Stream,
    pts: AVTimeLike,
):
    pts_normalized = None
    seek_pts_offset = 0

    assert stream.start_time is not None
    pts_normalized = max(pts, stream.start_time)

    # TODO max reseek attempts
    while True:
        should_reseek = False

        container.seek(
            int(pts_normalized + seek_pts_offset), 
            stream=stream,
            backward=True,
            any_frame=False,
        )

        is_first_frame_seen = False
        for _, frame in av_container_iter_frames(
            container,
            streams=[stream],
        ):
            if frame.pts is None:
                continue

            if not is_first_frame_seen:
                is_first_frame_seen = True

                _pts_overshoot = frame.pts - pts_normalized
                if _pts_overshoot > 0:
                    assert stream.time_base is not None
                    should_reseek = True
                    seek_pts_offset -= av_guess_stream_nominal_rate(stream) / stream.time_base
                    break

            yield frame

        if not should_reseek:
            break


# TODO allow use_intrinsic_durations=True
# TODO FIXME seealso upstream https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/23686
def av_seek_and_decode_stream_in_pts_range(
    container: av.container.InputContainer,
    stream: av.stream.Stream,
    pts_range: Interval,
    mode: Literal["continuous", "discrete"] = "continuous",
):
    def _iter_frames():
        for frame in av_container_iter_frames_in_stream_since_pts(
            container=container,
            stream=stream,
            pts=pts_range.begin,
        ):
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

        frame_interval_curr = ...

        if frame_next is not None:
            frame_interval_curr = Interval(
                begin=frame_curr.pts,
                end=frame_next.pts,
                inclusive=(True, False),
            )
        else:
            assert stream.start_time is not None and stream.duration is not None
            # TODO FIXME this isnt the end yet!!!
            # TODO FIXME stream.duration not accurate in current ffmpeg version; seealso https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/23670
            frame_interval_curr = Interval(
                begin=frame_curr.pts,
                # TODO FIXME do not infer when this isnt the last frame in stream!!!!!
                end=stream.start_time + stream.duration,
                # end=frame_curr.pts + frame_curr.duration,
                inclusive=(True, False),
            )

        match mode:
            case "continuous":
                if not pts_range.intersects(frame_interval_curr):
                    continue
            case "discrete":
                # TODO FIXME perf
                if not pts_range.contains(frame_curr.pts):
                    continue
        yield frame_interval_curr, frame_curr


def _compute_fastpath_fraction(
    numeric: fractions.Fraction | Any,
):
    match numeric:
        case fractions.Fraction() as _fraction:
            if _fraction.denominator == 1:
                return _fraction.numerator
    return numeric


# TODO use index entries should be better than demuxing all packets; 
# but pts is currently unavailable; seealso https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/23738
def av_iter_timestamps_in_time_range(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    time_range: Interval | None = None,
    include_time: bool = True,
):
    if streams is None:
        streams = container.streams

    if len(streams) == 0:
        return

    def _key(stream: av.stream.Stream):
        assert stream.start_time is not None
        assert stream.time_base is not None
        return stream.start_time * stream.time_base
    ref_stream = min(streams, key=_key)

    # NOTE seek to the earliest start time of all streams 
    # to ensure we get all packets in the time range
    assert ref_stream.start_time is not None
    container.seek(
        ref_stream.start_time,
        stream=ref_stream,
        backward=True,
        any_frame=True,
    )

    pts_range_by_stream = None
    if time_range is not None:
        pts_range_by_stream = {
            stream: Interval(
                begin=_compute_fastpath_fraction(time_range.begin / stream.time_base),
                end=_compute_fastpath_fraction(time_range.end / stream.time_base),
                inclusive=time_range.inclusive,
            )
            for stream in streams
        }

    for packet in container.demux(*streams):
        if packet.pts is None:
            continue
        assert packet.time_base is not None
        if pts_range_by_stream is not None:
            pts_range = pts_range_by_stream[packet.stream]
            assert packet.duration is not None
            packet_pts_interval = Interval(
                begin=packet.pts,
                end=packet.pts + packet.duration,
                inclusive=(True, False),
            )
            if not pts_range.intersects(packet_pts_interval):
                continue
        packet_time = None
        if include_time:
            packet_time = packet.pts * packet.time_base
        yield packet.stream, packet_time


_T = TypeVar("_T", covariant=True)


class AVReader:
    # TODO better way to handle this?
    default_executor = concurrent.futures.ThreadPoolExecutor(65536)

    # TODO allow custom executor
    @classmethod
    def open(
        cls,
        resource: str | pathlib.Path | IO | Callable[[], av.container.InputContainer], 
        max_containers: int | None = None, 
        **options,
    ):
        container_pool = AVContainerPool[av.container.InputContainer](
            resource=resource, 
            max_containers=max_containers, 
            mode="r",
            **options,
        )
        return cls(container_pool, container_pool_autoclose=True)

    def __init__(
        self, 
        container_pool: AVContainerPool[av.container.InputContainer],
        container_pool_autoclose: bool = False,
        executor: concurrent.futures.ThreadPoolExecutor = default_executor,
    ):
        self._container_pool = container_pool
        self._container_pool_autoclose = container_pool_autoclose
        self._executor = executor

        self._get_time_range_per_stream = functools.cache(self._get_time_range_per_stream)

    def __enter__(self):
        return self
    
    def __exit__(self, *_):
        self.close()

    def add_container_callback(
        self,
        callback: Callable[[av.container.InputContainer], None],
    ):
        self._container_pool.callbacks.add(callback)

    @cached_property
    def metadata(self):
        with self._container_pool.open_shared() as container:
            return container.metadata
    
    @cached_property
    def stream_keys(self):
        with self._container_pool.open_shared() as container:
            return set(av_get_stream_mappings(container=container).keys())
        
    def count_frames(
        self,
        stream_keys: Collection[int] | None = None,
        time_range: Interval | None = None,
    ):
        if stream_keys is None:
            stream_keys = self.stream_keys

        result: dict[int, int] = {
            stream_key: 0
            for stream_key in stream_keys
        }

        if time_range is None:
            with self._container_pool.open_shared() as container:
                for stream_key in stream_keys:
                    stream = av_find_stream_by_key(container, stream_key)
                    stream_frame_count = stream.frames if stream is not None else 0
                    result[stream_key] = stream_frame_count
        else:
            with self._container_pool.open() as container:
                stream_mappings = bidict.bidict({
                    stream_key: stream
                    for stream_key, stream in 
                    av_get_stream_mappings(container=container).items()
                    if stream_key in stream_keys
                })

                for stream, _ in av_iter_timestamps_in_time_range(
                    container=container,
                    streams=stream_mappings.values(),
                    time_range=time_range,
                    include_time=False,
                ):
                    stream_key = stream_mappings.inverse[stream]
                    result[stream_key] += 1

        return result

    def iter_timestamps(
        self,
        stream_keys: Collection[int] | None = None,
        time_range: Interval | None = None,
    ):
        with self._container_pool.open() as container:
            stream_mappings = bidict.bidict(av_get_stream_mappings(container=container))

            for stream, timestamp in av_iter_timestamps_in_time_range(
                container=container,
                streams=stream_mappings.values(),
                time_range=time_range,
            ):
                stream_key = stream_mappings.inverse[stream]
                if stream_keys is not None and stream_key not in stream_keys:
                    continue
                assert timestamp is not None
                yield stream_key, timestamp

    def _get_time_range_per_stream(self, stream_key: int):
        with self._container_pool.open_shared() as container:
            stream = av_find_stream_by_key(container, stream_key)
            if stream is None:
                return None
            return av_get_stream_time_range(stream)

    def get_time_range(
        self, 
        stream_keys: Collection[int] | None = None,
    ):
        if stream_keys is None:
            stream_keys = self.stream_keys

        _time_ranges = []

        for stream_key in stream_keys:
            _time_range = self._get_time_range_per_stream(stream_key)
            if _time_range is None:
                continue
            _time_ranges.append(_time_range)

        if len(_time_ranges) == 0:
            return None
        
        return Interval.enclose(*_time_ranges)

    class Frame(NamedTuple):
        stream_key: int
        interval: Interval | None
        av_frame: av.frame.Frame | av.Packet
    
    def _iter_frames_per_stream(
        self, 
        stream_key: int,
        time_range: Interval | None = None,
        include_time: bool = True,
        mode: Literal["continuous", "discrete"] = "continuous",
        transform: Callable[[Frame], _T] | None = None,
    ):
        with self._container_pool.open() as container:
            stream = av_find_stream_by_key(container, stream_key=stream_key)
            # TODO better way to handle this??
            if stream is None:
                return

            stream.discard = av.stream.Discard.none
            for other_stream in set(container.streams) - set([stream]):
                other_stream.discard = av.stream.Discard.all

            pts_range = ...
            if time_range is None:
                assert stream.start_time is not None
                pts_range = Interval(
                    begin=stream.start_time,
                    end=float("+inf"),
                    inclusive=(True, False),
                )
            else:
                assert stream.time_base is not None
                pts_range = Interval(
                    begin=_compute_fastpath_fraction(time_range.begin / stream.time_base),
                    end=_compute_fastpath_fraction(time_range.end / stream.time_base),
                    inclusive=time_range.inclusive,
                )

            for frame_pts_interval, frame in av_seek_and_decode_stream_in_pts_range(
                container, 
                stream=stream,
                pts_range=pts_range,
                mode=mode,
            ):
                frame_interval = None
                if include_time:
                    assert frame.time_base is not None
                    frame_interval = Interval(
                        begin=frame_pts_interval.begin * frame.time_base,
                        end=frame_pts_interval.end * frame.time_base,
                        inclusive=(True, False),
                    )

                result = AVReader.Frame(
                    stream_key=stream_key,
                    interval=frame_interval,
                    av_frame=frame,
                )
                if transform is not None:
                    result = transform(result)
                yield result

    def iter_frames(
        self,
        stream_keys: Collection[int] | None = None,
        time_range: Interval | None = None,
        include_time: bool = True,
        mode: Literal["continuous", "discrete"] = "continuous",
        transform: Callable[[Frame], _T] | None = None,
    ):
        if stream_keys is None:
            stream_keys = self.stream_keys

        # TODO FIXME this can deadlock in single thread mode!!!
        yield from more_itertools.interleave_longest(*(
            # NOTE concurrency is required for interleaving 
            # because _iter_frames may block to obtain exclusive access
            concurrent_iter(
                self._iter_frames_per_stream(
                    stream_key, 
                    time_range=time_range,
                    include_time=include_time,
                    mode=mode,
                    transform=transform,
                ), 
                executor=self._executor,
            )
            for stream_key in stream_keys
        ))

    def close(self):
        if self._container_pool_autoclose:
            self._container_pool.close()
        # TODO FIXME wait for pending tasks
