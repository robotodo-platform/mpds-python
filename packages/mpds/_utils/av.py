# SPDX-License-Identifier: Apache-2.0

import os
import fractions
import warnings
import logging
import time
import functools
from typing import Iterable, Literal

import av
import av.codec
import av.container
import av.error
import av.stream
import av.frame
import av.logging
from mpds._utils.interval import Interval
from mpds._utils.queue import CompletionQueue


logger = logging.getLogger(__name__)
if logger.isEnabledFor(logging.INFO):
    logger.info("Logging enabled")


AVTimeLike = int | float | fractions.Fraction


class AVWriter:
    def __init__(
        self, 
        container: av.container.OutputContainer,
        container_is_configurable: bool | None = None,
    ):
        self._container = container
        self.__container_is_configurable = container_is_configurable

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
                format_best, _ = av.codec.find_best_pix_fmt_of_list(
                    stream.codec.video_formats,
                    src_pix_fmt=sample_frame.format,
                    # TODO FIXME check this
                    has_alpha=False,
                )
                if format_best is None:
                    raise NotImplementedError("TODO")
                # NOTE width and height are not filled by find_best_pix_fmt_of_list
                stream.format = av.VideoFormat(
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


def av_get_time_range(stream: av.stream.Stream):
    assert stream.time_base is not None
    assert stream.start_time is not None
    assert stream.duration is not None
    return Interval(
        begin=stream.start_time * stream.time_base,
        end=(stream.start_time + stream.duration) * stream.time_base,
        inclusive=(True, True),
    )


def av_is_video_format_equal(format0: av.VideoFormat, format1: av.VideoFormat):
    return all(
        (
            format0.name == format1.name,
            format0.width == format1.width,
            format0.height == format1.height,
        )
    )


def av_seek_and_flush(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    time: AVTimeLike | None = None,
):
    if time is None:
        return

    if streams is None:
        streams = container.streams

    ref_stream = None
    # ref_stream: av.stream.Stream = min(list(streams), key=lambda stream: stream.time_base if stream.codec_context is None else stream.codec_context.time_base)

    # TODO FIXME this will not seek backward to incl all streams in some cases!!!!!
    # TODO NOTE not accurate
    # TODO NOTE not thread safe use thread lock
    container.seek(int(time * av.time_base), backward=True, any_frame=False)
    # container.seek(
    #     int(time / ref_stream.time_base), 
    #     backward=True, 
    #     any_frame=False,
    #     stream=ref_stream,
    # )
    if logger.isEnabledFor(logging.INFO):
        logger.info(f"{container}: Seeked to ~{time}secs using ref stream {ref_stream}")
        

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
            is_debug = logger.isEnabledFor(logging.DEBUG)
            if is_debug:
                logging.debug(
                    f"{packet}: "
                    f"Packet decoding not available, retrying attempt {_retry_num_attempts}",
                    exc_info=is_debug,
                )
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
            # TODO rm
            # print("TODO rm", stream, streams)
            continue
        match stream:
            case av.VideoStream() | av.AudioStream():
                for frame in av_decode_packet(packet):
                    assert isinstance(frame, (av.VideoFrame, av.AudioFrame)), frame
                    yield stream, frame
            case av.stream.DataStream():
                yield stream, packet


def av_iter_frames_with_interval(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
):
    frame_curr_by_stream = dict[av.stream.Stream, av.Packet | av.frame.Frame]()

    for stream, frame_next in av_iter_frames(
        container=container,
        streams=streams,
    ):
        if not _av_is_frame_timed(frame_next):
            continue
        if stream in frame_curr_by_stream:
            frame_curr = frame_curr_by_stream[stream]
            yield (
                stream,
                (
                    Interval(
                        begin=_av_compute_frame_time(frame_curr),
                        end=_av_compute_frame_time(frame_next),
                        inclusive=(True, False),
                    ),
                    frame_curr,
                ),
            )
        frame_curr_by_stream[stream] = frame_next
    
    for stream, frame_curr in frame_curr_by_stream.items():
        yield (
            stream,
            (
                Interval(
                    begin=_av_compute_frame_time(frame_curr),
                    end=_av_compute_stream_end_time(stream),
                    inclusive=(True, True),
                ),            
                frame_curr,    
            ),
        )


def _av_is_frame_timed(frame: av.Packet | av.frame.Frame):
    return (
        frame.pts is not None
    )


def _av_compute_frame_time(frame: av.Packet | av.frame.Frame):
    assert frame.pts is not None, frame
    assert frame.time_base is not None, frame
    return frame.pts * frame.time_base


def _av_compute_stream_end_time(stream: av.stream.Stream):
    assert stream.start_time is not None
    assert stream.duration is not None
    assert stream.time_base is not None
    return (stream.start_time + stream.duration) * stream.time_base
    

def av_iter_frames_since_time(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    time: AVTimeLike | None = None,
    _seek_offset: AVTimeLike = 0,
):
    if time is None:
        yield from av_iter_frames(
            container=container,
            streams=streams,
        )
        return
    
    if streams is None:
        streams = container.streams

    if time is not None:
        av_seek_and_flush(
            container,
            streams=streams,
            # TODO
            # time=max(time_range.begin + _seek_offset, interval_max.begin),
            time=time + _seek_offset,
        )

    state = "probing"
    pending_result = list()
    time_target_by_stream = dict[av.stream.Stream, AVTimeLike]({
        stream: av_get_time_range(stream).clamp(time) 
        for stream in streams
    })
    time_overshoot_by_stream = dict[av.stream.Stream, AVTimeLike]()

    for stream, frame in av_iter_frames(container=container, streams=streams):
        if not _av_is_frame_timed(frame):
            continue

        frame_time_overshoot = _av_compute_frame_time(frame) - time_target_by_stream[stream]

        if state == "probing":
            if stream not in time_overshoot_by_stream:
                frame_time_overshoot_normalized = frame_time_overshoot
                if frame_time_overshoot_normalized > 0:
                    frame_time_overshoot_normalized = max(
                        frame_time_overshoot, 
                        # TODO
                        frame.duration * frame.time_base,
                    )                        
                time_overshoot_by_stream[stream] = frame_time_overshoot_normalized

            # TODO immedidate dispatch upon first overshoot?
            # if True:
            if time_overshoot_by_stream.keys() == set(streams):
                time_overshoot_max = max(time_overshoot_by_stream.values())
                # NOTE backtrack when overshoot
                if time_overshoot_max > 0:
                    if logger.isEnabledFor(logging.INFO):
                        logger.info(f"{container}: Overshoot stats: {time_overshoot_by_stream}")
                    yield from av_iter_frames_since_time(
                        container, 
                        streams=streams, 
                        time=time, 
                        # TODO -time_overshoot_max directly?
                        _seek_offset=_seek_offset + (-time_overshoot_max),
                    )
                    return
                state = "emitting"

        if state == "probing":
            pending_result.append((stream, frame))

        if state == "emitting":
            yield from pending_result
            pending_result.clear()
            yield stream, frame

    if state == "emitting":
        yield from pending_result
        pending_result.clear()


def av_iter_frames_since_time_with_interval(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    time: AVTimeLike | None = None,
):
    frame_curr_by_stream = dict[av.stream.Stream, av.Packet | av.frame.Frame]()

    for stream, frame_next in av_iter_frames_since_time(
        container=container,
        streams=streams,
        time=time,
    ):
        if not _av_is_frame_timed(frame_next):
            continue
        if stream in frame_curr_by_stream:
            frame_curr = frame_curr_by_stream[stream]
            frame_interval = Interval(
                begin=_av_compute_frame_time(frame_curr),
                end=_av_compute_frame_time(frame_next),
                inclusive=(True, False),
            )
            yield (
                stream,
                (frame_interval, frame_curr),
            )
        frame_curr_by_stream[stream] = frame_next
    
    for stream, frame_curr in frame_curr_by_stream.items():
        frame_interval = Interval(
            begin=_av_compute_frame_time(frame_curr),
            end=_av_compute_stream_end_time(stream),
            inclusive=(True, True),
        )
        yield (
            stream,
            (frame_interval, frame_curr),
        )


def av_iter_frames_in_range(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    time_range: Interval | None = None,
):
    pending_streams = set(
        streams if streams is not None else
        container.streams
    )

    for stream, (frame_interval, frame) in av_iter_frames_since_time_with_interval(
        container=container,
        streams=pending_streams,
        time=(
            time_range.begin
            if time_range is not None else 
            None
        ),
    ):
        # TODO rm
        # print("TODO rm", frame_stream, (float(frame_interval.begin), float(frame_interval.end)))

        if time_range is not None:
            if frame_interval.is_left_of(time_range):
                continue
            # TODO
            if frame_interval.is_right_of(time_range):
                if stream in pending_streams:
                    pending_streams.remove(stream)
                if len(pending_streams) == 0:
                    break
                continue
        if len(pending_streams) == 0:
            break
        yield stream, (frame_interval, frame)


def av_group_frames_in_range(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    time_range: Interval | None = None,
):
    streams = set(
        streams if streams is not None else
        container.streams
    )

    results_pending = CompletionQueue[
        AVTimeLike, 
        dict[
            av.stream.Stream, 
            tuple[Interval, av.Packet | av.frame.Frame],
        ],
    ](
        default_factory=dict,
    )

    for stream, (frame_interval, frame) in av_iter_frames_in_range(
        container, 
        streams=streams,
        time_range=time_range,
    ):
        results_pending[frame_interval.begin][stream] = (frame_interval, frame)

        def _done_func(
            pending_time: AVTimeLike,
            pending_data: dict[
                av.stream.Stream, 
                tuple[Interval, av.Packet | av.frame.Frame],
            ],
        ):
            if pending_data.keys() == streams:
                return True
            return False

        while len(results_pending) > 0:
            _result = results_pending.pop(done_func=_done_func)
            if _result is None:
                break
            yield _result

    # NOTE drain pending frames
    while len(results_pending) > 0:
        _result = results_pending.pop()
        assert _result is not None, "Impossible"
        yield _result