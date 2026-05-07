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
                    container.mux(stream.encode(_frame))                    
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


def av_compute_num_reordering_frames(
    stream: av.stream.Stream,
):
    codec_context = stream.codec_context
    match codec_context:
        case av.VideoCodecContext():
            pass
        case _:
            return None

    num_b_frames = (
        int(codec_context.has_b_frames or 0) + codec_context.max_b_frames
    )
    # TODO FIXME for av<17 this is an estimate
    num_b_frames *= 16
    if hasattr(codec_context, "reorder_depth"):
        num_b_frames = codec_context.reorder_depth

    num_thread_frames = 0
    match codec_context.thread_type:
        case codec_context.thread_type.FRAME | codec_context.thread_type.AUTO:
            if not codec_context.thread_count:
                if (cpu_count := os.cpu_count()) is not None:
                    num_thread_frames = cpu_count * 2
            else:
                num_thread_frames = codec_context.thread_count * 2

    return num_b_frames + num_thread_frames


def av_seek_and_flush(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    time: AVTimeLike | None = None,
):
    if time is None:
        return

    if streams is None:
        streams = container.streams

    # TODO NOTE not accurate
    # TODO NOTE not thread safe use thread lock
    container.seek(int(time * av.time_base), backward=True, any_frame=False)
    if logger.isEnabledFor(logging.INFO):
        logger.info(f"{container}: Seeked to ~{time}secs")


def av_iter_frames_unordered(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    _retry_interval_secs: float | None = 0.1,
    _retry_interval_secs_max: float = 1.0,
):
    if streams is None:
        streams = container.streams

    _retry_num_attempts: int = 0

    for packet in container.demux(*streams):
        stream = packet.stream
        match stream:
            case av.VideoStream() | av.AudioStream():
                while True:
                    try:
                        for frame in packet.decode():
                            assert isinstance(
                                frame, (av.VideoFrame, av.AudioFrame)
                            )
                            yield stream, frame
                    except av.error.BlockingIOError as error:
                        warnings.warn(
                            f"Packet decoding not available, retrying: {error}"
                        )
                        is_debug = logger.isEnabledFor(logging.DEBUG)
                        if is_debug:
                            logging.debug(
                                f"{container}: "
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
                        pass
                    break
            case av.stream.DataStream():
                yield stream, packet


def av_iter_frames_ordered(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
):
    streams = set(
        streams if streams is not None else
        container.streams
    )

    frames_pending = CompletionQueue[
        fractions.Fraction, 
        dict[av.stream.Stream, av.Packet | av.frame.Frame],
    ](
        default_factory=dict,
    )

    for stream, frame in av_iter_frames_unordered(
        container, 
        streams=streams,
    ):
        if frame.pts is None:
            continue
        assert frame.time_base is not None
        
        frame_time = frame.pts * frame.time_base
        frames_pending[frame_time][stream] = frame

        def _done_func(
            pending_time: fractions.Fraction,
            pending_data: dict[av.stream.Stream, av.Packet | av.frame.Frame],
        ):
            if pending_data.keys() == streams:
                return True
            # # TODO
            # # if pending_data.num_reordered_frames > num_reordered_frames_max:
            # if len(frame_datas_pending) > num_reordered_frames_max:
            #     # TODO better msg; or necessary?
            #     warnings.warn(
            #         f"{container}: At least one frame exceeded the maximum "
            #         f"reordering limit ({num_reordered_frames_max}). "
            #         f"Expect increased memory usage or OOM. "
            #         f"Check container for long GOPs and large B-frame intervals. "
            #         f"For details (e.g. exact timestamps and frames), enable info logging" # TODO show how
            #     )
            #     if logger.isEnabledFor(logging.INFO):
            #         logger.warning(
            #             f"{container}: Frame reordering limit exceeded "
            #             # TODO
            #             # f"({pending_data.num_reordered_frames} > {num_reordered_frames_max}, "
            #             # f"queue length {len(frame_datas_pending)}) "
            #             f"({len(frame_datas_pending)} > {num_reordered_frames_max}) "
            #             f"for data at {pending_time}secs: {pending_data}"
            #         )
            #     # TODO rm?
            #     # return True
            #     pass
            return False

        while len(frames_pending) > 0:
            _result = frames_pending.pop(done_func=_done_func)
            if _result is None:
                break
            yield _result

    # NOTE drain pending frames
    while len(frames_pending) > 0:
        _result = frames_pending.pop()
        assert _result is not None, "Impossible"
        yield _result


def av_iter_frames_with_interval_ordered(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
):
    result_curr = None

    for result_next in av_iter_frames_ordered(container, streams=streams):
        if result_curr is None:
            result_curr = result_next
            continue
        (time_curr, frame_curr), (time_next, _) = result_curr, result_next
        interval_curr = Interval(time_curr, time_next, inclusive=(True, False))
        yield interval_curr, frame_curr
        result_curr = result_next

    if result_curr is not None:
        time_curr, frame_curr = result_curr
        interval_max = Interval.enclose(*(av_get_time_range(stream) for stream in streams))
        interval_curr = Interval(time_curr, float("+inf"), inclusive=(True, True))
        interval_curr = interval_max.intersect(interval_curr)
        yield interval_curr, frame_curr
        

# TODO FIXME
def av_sample_frames(
    container: av.container.InputContainer,
    interval: Interval, 
    streams: Iterable[av.stream.Stream] | None = None,
    # TODO use enum?
    mode: Literal["discrete", "continuous"] = "continuous",
    _seek_offset: AVTimeLike = 0,
):
    streams = set(
        streams if streams is not None else
        container.streams
    )

    interval_max = Interval.enclose(*(av_get_time_range(stream) for stream in streams))
    interval = interval_max.intersect(interval)

    av_seek_and_flush(
        container,
        streams=streams,
        time=max(interval.begin + _seek_offset, interval_max.begin),
    )

    # TODO use enum
    status: Literal["probing", "emitting"] = "probing"
    # TODO typing
    deferred_frames = list()

    # TODO
    # match mode:
    #     case "discrete":
    #         frame_iterator = av_iter_frames_ordered(
    #             container,
    #             streams=streams,
    #         )
    #     case "continuous":
    #         frame_iterator = av_iter_frames_with_interval_ordered(
    #             container,
    #             streams=streams,
    #         )
    #     case _unknown:
    #         raise ValueError(_unknown)

    frame_iterator = av_iter_frames_with_interval_ordered(
        container,
        streams=streams,
    )

    for frame_interval, frame in frame_iterator:
        # TODO rm
        # print("TODO rm", status, frame_interval, interval, [s.type for s in frame.keys()])
        #
        # frame_interval = Interval._cast(frame_interval)
        # TODO
        match mode:
            case "discrete":
                # TODO FIXME doesnt seem correct
                # TODO FIXME better, skip decoding
                # if not interval.contains(frame_interval):
                #     continue
                # frame_interval_pointwise = frame_interval
                # TODO 
                assert frame_interval.inclusive[0]
                frame_interval_pointwise = Interval(
                    frame_interval.begin, 
                    frame_interval.begin, 
                    inclusive=(frame_interval.inclusive[0], frame_interval.inclusive[0]),
                )
            case "continuous":
                frame_interval_pointwise = frame_interval
            case _unknown:
                raise ValueError(_unknown)
            
        match status:
            case "probing":
                if frame_interval_pointwise.intersects(interval):
                    deferred_frames.append((frame_interval, frame))
                if frame.keys() == streams:
                    time_overshoot = frame_interval.begin - interval.begin
                    if time_overshoot > 0:
                        # TODO
                        time_overshoot = max(time_overshoot, *(f.duration * f.time_base for f in frame.values()))                        
                        if logger.isEnabledFor(logging.INFO):
                            logger.info(f"{container}: Overshoot {time_overshoot}secs, rewinding")
                        yield from av_sample_frames(
                            container,
                            interval=interval,
                            streams=streams,
                            _seek_offset=_seek_offset + (-time_overshoot),
                        )
                        return
                    status = "emitting"
                    yield from deferred_frames
                    deferred_frames.clear()
            case "emitting":
                if frame_interval_pointwise.is_left_of(interval):
                    continue
                if frame_interval_pointwise.is_right_of(interval):
                    break                
                yield frame_interval, frame
            
    yield from deferred_frames
    deferred_frames.clear()
