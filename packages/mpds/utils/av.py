# SPDX-License-Identifier: Apache-2.0

import os
import dataclasses
import fractions
import warnings
import logging
import time
from typing import Iterable

import av
import av.container
import av.error
import av.stream
import av.frame
import av.logging
from mpds.utils.time_queue import TimeFrameQueue


logger = logging.getLogger(__name__)
if logger.isEnabledFor(logging.INFO):
    logger.info("Logging enabled")


AVTimeLike = int | float | fractions.Fraction


def av_ensure_codec_log_level(
    stream: av.stream.Stream,
    log_level: int | None = None,
):
    if log_level is None:
        log_level = av.logging.get_level()

    match stream:
        case av.VideoStream():
            match stream.codec.name:
                case "libx264" | "libx265" as codec_name:
                    x26x_log_level = "none"
                    match log_level:
                        case None:
                            x26x_log_level = "none"
                        case av.logging.ERROR:
                            x26x_log_level = "error"
                        case av.logging.WARNING:
                            x26x_log_level = "warning"
                        case av.logging.INFO:
                            x26x_log_level = "info"
                        case av.logging.DEBUG:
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


def av_get_time_range(
    streams: Iterable[av.stream.Stream],
):
    time_min = min(
        (
            stream.start_time * stream.time_base
            for stream in streams
            if stream.start_time is not None and stream.time_base is not None
        ),
        default=None,
    )

    time_max = max(
        (
            stream.duration * stream.time_base
            for stream in streams
            if stream.duration is not None and stream.time_base is not None
        ),
        default=None,
    )

    return (time_min, time_max)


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
            # TODO
            if not codec_context.thread_count:
                if (cpu_count := os.cpu_count()) is not None:
                    num_thread_frames = cpu_count * 2
            else:
                num_thread_frames = codec_context.thread_count * 2

    return num_b_frames + num_thread_frames


def av_seek_and_flush(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    # TODO
    time: AVTimeLike | None = None,
):
    if time is None:
        return

    if streams is None:
        streams = container.streams

    # TODO NOTE not accurate
    # TODO NOTE not thread safe use thread lock
    container.seek(int(time * av.time_base), backward=True, any_frame=False)
    for stream in streams:
        if stream.codec_context is None:
            continue
        stream.codec_context.flush_buffers()
    if logger.isEnabledFor(logging.INFO):
        logger.info(f"{container}: Seeked to ~{time}secs")


def av_iter_frames_maybe_unordered(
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
                        # TODO
                        pass
                    break
            case av.stream.DataStream():
                yield stream, packet


def av_iter_frames_timed_maybe_unordered(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    # TODO full interval?
    # time_interval: Interval | None = None,
    # TODO
    time: AVTimeLike | None = None,
):
    def _clip_time(time: AVTimeLike, stream: av.stream.Stream):
        time_min, time_max = av_get_time_range(streams=[stream])
        if time_min is not None: 
            time = max(time, time_min)
        # TODO
        # if time_max is not None:
        #     time = min(time, time_max)
        return time

    if streams is None:
        streams = container.streams

    time_cursor = time
    is_time_reachable = False

    av_seek_and_flush(
        container,
        streams=streams,
        time=time,
    )

    target_time_per_stream = {
        stream: (
            _clip_time(time, stream=stream) 
            if time is not None else None
        )
        for stream in streams
    }

    while not is_time_reachable:
        frame_time_overshoot_per_stream = dict[av.stream.Stream, AVTimeLike]()

        for stream, frame in av_iter_frames_maybe_unordered(
            container, streams=streams
        ):
            # TODO
            if frame.pts is None:
                continue
            if frame.time_base is None:
                # TODO
                raise NotImplementedError("TODO")

            frame_time_target = target_time_per_stream[stream]
            frame_time = frame.pts * frame.time_base
            
            if frame_time_target is None:
                is_time_reachable = True
            else:
                frame_time_overshoot = frame_time - frame_time_target

                # TODO
                if not is_time_reachable:
                    if stream not in frame_time_overshoot_per_stream:
                        frame_time_overshoot_per_stream[stream] = (
                            frame_time_overshoot
                        )
                        # TODO necesito?
                        if frame.duration is not None and frame.time_base is not None:
                            if frame_time_overshoot_per_stream[stream] > 0:
                                frame_time_overshoot_per_stream[stream] = max(
                                    frame_time_overshoot_per_stream[stream],
                                    frame.duration * frame.time_base,
                                )

                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            f"{stream}: "
                            f"Seeking, overshoot {frame_time_overshoot}secs "
                            f"(current time - target time = {frame_time} - {frame_time_target})"
                        )

                    if frame_time_overshoot_per_stream.keys() == streams:
                        if logger.isEnabledFor(logging.INFO):
                            logger.info(
                                f"{container}: "
                                f"Seeking, periodic overshoot stats complete: "
                                f"{frame_time_overshoot_per_stream}"
                            )

                        time_backoff = max(
                            frame_time_overshoot_per_stream.values(), default=0
                        )

                        if time_backoff > 0:
                            assert time_cursor is not None
                            time_cursor -= time_backoff
                            if logger.isEnabledFor(logging.INFO):
                                logger.info(
                                    f"{container}: "
                                    f"Seeking, backtrack {time_backoff}secs to {time_cursor}secs"
                                )
                            av_seek_and_flush(
                                container,
                                streams=streams,
                                time=time_cursor,
                            )
                            # NOTE retry
                            break

                        is_time_reachable = True
                        if logger.isEnabledFor(logging.INFO):
                            logger.info(
                                f"{container}: "
                                f"Seeking complete, ready to emit frames"
                            )

                if frame_time_overshoot < 0:
                    continue

            # TODO
            may_frame_repeat = not is_time_reachable

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Emitting frame from stream {stream}: {frame}")
            yield stream, frame, may_frame_repeat


@dataclasses.dataclass(slots=True)
class _AVIterPendingItem:
    value: dict[av.stream.Stream, av.Packet | av.frame.Frame] = (
        dataclasses.field(default_factory=dict)
    )
    num_reordered_frames: int = 0


# TODO testing
def av_iter_frames(
    container: av.container.InputContainer,
    streams: Iterable[av.stream.Stream] | None = None,
    # TODO full interval?
    time: AVTimeLike | None = None,
    duration: AVTimeLike | None = None,
    inclusive: tuple[bool, bool] = (True, False),
):
    match container:
        case av.container.InputContainer():
            pass
        case av.container.OutputContainer():
            raise NotImplementedError(
                f"AV container opened as write-only: {container!r}"
            )
        case unknown:
            raise ValueError(f"Impossible: {unknown}")

    if streams is None:
        streams = set(container.streams)
    streams = set(streams)

    # TODO
    num_reordered_frames_max = 0
    for stream in streams:
        num_reordered_frames_max += (
            av_compute_num_reordering_frames(stream) or 0
        )

    frame_datas_pending = TimeFrameQueue[
        fractions.Fraction, _AVIterPendingItem
    ](
        default_factory=_AVIterPendingItem,
    )

    initial_time: AVTimeLike | None = None
    end_time: AVTimeLike | None = None

    for stream, frame, may_frame_repeat in av_iter_frames_timed_maybe_unordered(
        container, 
        streams=streams, 
        time=time,
    ):
        # TODO
        if frame.pts is None:
            continue
        if frame.time_base is None:
            # TODO
            raise NotImplementedError("TODO")

        frame_time = frame.pts * frame.time_base
        
        # TODO
        if initial_time is None:
            initial_time = time if time is not None else frame_time
        if end_time is None:
            if duration is not None:
                end_time = initial_time + duration

        # TODO Interval(initial_time, end_time, inclusive=inclusive).contains(frame_time)
        if not inclusive[0]:
            if frame_time <= initial_time:
                continue
        else:
            # NOTE av_iter_frames_unbounded already guarantees inclusive initial time
            pass

        if end_time is not None:
            if not inclusive[1]:
                if frame_time >= end_time:
                    continue
            else:
                if frame_time > end_time:
                    continue

        pending_item = frame_datas_pending[frame_time]
        pending_item.value[stream] = frame
        if may_frame_repeat:
            pending_item.num_reordered_frames -= 1

        def _done_func(
            pending_time: fractions.Fraction,
            pending_data: _AVIterPendingItem,
        ):
            if pending_data.value.keys() == streams:
                return True
            # TODO
            # if pending_data.num_reordered_frames > num_reordered_frames_max:
            if len(frame_datas_pending) > num_reordered_frames_max:
                # TODO better msg; or necessary?
                warnings.warn(
                    f"{container}: At least one frame exceeded the maximum "
                    f"reordering limit ({num_reordered_frames_max}). "
                    f"Expect increased memory usage or OOM. "
                    f"Check container for long GOPs and large B-frame intervals. "
                    f"For details (e.g. exact timestamps and frames), enable info logging" # TODO show how
                )
                if logger.isEnabledFor(logging.INFO):
                    logger.warning(
                        f"{container}: Frame reordering limit exceeded "
                        # TODO
                        # f"({pending_data.num_reordered_frames} > {num_reordered_frames_max}, "
                        # f"queue length {len(frame_datas_pending)}) "
                        f"({len(frame_datas_pending)} > {num_reordered_frames_max}) "
                        f"for data at {pending_time}secs: {pending_data}"
                    )
                # TODO rm?
                # return True
                pass
            # TODO rm
            # if frame_time - pending_time > 0:
            #     pending_data.num_reordered_frames += 1
            return False

        result = frame_datas_pending.pop(done_func=_done_func)
        if result is not None:
            # TODO
            result_time, result_data = result

            # TODO end_time > interval
            if end_time is not None:
                if not inclusive[1]:
                    if result_time >= end_time:
                        break
                else:
                    if result_time > end_time:
                        break

            yield result_time, result_data.value

    # NOTE drain pending frames
    while len(frame_datas_pending) > 0:
        result = frame_datas_pending.pop()
        if result is None:
            raise RuntimeError("Impossible")
        result_time, result_data = result
        yield result_time, result_data.value
