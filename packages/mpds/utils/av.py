# SPDX-License-Identifier: Apache-2.0

import dataclasses
import fractions
from typing import Iterable

import av
import av.container
import av.error
import av.stream
import av.frame
import av.logging
from mpds.utils.time_queue import TimeFrameQueue


AVTimeLike = int | float | fractions.Fraction


def av_is_video_format_equal(format0: av.VideoFormat, format1: av.VideoFormat):
    return all((
        format0.name == format1.name,
        format0.width == format1.width,
        format0.height == format1.height,
    ))


def av_compute_num_reordering_frames(
    stream: av.stream.Stream,
):
    cc = stream.codec_context
    match cc:
        case av.VideoCodecContext():
            pass
        case _:
            return None

    reorder_frames = int(cc.has_b_frames or 0) + cc.max_b_frames

    thread_type = getattr(cc.thread_type, "name", str(cc.thread_type))
    if thread_type == "FRAME":
        thread_frames = int(getattr(cc, "thread_count", 1) or 1)
    else:
        thread_frames = 0

    total_frames = reorder_frames + thread_frames
    return total_frames


@dataclasses.dataclass
class _AVIterPendingItem:
    value: dict[av.stream.Stream, av.Packet | av.frame.Frame] \
        = dataclasses.field(default_factory=dict)
    num_reordered_frames: int = 0


# TODO testing
def av_iter_frames_unbounded(
    container: av.container.InputContainer, 
    streams: Iterable[av.stream.Stream] | None = None, 
    # TODO
    time: AVTimeLike | None = None, 
):
    def _iter_frames_impl(
        container: av.container.InputContainer, 
        streams: Iterable[av.stream.Stream] | None = None,
    ):
        for packet in container.demux(
            *(streams if streams is not None else []),
        ):
            stream = packet.stream
            match stream:
                case av.VideoStream():
                    try:
                        for frame in packet.decode():
                            assert isinstance(frame, av.VideoFrame)
                            yield stream, frame
                    except av.error.EOFError:
                        pass
                case av.AudioStream():
                    # TODO !!!
                    ...
                case av.stream.DataStream():
                    yield stream, packet
                case _:
                    # TODO
                    pass        

    match container:
        case av.container.InputContainer():
            pass
        case av.container.OutputContainer():
            raise NotImplementedError(
                f"AV container opened as write-only: {container!r}"
            )
        case unknown:
            raise ValueError(f"Impossible: {unknown}")
        
    # TODO not accurate??
    # TODO not thread safe use thread lock
    if time is not None:
        container.seek(int(time) * av.time_base, backward=True, any_frame=False)

    if streams is None:
        streams = set(container.streams)
    streams = set(streams)

    # TODO
    num_reordered_frames_max = 0
    for stream in streams:
        num_reordered_frames_max += (
            av_compute_num_reordering_frames(stream)
            or
            0
        )

    frame_datas_pending = TimeFrameQueue[fractions.Fraction, _AVIterPendingItem](
        default_factory=_AVIterPendingItem,
    )

    for stream, frame in _iter_frames_impl(container, streams=streams):
        # TODO
        if frame.pts is None:
            continue
        if frame.time_base is None:
            # TODO
            raise NotImplementedError("TODO")
        
        frame_time = frame.pts * frame.time_base
        if time is not None:
            if frame_time < time:
                continue

        frame_datas_pending[frame_time].value[stream] = frame

        def done_key(time: fractions.Fraction, data: _AVIterPendingItem):
            if data.value.keys() == streams:
                return True
            if data.num_reordered_frames > num_reordered_frames_max:
                return True
            if frame_time - time > 0:
                data.num_reordered_frames += 1
            return False
        result = frame_datas_pending.pop(done_key=done_key)
        if result is not None:
            # TODO
            result_time, result_data = result
            yield result_time, result_data.value

    # NOTE drain pending frames
    while len(frame_datas_pending) > 0:
        result_time, result_data = frame_datas_pending.pop()
        yield result_time, result_data.value


def av_iter_frames(
    container: av.container.InputContainer, 
    streams: Iterable[av.stream.Stream] | None = None, 
    time: AVTimeLike | None = None, 
    duration: AVTimeLike | None = None,
):
    initial_time = None

    for frame_time, frames_per_stream in av_iter_frames_unbounded(
        container=container,
        streams=streams,
        time=time,
    ):
        if initial_time is None:
            initial_time = (
                time
                if time is not None else
                frame_time
            )

        # TODO
        if (
            initial_time is not None
            and duration is not None
        ):
            if frame_time - initial_time >= duration:
                break

        yield frame_time, frames_per_stream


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
                        case "libx264":
                            stream.options["x264-params"] = str.join(
                                ":", 
                                [
                                    f"log-level={x26x_log_level}",
                                    str(stream.options.get("x264-params") or ""),
                                ],
                            )
                        case "libx265":
                            stream.options["x265-params"] = str.join(
                                ":", 
                                [
                                    f"log-level={x26x_log_level}",
                                    str(stream.options.get("x265-params") or ""),
                                ],
                            )
