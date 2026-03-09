# SPDX-License-Identifier: Apache-2.0

import av
import av.stream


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