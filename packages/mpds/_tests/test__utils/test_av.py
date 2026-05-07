# SPDX-License-Identifier: Apache-2.0

import io

import pytest
import av
import numpy
from mpds._utils.av import (
    av_is_video_format_equal,
    av_compute_num_reordering_frames,
)


def test_av_is_video_format_equal():
    assert av_is_video_format_equal(
        av.VideoFormat("rgb24", width=10, height=10),
        av.VideoFormat("rgb24", width=10, height=10),
    )
    assert not av_is_video_format_equal(
        av.VideoFormat("rgb24", width=10, height=10),
        av.VideoFormat("bgr0", width=10, height=10),
    )
    assert not av_is_video_format_equal(
        av.VideoFormat("rgb24", width=10, height=10),
        av.VideoFormat("rgb24", width=20, height=10),
    )
    assert not av_is_video_format_equal(
        av.VideoFormat("rgb24", width=10, height=10),
        av.VideoFormat("rgb24", width=10, height=20),
    )


def test_av_compute_num_reordering_frames():
    buffer = io.BytesIO()
    container = av.open(buffer, format="mp4", mode="w")
    stream = container.add_stream(
        "libx265",
        options={
            "x265-params": (
                "keyint=60:min-keyint=60:scenecut=0:bframes=16:b-adapt=0:"
            )
        },
    )
    assert isinstance(stream, av.VideoStream)
    stream.width = 480
    stream.height = 320
    for _ in range(100):
        frame = av.VideoFrame.from_ndarray(
            numpy.empty((stream.height, stream.width, 3), dtype=numpy.uint8),
            format="rgb24",
        )
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    buffer.seek(0)
    container = av.open(buffer, mode="r")
    # TODO
    # assert av_compute_num_reordering_frames(container.streams[0]) >= 16
    num_reordering_frames = av_compute_num_reordering_frames(container.streams[0]) 
    assert num_reordering_frames is not None
    assert num_reordering_frames > 0


# TODO FIXME
@pytest.mark.skip(reason="not implemented yet")
def test_av_sample_frames():
    ...
