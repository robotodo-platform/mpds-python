# SPDX-License-Identifier: Apache-2.0

import io

import pytest
import av
import numpy
from mpds._utils.av import (
    av_is_video_format_equal,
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


# TODO FIXME
@pytest.mark.skip(reason="not implemented yet")
def test_av_sample_frames():
    ...
