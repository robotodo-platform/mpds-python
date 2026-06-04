# SPDX-License-Identifier: Apache-2.0

import collections
import itertools
from typing import Collection

import pytest
import av
import av.frame
from mpds._utils.av import AVContainerPool, av_container_pool_iter_frames
from mpds._utils.interval import Interval
from mpds._tests.fixtures.av import av_generate_mp4_multistream_rand_fps

# TODO rm when upstream fixed
import av.logging
av.logging.set_level(None)
# av.logging.set_level(av.logging.DEBUG)


class FrameFingerprint:
    def __init__(
        self, 
        stream_id: int | None,
        av_frame: av.frame.Frame | av.Packet,
    ):
        self._stream_id = stream_id
        self._av_frame = av_frame

    def __repr__(self):
        return rf"<{self.__class__.__name__} stream:{self.stream_id} time:{float(self.timestamp)} payload:{hash(self.payload)}>"
    
    def __eq__(self, other: "FrameFingerprint"):
        return (
            (self.stream_id, self.timestamp, self.payload) 
            == (self.stream_id, other.timestamp, other.payload)
        )
    
    def __hash__(self):
        return hash((self.stream_id, self.timestamp, self.payload))

    @property
    def stream_id(self):
        return self._stream_id

    @property
    def timestamp(self):
        assert self._av_frame.pts is not None
        assert self._av_frame.time_base is not None
        return self._av_frame.pts * self._av_frame.time_base

    @property
    def payload(self):
        match self._av_frame:
            case av.VideoFrame():
                # TODO this does not incl shape
                return (
                    self._av_frame
                    .to_ndarray(format="rgb24")
                    .tobytes(order="C")
                )
            case av.AudioFrame():
                return (
                    self._av_frame
                    .to_ndarray()
                    .tobytes(order="C")
                )
            case av.Packet():
                return bytes(self._av_frame)
            case _:
                raise NotImplementedError


# TODO FIXME typing
def av_container_pool_iter_frames_ref_impl(
    container: ...,
    streams: Collection[int] | None = None,
    time_range: Interval | None = None,
):
    av_container = container

    av_streams = av_container.streams
    if streams is not None:
        av_streams = [
            # TODO FIXME stream id <-> stream converter
            av_container.streams[stream]
            for stream in streams
        ]

    frames_by_stream = collections.defaultdict[int, list[av.frame.Frame | av.Packet]](list)

    for av_packet in av_container.demux(*av_streams):
        match av_packet.stream.type:
            case "data":
                av_frames = [av_packet]
            case "audio" | "video":
                av_frames = av_packet.decode()
            case _:
                raise NotImplementedError
        frames_by_stream[av_packet.stream.index].extend(av_frames)

    for _stream, _av_frames in frames_by_stream.items():
        _av_stream = av_container.streams[_stream]
        for _av_frame_curr, _av_frame_next in (
            itertools.pairwise(
                itertools.chain(
                    (f for f in _av_frames if f.pts is not None), 
                    [None],
                )
            )
        ):
            assert _av_frame_curr is not None
            _time_curr = _av_frame_curr.pts * _av_frame_curr.time_base
            _av_frame_interval = (
                Interval(
                    begin=_time_curr,
                    end=(_av_frame_next.pts * _av_frame_next.time_base),
                    inclusive=(True, False),
                )
                if _av_frame_next is not None else
                Interval(
                    begin=_time_curr,
                    end=((_av_stream.start_time + _av_stream.duration) * _av_stream.time_base),
                    inclusive=(True, True),
                )
            )
            if time_range is not None:
                if not time_range.intersects(_av_frame_interval):
                    continue
            yield _stream, _av_frame_curr
    

@pytest.mark.parametrize(
    "resource_factory",
    [av_generate_mp4_multistream_rand_fps],
)
@pytest.mark.parametrize(
    "time_ranges", 
    [
        [None],
        [Interval(-10, -1)],
        [Interval(0, 10.05)],
        [Interval(1e-6, 10.05)],
        [Interval(1/3, 2/3)],
        [Interval(4/3, 1e6)],
        [Interval(1/3, 2/3), None, Interval(4/3, 1e6)],
    ],
)
def test_av_container_pool_iter_frames(
    resource_factory: ...,
    time_ranges: list[Interval | None],
):
    resource = resource_factory()
    streams = None
    
    for time_range in time_ranges:
        results_expected = [
            FrameFingerprint(_stream, _frame)
            for _stream, _frame in av_container_pool_iter_frames_ref_impl(
                av.open(resource, format="mp4", mode="r"), 
                streams=streams, 
                time_range=time_range,
            )
        ]
        results = [
            FrameFingerprint(_stream, _frame)
            for _stream, _frame in av_container_pool_iter_frames(
                AVContainerPool(resource, format="mp4", mode="r"), 
                stream_keys=streams, 
                time_range=time_range,
            )
        ]

        def _compute_fingerprint_order(fingerprint: FrameFingerprint):
            return (fingerprint.stream_id, fingerprint.timestamp)

        assert (
            sorted(results, key=_compute_fingerprint_order)
            == sorted(results_expected, key=_compute_fingerprint_order)
        )

