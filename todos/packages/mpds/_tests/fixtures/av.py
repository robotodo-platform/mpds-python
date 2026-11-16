import io
import fractions

import av
import av.stream
import numpy
import pytest


def av_generate_tricky_codec_config(
    codec_name: str,
    existing_options: dict = dict(),
):
    match codec_name:
        case "ffv1":
            # FFV1 is intra-only, so this does NOT emulate long-GOP/B-frame
            # seek overshoot. It only makes the bitstream a bit more complex.
            return "ffv1", {
                "coder": "range_tab",
                "context": "1",
                "g": "32",
                # NOTE disable to catch any frame corruption bugs
                "slicecrc": "0",
                "slices": "16",
                **existing_options,
            }

        case "h264" | "libx264":
            return "libx264", {
                **existing_options,
                "x264-params": (
                    "keyint=60:"
                    "min-keyint=60:"
                    "scenecut=0:"
                    "bframes=16:"
                    f"""{existing_options.get("x264-params", "")}"""
                ),
            }

        case "hevc" | "libx265":
            return "libx265", {
                **existing_options,
                # NOTE seealso https://x265.readthedocs.io/en/stable/cli.html
                "x265-params": (
                    "keyint=60:"
                    "min-keyint=60:"
                    "scenecut=0:"
                    "bframes=16:"
                    "b-adapt=0:"
                    f"""{existing_options.get("x265-params", "")}"""
                ),
            }

        case _ as _unsupported:
            raise ValueError(f"Unsupported codec: {_unsupported}")


def av_generate_mp4_multistream_rand_fps(resource: ... = None):
    if resource is None:
        resource = io.BytesIO()

    # TODO paramize
    rng = numpy.random.default_rng(seed=42)

    container = av.open(resource, format="mp4", mode="w")

    for _ in range(6):
        for codec_name in ("h264", "hevc"):
            codec, options = av_generate_tricky_codec_config(codec_name)
            stream = container.add_stream(codec, options=options)
            assert isinstance(stream, av.VideoStream)
            # TODO FIXME av1 currently requires >64
            stream.height = 16
            stream.width = 16
            stream.codec_context.time_base = fractions.Fraction(1, int(rng.integers(20, 200)))
    for _ in range(3):
        stream = container.add_data_stream("bin_data")
        stream.time_base = fractions.Fraction(1, int(rng.integers(20, 2000)))

    timestamp_generator = iter(numpy.sort(rng.uniform(low=0.0, high=120.0, size=1_000)))

    while True:
        should_stop = False

        for stream in container.streams:
            try:
                timestamp = next(timestamp_generator)
            except StopIteration:
                should_stop = True
                break

            match stream:
                case av.VideoStream():
                    frame = av.VideoFrame.from_ndarray(
                        rng.integers(
                            0, 256,
                            size=(stream.height, stream.width, 3),
                            dtype=numpy.uint8,
                        ),
                        format="rgb24",
                        channel_last=True,
                    )
                    frame.time_base = stream.codec_context.time_base
                    frame.pts = timestamp / frame.time_base
                    
                    for packet in stream.encode(frame.reformat(format=stream.format, threads=1)):
                        container.mux(packet)

                case av.stream.DataStream():
                    packet = av.Packet(rng.bytes(int(rng.integers(10, 200))))
                    packet.stream = stream
                    packet.time_base = stream.time_base
                    packet.pts = timestamp / packet.time_base
                    # NOTE must be specified or deprecation warnings may result
                    packet.dts = packet.pts

                    container.mux(packet)

                case _:
                    raise NotImplementedError
                
        if should_stop:
            break

    for stream in container.streams:
        match stream:
            case av.AudioStream() | av.VideoStream():
                for packet in stream.encode():
                    container.mux(packet)

    container.close()

    return resource


@pytest.fixture
def av_mp4_multistream_rand_fps():
    return av_generate_mp4_multistream_rand_fps()
