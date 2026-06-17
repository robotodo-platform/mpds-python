# SPDX-License-Identifier: Apache-2.0

import fractions
import io

import av
import av.stream
import av.frame
import av.container
import mimeparse
import numpy
from mpds.handlers.base import (
    MPFeatureMetadata,
    MPDataUnsupported, 
    ProtoMPHandler,
)


class MPNumpyTensorHandler(ProtoMPHandler):
    @classmethod
    def supports(cls, metadata: MPFeatureMetadata) -> bool:
        fitness, _ = mimeparse.quality_and_fitness_parsed(
            metadata["type"],
            [
                ("application", "x-npy", {"q": "1"}),
            ],
        )
        if fitness <= 0.0:
            return False
        return True
    
    def __init__(self, metadata: MPFeatureMetadata):
        self._metadata = metadata

    def create_av_stream(
        self,
        container: av.container.Container,
    ):
        match container:
            case av.container.InputContainer():
                return
            case av.container.OutputContainer():
                pass
            case _unknown:
                raise ValueError(_unknown)

        metadata = self._metadata

        _mime_type, _mime_subtype, _mime_options = mimeparse.parse_mime_type(metadata["type"])
        if len(_mime_options) > 0:
            # TODO better msg
            raise ValueError("Unexpected parameters", metadata["type"])

        codec_name = "bin_data"
        codec_options = dict()

        # TODO
        if "ffmpeg.encoder_name" in metadata:
            codec_name = metadata["ffmpeg.encoder_name"]
            
        # TODO
        if "ffmpeg.encoder_options" in metadata:
            codec_options.update(
                metadata["ffmpeg.encoder_options"]
            )

        time_base = None
        if "time_base" in metadata:
            time_base = fractions.Fraction(metadata["time_base"])

        stream = container.add_data_stream(
            codec_name=codec_name,
            options=codec_options,
        )

        stream.time_base = time_base

        return stream
    
    def init_av_stream(
        self,
        stream: av.stream.Stream, 
        frame: av.frame.Frame | av.Packet | None,
    ):
        return True

    def save(self, data: ...):
        buffer = io.BytesIO()
        numpy.save(buffer, data)
        return av.Packet(buffer.getbuffer())

    def load(self, data_saved: ...):
        assert isinstance(data_saved, av.Packet), data_saved
        buffer = io.BytesIO(memoryview(data_saved))
        return numpy.load(buffer)