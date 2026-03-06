# SPDX-License-Identifier: Apache-2.0

import warnings
import collections

# TODO
import av
import av.container
import PIL.Image
import numpy
import mimeparse
from mpds_legacy.handlers.base import Unsupported, UnsupportedType, ProtoHandler


class VideoHandler(ProtoHandler):
    # TODO
    supported_data_types = [
        "video/*",
        # "image/*",
    ]

    # TODO
    def resolve_codec(
        self, 
        data_type: str, 
        container: av.container.Container | None = None,
    ):
        match mimeparse.parse_mime_type(data_type):
            case "video", "*" | "" | None, _:
                match container:
                    case av.container.OutputContainer():
                        return container.default_video_codec, {}
                    case _:
                        # TODO warn
                        warnings.warn(
                            f"{self}: refusing to handle generic video type {data_type!r} "
                            f"due to unsupported container passed: {container}"
                        )
                # TODO
                return UnsupportedType()
            case "video", "h264", _:
                return "h264", {}
            case "video", "h265", _:
                return "hevc", {}
            case unknown:
                raise NotImplementedError(f"TODO {data_type}: {unknown}")
        return UnsupportedType()

    def save(self, data: ..., data_type: str):
        frame = Unsupported
        match data:
            case PIL.Image.Image() as image:
                frame = av.VideoFrame.from_image(image)
            case _:
                # TODO
                frame = av.VideoFrame.from_ndarray(data, channel_last=True)
        return frame
    
    def load(self, data_encoded: av.VideoFrame, data_type: str):
        # TODO
        return data_encoded.to_image()