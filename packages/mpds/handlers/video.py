# SPDX-License-Identifier: Apache-2.0

import av
import av.container
import numpy
import mimeparse
from mpds.handlers.base import Unsupported, UnsupportedType, ProtoMPHandler

try:
    from PIL.Image import Image as _PILImage
except ImportError:
    _PILImage = None


# TODO allow av.VideoFrame, _PILImage, numpy.ndarray
class MPImage:
    __slots__ = ["_av_frame"]

    def __init__(self, _av_frame: av.VideoFrame):
        self._av_frame = _av_frame

    def __array__(self, dtype=None, copy=None):
        return numpy.array(
            # TODO FIXME handle diff pixel formats!!!!!
            # TODO NOTE threads perf regression
            # TODO FIXME av>=17 defaults to multithread which causes perf regression; set to threads=1 by default as workaround
            self._av_frame.to_ndarray(format="rgb24", channel_last=True, threads=1),
            dtype=dtype,
            copy=copy if copy is not None else True,
        )


class MPVideoHandler(ProtoMPHandler):
    supported_data_types = [
        "video/*",
        # TODO add support for this
        # "image/*",
    ]

    # TODO raise error if param unknown
    def resolve_codec(
        self,
        data_type: str,
        container: av.container.Container | None = None,
    ):
        codec_name = None
        codec_options = dict()

        def _handle_common_mime_options(options: dict):
            if "crf" in options:
                codec_options["crf"] = options["crf"]

            # TODO FIXME implement
            if "pixel-format" in options:
                # TODO "pix_fmt"
                raise NotImplementedError

            if "gop-min" in options:
                codec_options["keyint_min"] = options["gop-min"]
            
            if "gop-max" in options:
                codec_options["g"] = options["gop-max"]

        match mimeparse.parse_mime_type(data_type):
            case "video", "*" | "" | None, options:
                match container:
                    case av.container.OutputContainer():
                        codec_name = container.default_video_codec
                    case _:
                        raise RuntimeError(
                            f"{self}: refusing to handle generic video type {data_type!r} "
                            f"due to unsupported container passed: {container}"
                        )
                _handle_common_mime_options(options)

            case "video", "av1", options:
                codec_name = "av1"
                _handle_common_mime_options(options)

            case "video", "ffv1", options:
                codec_name = "ffv1"                  
                _handle_common_mime_options(options)

            case "video", "h264", options:
                codec_name = "h264"
                _handle_common_mime_options(options)
                
            case "video", "h265", options:
                codec_name = "hevc"
                _handle_common_mime_options(options)
                match options.get("lossless", None):
                    case None:
                        pass
                    case "true": 
                        # TODO support other encoders
                        codec_name = "libx265"
                        codec_options["x265-params"] = "lossless=1"
                    case "false":
                        pass
                    case _unknown:
                        raise ValueError(f"Invalid `lossless` option value in {data_type!r}: {_unknown}")
                    
            # TODO not supported by upstream pyav yet
            # case "video", "h266", options:
            #     codec_name = "vvc"
            #     if "crf" in options:
            #         codec_options["crf"] = options["crf"]

            case _:
                return UnsupportedType(f"Unknown/unsupported video data type: {data_type!r}")

        return codec_name, codec_options

    def save(self, data, data_type):
        frame = Unsupported
        if _PILImage is not None:
            match data:
                case _PILImage() as image:
                    # TODO FIXME perf: pyav round-trips to rgb
                    return av.VideoFrame.from_image(image)

        # TODO better way to handle this?
        tensor = numpy.asarray(data)
        *_n, _height, _width, n_channels = tensor.shape
        match n_channels, tensor.dtype:
            case 1, numpy.uint8:
                frame = av.VideoFrame.from_ndarray(
                    tensor,
                    format="gray8",
                    channel_last=True,
                )
            case 3, numpy.uint8:
                frame = av.VideoFrame.from_ndarray(
                    tensor,
                    format="rgb24",
                    channel_last=True,
                )
            case _:
                raise NotImplementedError(
                    f"Failed to infer pixel format from image tensor, "
                    f"check shape ({tensor.shape}) and dtype ({tensor.dtype}): {tensor}"
                )
            
        return frame

    def load(self, data_encoded, data_type: str):
        # TODO FIXME using this results in higher mem usage; investigate
        return MPImage(_av_frame=data_encoded)
        # assert isinstance(data_encoded, av.VideoFrame), data_encoded
        # return data_encoded.to_ndarray(format="rgb24", channel_last=True)
        # # TODO FIXME perf: this is very slow
        # # TODO FIXME pyav round-trips to rgb
        # return data_encoded.to_image()

    def save_many(self, data, data_type):
        result = []
        for item in data:
            item_encoded = self.save(item, data_type=data_type)
            match item_encoded:
                case UnsupportedType():
                    return Unsupported
                case _:
                    result.append(item_encoded)
        return result

    def load_many(self, data_encoded, data_type):
        result = []
        for item_encoded in data_encoded:
            item = self.load(item_encoded, data_type=data_type)
            match item:
                case UnsupportedType():
                    return Unsupported
                case _:
                    result.append(item)
        return result
