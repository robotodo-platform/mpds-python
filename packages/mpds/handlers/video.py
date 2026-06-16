# SPDX-License-Identifier: Apache-2.0

import fractions
import warnings
from typing import Any, Callable, NamedTuple, Mapping

import bidict
import av.stream
import av.frame
import av.codec
import av.container
import mimeparse
from mpds._utils.av import AVFormatLoss, AVInterpolation
import numpy.typing
# TODO rm
# try:
#     from PIL.Image import Image as _PILImage
# except ImportError:
#     _PILImage = None

from mpds.data.image import MPImageMode, ProtoMPImage, MPImage
from mpds.dataset.base import MPFeatureMetadata
from mpds.handlers.base import MaybeAVFrame, ProtoMPHandler, MPDataUnsupported


class MPVideoHandler(ProtoMPHandler[ProtoMPImage]):
    @classmethod
    def supports(cls, metadata: MPFeatureMetadata) -> bool:
        fitness, _ = mimeparse.quality_and_fitness_parsed(
            metadata["type"],
            [
                ("video", "*", {"q": "1"}),
                # TODO add support for this
                # ("image", "*", {"q": "1"}),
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
            
        codec_name = None
        codec_options = dict()

        # TODO
        if "ffmpeg/codec_name" in metadata:
            codec_name = metadata["ffmpeg/codec_name"]
            
        # TODO
        if "ffmpeg/codec_options" in metadata:
            assert isinstance(metadata["ffmpeg/codec_options"], Mapping)
            codec_options.update(
                metadata["ffmpeg/codec_options"]
            )

        _mime_type, _mime_subtype, _mime_options = mimeparse.parse_mime_type(metadata["type"])
        _unknown_mime_options = dict(_mime_options)

        def _handle_mime_option(key: str, default_value: ...):
            _unknown_mime_options.pop(key, None)
            return _mime_options.get(key, default_value)
    
        def _handle_common_mime_options():
            if "crf" in _mime_options:
                codec_options["crf"] = _mime_options["crf"]

            if "lossless" in _mime_options:
                pass

            # TODO FIXME implement
            if "pixel-format" in _mime_options:
                # TODO "pix_fmt"
                raise NotImplementedError

            if "gop-min" in _mime_options:
                codec_options["keyint_min"] = _mime_options["gop-min"]
            
            if "gop-max" in _mime_options:
                codec_options["g"] = _mime_options["gop-max"]

        def _handle_unknown_mime_option():
            if len(_unknown_mime_options) == 0:
                return
            # TODO better msg
            raise ValueError("Unexpected parameters", _unknown_mime_options, metadata["type"])

        match (_mime_type, _mime_subtype):
            # TODO link to spec
            case "video", "*" | "" | None:
                match _handle_mime_option("lossless", "false"):
                    case "true":
                        _mime_subtype = "ffv1"
                    case "false":
                        _mime_subtype = "h264"
                    case _unknown:
                        raise ValueError(_unknown)

        match (_mime_type, _mime_subtype):
            case "video", "av1":
                codec_name = "av1"
                _handle_common_mime_options()
                match _handle_mime_option("lossless", "false"):
                    case "true": 
                        # TODO impl
                        raise NotImplementedError
                    case "false":
                        pass
                    case _unknown:
                        raise ValueError(_unknown)
                    
            case "video", "ffv1":
                codec_name = "ffv1"                  
                _handle_common_mime_options()
                match _handle_mime_option("lossless", "false"):
                    case "true": 
                        pass
                    case "false":
                        pass
                    case _unknown:
                        raise ValueError(_unknown)

            case "video", "h264":
                codec_name = "h264"
                _handle_common_mime_options()
                match _handle_mime_option("lossless", "false"):
                    case "true": 
                        # TODO impl
                        raise NotImplementedError
                    case "false":
                        pass
                    case _unknown:
                        raise ValueError(_unknown)

            case "video", "h265":
                codec_name = "hevc"
                _handle_common_mime_options()
                match _handle_mime_option("lossless", "false"):
                    case "true": 
                        # TODO FIXME currently not bitexact due to libx265???
                        raise NotImplementedError("TODO")
                        # TODO warn on override
                        # TODO support other encoders
                        codec_name = "libx265"
                        _x265_params = [
                            _x265_param
                            for _x265_param in str.split(
                                codec_options.get("x265-params", ""), ":",
                            )
                            if _x265_param
                        ]
                        codec_options["x265-params"] = str.join(
                            ":", [*_x265_params, "lossless=1"]
                        )
                    case "false":
                        pass
                    case _unknown:
                        raise ValueError(_unknown)
                    
            case _unknown:
                raise MPDataUnsupported(f"Unknown/unsupported: {_unknown!r}")

        _handle_unknown_mime_option()

        time_base = None
        if "time_base" in metadata:
            time_base = fractions.Fraction(metadata["time_base"])

        stream = container.add_stream(
            codec_name,
            rate=(1 / time_base if time_base is not None else None),
            options=codec_options,
        )

        if time_base is not None:
            stream.codec_context.time_base = time_base

        return stream

    def init_av_stream(
        self,
        stream: av.stream.Stream, 
        frame: av.frame.Frame | av.Packet | None,
    ):
        match stream.codec.mode:
            case "r":
                return
            case "w":
                pass
            case _unknown:
                raise ValueError(_unknown)
            
        metadata = self._metadata

        match stream:
            case av.VideoStream():
                # TODO FIXME no need to configure when user specifies the format beforehand

                if frame is None:
                    return False

                assert isinstance(frame, av.VideoFrame)

                stream.format = av.VideoFormat(
                    name=stream.format.name,
                    width=frame.width,
                    height=frame.height,
                )

                supported_formats = (
                    stream.codec.video_formats
                    if stream.codec.video_formats is not None else
                    [stream.format]
                )

                best_format, best_format_loss = av.codec.find_best_pix_fmt_of_list(
                    supported_formats,
                    src_pix_fmt=frame.format,
                    has_alpha=True,
                )
                best_format_loss = AVFormatLoss(best_format_loss)

                # TODO better msg
                if best_format is None:
                    raise NotImplementedError

                stream.format = av.VideoFormat(
                    name=best_format.name,
                    width=frame.width,
                    height=frame.height,
                )

                if best_format_loss:
                    mime_type, mime_subtype, mime_options = mimeparse.parse_mime_type(metadata["type"])
                    match mime_options.get("lossless", "false"):
                        case "true":
                            # TODO better message: not possible to be lossless
                            raise MPDataUnsupported(
                                f"{stream}: "
                                f"Explicit format conversion may result in loss: "
                                f"{frame.format} -> {best_format}: {best_format_loss!r}. "
                                f"Supported: {supported_formats}"
                            )
                        case "false":
                            pass
                        case _unknown:
                            raise ValueError(_unknown)
                    # TODO mv to mpds._utils.av av_reformat_safe
                    # TODO better msg
                    # warnings.warn(
                    #     f"{stream}: "
                    #     f"Explicit format conversion may result in loss: "
                    #     f"{frame.format} -> {best_format}: {best_format_loss!r}. "
                    #     f"Supported: {supported_formats}"
                    # )

                return True
            
        raise MPDataUnsupported(stream)
    
    def save(
        self,
        data: numpy.typing.ArrayLike | ProtoMPImage | Any,
    ):
        data_normalized = None

        match data:
            case ProtoMPImage() as image:
                data_normalized = image

            case _ as unknown:
                data_normalized = MPImage(unknown)

        if data_normalized is None:
            raise NotImplementedError
        
        av_format = _AV_REPR_FORMAT_INFOS.inverse[
            _AVReprFormatInfo(
                dtype=data_normalized.dtype,
                mode=data_normalized.mode,
            )                    
        ]

        # TODO better way to handle this???
        self._metadata.setdefault("image/mode", data_normalized.mode)

        return av.VideoFrame.from_ndarray(
            numpy.asarray(data_normalized),
            format=av_format,
            channel_last=True,
        )

    def load(
        self,
        data_saved: MaybeAVFrame,
    ):
        assert isinstance(data_saved, av.VideoFrame)

        return _MPAVFrameImage(
            data_saved,
            mode=self._metadata.get("image/mode", None),
        )


class _AVReprFormatInfo(NamedTuple):
    dtype: numpy.dtype
    mode: MPImageMode

    @property
    def num_channels(self):
        match self.mode:
            case MPImageMode.L:
                return 1
            case MPImageMode.RGB:
                return 3
        raise ValueError(self.mode)


_AV_REPR_FORMAT_INFOS: bidict.bidict[str, _AVReprFormatInfo] = bidict.bidict({
    "gray8": _AVReprFormatInfo(numpy.dtype("|u1"), MPImageMode.L),
    "gray16le": _AVReprFormatInfo(numpy.dtype("<u2"), MPImageMode.L),
    "gray16be": _AVReprFormatInfo(numpy.dtype(">u2"), MPImageMode.L),
    "rgb24": _AVReprFormatInfo(numpy.dtype("|u1"), MPImageMode.RGB),
    "rgb48le": _AVReprFormatInfo(numpy.dtype("<u2"), MPImageMode.RGB),
    "rgb48be": _AVReprFormatInfo(numpy.dtype(">u2"), MPImageMode.RGB),
})


class _MPAVFrameImage(ProtoMPImage):
    __slots__ = ("_av_frame", )

    def __init__(
        self, 
        frame: av.VideoFrame,
        mode: MPImageMode | None = None,
    ):
        self._av_frame = frame
        self._mode = mode

    @property
    def _representation_pixel_format(self):
        av_format = self._av_frame.format.name

        # TODO memoize
        best_format, _ = av.codec.find_best_pix_fmt_of_list(
            [
                _av_repr_format
                for _av_repr_format, _format_info in _AV_REPR_FORMAT_INFOS.items()
                if ((_format_info.mode == self._mode) if self._mode is not None else True)
            ],
            src_pix_fmt=av_format,
            has_alpha=True,
        )
        if best_format is None:
            # TODO better msg
            raise NotImplementedError(av_format)
        
        # TODO FIXME this does NOT often correspond to str passed!!!!!! eg gray gray8
        return best_format.name

    @property
    def _representation_frame(self):
        return self._av_frame.reformat(
            format=self._representation_pixel_format,
            # TODO FIXME not working
            # TODO enable only when lossless??
            # interpolation=AVInterpolation.BITEXACT | AVInterpolation.ACCURATE_RND | AVInterpolation.FULL_CHR_H_INT | AVInterpolation.FULL_CHR_H_INP,
            threads=1,
        )
    
    @property
    def shape(self):
        height = self._av_frame.height
        width = self._av_frame.width
        channels = _AV_REPR_FORMAT_INFOS[
            self._representation_pixel_format
        ].num_channels
        return (height, width, channels)
    
    @property
    def dtype(self):
        return _AV_REPR_FORMAT_INFOS[
            self._representation_pixel_format
        ].dtype

    @property
    def mode(self):
        return _AV_REPR_FORMAT_INFOS[
            self._representation_pixel_format
        ].mode

    def __array__(self, dtype=None, copy=None):
        av_array = self._representation_frame.to_ndarray(channel_last=True)
        match av_array.shape:
            # NOTE ensure (height, width, channel)
            case (_, _) as _shape:
                av_array = av_array.reshape((*_shape, 1))
        return numpy.array(
            av_array,
            dtype=dtype,
            copy=copy if copy is not None else True,
        )

