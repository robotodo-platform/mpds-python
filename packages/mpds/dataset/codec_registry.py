"""Public registry for Python codecs backed by the native Dataset registry."""

from .dataset import CodecCategory, _NativeDatasetCodecRegistry
from mpds.codecs.common import PythonDataDecoder, PythonDataEncoder
from mpds.codecs.data_json import JSON_CODEC_URI, JsonDecoder, JsonEncoder
from mpds.codecs.data_numpy import NUMPY_CODEC_URI, NumpyDecoder, NumpyEncoder


class DatasetCodecRegistry:
    def __init__(self):
        self._native = _NativeDatasetCodecRegistry()
        self.register_encoder("json", JsonEncoder, [JSON_CODEC_URI])
        self.register_decoder("json", JsonDecoder, [JSON_CODEC_URI])
        self.register_encoder("numpy", NumpyEncoder, [NUMPY_CODEC_URI])
        self.register_decoder("numpy", NumpyDecoder, [NUMPY_CODEC_URI])
        self.register_default_encoder(CodecCategory.Object, "json")
        self.register_default_decoder(CodecCategory.Object, "json")
        self.register_default_encoder(CodecCategory.Tensor, "numpy")
        self.register_default_decoder(CodecCategory.Tensor, "numpy")

    def register_default_encoder(self, dtype: CodecCategory, name: str) -> None:
        self._native.register_default_encoder(dtype, name)

    def register_default_decoder(self, dtype: CodecCategory, name: str) -> None:
        self._native.register_default_decoder(dtype, name)

    def register_encoder(
        self, name: str, codec: type[PythonDataEncoder], codecs: list[str]
    ) -> None:
        if not isinstance(codec, type) or not issubclass(codec, PythonDataEncoder):
            raise TypeError("encoder must inherit from PythonDataEncoder")
        self._native.register_encoder(name, codec, codecs)

    def register_decoder(
        self, name: str, codec: type[PythonDataDecoder], codecs: list[str]
    ) -> None:
        if not isinstance(codec, type) or not issubclass(codec, PythonDataDecoder):
            raise TypeError("decoder must inherit from PythonDataDecoder")
        self._native.register_decoder(name, codec, codecs)
