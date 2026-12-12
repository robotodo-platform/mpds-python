# SPDX-License-Identifier: Apache-2.0
"""DataEncoder/DataDecoder for NumPy's portable NPY format."""

from io import BytesIO

import numpy as np

from mpds.codecs.common import CodecState, DataConfig, Packet
from mpds.codecs.common import (
    DataSample,
    EncodedDataSample,
    PythonDataDecoder,
    PythonDataEncoder,
)

NUMPY_CODEC_URI = "https://numpy.org/neps/nep-0001-npy-format.html"


class NumpyEncoder(PythonDataEncoder):
    def configure(self) -> None:
        super().configure()
        self._emit_config = True

    def encode(self, frame: DataSample) -> None:
        if self.state() != CodecState.Configured:
            raise RuntimeError("NumPy encoder is not configured")
        output = BytesIO()
        np.save(output, frame.value, allow_pickle=False)
        self._output.append(
            EncodedDataSample(
                config=DataConfig(NUMPY_CODEC_URI)
                if self._emit_config
                else None,
                packet=Packet(
                    data=output.getvalue(),
                    timestamp=frame.timestamp,
                    duration=frame.duration,
                ),
            )
        )
        self._emit_config = False

    def reset(self) -> None:
        super().reset()
        self._emit_config = True


class NumpyDecoder(PythonDataDecoder):
    def decode(self, sample: EncodedDataSample) -> None:
        if self.state() == CodecState.Closed:
            raise RuntimeError("NumPy decoder is closed")
        if sample.config is None and sample.packet is None:
            raise ValueError("empty NumPy sample")
        if sample.config is not None:
            if (
                sample.config.codec_uri != NUMPY_CODEC_URI
                or sample.config.codec_privdata
            ):
                raise ValueError("unsupported NumPy codec configuration")
            self._state = CodecState.Configured
        if sample.packet is None:
            return
        if self.state() != CodecState.Configured:
            raise RuntimeError("NumPy decoder requires a configuration")
        packet = sample.packet
        self._output.append(
            DataSample(
                value=np.load(BytesIO(packet.data), allow_pickle=False),
                timestamp=packet.timestamp,
                duration=packet.duration,
            )
        )


def register_codecs(registry) -> None:
    from mpds.datatypes.tensor import DataType

    registry.register_encoder("numpy", NumpyEncoder, [NUMPY_CODEC_URI])
    registry.register_decoder("numpy", NumpyDecoder, [NUMPY_CODEC_URI])
    registry.register_default_encoder(DataType.Tensor, "numpy")
    registry.register_default_decoder(DataType.Tensor, "numpy")
