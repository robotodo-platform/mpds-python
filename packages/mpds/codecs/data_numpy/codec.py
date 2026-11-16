"""DataEncoder/DataDecoder for NumPy's portable NPY format."""

from io import BytesIO

import numpy as np

from ..common import (
    CodecState, DataConfig, DataSample, EncodedDataSample, Packet,
    PythonDataDecoder, PythonDataEncoder,
)

NUMPY_CODEC_URI = "urn:mpds:npy:v1"


class NumpyEncoder(PythonDataEncoder):
    def configure(self) -> None:
        super().configure()
        self._emit_config = True

    def encode(self, frame: DataSample) -> None:
        if self.state() != CodecState.Configured:
            raise RuntimeError("NumPy encoder is not configured")
        output = BytesIO()
        np.save(output, frame.value, allow_pickle=False)
        self._output.append(EncodedDataSample(
            config=DataConfig(NUMPY_CODEC_URI) if self._emit_config else None,
            packet=Packet(data=output.getvalue(), timestamp=frame.timestamp,
                          duration=frame.duration),
        ))
        self._emit_config = False


class NumpyDecoder(PythonDataDecoder):
    def decode(self, sample: EncodedDataSample) -> None:
        if self.state() == CodecState.Closed:
            raise RuntimeError("NumPy decoder is closed")
        if sample.config is not None:
            if sample.config.codec_uri != NUMPY_CODEC_URI or sample.config.codec_privdata:
                raise ValueError("unsupported NumPy codec configuration")
            self._state = CodecState.Configured
        if sample.packet is None:
            return
        if self.state() != CodecState.Configured:
            raise RuntimeError("NumPy decoder requires a configuration")
        packet = sample.packet
        self._output.append(DataSample(
            value=np.load(BytesIO(packet.data), allow_pickle=False),
            timestamp=packet.timestamp,
            duration=packet.duration,
        ))
