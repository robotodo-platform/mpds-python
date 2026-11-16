"""DataEncoder/DataDecoder using the standard-library JSON module."""

import json

from ..common import (
    CodecState, DataConfig, DataSample, EncodedDataSample, Packet,
    PythonDataDecoder, PythonDataEncoder,
)

JSON_CODEC_URI = "urn:ietf:rfc:8259"


class JsonEncoder(PythonDataEncoder):
    def configure(self) -> None:
        super().configure()
        self._emit_config = True

    def encode(self, frame: DataSample) -> None:
        if self.state() != CodecState.Configured:
            raise RuntimeError("JSON encoder is not configured")
        data = json.dumps(frame.value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self._output.append(EncodedDataSample(
            config=DataConfig(JSON_CODEC_URI) if self._emit_config else None,
            packet=Packet(data=data, timestamp=frame.timestamp, duration=frame.duration),
        ))
        self._emit_config = False


class JsonDecoder(PythonDataDecoder):
    def decode(self, sample: EncodedDataSample) -> None:
        if self.state() == CodecState.Closed:
            raise RuntimeError("JSON decoder is closed")
        if sample.config is not None:
            if sample.config.codec_uri != JSON_CODEC_URI or sample.config.codec_privdata:
                raise ValueError("unsupported JSON codec configuration")
            self._state = CodecState.Configured
        if sample.packet is None:
            return
        if self.state() != CodecState.Configured:
            raise RuntimeError("JSON decoder requires a configuration")
        packet = sample.packet
        self._output.append(DataSample(
            value=json.loads(packet.data.decode("utf-8")),
            timestamp=packet.timestamp,
            duration=packet.duration,
        ))
