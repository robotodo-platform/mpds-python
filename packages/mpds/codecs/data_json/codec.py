# SPDX-License-Identifier: Apache-2.0
"""DataEncoder/DataDecoder using the standard-library JSON module."""

import json

from mpds.codecs.common import CodecState, DataConfig, Packet
from mpds.codecs.common import (
    DataSample,
    EncodedDataSample,
    PythonDataDecoder,
    PythonDataEncoder,
)

JSON_CODEC_URI = "urn:ietf:rfc:8259"


class JsonEncoder(PythonDataEncoder):
    def configure(self) -> None:
        super().configure()
        self._emit_config = True

    def encode(self, frame: DataSample) -> None:
        if self.state() != CodecState.Configured:
            raise RuntimeError("JSON encoder is not configured")
        data = json.dumps(
            frame.value, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        self._output.append(
            EncodedDataSample(
                config=DataConfig(JSON_CODEC_URI)
                if self._emit_config
                else None,
                packet=Packet(
                    data=data,
                    timestamp=frame.timestamp,
                    duration=frame.duration,
                ),
            )
        )
        self._emit_config = False

    def reset(self) -> None:
        super().reset()
        self._emit_config = True


class JsonDecoder(PythonDataDecoder):
    def decode(self, sample: EncodedDataSample) -> None:
        if self.state() == CodecState.Closed:
            raise RuntimeError("JSON decoder is closed")
        if sample.config is None and sample.packet is None:
            raise ValueError("empty JSON sample")
        if sample.config is not None:
            if (
                sample.config.codec_uri != JSON_CODEC_URI
                or sample.config.codec_privdata
            ):
                raise ValueError("unsupported JSON codec configuration")
            self._state = CodecState.Configured
        if sample.packet is None:
            return
        if self.state() != CodecState.Configured:
            raise RuntimeError("JSON decoder requires a configuration")
        packet = sample.packet
        self._output.append(
            DataSample(
                value=json.loads(packet.data.decode("utf-8")),
                timestamp=packet.timestamp,
                duration=packet.duration,
            )
        )


def register_codecs(registry) -> None:
    from mpds.datatypes.tensor import DataType

    registry.register_encoder("json", JsonEncoder, [JSON_CODEC_URI])
    registry.register_decoder("json", JsonDecoder, [JSON_CODEC_URI])
    registry.register_default_encoder(DataType.Object, "json")
    registry.register_default_decoder(DataType.Object, "json")
