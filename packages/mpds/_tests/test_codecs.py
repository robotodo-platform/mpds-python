import io
import json
import struct
from dataclasses import is_dataclass

import numpy as np
import pytest

from mpds import (
    CodecState,
    DataConfig,
    DataFrame,
    DataSample,
    Dataset,
    DatasetCodecRegistry,
    DatasetSpec,
    Fraction,
    Packet,
    PacketType,
    PythonDataDecoder,
    PythonDataEncoder,
    Tensor,
)
from mpds.codecs.data_json import JsonDecoder, JsonEncoder
from mpds.codecs.data_numpy import NumpyDecoder, NumpyEncoder


class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y


POINT_URI = "urn:mpds:test:point:v1"


class PointEncoder(PythonDataEncoder):
    def configure(self):
        super().configure()
        self._emit_config = True

    def encode(self, frame):
        assert self.state() == CodecState.Configured
        assert isinstance(frame.value, Point)
        packet = Packet(
            data=struct.pack("<dd", frame.value.x, frame.value.y),
            timestamp=frame.timestamp,
            duration=frame.duration,
        )
        self._output.append(DataSample(
            config=DataConfig(POINT_URI) if self._emit_config else None,
            packet=packet,
        ))
        self._emit_config = False


class PointDecoder(PythonDataDecoder):
    def decode(self, sample):
        if sample.config is not None:
            assert sample.config.codec_uri == POINT_URI
            self._state = CodecState.Configured
        if sample.packet is None:
            return
        assert self.state() == CodecState.Configured
        x, y = struct.unpack("<dd", sample.packet.data)
        self._output.append(DataFrame(
            value=Point(x, y),
            timestamp=sample.packet.timestamp,
            duration=sample.packet.duration,
        ))


def _spec(columns):
    return DatasetSpec({
        "version": "2.0.0",
        "index": {"type": "fraction"},
        "columns": columns,
    })


def test_python_codec_roundtrip(tmp_path):
    registry = DatasetCodecRegistry()
    registry.register_encoder("point", PointEncoder, [POINT_URI])
    registry.register_decoder("point", PointDecoder, [POINT_URI])

    path = str(tmp_path / "point.mp4")
    writer = Dataset.create(
        path,
        _spec({"point": {"type": "object"}, "metadata": {"type": "object"}}),
        codecs=registry,
        encoders={"point": "point"},
    )
    original = Point(1.5, -2.25)
    writer.write(Fraction(0), {"point": original, "metadata": {"label": "first"}})
    writer.write(Fraction(1, 25), {"point": Point(-3, 7)})
    writer.close()

    reader = Dataset.open(path, codecs=registry)
    first = reader.read(Fraction(0))
    assert type(first["point"]) is Point
    assert first["point"].x == 1.5
    assert first["point"].y == -2.25
    assert first["metadata"] == {"label": "first"}
    assert reader.read(Fraction(1, 25))["point"].x == -3
    reader.close()


def test_custom_codec_requires_registered_decoder(tmp_path):
    registry = DatasetCodecRegistry()
    registry.register_encoder("point", PointEncoder, [POINT_URI])
    path = str(tmp_path / "point.mp4")
    writer = Dataset.create(
        path, _spec({"point": {"type": "object"}}),
        codecs=registry, encoders={"point": "point"},
    )
    writer.write(Fraction(0), {"point": Point(3, 5)})
    writer.close()

    reader = Dataset.open(path)
    with pytest.raises(ValueError, match="no compatible data decoder"):
        reader.read(Fraction(0))
    reader.close()


def test_registry_requires_inheritance():
    registry = DatasetCodecRegistry()
    with pytest.raises(TypeError, match="PythonDataEncoder"):
        registry.register_encoder("invalid", object, [POINT_URI])
    with pytest.raises(TypeError, match="PythonDataDecoder"):
        registry.register_decoder("invalid", object, [POINT_URI])


def test_builtin_codecs_are_python_classes():
    registry = DatasetCodecRegistry()
    assert issubclass(JsonEncoder, PythonDataEncoder)
    assert issubclass(JsonDecoder, PythonDataDecoder)
    assert issubclass(NumpyEncoder, PythonDataEncoder)
    assert issubclass(NumpyDecoder, PythonDataDecoder)


@pytest.mark.parametrize(
    ("encoder_type", "decoder_type", "value"),
    [
        (JsonEncoder, JsonDecoder, {"text": "caf\u00e9", "items": [True, None, 3]}),
        (NumpyEncoder, NumpyDecoder, np.arange(12, dtype=np.int16).reshape(3, 4)),
    ],
)
def test_builtin_codec_native_packets_and_reconfiguration(
    encoder_type, decoder_type, value
):
    import asyncio

    encoder = encoder_type()
    decoder = decoder_type()
    encoder.configure()
    frame = DataFrame(value, Fraction(3, 25), Fraction(1, 25))
    encoder.encode(frame)
    sample = encoder.try_receive()
    assert isinstance(sample, DataSample)
    assert sample.config is not None
    assert sample.packet.timestamp.numerator == 3
    assert (
        sample.packet.duration.numerator,
        sample.packet.duration.denominator,
    ) == (1, 25)
    if encoder_type is JsonEncoder:
        assert json.loads(sample.packet.data) == value
    else:
        np.testing.assert_array_equal(
            np.load(io.BytesIO(sample.packet.data), allow_pickle=False), value
        )

    decoder.decode(sample)
    output = decoder.try_receive()
    if encoder_type is JsonEncoder:
        assert output.value == value
    else:
        np.testing.assert_array_equal(output.value, value)
    assert decoder.try_receive() is None
    assert encoder.try_receive() is None
    asyncio.run(encoder.flush())
    asyncio.run(decoder.flush())

    encoder.reset()
    decoder.reset()
    encoder.configure()
    encoder.encode(frame)
    again = encoder.try_receive()
    assert again.config is not None
    decoder.decode(again)
    assert decoder.try_receive() is not None
    encoder.close()
    decoder.close()
    assert encoder.state() == CodecState.Closed
    assert decoder.state() == CodecState.Closed


def test_codec_records_wrap_native_structs():
    # These are Cython bindings to the same structs used by mpds-core,
    # not Python copies of their definitions.
    for cls in (DataConfig, Packet, DataSample, DataFrame):
        assert cls.__module__ == "mpds.dataset.dataset"
        assert not is_dataclass(cls)

    config = DataConfig("urn:mpds:test:échantillon", b"\x00\xff")
    assert config.codec_uri == "urn:mpds:test:échantillon"
    assert config.codec_privdata == b"\x00\xff"
    config.codec_privdata = b"custom"

    packet = Packet(b"hello", Fraction(3, 2))
    packet.data = b"world"
    packet.type = PacketType.Delta
    packet.duration = Fraction(1, 25)
    sample = DataSample()
    sample.config = config
    sample.packet = packet
    assert sample.config.codec_privdata == b"custom"
    assert sample.packet.data == b"world"
    assert sample.packet.type == PacketType.Delta
    assert sample.packet.duration.numerator == 1
    sample.packet = None
    assert sample.packet is None

    marker = Point(2, 4)
    frame = DataFrame(marker, Fraction(0))
    assert frame.value is marker
    frame.value = Point(5, 6)
    assert isinstance(frame.value, Point)
    assert frame.value.x == 5


def test_json_codec_accepts_non_mapping_values(tmp_path):
    path = str(tmp_path / "values.mp4")
    writer = Dataset.create(path, _spec({"payload": {"type": "object"}}))
    writer.write(Fraction(0), {"payload": [1, True, None, {"label": "test"}]})
    writer.close()

    reader = Dataset.open(path)
    assert reader.read(Fraction(0))["payload"] == [1, True, None, {"label": "test"}]
    reader.close()


def test_numpy_codec_rejects_pickle_objects(tmp_path):
    spec = _spec({"tensor": {"type": "tensor", "shape": [1], "dtype": "float64"}})
    writer = Dataset.create(str(tmp_path / "unsafe.mp4"), spec)
    with pytest.raises((ValueError, RuntimeError), match="pickle"):
        writer.write(Fraction(0), {
            "tensor": np.array([{"unexpected": "object"}], dtype=object)
        })



def test_native_arraycodec_dataset_roundtrip(tmp_path):
    """Dataset integration; ArrayCodec wire details are tested by C++ unit tests."""
    path = str(tmp_path / "arraycodec.mpds.mp4")
    spec = _spec({"sample_state": {"type": "tensor", "shape": [7, 5],
                                   "dtype": "int16"}})
    values = np.arange(35, dtype=np.int16).reshape(7, 5)
    writer = Dataset.create(path, spec, encoders={"sample_state": "arraycodec"})
    writer.write(Fraction(13, 1000), {"sample_state": Tensor(values)})
    writer.close()
    reader = Dataset.open(path)
    try:
        np.testing.assert_array_equal(
            np.asarray(reader.read(Fraction(13, 1000))["sample_state"]), values
        )
    finally:
        reader.close()
