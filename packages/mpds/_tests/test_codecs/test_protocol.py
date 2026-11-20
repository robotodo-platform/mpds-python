# SPDX-License-Identifier: Apache-2.0
"""Observable Python-owned codec protocol roundtrips, independent of Dataset."""

from fractions import Fraction

import numpy as np
import pytest

from mpds.codecs.common import CodecState, DataSample
from mpds.codecs.data_json.codec import JsonDecoder, JsonEncoder
from mpds.codecs.data_numpy.codec import NumpyDecoder, NumpyEncoder


@pytest.mark.parametrize(
    ("encoder_type", "decoder_type", "value"),
    [
        (JsonEncoder, JsonDecoder, {"text": "café", "items": [True, None, 3]}),
        (NumpyEncoder, NumpyDecoder, np.arange(12, dtype=np.int16).reshape(3, 4)),
    ],
)
def test_codec_protocol_roundtrip(encoder_type, decoder_type, value):
    timestamp = Fraction(3, 25)
    duration = Fraction(1, 25)
    encoder = encoder_type()
    assert encoder.state() == CodecState.Unconfigured
    encoder.configure()
    assert encoder.state() == CodecState.Configured
    encoder.encode(DataSample(value, timestamp, duration))
    assert encoder.flush() is None
    encoded = encoder.try_receive()
    assert encoded is not None

    decoder = decoder_type()
    assert decoder.state() == CodecState.Unconfigured
    decoder.decode(encoded)
    assert decoder.state() == CodecState.Configured
    assert decoder.flush() is None
    decoded = decoder.try_receive()
    assert decoded is not None
    assert (decoded.timestamp.numerator, decoded.timestamp.denominator) == (3, 25)
    assert (decoded.duration.numerator, decoded.duration.denominator) == (1, 25)
    if isinstance(value, np.ndarray):
        np.testing.assert_array_equal(decoded.value, value)
    else:
        assert decoded.value == value

    encoder.reset()
    decoder.reset()
    assert encoder.state() == CodecState.Unconfigured
    assert decoder.state() == CodecState.Unconfigured
    encoder.close()
    decoder.close()
    assert encoder.state() == CodecState.Closed
    assert decoder.state() == CodecState.Closed


@pytest.mark.parametrize(("encoder_type", "decoder_type", "values"), [
    (JsonEncoder, JsonDecoder, [None, ["café", True, 42], {"tail": "数据"}]),
    (NumpyEncoder, NumpyDecoder, [np.asarray(7, dtype=np.int32), np.empty((0, 3), dtype=np.float64), np.arange(24, dtype=np.int16).reshape(4, 6)[:, ::2]]),
])
def test_codec_stream_and_reset_preserve_values(encoder_type, decoder_type, values):
    encoder, decoder = encoder_type(), decoder_type()
    for _ in range(2):
        encoder.configure()
        for i, value in enumerate(values):
            encoder.encode(DataSample(value, Fraction(i, 7)))
        encoder.flush()
        while (encoded := encoder.try_receive()) is not None:
            decoder.decode(encoded)
        decoder.flush()
        for i, value in enumerate(values):
            decoded = decoder.try_receive()
            assert decoded.timestamp == Fraction(i, 7)
            assert decoded.duration is None
            if isinstance(value, np.ndarray):
                assert decoded.value.dtype == value.dtype
                assert decoded.value.shape == value.shape
                np.testing.assert_array_equal(decoded.value, value)
            else:
                assert decoded.value == value
        assert decoder.try_receive() is None
        encoder.reset()
        decoder.reset()


@pytest.mark.parametrize(("encoder_type", "decoder_type", "value"), [
    (JsonEncoder, JsonDecoder, {"ok": True}),
    (NumpyEncoder, NumpyDecoder, np.arange(3)),
])
def test_codec_rejects_invalid_state_and_recovers_from_bad_payload(encoder_type, decoder_type, value):
    from mpds.codecs.common import EncodedDataSample, Packet

    encoder, decoder = encoder_type(), decoder_type()
    frame = DataSample(value, Fraction(0))
    with pytest.raises(RuntimeError):
        encoder.encode(frame)
    encoder.configure()
    encoder.encode(frame)
    valid = encoder.try_receive()
    with pytest.raises(RuntimeError):
        decoder.decode(EncodedDataSample(packet=valid.packet))
    with pytest.raises(ValueError):
        decoder.decode(EncodedDataSample())
    with pytest.raises(ValueError):
        decoder.decode(EncodedDataSample(config=valid.config, packet=Packet(b"invalid", Fraction(0))))
    decoder.decode(valid)
    decoded = decoder.try_receive()
    if isinstance(value, np.ndarray):
        np.testing.assert_array_equal(decoded.value, value)
    else:
        assert decoded.value == value
    encoder.close()
    decoder.close()
    with pytest.raises(RuntimeError):
        encoder.encode(frame)
    with pytest.raises(RuntimeError):
        decoder.decode(valid)


def test_numpy_codec_rejects_pickled_objects():
    import io
    from mpds.codecs.common import DataConfig, EncodedDataSample, Packet
    from mpds.codecs.data_numpy.codec import NUMPY_CODEC_URI

    values = np.array([{"unsafe": "object"}], dtype=object)
    encoder = NumpyEncoder()
    encoder.configure()
    with pytest.raises(ValueError):
        encoder.encode(DataSample(values, Fraction(0)))
    assert encoder.try_receive() is None
    output = io.BytesIO()
    np.save(output, values, allow_pickle=True)
    decoder = NumpyDecoder()
    with pytest.raises(ValueError):
        decoder.decode(EncodedDataSample(config=DataConfig(NUMPY_CODEC_URI), packet=Packet(output.getvalue(), Fraction(0))))
    assert decoder.try_receive() is None
