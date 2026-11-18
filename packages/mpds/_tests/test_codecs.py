"""Observable Python-owned codec protocol roundtrips, independent of Dataset."""

from fractions import Fraction

import numpy as np
import pytest

from mpds.codecs import CodecState, DataSample
from mpds.codecs.data_json import JsonDecoder, JsonEncoder
from mpds.codecs.data_numpy import NumpyDecoder, NumpyEncoder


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
