# SPDX-License-Identifier: Apache-2.0
"""Python argument and lifetime safety, owned by the binding."""

import gc
from fractions import Fraction

from mpds.codecs.common import DataSample, Packet


def test_packet_and_sample_preserve_exact_times_and_nullable_fields():
    from mpds.codecs.common import DataConfig, EncodedDataSample, PacketType

    config = DataConfig("urn:test:é", b"\x00\xff")
    assert config.codec_uri == "urn:test:é"
    assert config.codec_privdata == b"\x00\xff"
    packet = Packet(b"\x00data\xff", Fraction(3, 25), duration=Fraction(1, 25), type=PacketType.Delta, decode_timestamp=Fraction(-1, 25), decode_duration=Fraction(1, 30))
    encoded = EncodedDataSample(config, packet)
    del config, packet
    gc.collect()
    assert encoded.config.codec_privdata == b"\x00\xff"
    assert encoded.packet.data == b"\x00data\xff"
    assert encoded.packet.type == PacketType.Delta
    assert encoded.packet.timestamp == Fraction(3, 25)
    assert encoded.packet.decode_timestamp == Fraction(-1, 25)
    assert encoded.packet.decode_duration == Fraction(1, 30)
    assert encoded.packet.duration == Fraction(1, 25)
    packet = encoded.packet
    packet.duration = None
    packet.decode_timestamp = None
    packet.decode_duration = None
    assert packet.duration is None
    assert packet.decode_timestamp is None
    assert packet.decode_duration is None
    assert encoded.packet is packet
    sample = DataSample({"value": 7}, Fraction(3, 25), Fraction(1, 25))
    sample.duration = None
    assert sample.value == {"value": 7}
    assert sample.timestamp == Fraction(3, 25)
    assert sample.duration is None
