# SPDX-License-Identifier: Apache-2.0

import msgspec
import numpy


class ArrayCodec:
    class Record(msgspec.Struct, array_like=True):
        dtype: str
        shape: tuple[int, ...]
        data: memoryview

    _encoder = msgspec.msgpack.Encoder()
    _decoder = msgspec.msgpack.Decoder(Record)

    @classmethod
    def dumps(cls, a):
        a = numpy.asarray(a, order="C")
        assert a.dtype.kind not in ("O", "V"), "object/structured arrays are unsupported"
        data = a.reshape(-1).view(numpy.uint8).data
        return cls._encoder.encode(cls.Record(a.dtype.str, a.shape, data))

    @classmethod
    def loads(cls, b):
        x = cls._decoder.decode(b)
        return numpy.ndarray(x.shape, dtype=x.dtype, buffer=x.data, order="C")
