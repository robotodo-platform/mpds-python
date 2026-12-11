# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8
# distutils: sources = packages/mpds/codecs/data_python/adapter.cpp

# SPDX-License-Identifier: Apache-2.0
"""Python implementations of the mpds-core data codec interfaces."""

import abc
import collections
import dataclasses
import enum
from fractions import Fraction

import cython
import cython.cimports.mpds._bindings.dataset as core_dataset
import cython.cimports.mpds._bindings.codecs.common as core_common
from cython.cimports.cpython.ref import PyObject
from cython.cimports.libcpp.memory import make_shared, shared_ptr

from mpds.datatypes.tensor import DataType


class PacketType(enum.IntEnum):
    Key = cython.cast(cython.int, core_common.PacketType_Key)
    Delta = cython.cast(cython.int, core_common.PacketType_Delta)


class CodecState(enum.IntEnum):
    Unconfigured = cython.cast(cython.int, core_common.CodecState_Unconfigured)
    Configured = cython.cast(cython.int, core_common.CodecState_Configured)
    Closed = cython.cast(cython.int, core_common.CodecState_Closed)


@dataclasses.dataclass(slots=True, eq=False)
class DataConfig:
    codec_uri: str
    codec_privdata: bytes = b""


@dataclasses.dataclass(slots=True, eq=False)
class Packet:
    data: bytes
    timestamp: Fraction
    duration: Fraction | None = None
    type: PacketType = PacketType.Key
    decode_timestamp: Fraction | None = None
    decode_duration: Fraction | None = None


@dataclasses.dataclass(slots=True, eq=False)
class EncodedDataSample:
    config: DataConfig | None = None
    packet: Packet | None = None


@dataclasses.dataclass(slots=True, eq=False)
class DataSample:
    value: object
    timestamp: Fraction
    duration: Fraction | None = None


@cython.cclass
class DatasetCodecRegistry:
    _registry: shared_ptr[core_dataset.DatasetCodecRegistry]

    def _native_capsule(self):
        return core_dataset.registry_capsule(self._registry)

    def __cinit__(self):
        self._registry = make_shared[core_dataset.DatasetCodecRegistry](False)
        core_common.register_data_arraycodec(self._registry.get()[0])
        core_common.register_av_gstreamer(self._registry.get()[0])
        from mpds.codecs.data_json.codec import (
            register_codecs as register_json_codecs,
        )
        from mpds.codecs.data_numpy.codec import (
            register_codecs as register_numpy_codecs,
        )

        register_json_codecs(self)
        register_numpy_codecs(self)

    def register_encoder(
        self, name: str, codec: type["PythonDataEncoder"], codecs
    ):
        core_common.register_encoder(
            self._registry,
            name,
            codecs,
            cython.cast(cython.pointer[PyObject], codec),
        )

    def register_decoder(
        self, name: str, codec: type["PythonDataDecoder"], codecs
    ):
        core_common.register_decoder(
            self._registry,
            name,
            codecs,
            cython.cast(cython.pointer[PyObject], codec),
        )

    def register_default_encoder(self, category, selector: str):
        self._registry.get().register_default_encoder(
            cython.cast(
                core_dataset.DataType,
                cython.cast(cython.int, DataType(category)),
            ),
            selector,
        )

    def register_default_decoder(self, category, selector: str):
        self._registry.get().register_default_decoder(
            cython.cast(
                core_dataset.DataType,
                cython.cast(cython.int, DataType(category)),
            ),
            selector,
        )


class PythonDataEncoder(abc.ABC):
    """The DataEncoder contract, with ordinary queue and lifecycle behavior."""

    def __init__(self):
        self._state = CodecState.Unconfigured
        self._output = collections.deque()

    def state(self) -> CodecState:
        return self._state

    def configure(self) -> None:
        if self._state != CodecState.Unconfigured:
            raise RuntimeError("encoder is not unconfigured")
        self._state = CodecState.Configured

    @abc.abstractmethod
    def encode(self, frame: DataSample) -> None:
        pass

    def try_receive(self) -> EncodedDataSample | None:
        return self._output.popleft() if self._output else None

    def flush(self) -> None:
        if self._state != CodecState.Configured:
            raise RuntimeError("encoder is not configured")

    def reset(self) -> None:
        if self._state == CodecState.Closed:
            raise RuntimeError("encoder is closed")
        self._output.clear()
        self._state = CodecState.Unconfigured

    def close(self) -> None:
        self._output.clear()
        self._state = CodecState.Closed


class PythonDataDecoder(abc.ABC):
    """The DataDecoder contract, with ordinary queue and lifecycle behavior."""

    def __init__(self):
        self._state = CodecState.Unconfigured
        self._output = collections.deque()

    def state(self) -> CodecState:
        return self._state

    @abc.abstractmethod
    def decode(self, sample: EncodedDataSample) -> None:
        pass

    def try_receive(self) -> DataSample | None:
        return self._output.popleft() if self._output else None

    def flush(self) -> None:
        if self._state != CodecState.Configured:
            raise RuntimeError("decoder is not configured")

    def reset(self) -> None:
        if self._state == CodecState.Closed:
            raise RuntimeError("decoder is closed")
        self._output.clear()
        self._state = CodecState.Unconfigured

    def close(self) -> None:
        self._output.clear()
        self._state = CodecState.Closed
