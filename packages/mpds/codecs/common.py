"""Python implementations of the mpds-core data codec interfaces."""

from abc import ABC, abstractmethod
from collections import deque
from mpds.dataset.dataset import CodecState, PacketType, DataConfig, Packet, EncodedDataSample, DataSample


class PythonDataEncoder(ABC):
    """The DataEncoder contract, with ordinary queue and lifecycle behavior."""

    def __init__(self):
        self._state = CodecState.Unconfigured
        self._output = deque()

    def state(self) -> CodecState:
        return self._state

    def configure(self) -> None:
        if self._state != CodecState.Unconfigured:
            raise RuntimeError("encoder is not unconfigured")
        self._state = CodecState.Configured

    @abstractmethod
    def encode(self, frame: DataSample) -> None:
        pass

    def try_receive(self) -> EncodedDataSample | None:
        return self._output.popleft() if self._output else None

    async def flush(self) -> None:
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


class PythonDataDecoder(ABC):
    """The DataDecoder contract, with ordinary queue and lifecycle behavior."""

    def __init__(self):
        self._state = CodecState.Unconfigured
        self._output = deque()

    def state(self) -> CodecState:
        return self._state

    @abstractmethod
    def decode(self, sample: EncodedDataSample) -> None:
        pass

    def try_receive(self) -> DataSample | None:
        return self._output.popleft() if self._output else None

    async def flush(self) -> None:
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
