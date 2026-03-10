# SPDX-License-Identifier: Apache-2.0

import abc
from typing import TypeVar, Generic


import av
import av.stream
import av.container
import av.frame


class UnsupportedType:
    pass


Unsupported = UnsupportedType()


_DataT = TypeVar("_DataT")
# TODO
EncodedData = av.Packet | av.AudioFrame | av.VideoFrame


class ProtoHandler(Generic[_DataT], abc.ABC):
    # TODO
    supported_data_types: list[str]

    # TODO use this instead
    # @abc.abstractmethod
    # def initialize_container(
    #     self,
    #     data_type: str,
    #     container: av.container.Container | None = None,
    # ):
    #     raise NotImplementedError
    #     ...

    # TODO rm
    @abc.abstractmethod
    def resolve_codec(
        self, 
        data_type: str,
        container: av.container.Container | None = None,
        compression: float | None = None,
    ) -> tuple[str | None, dict] | UnsupportedType:
        ...

    @abc.abstractmethod
    def save(self, data: _DataT, data_type: str) -> EncodedData | UnsupportedType:
        ...

    @abc.abstractmethod
    def load(self, data_encoded: EncodedData, data_type: str) -> _DataT | UnsupportedType:
        ...

    # TODO
    # @abc.abstractmethod
    # def save_many(self, data: _DataT, data_type: str) -> list[EncodedData] | UnsupportedType:        
    #     ...

    # @abc.abstractmethod
    # def load_many(self, data_encoded: list[EncodedData], data_type: str) -> _DataT | UnsupportedType:
    #     ...

