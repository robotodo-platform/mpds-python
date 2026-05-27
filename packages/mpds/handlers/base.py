# SPDX-License-Identifier: Apache-2.0

import abc
import dataclasses
from typing import Any, TypeVar, Generic

import av
import av.container
import av.frame


@dataclasses.dataclass(slots=True)
class UnsupportedType:
    reason: Any | None = None


Unsupported = UnsupportedType()


MaybeAVFrame = av.Packet | av.AudioFrame | av.VideoFrame | av.frame.Frame


_DataT = TypeVar("_DataT")


class ProtoMPHandler(Generic[_DataT], abc.ABC):
    r"""
    Handler base class.
    """

    supported_data_types: list[str]
    r"""
    Supported MIME type patterns for data handled by this handler.
    All elements should be valid MIME types with optional wildcards, 
    e.g. ``video/*``, ``application/json+*``.
    """

    # TODO use this instead
    # @abc.abstractmethod
    # def initialize_container(
    #     self,
    #     data_type: str,
    #     container: av.container.Container | None = None,
    # ):
    #     raise NotImplementedError
    #     ...

    @abc.abstractmethod
    def resolve_codec(
        self,
        data_type: str,
        container: av.container.Container | None = None,
    ) -> tuple[str | None, dict] | UnsupportedType: 
        r"""
        Resolve codec for encoding.

        :param data_type: MIME type of the data to be encoded.
        :param container: Optional container to consider when resolving codec.
        :return: Tuple of codec name and codec options if resolved, or :obj:`UnsupportedType` if unsupported.
        """
        ...

    # TODO skip encoding if already av.Packet??
    @abc.abstractmethod
    def save(
        self, data: _DataT, data_type: str
    ) -> MaybeAVFrame | UnsupportedType: 
        r"""
        Save/serialize data to a format suitable for encoding.

        :param data: Data to be saved/serialized.
        :param data_type: MIME type of the data to be encoded.
        :return: 
            Serialized data or instance of :obj:`UnsupportedType` if unsupported.
        """
        ...

    @abc.abstractmethod
    def load(
        self, data_encoded: MaybeAVFrame, data_type: str
    ) -> _DataT | UnsupportedType: 
        r"""
        Load/deserialize data from a format suitable for encoding.

        :param data_encoded: Serialized data to be loaded/deserialized.
        :param data_type: MIME type of the data to be decoded.
        :return: 
            Deserialized data or instance of :obj:`UnsupportedType` if unsupported.
        """
        ...

    # TODO
    # @abc.abstractmethod
    # def save_many(self, data: _DataT, data_type: str) -> list[MaybeAVFrame] | UnsupportedType:
    #     ...

    # @abc.abstractmethod
    # def load_many(self, data_encoded: list[MaybeAVFrame], data_type: str) -> _DataT | UnsupportedType:
    #     ...
