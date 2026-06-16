# SPDX-License-Identifier: Apache-2.0

import abc
import dataclasses
import functools
from typing import Any, Iterable, Type, TypeVar, Generic

import av
import av.container
import av.frame
import av.stream
import mimeparse
from mpds.dataset.base import MPFeatureMetadata


class MPDataUnsupported(Exception):
    pass


MaybeAVFrame = av.Packet | av.AudioFrame | av.VideoFrame | av.frame.Frame


_DataT = TypeVar("_DataT")


class ProtoMPHandler(Generic[_DataT], abc.ABC):
    r"""
    Handler base class.
    """

    @classmethod
    @abc.abstractmethod
    def supports(cls, metadata: MPFeatureMetadata) -> bool:
        ...

    @abc.abstractmethod
    def __init__(self, metadata: MPFeatureMetadata):
        ...

    @abc.abstractmethod
    def create_av_stream(
        self,
        container: av.container.Container,
    ) -> av.stream.Stream: 
        r"""
        Create an AV stream for the given context and container.
        This method is called when a new stream needs to be created for encoding data.

        :param context: Metadata context for the feature being handled.
        :param container: The AV container for which the stream is being created.
        :return:
            - An instance of :class:`av.stream.Stream` if the stream was successfully created.
            - An instance of :obj:`Unsupported` if the handler does not support creating
            a stream for the given context or container.
        """
        ...

    @abc.abstractmethod
    def init_av_stream(
        self,
        stream: av.stream.Stream, 
        frame: av.frame.Frame | av.Packet | None,
    ) -> bool:
        r"""
        Initialize an AV stream with the given context and an optional frame or packet.
        This method can be used to set stream parameters based on the context and frame/packet properties.

        :param context: Metadata context for the feature being handled.
        :param stream: The AV stream to be initialized.
        :param frame: Optional frame or packet that may provide additional information for stream initialization.
        :return:
            - ``True`` if the stream was successfully initialized.
            - ``False`` if the stream was not initialized but the handler can still proceed;
            The handler will be called again with the same context and stream 
            when the next frame or packet is available, until this method returns ``True`` 
            or an instance of :obj:`Unsupported`.
            - An instance of :obj:`Unsupported` if the handler does not support initializing 
            the stream with the given context or frame/packet.
        """
        ...

    # TODO skip encoding if already av.Packet??
    @abc.abstractmethod
    def save(
        self, 
        data: _DataT,
    ) -> MaybeAVFrame: 
        r"""
        Save/serialize data to a format suitable for encoding.

        :param context: Metadata context for the feature being handled.
        :param data: Data to be saved/serialized.
        :return: 
            Serialized data or instance of :obj:`UnsupportedType` if unsupported.
        """
        ...

    @abc.abstractmethod
    def load(
        self, 
        data_saved: MaybeAVFrame, 
    ) -> _DataT: 
        r"""
        Load/deserialize data from a format suitable for encoding.

        :param context: Metadata context for the feature being handled.
        :param data_saved: Serialized data to be loaded/deserialized.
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
