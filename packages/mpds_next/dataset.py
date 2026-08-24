# SPDX-License-Identifier: Apache-2.0

import abc
import os
import fractions
import copy
import json
import pathlib
import threading
import warnings
import collections
import concurrent.futures
import functools
import logging
import math
import json
import functools
from typing import IO, Any, Iterable, Mapping, TypeVar, Generic, Callable, cast

import av
import av.frame
import av.container
import bidict
import semver
# TODO
from mpds.device import mp_use_device
from mpds._utils.av import av_ensure_codec_log_level
from mpds._utils.cache import cached_property
from mpds.handlers.base import ProtoMPHandler
from mpds.handlers.default import mp_create_handler
from mpds.errors import MPUnsupportedOperationError
from mpds_next._utils.av import AVReader, AVWriter
from mpds_generic.primitives.interval import Interval
from mpds_generic.dataset.proto import Selection, compose_selections, Transform, compose_transforms, ProtoMPDataset, MPDatum, MPMetadata, Coord, Key, Value
from mpds_generic.dataset.base import BaseMPDataset


_MP_STD_VERSION = "1.1.0"


class MPDataset(BaseMPDataset[Coord, Key, Value]):
    @classmethod
    def open(
        cls,
        resource: str | pathlib.Path | IO,
        # TODO better way to handle this
        # handler: ProtoMPHandler = default_handler,
        # feature_keys: Iterable[MPFeatureKeyT] | None = None,
        # _logger: logging.Logger | None = None,
    ):
        # _mp_av_debug_setup()

        _reader = AVReader.open(
            resource, 
            format="mp4",
            # TODO
            hwaccel=mp_use_device._hwaccel,
        )

        def _container_callback(container: av.container.InputContainer):
            for stream in container.streams:
                av_ensure_codec_log_level(stream)
                mp_use_device._configure_stream(stream)

        _reader.add_container_callback(_container_callback)

        return cls(
            _reader_or_writer=_reader,
            _reader_or_writer_autoclose=True,
        )

    def __init__(
        self,
        _reader_or_writer: AVReader | AVWriter,
        _reader_or_writer_autoclose: bool = False,
        _selection: Selection | None = None,
        _transform: Transform | None = None,
        _handler_factory: Callable[["MPDataset", Key], ProtoMPHandler] | None = None,
    ):
        self._reader_or_writer = _reader_or_writer
        self._reader_or_writer_autoclose = _reader_or_writer_autoclose

        self._selection = _selection
        self._transform = _transform

        if _handler_factory is None:
            @functools.cache
            def _f(self: "MPDataset", key: Key):
                metadata = self.__mpdataset_metadata__["features"][key]
                return mp_create_handler(metadata=metadata)
            _handler_factory = _f
        self._handler_factory = _handler_factory

    def __mpdataset_view__(
        self, 
        selection: Selection | None = None, 
        transform: Transform | None = None,
    ) -> ProtoMPDataset:
        if selection is not None and self._selection is not None:
            selection = compose_selections(self._selection, selection)

        if transform is not None and self._transform is not None:
            transform = compose_transforms(self._transform, transform)

        return self.__class__(
            _reader_or_writer=self._reader_or_writer,
            _reader_or_writer_autoclose=self._reader_or_writer_autoclose,
            _selection=selection,
            _transform=transform,
            _handler_factory=self._handler_factory,
        )

    # TODO do not cache until finalized??
    @cached_property
    def __mpdataset_metadata__(self):
        metadata = _MPMetadataHandler.load(
            self._reader_or_writer.metadata["mpds_metadata"]
        )
        keys = None
        if self._selection is not None:
            keys = self._selection.keys
        return _MPMetadataHandler.select(
            metadata,
            feature_keys=keys,
        )

    @cached_property
    def _stream_key_mapping(self):
        result: dict[Key, int] = {}
        for stream_key, (feature_key, feature) in enumerate(
            self.__mpdataset_metadata__["features"].items()
        ):
            if "index" in feature:
                stream_key = feature["index"]
            result[feature_key] = stream_key
        return bidict.bidict(result)

    def __mpdataset_count__(self, selection: Selection | None = None):
        if not isinstance(self._reader_or_writer, AVReader):
            raise MPUnsupportedOperationError(self)

        reader = self._reader_or_writer

        if self._selection is not None and selection is not None:
            selection = compose_selections(self._selection, selection)

        time_cursor = (
            selection.left
            if selection is not None
            else None
        )

        stream_keys = (
            [self._stream_key_mapping[key] for key in selection.keys]
            if selection is not None and selection.keys is not None else
            self._stream_key_mapping.values()
        )

        # TODO impl
        raise NotImplementedError

        return reader.count_frames(
            stream_keys=stream_keys,
            time_cursor=time_cursor,
        )

    def __mpdataset_read__(self, selection: Selection | None = None):
        if not isinstance(self._reader_or_writer, AVReader):
            raise MPUnsupportedOperationError(self)
        
        reader = self._reader_or_writer

        if self._selection is not None and selection is not None:
            selection = compose_selections(self._selection, selection)

        transform = self._transform

        def _create_datum_stream(frame_stream: Iterable[tuple[int, av.frame.Frame | av.Packet]]):
            for stream_key, frame in frame_stream:
                key = self._stream_key_mapping.inverse[stream_key]
                handler = self._handler_factory(self, key)
                assert frame.pts is not None and frame.time_base is not None
                yield MPDatum(
                    coord=frame.pts * frame.time_base,
                    key=key,
                    value=handler.load(frame),
                )

        def _reader_frame_transform(frame_stream: Iterable[tuple[int, av.frame.Frame | av.Packet]]):
            datum_stream = _create_datum_stream(frame_stream)
            if transform is not None:
                datum_stream = transform(selection, datum_stream)

            for datum in datum_stream:
                if selection is None or selection.contains(datum.coord):
                    yield datum

                if selection is not None:
                    if selection.is_left_of_or_at(datum.coord):
                        break
                
        time_cursor = (
            selection.left
            if selection is not None
            else None
        )

        stream_keys = (
            [self._stream_key_mapping[key] for key in selection.keys]
            if selection is not None and selection.keys is not None else
            self._stream_key_mapping.values()
        )

        yield from reader.iter_frames(
            stream_keys=stream_keys,
            time_cursor=time_cursor,
            transform=_reader_frame_transform,
        )

    def __mpdataset_finalize__(self):
        if self._reader_or_writer_autoclose:
            self._reader_or_writer.close()
        

class _MPMetadataHandler:
    @classmethod
    def load(cls, metadata_encoded: str | bytes, validate: bool = True):
        metadata = MPMetadata(json.loads(metadata_encoded))
        if validate:
            cls.validate(metadata=metadata)
        return metadata

    @classmethod
    def save(cls, metadata: MPMetadata[Key], validate: bool = True):
        if validate:
            cls.validate(metadata=metadata)
        return json.dumps(metadata)

    @classmethod
    def validate(cls, metadata: MPMetadata[Key]):
        version = metadata.get("version", None)
        if version is not None:
            if semver.Version.parse(version).major > semver.Version.parse(
                _MP_STD_VERSION
            ).major:
                raise RuntimeError(f"Unsupported MPDS version: {version}")
            
    @classmethod
    def select(
        cls, 
        metadata: MPMetadata[Key],
        feature_keys: Iterable[Key] | None = None,
    ):
        if feature_keys is None:
            return metadata

        return MPMetadata({       
            **metadata,
            "features": {
                feature_key: feature
                for feature_key, feature in metadata["features"].items()
                if feature_key in feature_keys
            },
        })