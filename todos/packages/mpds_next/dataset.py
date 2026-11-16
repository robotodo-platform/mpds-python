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
import av.stream
import bidict
import semver

# TODO
from mpds.device import mp_use_device
from mpds._utils.cache import cached_property
from mpds.handlers.base import ProtoMPHandler
from mpds.handlers.default import mp_create_handler
from mpds.errors import MPUnsupportedOperationError
from mpds_next._utils.av import AVReader, AVWriter, av_ensure_codec_log_level, av_set_stream_mappings
from mpds_generic.primitives.interval import Interval
from mpds_generic.dataset.proto import Selection, compose_selections, Transform, compose_transforms, ProtoMPDataset, MPDatum, MPMetadata, Coord, Key, Value, NA
from mpds_generic.dataset.base import BaseMPDataset


_MP_STD_VERSION = "1.1.0"


class MPDataset(BaseMPDataset[Coord, Key, Value]):
    @classmethod
    def create(
        cls,
        resource: str | pathlib.Path | IO,
        metadata: MPMetadata[Key],
    ):
        _writer = AVWriter.open(
            resource, 
            format="mp4", 
            options={
                "movflags": (
                    "+use_metadata_tags"
                ),
            },
            hwaccel=mp_use_device._hwaccel,
        )

        _handlers: dict[Key, ProtoMPHandler] = dict()

        _metadata = MPMetadata(copy.deepcopy(metadata))

        def _init_container(
            container: av.container.OutputContainer,
            _metadata: MPMetadata[Key] = _metadata,
            _handlers: dict[Key, ProtoMPHandler] = _handlers,
        ):
            _metadata.setdefault("version", str(_MP_STD_VERSION))

            for _feature_key, _feature_metadata in _metadata["features"].items():
                _feature_time_base = _feature_metadata.setdefault("time_base", "1/1000000")
                if isinstance(_feature_time_base, float):
                    warnings.warn(
                        f"{cls}:{resource}:{_feature_key}: "
                        f"Time base {_feature_time_base} is a float. "
                        f"Unintended precision loss may occur"                
                    )

                _handler = mp_create_handler(_feature_metadata)
                _handlers[_feature_key] = _handler

                _stream = _handler.create_av_stream(container=container)

                _stream.time_base = fractions.Fraction(_feature_time_base)
                if _stream.codec_context is not None:
                    _stream.codec_context.time_base = fractions.Fraction(_feature_time_base)

                def _init_stream(
                    stream: av.stream.Stream,
                    frame: av.frame.Frame | av.Packet | None,
                    _handler: ProtoMPHandler = _handler,
                ):
                    return _handler.init_av_stream(stream, frame)

                _writer.stream_init_callbacks[_stream] = _init_stream

                av_ensure_codec_log_level(_stream)
                mp_use_device._configure_stream(_stream)

                av_set_stream_mappings(
                    container,
                    stream_mappings={
                        _stream.index: _stream
                    },
                )
                _feature_metadata["index"] = _stream.index

            _stream_time_bases = (
                stream.codec_context.time_base 
                if stream.codec_context is not None else 
                stream.time_base 
                for stream in container.streams
            )
            _common_timescale = math.lcm(*(
                time_base.denominator 
                for time_base in _stream_time_bases 
                if time_base is not None
            ))
            container.options["movie_timescale"] = str(_common_timescale)

        _writer.container_init_callback = _init_container

        def _commit_metadata(
            container: av.container.OutputContainer,
            _metadata: MPMetadata[Key] = _metadata,
        ):
            container.metadata["mpds_metadata"] = _MPMetadataHandler.save(_metadata)

        _writer.container_start_muxing_callback = _commit_metadata

        def _metadata_provider(self: "MPDataset", _metadata: MPMetadata[Key] = _metadata):
            keys = None
            if self._selection is not None:
                keys = self._selection.keys
            return _MPMetadataHandler.select(
                _metadata,
                feature_keys=keys,
            )

        def _handler_provider(self: "MPDataset", key: Key, _handlers: dict[Key, ProtoMPHandler] = _handlers):
            return _handlers[key]

        return cls(
            _reader_or_writer=_writer,
            _reader_or_writer_autoclose=True,
            _metadata_provider=_metadata_provider,
            _handler_provider=_handler_provider,
            _name=resource,
        )

    @classmethod
    def open(
        cls,
        resource: str | pathlib.Path | IO,
    ):
        _reader = AVReader.open(
            resource, 
            format="mp4",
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
            _name=resource,
        )

    def __init__(
        self,
        _reader_or_writer: AVReader | AVWriter,
        _reader_or_writer_autoclose: bool = False,
        _selection: Selection | None = None,
        _transform: Transform | None = None,
        _metadata_provider: Callable[["MPDataset"], MPMetadata[Key]] | None = None,
        _handler_provider: Callable[["MPDataset", Key], ProtoMPHandler] | None = None,
        _name: Any | None = None,
    ):
        self._reader_or_writer = _reader_or_writer
        self._reader_or_writer_autoclose = _reader_or_writer_autoclose

        self._selection = _selection
        self._transform = _transform

        if _metadata_provider is None:
            @functools.cache
            def _metadata_provider_f(self: "MPDataset"):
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
            _metadata_provider = _metadata_provider_f
        self._metadata_provider = _metadata_provider

        if _handler_provider is None:
            @functools.cache
            def _handler_provider_f(self: "MPDataset", key: Key):
                metadata = self.__mpdataset_metadata__["features"][key]
                return mp_create_handler(metadata=metadata)
            _handler_provider = _handler_provider_f
        self._handler_provider = _handler_provider

        self._name = _name

    @property
    def __mpdataset_name__(self):
        return self._name

    def __mpdataset_view__(
        self, 
        selection: Selection | None = None, 
        transform: Transform | None = None,
    ) -> ProtoMPDataset:
        selection = compose_selections(self._selection, selection)
        transform = compose_transforms(self._transform, transform)

        return self.__class__(
            _reader_or_writer=self._reader_or_writer,
            _reader_or_writer_autoclose=self._reader_or_writer_autoclose,
            _selection=selection,
            _transform=transform,
            _metadata_provider=self._metadata_provider,
            _handler_provider=self._handler_provider,
            _name=self._name,
        )

    @property
    def __mpdataset_metadata__(self):
        return self._metadata_provider(self)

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

    def _select_stream_key_mapping(self, selection: Selection[Coord, Key] | None = None):
        if selection is not None and selection.keys is not None:
            return bidict.bidict({key: self._stream_key_mapping[key] for key in selection.keys})
        return self._stream_key_mapping

    def __mpdataset_count__(self, selection: Selection[Coord, Key] | None = None):
        if not isinstance(self._reader_or_writer, AVReader):
            raise MPUnsupportedOperationError(self)

        reader = self._reader_or_writer

        selection = compose_selections(self._selection, selection)

        stream_key_mapping = self._select_stream_key_mapping(selection=selection)

        time_query = (
            selection.coords
            if selection is not None else
            None
        )

        return {
            stream_key_mapping.inverse[stream_key]: frame_count
            for stream_key, frame_count in reader.count_frames(
                stream_keys=stream_key_mapping.values(),
                time_query=time_query,
            ).items()
        }

    def __mpdataset_get_coord_range__(self, selection: Selection[Coord, Key] | None = None):
        if not isinstance(self._reader_or_writer, AVReader):
            # TODO implement
            raise NotImplementedError

        reader = self._reader_or_writer

        stream_key_mapping = self._select_stream_key_mapping(selection=selection)

        time_ranges: dict[Key, Interval[Coord]] = {}

        for stream_key, time_range in (
            reader.get_time_ranges(stream_keys=stream_key_mapping.values()).items()
        ):
            if time_range is None:
                time_range = Interval(float("nan"), float("nan"), inclusive=(True, False))
            key = stream_key_mapping.inverse[stream_key]
            if self._selection is not None and self._selection.coords is not None:
                # TODO impl for discrete coords!!!
                selection_range = ...
                match self._selection.coords:
                    case Interval() as _selection_range:
                        selection_range = _selection_range
                    case _ as _coords:
                        selection_range = Interval(min(_coords), max(_coords), inclusive=(True, True))
                time_range = Interval.intersect(time_range, selection_range)
            time_ranges[key] = time_range

        return time_ranges

    def __mpdataset_read__(
        self, 
        selection: Selection[Coord, Key] | None = None,
        include_value: bool = True,
    ):
        if not isinstance(self._reader_or_writer, AVReader):
            raise MPUnsupportedOperationError(self)

        reader = self._reader_or_writer

        selection = compose_selections(self._selection, selection)

        stream_key_mapping = (
            self._select_stream_key_mapping(selection=selection)
        )

        transform = self._transform

        if not include_value:
            for stream_key, timestamp in reader.iter_timestamps(
                stream_keys=stream_key_mapping.values(),
                # TODO impl for discrete coords!!!
                time_query=selection.coords if selection is not None else None,
            ):
                yield MPDatum(
                    coord=timestamp, 
                    key=stream_key_mapping.inverse[stream_key],
                )
            return

        def _create_datum_stream(frame_stream: Iterable[tuple[int, av.frame.Frame | av.Packet]]):
            for stream_key, frame in frame_stream:
                key = stream_key_mapping.inverse[stream_key]
                handler = self._handler_provider(self, key)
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
                # TODO FIXME keep coord order!!!!!
                if selection is None or selection.contains(datum.coord):
                    yield datum

                if selection is not None:
                    if selection.is_left_of_or_at(datum.coord):
                        break

        yield from reader.iter_frames(
            stream_keys=stream_key_mapping.values(),
            # TODO use left_of(selection.coords)
            time_cursor=(
                selection.left
                if selection is not None
                else None
            ),
            transform=_reader_frame_transform,
        )

    def __mpdataset_write__(
        self,
        datums: Iterable[MPDatum[Coord, Key, Value]],
    ):
        def _compute_pts_safe(
            time: ...,
            time_base: ...,
        ):
            pts = time / time_base
            # TODO FIXME warn only when user specified
            if True:
                if not float(pts).is_integer():
                    warnings.warn(
                        f"Time {time} not divisible by time base {time_base}, "
                        f"timing accuracy may suffer: {pts}"
                    )
            return int(round(pts))    
        
        if not isinstance(self._reader_or_writer, AVWriter):
            raise MPUnsupportedOperationError(self)

        writer = self._reader_or_writer

        stream_key_mapping = self._select_stream_key_mapping(selection=None)

        for datum in datums:
            stream_key = stream_key_mapping[datum.key]

            def frame_factory(
                stream: av.stream.Stream, 
                suggested_pts: int | None,
                datum: MPDatum[Coord, Key, Value] = datum,
            ):
                feature_handler = self._handler_provider(self, datum.key)
                frame = feature_handler.save(datum.value)

                match frame:
                    case av.Packet() as _packet:
                        assert stream.time_base is not None
                        _packet.time_base = stream.time_base                
                    case av.frame.Frame() as _frame:
                        _frame.time_base = stream.codec_context.time_base
                    
                match datum.coord:
                    case _x if _x is NA:
                        # TODO default to 0 when pts is None??
                        frame.pts = suggested_pts if suggested_pts is not None else 0
                        frame.duration = 1                                    

                    # TODO rm 
                    # case Interval() as _time_interval:
                    #     if _time_interval.inclusive != (True, False):
                    #         raise MPUnsupportedOperationError(_time_interval)
                    #     assert frame.time_base is not None
                    #     frame.pts = _compute_pts_safe(_time_interval.begin, frame.time_base)
                    #     frame.duration = _compute_pts_safe(
                    #         _time_interval.end - _time_interval.begin, frame.time_base
                    #     )
                    
                    case _ as _timestamp:
                        assert frame.time_base is not None
                        frame.pts = _compute_pts_safe(_timestamp, frame.time_base)
                        frame.duration = 1

                return frame

            writer.add_frame(
                stream_key=stream_key,
                frame_factory=frame_factory,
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
