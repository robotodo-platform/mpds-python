# SPDX-License-Identifier: Apache-2.0

import abc
import fractions
import io
import copy
import json
import warnings
import collections
from types import MappingProxyType
from typing import IO, Generic, Iterable, TypedDict, TypeVar, Generic

from mpds_legacy.handlers.base import ProtoHandler, UnsupportedType
from mpds_legacy.handlers.default import handler
# TODO
from mpds_legacy.utils.time_queue import TimeQueue

import semver
import av
import av.stream
import av.container
import av.frame


TimeT = TypeVar("TimeT", bound=float)
FeatureNameT = TypeVar("FeatureNameT", bound=str)
FeatureDataT = TypeVar("FeatureDataT")


MPMetadata = TypedDict("MPMetadata", {
    "version": str,
    "features": dict[FeatureNameT, "MPFeatureMetadata"],
}, total=False)


MPFeatureMetadata = TypedDict("MPFeatureMetadata", {
    "index": int,
    "type": str,
}, total=False)


MPData = dict[FeatureNameT, FeatureDataT]


# TODO
# class ProtoMPDataset(abc.ABC, Generic[TimeT]):
#     # TODO private
#     # @property
#     # @abc.abstractmethod
#     # def metadata(self) -> MPMetadata:
#     #     ...

#     @abc.abstractmethod
#     async def set(self, time: TimeT, data: MPData):
#         ...

#     @abc.abstractmethod
#     async def get(self, time: TimeT) -> MPData:
#         ...

#     @abc.abstractmethod
#     async def stream(self, time: TimeT | None = None) -> Iterable[tuple[float, MPData]]:
#         ...


class _MPMetadataHandler:
    @classmethod
    def load(cls, metadata_encoded: str | bytes, validate: bool = True):
        metadata = MPMetadata(json.loads(metadata_encoded))
        if validate:
            cls.validate(metadata=metadata)
        return metadata

    @classmethod
    def save(cls, metadata: MPMetadata, validate: bool = True):
        if validate:
            cls.validate(metadata=metadata)
        return json.dumps(metadata)

    @classmethod
    def validate(cls, metadata: MPMetadata):
        version = metadata.get("version", None)
        if version is not None:
            if semver.compare(version, "1.0.0") > 0:
                raise NotImplementedError("TODO")

        features = metadata.get("features", {})
        # TODO
        ...


class MPDataset(Generic[TimeT, FeatureNameT]):
    @classmethod
    def create(
        cls, 
        resource: str | IO,
        metadata: MPMetadata,
        handler: ProtoHandler = handler,
    ):
        r"""
        Create the dataset.

        :param resource: 
            URL, path, or buffer referencing the underlying storage resource 
            of the created dataset (e.g. ``"some/path/to/dataset.mpds"``, ``io.BytesIO()``).
        :param metadata:
            Metadata describing the dataset, including the features and their types.
        :param handler:
            Handler to use for encoding and decoding feature data. 
            The default handler :obj:`handler` if unspecified.
        :returns:
            The created dataset.
        """

        # TODO custom resource handler for non-file resources (e.g. in-memory buffers, cloud storage, git, etc.)

        container = av.open(
            resource, 
            mode="w", 
            format="mp4", 
            options={
                "movflags": "+use_metadata_tags",
            },
        )

        metadata = copy.deepcopy(metadata)

        # TODO
        metadata.setdefault("version", "1.0.0")
        for _, feature in metadata["features"].items():
            # TODO support options
            match handler.resolve_codec(data_type=feature["type"], container=container):
                case UnsupportedType():
                    raise NotImplementedError(f"TODO: {feature}")
                case None, options:
                    stream = container.add_data_stream(
                        codec_name="bin_data",
                        options=options,
                    )
                case codec_name, options:
                    stream = container.add_stream(
                        codec_name=codec_name,
                        # TODO ? rate=30,
                        options=options,
                    )
                case unknown:
                    raise ValueError(f"Invalid resolved codec and options: {unknown}")
            feature["index"] = stream.index

        container.metadata["mpds_metadata"] = _MPMetadataHandler.save(metadata)

        # TODO    
        return cls(
            _av_container=container,
            _handler=handler,
        )
    
    @classmethod
    def open(
        cls,
        resource: str | IO,
        handler: ProtoHandler = handler,
    ):
        r"""
        Open an existing dataset.

        :param resource:
            URL, path, or buffer referencing the underlying storage resource 
            of the dataset to open (e.g. ``"some/path/to/dataset.mpds"``, ``io.BytesIO()``).
        :param handler:
            Handler to use for encoding and decoding feature data. 
            The default handler :obj:`handler` if unspecified.
        :returns:
            The opened dataset.
        """

        container = av.open(resource, mode="r", format="mp4")
        # TODO    
        return cls(
            _av_container=container,
            _handler=handler,
        )

    def __init__(
        self, 
        _av_container: av.container.Container,
        _handler: ProtoHandler = handler,
    ):
        self._av_container = _av_container
        self._handler = _handler

    @property
    def metadata(self) -> MPMetadata:
        r"""
        Read-only metadata of this dataset.
        """

        value = _MPMetadataHandler.load(self._av_container.metadata["mpds_metadata"])
        return MappingProxyType(value)
    
    @property
    def _av_streams(self):
        metadata = self.metadata

        result = dict[FeatureNameT, av.stream.Stream]()
        # TODO
        assert "features" in metadata
        for feature_key, feature in metadata["features"].items():
            # TODO
            assert "index" in feature
            index = feature["index"]
            stream = self._av_container.streams[index]
            result[feature_key] = stream

        return result

    def add(self, data: MPData, time: TimeT | None = None):
        def _compute_pts(time, time_base, warn_division: bool = True):
            pts = time / time_base
            if warn_division:
                if not float(pts).is_integer():
                    warnings.warn(
                        f"Time {time} not divisible by time base {time_base}, "
                        f"timing accuracy may suffer: {pts}"
                    )
            return int(round(pts))

        # TODO
        container: av.container.OutputContainer = self._av_container
        packets = list[av.Packet]()

        for feature_key, feature_value in data.items():
            if  feature_key not in self.metadata["features"]:
                raise ValueError(
                    f"""Feature {feature_key!r} not one of features present in metadata: """
                    f"""{list(self.metadata["features"].keys())}"""
                )

            feature_metadata = self.metadata["features"][feature_key]

            # TODO
            # match feature_value:
            #     case av.Packet() | av.VideoFrame() | av.AudioFrame():
            #         ...
            #     case _:
            #         ...

            if feature_key not in self._av_streams:
                raise ValueError("Impossible")

            stream = self._av_streams[feature_key]
            if stream.time_base is None:
                # TODO is this a sane default?
                stream.time_base = fractions.Fraction(1, av.time_base)
            
            if stream.codec_context is not None:
                # TODO
                if stream.codec_context.time_base is None:
                    stream.codec_context.time_base = stream.time_base

            # TODO skip encoding if already av.Packet
            feature_value_encoded = self._handler.save(
                feature_value,
                data_type=feature_metadata["type"],
            )
            match feature_value_encoded:
                case av.Packet() as packet:
                    assert isinstance(stream, av.stream.DataStream), stream
                    packet.stream = stream
                    if time is not None:
                        packet.pts = _compute_pts(time, time_base=stream.time_base)
                    # TODO required?
                    # packet.pts = 0
                    # packet.dts = 0
                    packets.append(packet)
                case av.VideoFrame() as frame:
                    assert isinstance(stream, av.VideoStream), stream
                    stream.height = frame.height
                    stream.width = frame.width
                    # TODO
                    if time is not None:
                        frame.pts = _compute_pts(time, time_base=stream.codec_context.time_base)
                    packets.extend(
                        stream.encode(frame.reformat(format=stream.format))
                    )
                case av.AudioFrame() as frame:
                    assert isinstance(stream, av.AudioStream), stream
                    # TODO
                    if time is not None:
                        frame.pts = _compute_pts(time, time_base=stream.codec_context.time_base)
                    packets.extend(
                        stream.encode(frame)
                    )
                case UnsupportedType() as error:
                    # TODO better msg
                    raise NotImplementedError(f"TODO: {error}")
                case unknown:
                    # TODO
                    raise ValueError(
                        f"Invalid encoded data {unknown!r}, "
                        f"must be of type: {av.Packet, av.VideoFrame, av.AudioFrame}"
                    )

        # TODO time
        for packet in packets:
            container.mux(packet)

    # TODO
    def get(self, time: ... = None, duration: ... = None) -> MPData:
        # TODO
        container: av.container.InputContainer = self._av_container

        # TODO
        frames_by_feature = collections.defaultdict(list)
        initial_times_by_feature = dict()
        match duration:
            case dict():
                durations_by_feature = dict(duration)
            case _:
                durations_by_feature = collections.defaultdict(duration)

        features = self.metadata["features"]
        features_by_index = dict[int, tuple[FeatureNameT, MPFeatureMetadata]]()
        for feature_key, feature_metadata in features.items():
            features_by_index[feature_metadata["index"]] = (feature_key, feature_metadata)

        # TODO
        if time is not None:
            # TODO
            container.seek(int(round(time * av.time_base)), any_frame=True)

        for packet in container.demux():
            if not packet.stream.index in features_by_index:
                continue
            feature_key, feature = features_by_index[packet.stream.index]

            frames = list[av.frame.Frame | av.Packet]()

            match packet.stream:
                case av.VideoStream():
                    for frame in packet.decode():
                        assert isinstance(frame, av.VideoFrame)
                        frames.append(frame)
                case av.AudioStream():
                    # TODO !!!
                    ...
                case av.stream.DataStream():
                    if packet.pts is None:
                        # TODO
                        continue
                    frames.append(packet)
                case _:
                    # TODO
                    pass

            for frame in frames:
                # TODO
                if frame.pts is None:
                    continue
                if frame.time_base is None:
                    # TODO
                    raise NotImplementedError("TODO")
                frame_time = frame.pts * frame.time_base
                # TODO
                if durations_by_feature.get(feature_key, None) is not None:
                    if feature_key not in initial_times_by_feature:
                        initial_times_by_feature[feature_key] = frame_time
                    if frame_time - initial_times_by_feature[feature_key] > duration:
                        break
                # TODO
                frames_by_feature[feature_key].append(frame)

        # TODO
        return frames_by_feature

        # TODO next
        return {
            feature_key: self._handler.load(
                frames_by_feature[feature_key], 
                data_type=feature["type"],
            )
            for feature_key in features.keys()
        }

    # TODO 
    def close(self):
        container = self._av_container
        # TODO
        assert isinstance(container, av.container.OutputContainer)
        for stream in container.streams:
            match stream:
                case av.VideoStream() | av.AudioStream():
                    for packet in stream.encode():
                        container.mux(packet)
                case av.stream.DataStream():
                    continue
        container.close()