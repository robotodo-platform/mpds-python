# SPDX-License-Identifier: Apache-2.0

import abc
import fractions
import io
import copy
import json
import warnings
import collections
import dataclasses
from types import MappingProxyType
from typing import IO, Generic, Iterable, TypedDict, TypeVar, Generic

import semver
import av
import av.stream
import av.container
import av.codec
import av.frame
import av.error
from sortedcontainers import SortedDict
from mpds.handlers.base import ProtoHandler, UnsupportedType
from mpds.handlers.default import handler
from mpds.device import mp_use_device
from mpds.utils.time_queue import TimeQueue
from mpds.utils.av import av_is_video_format_equal, av_compute_num_reordering_frames


MPTimeT = TypeVar("MPTimeT", float, fractions.Fraction)
MPFeatureNameT = TypeVar("MPFeatureNameT", bound=str)
MPFeatureDataT = TypeVar("MPFeatureDataT")


MPMetadata = TypedDict(
    "MPMetadata", 
    {
        "version": str,
        "features": dict[MPFeatureNameT, "MPFeatureMetadata"],
    }, 
    total=False,
)


MPFeatureMetadata = TypedDict(
    "MPFeatureMetadata", 
    {
        "index": int,
        "type": str,
    }, 
    total=False,
)


MPData = dict[MPFeatureNameT, MPFeatureDataT]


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
            if semver.Version.parse(version) > semver.Version(1):
                raise NotImplementedError("TODO")

        features = metadata.get("features", {})
        # TODO
        ...


class MPDataset(Generic[MPTimeT, MPFeatureNameT]):
    default_handler = handler

    @classmethod
    def create(
        cls, 
        resource: str | IO,
        metadata: MPMetadata[MPFeatureNameT],
        time_base: MPTimeT | dict[MPFeatureNameT, MPTimeT] | None = None,
        compression: float | dict[MPFeatureNameT, float] | None = None,
        handler: ProtoHandler = default_handler,
    ):
        r"""
        Create the dataset.

        :param resource: 
            URL, path, or buffer referencing the underlying storage resource 
            of the created dataset.
            For example, ``"udp://localhost:1234"``, 
            ``"some/path/to/dataset.mpds"``, ``io.BytesIO()``, etc.
        :param metadata:
            Metadata describing the dataset, including the features and their types.
            TODO doc
        :param time_base:
            Time base of the dataset (Unit: frames per second), 
            which determines the timing accuracy of the frames in the dataset.
            For example, if the times passed to :obj:`add` are all multiples 
            of 1/30, then a time base of 1/30 is sufficient to represent 
            the timing of the frames without loss of accuracy.
            If unspecified, the default time base of the handler and codec will be used.
        :param compression:
            Compression level of the dataset (Unit: percent), 
            which determines the trade-off between the size of the dataset and
            the quality of the frames in the dataset.
            The value should be between 0 and 1, where 0 means no compression (i.e. best quality) 
            and 1 means maximum compression (i.e. worst quality).
            If unspecified, the default compression level of the handler and codec will be used.
            The statistical distribution of such value depends on the handler and codec used for each feature.
        :param handler:
            Handler to use for encoding and decoding feature data. 
            The default handler :obj:`default_handler` if unspecified.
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
            hwaccel=mp_use_device._hwaccel,
        )

        metadata = copy.deepcopy(metadata)

        # TODO
        metadata.setdefault("version", "1.0.0")
        for feature_key, feature in metadata["features"].items():
            stream_compression = None
            match compression:
                case dict():
                    stream_compression = compression.get(feature_key, None)
                case _:
                    stream_compression = compression
            # TODO warn if clipped
            if stream_compression is not None:
                stream_compression = max(0., min(1., stream_compression))

            stream_time_base = None
            match time_base:
                case dict():
                    stream_time_base = time_base.get(feature_key, None)
                case _:
                    stream_time_base = time_base

            # TODO support options? necesito? use ._av_streams[...].options directly?
            match handler.resolve_codec(
                data_type=feature["type"], 
                container=container,
                compression=stream_compression,
            ):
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
                        options=options,
                    )
                case unknown:
                    raise ValueError(f"Invalid resolved codec and options: {unknown}")

            if stream_time_base is not None:
                stream.time_base = stream_time_base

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
        handler: ProtoHandler = default_handler,
    ):
        r"""
        Open an existing dataset.

        :param resource:
            URL, path, or buffer referencing the underlying storage resource 
            of the dataset to open (e.g. ``"some/path/to/dataset.mpds"``, ``io.BytesIO()``).
        :param handler:
            Handler to use for encoding and decoding feature data. 
            The default handler :obj:`default_handler` if unspecified.
        :returns:
            The opened dataset.
        """

        container = av.open(
            resource, 
            mode="r", 
            format="mp4",
            hwaccel=mp_use_device._hwaccel,
        )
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

    def __enter__(self):
        return self
    
    def __exit__(self, *_):
        self.close()

    # TODO 
    def close(self):
        r"""
        Close the opened/created dataset 
        and release any resources associated with it.
        Oftentimes this is necessary to finalize 
        the writing of the dataset (and make it available for reading).
        """

        container = self._av_container
        match container:
            case av.container.OutputContainer():
                for stream in container.streams:
                    match stream:
                        case av.VideoStream() | av.AudioStream():
                            for packet in stream.encode():
                                container.mux(packet)
                        case av.stream.DataStream():
                            continue
                container.close()
            case av.container.InputContainer():
                container.close()
            case unknown:
                raise ValueError(f"Impossible: {unknown}")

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

        result = dict[MPFeatureNameT, av.stream.Stream]()
        # TODO
        assert "features" in metadata
        for feature_key, feature in metadata["features"].items():
            # TODO
            assert "index" in feature
            index = feature["index"]
            stream = self._av_container.streams[index]
            result[feature_key] = stream

        return result

    def add(self, data: MPData, time: MPTimeT | None = None):
        r"""
        Add one frame to this dataset.

        TODO examples

        :param data:
            Data to add, mapping feature keys in 
            :obj:`self.metadata["features"]` to their corresponding data.
        :param time:
            Time in which the frame appears (Unit: seconds). 
            TODO If unspecified, the time of the frame will be determined.
        """

        def _compute_pts(time, time_base, warn_division: bool = True):
            pts = time / time_base
            if warn_division:
                if not float(pts).is_integer():
                    warnings.warn(
                        f"Time {time} not divisible by time base {time_base}, "
                        f"timing accuracy may suffer: {pts}. "
                        f"Create a new dataset with a compatible time base"
                    )
            return int(round(pts))

        # TODO
        container: av.container.OutputContainer = self._av_container
        match container:
            case av.container.InputContainer():
                raise NotImplementedError(
                    f"Writing data mid reading is not "
                    f"a supported feature of {container!r}. "
                    f"Create a new dataset using {self.__class__.create} "
                    f"and transfer the frames manually"
                )
            case av.container.OutputContainer():
                pass
            case unknown:
                raise ValueError(f"Impossible: {unknown}")
            
        packets = list[av.Packet]()

        for feature_key, feature_value in data.items():
            if feature_key not in self.metadata["features"]:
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
                    # TODO NOTE required for last packet
                    packet.duration = _compute_pts(1, time_base=stream.time_base)
                    # TODO required?
                    # packet.pts = 0
                    # packet.dts = 0
                    packets.append(packet)
                case av.VideoFrame() as frame:
                    assert isinstance(stream, av.VideoStream), stream
                    # TODO rm
                    # stream.height = frame.height
                    # stream.width = frame.width
                    # stream.format = frame.format
                    if not av_is_video_format_equal(stream.format, frame.format):
                        if stream.codec.video_formats is not None:
                            format_best, _ = av.codec.find_best_pix_fmt_of_list(
                                stream.codec.video_formats,
                                src_pix_fmt=frame.format,
                                has_alpha=False,
                            )
                            if format_best is None:
                                raise NotImplementedError("TODO")
                            # NOTE width and height are not filled by find_best_pix_fmt_of_list
                            stream.format = av.VideoFormat(
                                name=format_best.name,
                                width=frame.width,
                                height=frame.height,
                            )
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

    @property
    def duration(self):
        r"""
        Duration of this dataset (Unit: seconds).
        """

        container = self._av_container
        match container:
            case av.container.InputContainer():
                if container.duration is None:
                    return None
                return fractions.Fraction(container.duration, av.time_base)
            case av.container.OutputContainer():
                raise NotImplementedError(
                    f"Duration is not available on newly created dataset "
                    f"because the underlying {container!r} does not support it"
                )
            case unknown:
                raise ValueError(f"Impossible: {unknown}")
            
    def _iter_frames(
        self, 
        streams: Iterable[av.stream.Stream] | None = None, 
        # TODO
        time: float | None = None, 
        duration: float | None = None,
    ):
        # TODO
        container = self._av_container
        match container:
            case av.container.InputContainer():
                pass
            case av.container.OutputContainer():
                raise NotImplementedError(
                    f"Reading data mid writing is not "
                    f"a supported feature of {container!r}. "
                    f"Call {self.__class__.open} after writing is finalized"
                )
            case unknown:
                raise ValueError(f"Impossible: {unknown}")
            
        def _iter_frames_impl(
            container: av.container.InputContainer, 
            streams: Iterable[av.stream.Stream] | None = None,
        ):
            for packet in container.demux(
                streams=(
                    [stream.index for stream in streams] 
                    if streams is not None else 
                    None
                )
            ):
                stream = packet.stream
                match stream:
                    case av.VideoStream():
                        try:
                            for frame in packet.decode():
                                assert isinstance(frame, av.VideoFrame)
                                yield stream, frame
                        except av.error.EOFError:
                            pass
                    case av.AudioStream():
                        # TODO !!!
                        ...
                    case av.stream.DataStream():
                        yield stream, packet
                    case _:
                        # TODO
                        pass
            
        # TODO
        if time is not None:
            container.seek(int(round(time * av.time_base)), backward=True, any_frame=False)

        # TODO
        initial_times_by_stream = dict()

        for stream, frame in _iter_frames_impl(container, streams=streams):
            # TODO
            if frame.pts is None:
                continue
            if frame.time_base is None:
                # TODO
                raise NotImplementedError("TODO")
            
            frame_time = frame.pts * frame.time_base
            if time is not None:
                if frame_time < time:
                    continue

            if duration is not None:
                initial_times_by_stream.setdefault(stream, frame_time)
                if frame_time - initial_times_by_stream[stream] >= duration:
                    break

            yield stream, frame_time, frame

    def _iter_frames_by_feature(
        self,
        # TODO
        time: float | None = None, 
        duration: float | None = None,
    ):
        features_by_stream = {
            self._av_container.streams[feature["index"]]: (feature_key, feature)
            for feature_key, feature in self.metadata["features"].items()
        }

        for stream, frame_time, frame in self._iter_frames(
            streams=features_by_stream.keys(),
            time=time,
            duration=duration,
        ):
            feature_key, _ = features_by_stream[stream]
            yield feature_key, frame_time, frame
    
    def get(
        self, 
        time: float | None = None, 
        duration: float | None = None,
    ):
        r"""
        Get one or more frames from this dataset.

        :param time:
            Time at which to get the frame(s) (Unit: seconds).
            TODO If unspecified, read from the beginning of the dataset.
        :param duration:
            Duration of the frame(s) to get (Unit: seconds).
            TODO If unspecified, read until the end of the dataset.
        :returns:
            A tuple of two dicts: (data, time), where data maps feature keys to
            the corresponding data, and time maps feature keys to the corresponding
            times of the returned frames.
        """

        # TODO
        frames_by_feature = collections.defaultdict(SortedDict)

        for feature_key, frame_time, frame in self._iter_frames_by_feature(
            time=time,
            duration=duration,
        ):
            # TODO
            frames_by_feature[feature_key][frame_time] = frame

        features = self.metadata["features"]

        time_result = {
            feature_key: [
                frame_time
                for frame_time in frames_by_feature[feature_key].keys()
            ]
            for feature_key, _ in features.items()
        }

        # TODO
        data_result = {
            # TODO use self._handler.load_many instead
            feature_key: [
                self._handler.load(
                    data_encoded=frame, 
                    data_type=feature["type"],
                )
                for frame in frames_by_feature[feature_key].values()
            ]
            for feature_key, feature in features.items()
        }

        return data_result, time_result

    @dataclasses.dataclass
    class _PendingItem:
        value: MPData = dataclasses.field(default_factory=MPData)
        num_reordered_frames: int = 0

    def items(
        self, 
        time: float | None = None, 
        duration: float | None = None,
    ) -> Iterable[tuple[MPTimeT, MPData]]:
        r"""
        TODO doc
        """
        
        frame_datas_pending = TimeQueue[fractions.Fraction, MPDataset._PendingItem](
            default_factory=MPDataset._PendingItem,
        )

        features = self.metadata["features"]
        
        num_reordered_frames_max = 0
        for stream in self._av_streams.values():
            num_reordered_frames_max += (
                av_compute_num_reordering_frames(stream)
                or
                0
            )

        for feature_key, frame_time, frame in self._iter_frames_by_feature(
            time=time,
            duration=duration,
        ):
            feature = features[feature_key]
            frame_data = self._handler.load(frame, data_type=feature["type"])
            frame_datas_pending[frame_time].value[feature_key] = frame_data

            if len(frame_datas_pending) <= 0:
                continue

            def done_key(time: MPTimeT, data: MPDataset._PendingItem):
                if data.value.keys() == features.keys():
                    return True
                
                if data.num_reordered_frames > num_reordered_frames_max:
                    return True
                
                # TODO 
                if frame_time - time > 0:
                    data.num_reordered_frames += 1            

                return False

            result = frame_datas_pending.pop(done_key=done_key)
            if result is not None:
                # TODO
                time, data = result
                yield time, data.value

        # NOTE drain pending frames
        while len(frame_datas_pending) > 0:
            time, data = frame_datas_pending.pop()
            yield time, data.value
