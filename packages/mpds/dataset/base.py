# SPDX-License-Identifier: Apache-2.0

import abc
import contextlib
import fractions
from typing import IO, Any, Iterable, Generic, TypeVar
from typing_extensions import NotRequired, TypedDict


# TODO rm
# from mpds.handlers.base import ProtoMPHandler


MPTimeLike = int | float | fractions.Fraction
r"""
All types that can represent time in seconds.
Designed to be used for the time and duration parameters 
in :obj:`MPDataset` and related classes.
"""


MPFeatureKeyT = TypeVar("MPFeatureKeyT", bound=str)
r"""
TODO doc
"""


MPFeatureDataT = TypeVar("MPFeatureDataT")
r"""
TODO doc
"""


class MPMetadata(TypedDict, Generic[MPFeatureKeyT], extra_items=Any):
    r"""
    Motion-Picture Dataset (MPDS) metadata.
    TODO link to standard
    """

    version: NotRequired[str]
    r"""
    Semantic version string. 
    TODO link to standard
    """
    features: dict[MPFeatureKeyT, "MPFeatureMetadata"]
    r"""
    Mapping from feature keys to their corresponding metadata. 
    TODO link to standard
    """


class MPFeatureMetadata(TypedDict, extra_items=Any):
    r"""
    Metadata of a feature in Motion-Picture Dataset (MPDS).
    TODO link to standard
    """

    type: str
    r"""
    Type of the feature, which determines 
    how the data of the feature is encoded and decoded.
    TODO link to standard
    """
    time_base: NotRequired[str | int | float]
    r"""
    Time base of the feature in seconds. 
    The time base is the smallest representable timestamp step for
    the feature. If unspecified, the default 1 microsecond time base is used (`"1/1000000"`).
    The following formats are supported:
    - Integer or float: interpreted as is (e.g. ``0.01``).
    - String: interpreted as string representation 
    of an integer, a float, or a fraction (e.g. ``"0.01"``, ``"1/100"``).
    TODO link to standard
    """
    index: NotRequired[int]
    r"""
    Index of the feature, which MAY correspond
    to the stream/track index in the underlying container.
    TODO link to standard
    """
    lossless: NotRequired[bool]
    r"""
    Whether or not the feature is encoded without any loss of information.
    TODO link to standard
    """


class ProtoMPDataset(
    Generic[MPFeatureKeyT, MPFeatureDataT], 
    contextlib.AbstractContextManager["ProtoMPDataset"], 
    abc.ABC,
):
    r"""
    Abstract interface for Motion-Picture Dataset (MPDS).

    This interface defines the public dataset operations shared by readable,
    writable, and read-write dataset implementations.

    A concrete implementation MAY support only a subset of the operations.
    Unsupported operations SHOULD raise :class:`NotImplementedError`.
    """

    @classmethod
    @abc.abstractmethod
    def create(
        cls,
        resource: str | IO,
        metadata: MPMetadata[MPFeatureKeyT],
        # TODO deprecate
        time_base: MPTimeLike | dict[MPFeatureKeyT, MPTimeLike] | None = None,
        # TODO rm
        # handler: ProtoMPHandler[MPFeatureDataT] | None = None,
    ) -> "ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT]":
        r"""
        Create a new dataset.

        :param resource:
            URL, path, or buffer referencing the underlying storage resource
            of the dataset to open, e.g. ``"some/path/to/dataset.mpds"``
            or ``io.BytesIO()``.
        :param metadata:
            Metadata describing the dataset, including feature keys and
            feature types.
        :param handler:
            Handler to use for encoding and decoding feature data.
            If unspecified, a default handler is used.            
        :returns:
            The created dataset.
        """

        ...

    @classmethod
    @abc.abstractmethod
    def open(
        cls,
        resource: str | IO,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
        # TODO rm
        # handler: ProtoMPHandler[MPFeatureDataT] | None = None,
    ) -> "ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT]":
        r"""
        Open an existing dataset.

        :param resource:
            Path, URL, or buffer referencing the underlying dataset resource.
            See :meth:`create` for examples.
        :param feature_keys:
            Optional subset of feature keys to expose. If unspecified, all
            features are exposed.
        :param handler:
            Handler to use for encoding and decoding feature data.
            If unspecified, a default handler is used.
        :returns:
            The opened dataset.
        """

        ...

    @abc.abstractmethod
    def close(self) -> None:
        r"""
        Finalize the dataset and release associated resources.
        """

        ...

    @abc.abstractmethod
    def select(
        self,
        feature_keys: Iterable[MPFeatureKeyT] | None = None,
    ) -> "ProtoMPDataset[MPFeatureKeyT, MPFeatureDataT]":
        r"""
        Select a subset of features from this dataset.

        :param feature_keys:
            Feature keys to expose. If unspecified, all features are exposed.
        :returns:
            A dataset view exposing the selected features.
        """

        ...

    @property
    @abc.abstractmethod
    def metadata(self) -> MPMetadata[MPFeatureKeyT]:
        r"""
        Metadata of this dataset.

        The metadata includes the MPDS version and feature definitions.
        A selected dataset view may return metadata containing only the
        selected features.
        """

        ...

    @property
    @abc.abstractmethod
    def time_bases(self) -> dict[MPFeatureKeyT, fractions.Fraction]:
        r"""
        Time base of each feature in seconds.

        The time base is the smallest representable timestamp step for a
        feature.
        """

        ...

    @property
    @abc.abstractmethod
    def counts(self) -> dict[MPFeatureKeyT, int]:
        r"""
        Number of data points for each feature.
        """

        ...

    @property
    @abc.abstractmethod
    def duration(self) -> MPTimeLike | None:
        r"""
        Dataset duration in seconds.

        Returns ``None`` if the duration is unknown.
        """

        ...

    def add(
        self,
        data: dict[MPFeatureKeyT, MPFeatureDataT],
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
    ) -> None:
        r"""
        Add one frame or sample group to the dataset.

        :param data:
            Mapping from feature keys to feature data.
        :param time:
            Timestamp of the added data in seconds. If unspecified, the
            implementation may infer or assign the timestamp.
        :param duration:
            Duration of the added data in seconds. If unspecified, the
            implementation may infer or assign the duration.
        :raises NotImplementedError:
            If the dataset does not support writing.
        """

        raise NotImplementedError(
            f"{self.__class__.__name__} does not support add()"
        )

    def items(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ) -> Iterable[tuple[MPTimeLike, dict[MPFeatureKeyT, MPFeatureDataT]]]:
        r"""
        Iterate over data in a time range.

        The default interval is interpreted as ``[time, time + duration)``.

        :param time:
            Start time in seconds. If unspecified, iteration starts from the
            beginning of the dataset.
        :param duration:
            Duration in seconds. If unspecified, iteration continues until the
            end of the dataset.
        :param inclusive:
            Pair indicating whether the interval begin and end are inclusive.
        :returns:
            Iterable of ``(time, data)`` pairs.
        :raises NotImplementedError:
            If the dataset does not support reading.
        """

        raise NotImplementedError(
            f"{self.__class__.__name__} does not support items()"
        )

    def get(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
        inclusive: tuple[bool, bool] = (True, False),
    ) -> tuple[
        dict[MPFeatureKeyT, list[MPTimeLike]],
        dict[MPFeatureKeyT, list[MPFeatureDataT]],
    ]:
        r"""
        Get data in a time range.

        The default interval is interpreted as ``[time, time + duration)``.

        :param time:
            Start time in seconds. If unspecified, reading starts from the
            beginning of the dataset.
        :param duration:
            Duration in seconds. If unspecified, reading continues until the
            end of the dataset.
        :param inclusive:
            Pair indicating whether the interval begin and end are inclusive.
        :returns:
            ``(times, data)``, where ``times`` maps feature keys to timestamps
            and ``data`` maps feature keys to decoded feature data.
        :raises NotImplementedError:
            If the dataset does not support reading.
        """

        raise NotImplementedError(
            f"{self.__class__.__name__} does not support get()"
        )

    # TODO
    # @property
    # def cache(self) -> "MPDatasetCacheContext[MPFeatureKeyT, MPFeatureDataT]":
    #     r"""
    #     Cache context for this dataset.

    #     Concrete readable implementations may override this property.
    #     """

    #     raise NotImplementedError(
    #         f"{self.__class__.__name__} does not support cache"
    #     )