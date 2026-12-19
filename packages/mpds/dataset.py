# SPDX-License-Identifier: Apache-2.0
# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

"""Typed Cython binding for the native MPDS Dataset."""

import heapq
import io
import json
import os
import warnings
from collections.abc import Iterable, Iterator, Mapping
from fractions import Fraction
from typing import Any, BinaryIO, TypedDict
from typing_extensions import Self

import cython
from cython.operator import dereference, preincrement
import cython.cimports.mpds._bindings.dataset as core_dataset
import cython.cimports.mpds._bindings.device as core_device
import cython.cimports.mpds._bindings.datatypes.image as core_image
import cython.cimports.mpds._bindings.datatypes.tensor as core_tensor
import cython.cimports.mpds._bindings.utils.fraction as core_fraction
from cython.cimports.cpython.ref import PyObject
from cython.cimports.libcpp.map import map as cppmap
from cython.cimports.libcpp.memory import make_unique, shared_ptr, unique_ptr
from cython.cimports.libcpp.optional import optional
from cython.cimports.libcpp.string import string
from cython.cimports.libcpp.vector import vector

from mpds.datatypes.image import Image
from mpds.datatypes.tensor import Tensor
from mpds.codecs.common import DatasetCodecRegistry
from mpds.device import DeviceSpec, DeviceType
from mpds_generic.primitives.interval import Interval
from mpds_generic.primitives.null import NA
from mpds_generic.dataset.base import BaseDataset, Transform
from mpds_generic.dataset.protocol import (
    Coord,
    Key,
    Value,
    DatasetSample,
    DatasetSpec,
    Selection,
    compose_selections,
)
from mpds_generic.interpolators.base import Missing


@cython.cfunc
def _native_device(device: object) -> core_device.DeviceSpec:
    if isinstance(device, str):
        device = DeviceSpec(device)
    if not isinstance(device, DeviceSpec):
        raise TypeError("device must be a DeviceSpec or string")
    result: core_device.DeviceSpec = core_device.DeviceSpec()
    result.type = cython.cast(
        core_device.DeviceType, cython.cast(cython.int, device.type)
    )
    result.id = device.id
    return result


@cython.cclass
class ColumnCreateOptions:
    r"""
    Options for encoding and writing a single dataset column.
    """
    _value: core_dataset.ColumnCreateOptions

    def __init__(
        self,
        *,
        encoder: str | None = None,
        encoder_options: Mapping[str, str] | None = None,
        device: DeviceSpec | str | None = None,
        time_base: Fraction | int | float | str | None = None,
        time_rounding: bool = False,
    ) -> None:
        r"""
        Initialize column creation options.

        :param encoder:
            Encoder selector, or ``None`` for automatic selection.
        :param encoder_options:
            Backend-specific encoder options as string keys and values.
        :param device:
            Device specification or device string. Overrides the dataset device.
        :param time_base:
            Timestamp unit in seconds. Accepts a fraction, integer, float or
            rational string. If omitted, the default is one microsecond
            (``1/1000000`` second). Prefer exact fractions or rational strings
            to floats; a float emits a warning about possible precision loss.
        :param time_rounding:
            Whether to round coordinates to the nearest time-base tick,
            with ties rounded to even. By default, coordinates must lie
            exactly on the time-base grid.
        """
        self._value = core_dataset.ColumnCreateOptions()
        self._value.time_rounding = time_rounding
        if encoder is not None:
            self._value.encoder = cython.cast(string, encoder)
        if encoder_options is not None:
            self._value.encoder_options = encoder_options
        if device is not None:
            self._value.device = _native_device(device)
        if time_base is not None:
            if isinstance(time_base, float):
                warnings.warn(
                    "float time_base may lose precision; use Fraction or a rational string",
                    RuntimeWarning,
                    stacklevel=2,
                )
                time_base = str(time_base)
            self._value.time_base = core_fraction.fraction(Fraction(time_base))

    @property
    def encoder(self) -> str | None:
        r"""
        Encoder selector, or ``None`` for automatic selection.
        """
        return (
            self._value.encoder.value()
            if self._value.encoder.has_value()
            else None
        )

    @property
    def encoder_options(self) -> dict[str, str]:
        r"""
        Backend-specific encoder options.
        """
        return self._value.encoder_options

    @property
    def device(self) -> DeviceSpec | None:
        r"""
        Column device override, or ``None`` if unspecified.
        """
        if not self._value.device.has_value():
            return None
        device: core_device.DeviceSpec = self._value.device.value()
        return DeviceSpec(
            DeviceType(cython.cast(cython.int, device.type)), device.id
        )

    @property
    def time_base(self) -> Fraction | None:
        r"""
        Configured timestamp unit in seconds, or ``None`` if unspecified.
        """
        if not self._value.time_base.has_value():
            return None
        return core_fraction.python_fraction(self._value.time_base.value())


    @property
    def time_rounding(self) -> bool:
        r"""
        Whether off-grid coordinates may be rounded.
        """
        return self._value.time_rounding


class _ColumnCreateSettings(TypedDict, total=False):
    encoder: str | None
    encoder_options: Mapping[str, str]
    device: DeviceSpec | str | None
    time_base: Fraction | int | float | str | None
    time_rounding: bool


@cython.cclass
class ColumnOpenOptions:
    r"""
    Options for decoding a single dataset column.
    """
    _value: core_dataset.ColumnOpenOptions

    def __init__(
        self,
        *,
        decoder: str | None = None,
        decoder_options: Mapping[str, str] | None = None,
        device: DeviceSpec | str | None = None,
    ) -> None:
        r"""
        Initialize column opening options.

        :param decoder:
            Decoder selector, or ``None`` for automatic selection.
        :param decoder_options:
            Backend-specific decoder options as string keys and values.
        :param device:
            Device specification or device string. Overrides the dataset device.
        """
        self._value = core_dataset.ColumnOpenOptions()
        if decoder is not None:
            self._value.decoder = cython.cast(string, decoder)
        if decoder_options is not None:
            self._value.decoder_options = decoder_options
        if device is not None:
            self._value.device = _native_device(device)

    @property
    def decoder(self) -> str | None:
        r"""
        Decoder selector, or ``None`` for automatic selection.
        """
        return (
            self._value.decoder.value()
            if self._value.decoder.has_value()
            else None
        )

    @property
    def decoder_options(self) -> dict[str, str]:
        r"""
        Backend-specific decoder options.
        """
        return self._value.decoder_options

    @property
    def device(self) -> DeviceSpec | None:
        r"""
        Column device override, or ``None`` if unspecified.
        """
        if not self._value.device.has_value():
            return None
        device: core_device.DeviceSpec = self._value.device.value()
        return DeviceSpec(
            DeviceType(cython.cast(cython.int, device.type)), device.id
        )


class _ColumnOpenSettings(TypedDict, total=False):
    decoder: str | None
    decoder_options: Mapping[str, str]
    device: DeviceSpec | str | None


@cython.cclass
class CreateOptions:
    r"""
    Options for creating a dataset.
    """
    _value: core_dataset.CreateOptions

    def __init__(
        self,
        spec: DatasetSpec[Key],
        *,
        userdata: Any = NA,
        column_options: Mapping[
            Key, ColumnCreateOptions | _ColumnCreateSettings
        ]
        | None = None,
        codec_registry: DatasetCodecRegistry | None = None,
        device: DeviceSpec | str | None = None,
    ) -> None:
        r"""
        Initialize dataset creation options.

        :param spec:
            :class:`DatasetSpec` describing coordinate and column types.
            If unspecified in the schema, the format version is ``2.0.0``.
        :param userdata:
            Optional JSON-serializable application metadata. :data:`~mpds_generic.primitives.null.NA` indicates
            that no user data is supplied.
        :param column_options:
            Mapping of column keys to :class:`ColumnCreateOptions` or dictionaries
            of their constructor arguments.
        :param codec_registry:
            Codec registry to use. If omitted, a default registry is created.
        :param device:
            Default device specification or device string for data placement.
        """
        self._value = core_dataset.CreateOptions()
        self._update(dict(
            spec=spec, userdata=userdata, column_options=column_options,
            codec_registry=codec_registry, device=device,
        ))

    @cython.cfunc
    def _update(self, settings: dict) -> cython.void:
        native_setting: ColumnCreateOptions
        for key, value in settings.items():
            if key == "spec":
                if isinstance(value, DatasetSpec):
                    schema = {
                        "version": value.version,
                        "coords": value.coords,
                        "columns": value.columns,
                    }
                    columns = value.columns
                elif isinstance(value, Mapping):
                    schema = {"version": "2.0.0", **value}
                    columns = value.get("columns")
                else:
                    raise TypeError("spec must be a DatasetSpec or schema mapping")
                if isinstance(columns, Mapping) and any(
                    not isinstance(name, str) for name in columns
                ):
                    raise TypeError("Column keys must be strings")
                if isinstance(columns, Mapping):
                    schema["columns"] = {
                        name: dict(col) if isinstance(col, Mapping) else col
                        for name, col in columns.items()
                    }
                coords = schema.get("coords")
                if isinstance(coords, Mapping):
                    schema["coords"] = dict(coords)
                self._value.spec = core_dataset.DatasetSpec.parse(
                    core_dataset.Object.parse(
                        json.dumps(
                            schema,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                    )
                )
            elif key == "userdata":
                self._value.userdata = (
                    optional[core_dataset.Object]() if value is NA else
                    optional[core_dataset.Object](
                        core_dataset.Object.parse(json.dumps(value, allow_nan=False))
                    )
                )
            elif key == "codec_registry":
                if value is None:
                    value = DatasetCodecRegistry()
                self._value.codec_registry = core_dataset.registry_from_capsule(
                    value._native_capsule()
                )
            elif key == "device":
                self._value.device = (
                    optional[core_device.DeviceSpec]() if value is None else
                    optional[core_device.DeviceSpec](_native_device(value))
                )
            elif key == "column_options":
                self._value.column_options.clear()
                if value is not None:
                    for name, setting in value.items():
                        native_setting = (
                            ColumnCreateOptions(**setting)
                            if isinstance(setting, Mapping)
                            else setting
                        )
                        self._value.column_options[name] = native_setting._value
            else:
                raise TypeError(f"unexpected keyword argument {key!r}")

    @property
    def device(self) -> DeviceSpec | None:
        r"""
        Default dataset device, or ``None`` if unspecified.
        """
        if not self._value.device.has_value():
            return None
        value: core_device.DeviceSpec = self._value.device.value()
        return DeviceSpec(
            DeviceType(cython.cast(cython.int, value.type)), value.id
        )


@cython.cclass
class OpenOptions:
    r"""
    Options for opening a dataset.
    """
    _value: core_dataset.OpenOptions

    def __init__(
        self,
        *,
        column_options: Mapping[Key, ColumnOpenOptions | _ColumnOpenSettings] | None = None,
        codec_registry: DatasetCodecRegistry | None = None,
        device: DeviceSpec | str | None = None,
    ) -> None:
        r"""
        Initialize dataset opening options.

        :param column_options:
            Mapping of column keys to :class:`ColumnOpenOptions` or dictionaries
            of their constructor arguments.
        :param codec_registry:
            Codec registry to use. If omitted, a default registry is created.
        :param device:
            Default device specification or device string for decoded data.
        """
        self._value = core_dataset.OpenOptions()
        self._update(dict(
            column_options=column_options, codec_registry=codec_registry,
            device=device,
        ))

    @cython.cfunc
    def _update(self, settings: dict) -> cython.void:
        native_setting: ColumnOpenOptions
        for key, value in settings.items():
            if key == "codec_registry":
                if value is None:
                    value = DatasetCodecRegistry()
                self._value.codec_registry = core_dataset.registry_from_capsule(
                    value._native_capsule()
                )
            elif key == "device":
                self._value.device = (
                    optional[core_device.DeviceSpec]() if value is None else
                    optional[core_device.DeviceSpec](_native_device(value))
                )
            elif key == "column_options":
                self._value.column_options.clear()
                if value is not None:
                    for name, setting in value.items():
                        native_setting = (
                            ColumnOpenOptions(**setting)
                            if isinstance(setting, Mapping)
                            else setting
                        )
                        self._value.column_options[name] = native_setting._value
            else:
                raise TypeError(f"unexpected keyword argument {key!r}")

    @property
    def device(self) -> DeviceSpec | None:
        r"""
        Default dataset device, or ``None`` if unspecified.
        """
        if not self._value.device.has_value():
            return None
        value: core_device.DeviceSpec = self._value.device.value()
        return DeviceSpec(
            DeviceType(cython.cast(cython.int, value.type)), value.id
        )


@cython.cfunc
def _native_selection(selection: Selection[Coord, Key] | None) -> core_dataset.Selection:
    coords = None if selection is None else selection.coords
    columns = None if selection is None else selection.keys
    keys: optional[vector[string]] = optional[vector[string]]()
    begin: optional[core_fraction.Fraction] = optional[core_fraction.Fraction]()
    end: optional[core_fraction.Fraction] = optional[core_fraction.Fraction]()
    discrete: vector[core_fraction.Fraction] = vector[core_fraction.Fraction]()
    if columns is not None:
        keys = cython.cast(vector[string], columns)
    if coords is None:
        return core_dataset.interval_selection(begin, end, True, True, keys)
    if isinstance(coords, Interval):
        if coords.begin is not None:
            begin = core_fraction.fraction(Fraction(coords.begin))
        if coords.end is not None:
            end = core_fraction.fraction(Fraction(coords.end))
        return core_dataset.interval_selection(
            begin, end, coords.inclusive[0], coords.inclusive[1], keys
        )
    for coord in coords:
        discrete.push_back(core_fraction.fraction(Fraction(coord)))
    return core_dataset.discrete_selection(discrete, keys)


@cython.cfunc
def _to_native_row(
    values: dict[Key, Value],
    spec: cython.pointer[cython.const[core_dataset.DatasetSpec]],
) -> core_dataset.Row:
    row: core_dataset.Row = core_dataset.Row()
    dtype: optional[core_dataset.DataType]
    for name, value in values.items():
        dtype = spec[0].column_type(name)
        if dtype.has_value() and dtype.value() in (
            core_dataset.DataType_Image,
            core_dataset.DataType_Tensor,
        ):
            if isinstance(value, Image):
                row[name] = core_dataset.Value(
                    core_image.image_from_capsule(value._native_capsule())
                )
            else:
                row[name] = core_dataset.Value(
                    core_tensor.tensor_from_capsule(
                        Tensor(value)._native_capsule()
                    )
                )
        else:
            row[name] = core_dataset.python_value(
                cython.cast(cython.pointer[PyObject], value)
            )
    return row


@cython.cclass
class _DatasetOwner:
    _dataset: unique_ptr[core_dataset.Dataset]

    def __cinit__(self) -> None:
        self._dataset = unique_ptr[core_dataset.Dataset]()

    def __dealloc__(self) -> None:
        # Native destruction can wait on locks held by a Python I/O callback.
        with cython.nogil:
            self._dataset.reset()


@cython.cfunc
def _native_dataset(dataset: object) -> cython.pointer[core_dataset.Dataset]:
    owner: _DatasetOwner = getattr(dataset, "_dataset", None)
    if owner is None or owner._dataset.get() == cython.NULL:
        raise RuntimeError("Dataset is not initialized")
    return owner._dataset.get()


@cython.cclass
class _DatasetIterator:
    _iterator: unique_ptr[core_dataset.DatasetIterator]
    _owner: _DatasetOwner

    def __cinit__(self) -> None:
        self._iterator = unique_ptr[core_dataset.DatasetIterator]()

    def __dealloc__(self) -> None:
        with cython.nogil:
            self._iterator.reset()

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> DatasetSample[Fraction, str, Any]:
        if self._iterator.get() == cython.NULL:
            raise RuntimeError("Dataset iterator is not initialized")
        sample: optional[core_dataset.DatasetSample]
        with cython.nogil:
            sample = self._iterator.get().next().get()
        if not sample.has_value():
            raise StopIteration
        return DatasetSample(
            core_fraction.python_fraction(sample.value().coord),
            sample.value().key,
            core_dataset.to_python_value(sample.value().value),
        )


def _validate_stream(resource: BinaryIO, *, writable: bool) -> None:
    if isinstance(resource, io.TextIOBase):
        raise TypeError("Dataset resource must be a binary stream")
    if getattr(resource, "closed", False):
        raise ValueError("Dataset stream is closed")

    methods = ("read", "seek", "tell")
    if writable:
        methods += ("write", "truncate", "flush")
    for method in methods:
        if not callable(getattr(resource, method, None)):
            raise TypeError(
                f"Dataset resource must be a path or binary stream with {method}()"
            )

    capabilities = ("seekable", "readable")
    if writable:
        capabilities += ("writable",)
    for capability in capabilities:
        check = getattr(resource, capability, None)
        if callable(check) and not check():
            raise io.UnsupportedOperation(f"Dataset stream must be {capability}")

    mode = getattr(resource, "mode", None)
    if writable and isinstance(mode, str) and "a" in mode:
        raise io.UnsupportedOperation(
            "Dataset stream must support writes at arbitrary offsets"
        )
    if not isinstance(resource.read(0), bytes):
        raise TypeError("Dataset stream read() must return bytes")


class Dataset(BaseDataset[Coord, Key, Value]):
    r"""
    Motion-Picture Dataset (MPDS).

    Use :meth:`create` to create a writable dataset or :meth:`open` to
    open a readable dataset. Appending without a coordinate starts each
    column at zero and advances independently by its effective time base.
    """

    def __init__(
        self,
        _dataset: _DatasetOwner,
        *,
        _source: "Dataset[Coord, Key, Value] | None" = None,
        _selection: Selection[Coord, Key] | None = None,
        _transform: Transform[Coord, Key, Value] | None = None,
        _name: Any | None = None,
    ) -> None:
        r"""
        Initialize a dataset backed by an existing storage resource.

        Use :meth:`create` or :meth:`open` to construct a root dataset.

        :param _dataset:
            Owner of the underlying dataset resource.
        :param _source:
            Source dataset for a view, or ``None`` for a root dataset.
        :param _selection:
            Optional coordinate and column constraints on the source.
        :param _transform:
            Optional sample transformation for a view.
        :param _name:
            Name identifying the dataset.
        """
        if _dataset is None:
            raise TypeError("Dataset requires a native owner")
        super().__init__(source=_source, selection=_selection, transform=_transform)
        self._dataset = _dataset
        self._name = _name

    @property
    def __mpdataset_name__(self) -> Any | None:
        r"""
        Name identifying the dataset resource.
        """
        return self._name

    @property
    def __mpdataset_spec__(self) -> DatasetSpec[Key]:
        r"""
        Return the normalized schema of the dataset or selected view.
        """
        if self._source is not None:
            source_spec = self._source.__mpdataset_spec__
            if self._selection is None or self._selection.keys is None:
                return source_spec
            return DatasetSpec(
                version=source_spec.version,
                coords=source_spec.coords,
                columns={
                    key: source_spec.columns[key]
                    for key in self._selection.keys
                    if key in source_spec.columns
                },
                raw_fields=source_spec.raw_fields,
            )
        native_spec: cython.pointer[cython.const[core_dataset.DatasetSpec]] = (
            cython.address(_native_dataset(self).spec())
        )
        data = json.loads(core_dataset.spec_to_object(native_spec[0]).dump())
        fields: optional[core_dataset.Object] = native_spec[0].raw_fields
        raw_fields = json.loads(fields.value().dump()) if fields.has_value() else None
        return DatasetSpec(
            version=data["version"],
            coords=data["coords"],
            columns=data["columns"],
            raw_fields=raw_fields,
        )

    @property
    def userdata(self) -> Any:
        r"""
        JSON-serializable application metadata associated with this dataset.

        :data:`~mpds_generic.primitives.null.NA` indicates that no user data is stored, distinct from a stored
        ``None``. User data may be assigned on a writable dataset before it is
        finalized, but not through a selected view.
        """
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        value: optional[core_dataset.Object]
        with cython.nogil:
            value = native.userdata()
        return json.loads(value.value().dump()) if value.has_value() else NA

    @userdata.setter
    def userdata(self, value: Any) -> None:
        r"""
        Set the application metadata of this writable dataset.

        :param value:
            A JSON-serializable value, or :data:`~mpds_generic.primitives.null.NA` to remove user data.
        :raises TypeError:
            If called on a dataset view.
        """
        if self._source is not None:
            raise TypeError("cannot modify userdata through a dataset view")
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        parsed: optional[core_dataset.Object] = optional[core_dataset.Object]()
        if value is not NA:
            parsed = optional[core_dataset.Object](
                core_dataset.Object.parse(json.dumps(value, allow_nan=False))
            )
        with cython.nogil:
            native.set_userdata(parsed)

    @classmethod
    def create(
        cls,
        resource: str | os.PathLike[str] | BinaryIO,
        options: Mapping[str, Any] | CreateOptions | None = None,
        **options_kwds: Any,
    ) -> Self:
        r"""
        Create a new writable dataset.

        :param resource:
            Local path or seekable binary stream, such as ``io.BytesIO()``.
            Streams must support reading, writing at arbitrary offsets,
            truncation and flushing.
        :param options:
            :class:`CreateOptions` or a mapping of its constructor arguments.
        :param options_kwds:
            Creation options, including ``spec``, ``userdata``,
            ``column_options``, ``codec_registry`` and ``device``. These
            override corresponding fields in ``options`` without modifying
            the supplied mapping or instance. Each field is replaced as a whole.
        :raises TypeError:
            If an unknown option is supplied or required creation options
            are missing.
        :returns:
            The created dataset.

        Close the dataset to finalize it before reading. A supplied stream
        remains open after the dataset is closed.
        """
        native_options: CreateOptions
        if isinstance(options, CreateOptions):
            native_options = options
            if options_kwds:
                native_options = CreateOptions.__new__(CreateOptions)
                native_options._value = cython.cast(CreateOptions, options)._value
                native_options._update(options_kwds)
        else:
            settings = {} if options is None else dict(options)
            settings.update(options_kwds)
            native_options = CreateOptions(**settings)
        owner: _DatasetOwner = _DatasetOwner()
        native_path: core_dataset.Path
        native_file: shared_ptr[core_dataset.FileIO]
        if isinstance(resource, (str, os.PathLike)):
            name = os.fspath(resource)
            native_path = core_dataset.Path(name)
            with cython.nogil:
                owner._dataset = core_dataset.Dataset.create(
                    native_path, native_options._value
                ).get()
        else:
            _validate_stream(resource, writable=True)
            name = getattr(resource, "name", None)
            native_file = core_dataset.python_file_io(
                cython.cast(cython.pointer[PyObject], resource)
            )
            with cython.nogil:
                owner._dataset = core_dataset.Dataset.create(
                    native_file, native_options._value
                ).get()
        return cls(_dataset=owner, _name=name)

    @classmethod
    def open(
        cls,
        resource: str | os.PathLike[str] | BinaryIO,
        options: Mapping[str, Any] | OpenOptions | None = None,
        **options_kwds: Any,
    ) -> Self:
        r"""
        Open an existing dataset for reading.

        :param resource:
            Local path or seekable binary stream. Reading starts at byte
            zero, regardless of the initial stream position.
        :param options:
            :class:`OpenOptions` or a mapping of its constructor arguments.
        :param options_kwds:
            Opening options, including ``column_options``,
            ``codec_registry`` and ``device``. These override corresponding
            fields in ``options`` without modifying the supplied mapping or
            instance. Each field is replaced as a whole.
        :raises TypeError:
            If an unknown option is supplied.
        :returns:
            The opened dataset.

        Keep a supplied stream open and available while reading. Dataset
        operations may move its cursor. Closing the dataset does not close
        the stream.
        """
        native_options: OpenOptions
        if isinstance(options, OpenOptions):
            native_options = options
            if options_kwds:
                native_options = OpenOptions.__new__(OpenOptions)
                native_options._value = cython.cast(OpenOptions, options)._value
                native_options._update(options_kwds)
        else:
            settings = {} if options is None else dict(options)
            settings.update(options_kwds)
            native_options = OpenOptions(**settings)
        owner: _DatasetOwner = _DatasetOwner()
        native_path: core_dataset.Path
        native_file: shared_ptr[core_dataset.FileIO]
        if isinstance(resource, (str, os.PathLike)):
            name = os.fspath(resource)
            native_path = core_dataset.Path(name)
            with cython.nogil:
                owner._dataset = core_dataset.Dataset.open(
                    native_path, native_options._value
                ).get()
        else:
            _validate_stream(resource, writable=False)
            name = getattr(resource, "name", None)
            native_file = core_dataset.python_file_io(
                cython.cast(cython.pointer[PyObject], resource)
            )
            with cython.nogil:
                owner._dataset = core_dataset.Dataset.open(
                    native_file, native_options._value
                ).get()
        return cls(_dataset=owner, _name=name)

    def __mpdataset_read__(
        self,
        selection: Selection[Coord, Key] | None = None,
        group_coord: bool = False,
    ) -> Iterable[DatasetSample[Coord, Key, Value]]:
        r"""
        Read samples according to
        :meth:`~mpds_generic.dataset.protocol.DatasetProtocol.__mpdataset_read__`.

        :param selection:
            Optional coordinate and column constraints on this dataset.
        :param group_coord:
            Whether to group samples in ascending coordinate order.
        :returns:
            An iterable of samples with coordinates represented as
            :class:`fractions.Fraction`.
        """
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_read__(selected, group_coord)
            if group_coord:
                streams = [
                    self.__mpdataset_read__(Selection(selected.coords, [key]))
                    for key in self.spec.columns
                    if selected.keys is None or key in selected.keys
                ]
                return heapq.merge(*streams, key=lambda sample: sample.coord)
            stream = self._source.__mpdataset_read__(
                Selection(keys=selected.keys)
            )
            if selected.coords is not None and not isinstance(
                selected.coords, Interval
            ):
                selected = Selection(
                    sorted(set(selected.coords)), selected.keys
                )
            return (
                sample
                for sample in self._transform(selected, stream)
                if selected.contains(sample.coord, [sample.key])
            )
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        native_selected: core_dataset.Selection = _native_selection(selection)
        native_group_coord: cython.bint = group_coord
        result: _DatasetIterator = _DatasetIterator.__new__(_DatasetIterator)
        with cython.nogil:
            result._iterator = make_unique[core_dataset.DatasetIterator](
                native.read_samples(native_selected, native_group_coord)
            )
        result._owner = self._dataset
        return result

    def __mpdataset_read_coords__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Iterable[tuple[Coord, Key]]:
        r"""
        Read coordinate and column-key pairs without returning values.

        :param selection:
            Optional coordinate and column constraints on this dataset.
        :returns:
            An iterable of ``(coord, key)`` tuples with rational coordinates.
        """
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_read_coords__(selected)
            stream = (
                DatasetSample(coord, key, Missing)
                for coord, key in self._source.__mpdataset_read_coords__(
                    Selection(keys=selected.keys)
                )
            )
            if selected.coords is not None and not isinstance(
                selected.coords, Interval
            ):
                selected = Selection(
                    sorted(set(selected.coords)), selected.keys
                )
            return (
                (sample.coord, sample.key)
                for sample in self._transform(selected, stream)
                if selected.contains(sample.coord, [sample.key])
            )
        return self._read_coords_native(selection)

    def _read_coords_native(
        self, selection: Selection[Coord, Key] | None
    ) -> Iterator[tuple[Coord, Key]]:
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        selected: core_dataset.Selection = _native_selection(selection)
        iterator: unique_ptr[core_dataset.CoordIterator]
        sample: optional[core_dataset.SampleCoord]
        with cython.nogil:
            iterator = make_unique[core_dataset.CoordIterator](native.read_coords(selected))
        while True:
            with cython.nogil:
                sample = iterator.get().next().get()
            if not sample.has_value():
                break
            yield core_fraction.python_fraction(sample.value().coord), sample.value().key

    def __mpdataset_count__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Mapping[Key, int]:
        r"""
        Count the selected samples per column.

        :param selection:
            Optional coordinate and column constraints on this dataset.
        :returns:
            A mapping of selected column keys to counts, including empty columns.
        """
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_count__(selected)
            counts = {
                key: 0
                for key in self.__mpdataset_spec__.columns
                if selected.keys is None or key in selected.keys
            }
            for _, key in self.__mpdataset_read_coords__(selection):
                counts[key] += 1
            return counts
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        native_selected: core_dataset.Selection = _native_selection(selection)
        native_result: cppmap[string, cython.size_t]
        with cython.nogil:
            native_result = native.count(native_selected)
        result: dict[str, int] = {}
        entry: cppmap[string, cython.size_t].const_iterator = native_result.cbegin()
        while entry != native_result.cend():
            result[dereference(entry).first] = dereference(entry).second
            preincrement(entry)
        return result

    def __mpdataset_min_coord__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Mapping[Key, Coord]:
        r"""
        Retrieve the minimum coordinate of the selected samples per column.

        :param selection:
            Optional coordinate and column constraints on this dataset.
        :returns:
            A mapping of nonempty selected column keys to their minimum coordinate.
        """
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_min_coord__(selected)
            mins = {}
            for coord, key in self.__mpdataset_read_coords__(selection):
                previous = mins.get(key)
                if previous is None or coord < previous:
                    mins[key] = coord
            return mins
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        native_selected: core_dataset.Selection = _native_selection(selection)
        native_result: cppmap[string, core_fraction.Fraction]
        with cython.nogil:
            native_result = native.min_coord(native_selected)
        result = {}
        entry: cppmap[string, core_fraction.Fraction].const_iterator = native_result.cbegin()
        while entry != native_result.cend():
            result[dereference(entry).first] = core_fraction.python_fraction(
                dereference(entry).second
            )
            preincrement(entry)
        return result

    def __mpdataset_max_coord__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Mapping[Key, Coord]:
        r"""
        Retrieve the maximum coordinate of the selected samples per column.

        :param selection:
            Optional coordinate and column constraints on this dataset.
        :returns:
            A mapping of nonempty selected column keys to their maximum coordinate.
        """
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_max_coord__(selected)
            maxs = {}
            for coord, key in self.__mpdataset_read_coords__(selection):
                previous = maxs.get(key)
                if previous is None or coord > previous:
                    maxs[key] = coord
            return maxs
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        native_selected: core_dataset.Selection = _native_selection(selection)
        native_result: cppmap[string, core_fraction.Fraction]
        with cython.nogil:
            native_result = native.max_coord(native_selected)
        result = {}
        entry: cppmap[string, core_fraction.Fraction].const_iterator = native_result.cbegin()
        while entry != native_result.cend():
            result[dereference(entry).first] = core_fraction.python_fraction(
                dereference(entry).second
            )
            preincrement(entry)
        return result

    def __mpdataset_view__(
        self,
        selection: Selection[Coord, Key] | None = None,
        transform: Transform[Coord, Key, Value] | None = None,
    ) -> Self:
        r"""
        Create a lazy view sharing this dataset's resource.

        :param selection:
            Optional coordinate and column constraints on this dataset.
        :param transform:
            Optional sample transformation, as defined by
            :meth:`BaseDataset.__mpdataset_view__`.
        :returns:
            A dataset view of the same class as this dataset.
        """
        return type(self)(
            _dataset=self._dataset,
            _source=self,
            _selection=selection,
            _transform=transform,
            _name=self.name,
        )

    def __mpdataset_write__(
        self, coord: Coord | NA, values: Mapping[Key, Value]
    ) -> None:
        r"""
        Write the supplied samples to the dataset.

        :param coord:
            Coordinate in seconds, or :data:`~mpds_generic.primitives.null.NA` to advance each supplied column
            independently by its time base, starting at zero.
        :param values:
            Mapping of column keys to sample values.
        :raises TypeError:
            If called on a dataset view.
        """
        if self._source is not None:
            raise TypeError("cannot write to a dataset view")
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        row: core_dataset.Row = _to_native_row(
            dict(values), cython.address(native.spec())
        )
        timestamp: optional[core_fraction.Fraction] = optional[core_fraction.Fraction]()
        if coord is not NA:
            timestamp = core_fraction.fraction(Fraction(coord))
        entry: core_dataset.Row.const_iterator = row.cbegin()
        while entry != row.cend():
            with cython.nogil:
                native.write_sample(timestamp, dereference(entry).first, dereference(entry).second).get()
            preincrement(entry)

    def __mpdataset_finalize__(self) -> None:
        r"""
        Finalize the dataset without closing a caller-owned stream.

        Finalizing a view does not finalize its source dataset.
        """
        if self._source is None:
            native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
            with cython.nogil:
                native.close().get()
