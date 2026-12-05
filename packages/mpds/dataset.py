# SPDX-License-Identifier: Apache-2.0
# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

"""Typed Cython binding for the native MPDS Dataset."""

import io
import json
import os
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any, BinaryIO, TypedDict
from typing_extensions import Self

import cython
from cython.operator import dereference, preincrement
import cython.cimports.mpds._core.dataset as core_dataset
import cython.cimports.mpds._core.device as core_device
import cython.cimports.mpds._core.datatypes.image as core_image
import cython.cimports.mpds._core.datatypes.tensor as core_tensor
import cython.cimports.mpds._core.utils.fraction as core_fraction
from cython.cimports.cpython.ref import PyObject
from cython.cimports.libc.stddef import size_t
from cython.cimports.libcpp.map import map as cppmap
from cython.cimports.libcpp.memory import make_unique, shared_ptr, unique_ptr
from cython.cimports.libcpp.optional import optional
from cython.cimports.libcpp.string import string
from cython.cimports.libcpp.utility import pair
from cython.cimports.libcpp.vector import vector

from mpds.datatypes.image import Image
from mpds.datatypes.tensor import Tensor
from mpds.codecs.common import DatasetCodecRegistry
from mpds.device import DeviceSpec, DeviceType
from mpds_generic.primitives.interval import Interval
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
    _value: core_dataset.ColumnCreateOptions

    def __init__(
        self,
        *,
        encoder: str | None = None,
        encoder_options: Mapping[str, str] | None = None,
        device: DeviceSpec | str | None = None,
        time_base: Fraction | int | float | str | None = None,
    ) -> None:
        self._value = core_dataset.ColumnCreateOptions()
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
        return (
            self._value.encoder.value()
            if self._value.encoder.has_value()
            else None
        )

    @property
    def encoder_options(self) -> dict[str, str]:
        return self._value.encoder_options

    @property
    def device(self) -> DeviceSpec | None:
        if not self._value.device.has_value():
            return None
        device: core_device.DeviceSpec = self._value.device.value()
        return DeviceSpec(
            DeviceType(cython.cast(cython.int, device.type)), device.id
        )

    @property
    def time_base(self) -> Fraction | None:
        if not self._value.time_base.has_value():
            return None
        return core_fraction.python_fraction(self._value.time_base.value())


class _ColumnCreateSettings(TypedDict, total=False):
    encoder: str | None
    encoder_options: Mapping[str, str]
    device: DeviceSpec | str | None
    time_base: Fraction | int | float | str | None


@cython.cclass
class ColumnOpenOptions:
    _value: core_dataset.ColumnOpenOptions

    def __init__(
        self,
        *,
        decoder: str | None = None,
        decoder_options: Mapping[str, str] | None = None,
        device: DeviceSpec | str | None = None,
    ) -> None:
        self._value = core_dataset.ColumnOpenOptions()
        if decoder is not None:
            self._value.decoder = cython.cast(string, decoder)
        if decoder_options is not None:
            self._value.decoder_options = decoder_options
        if device is not None:
            self._value.device = _native_device(device)

    @property
    def decoder(self) -> str | None:
        return (
            self._value.decoder.value()
            if self._value.decoder.has_value()
            else None
        )

    @property
    def decoder_options(self) -> dict[str, str]:
        return self._value.decoder_options

    @property
    def device(self) -> DeviceSpec | None:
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
    _value: core_dataset.CreateOptions

    def __init__(
        self,
        spec: DatasetSpec[Key],
        *,
        column_options: Mapping[
            Key, ColumnCreateOptions | _ColumnCreateSettings
        ]
        | None = None,
        codec_registry: DatasetCodecRegistry | None = None,
        device: DeviceSpec | str | None = None,
    ) -> None:
        if not isinstance(spec, dict):
            raise TypeError("spec must be a schema dictionary")
        native_setting: ColumnCreateOptions
        self._value = core_dataset.CreateOptions()
        self._value.spec = core_dataset.DatasetSpec.parse(
            json.dumps(spec, separators=(",", ":"))
        )
        if codec_registry is None:
            codec_registry = DatasetCodecRegistry()
        self._value.codec_registry = core_dataset.registry_from_capsule(
            codec_registry._native_capsule()
        )
        if device is not None:
            self._value.device = _native_device(device)
        if column_options is not None:
            for name, setting in column_options.items():
                native_setting = (
                    ColumnCreateOptions(**setting)
                    if isinstance(setting, Mapping)
                    else setting
                )
                self._value.column_options[name] = native_setting._value

    @property
    def device(self) -> DeviceSpec | None:
        if not self._value.device.has_value():
            return None
        value: core_device.DeviceSpec = self._value.device.value()
        return DeviceSpec(
            DeviceType(cython.cast(cython.int, value.type)), value.id
        )


@cython.cclass
class OpenOptions:
    _value: core_dataset.OpenOptions

    def __init__(
        self,
        *,
        column_options: Mapping[Key, ColumnOpenOptions | _ColumnOpenSettings] | None = None,
        codec_registry: DatasetCodecRegistry | None = None,
        device: DeviceSpec | str | None = None,
    ) -> None:
        native_setting: ColumnOpenOptions
        self._value = core_dataset.OpenOptions()
        if codec_registry is None:
            codec_registry = DatasetCodecRegistry()
        self._value.codec_registry = core_dataset.registry_from_capsule(
            codec_registry._native_capsule()
        )
        if device is not None:
            self._value.device = _native_device(device)
        if column_options is not None:
            for name, setting in column_options.items():
                native_setting = (
                    ColumnOpenOptions(**setting)
                    if isinstance(setting, Mapping)
                    else setting
                )
                self._value.column_options[name] = native_setting._value

    @property
    def device(self) -> DeviceSpec | None:
        if not self._value.device.has_value():
            return None
        value: core_device.DeviceSpec = self._value.device.value()
        return DeviceSpec(
            DeviceType(cython.cast(cython.int, value.type)), value.id
        )


@cython.cclass
class _NativeSelection:
    begin: optional[core_fraction.Fraction]
    end: optional[core_fraction.Fraction]
    columns: optional[vector[string]]
    include_begin: cython.bint
    include_end: cython.bint

    def __init__(self, selection: Selection[Coord, Key] | None) -> None:
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.keys
        self.begin = optional[core_fraction.Fraction]()
        self.end = optional[core_fraction.Fraction]()
        self.columns = optional[vector[string]]()
        self.include_begin = True
        self.include_end = True
        if coords is not None:
            if coords.begin is not None:
                self.begin = core_fraction.fraction(Fraction(coords.begin))
            if coords.end is not None:
                self.end = core_fraction.fraction(Fraction(coords.end))
            self.include_begin, self.include_end = coords.inclusive
        if columns is not None:
            self.columns = cython.cast(vector[string], columns)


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
                        Tensor.cast(value)._native_capsule()
                    )
                )
        else:
            row[name] = core_dataset.python_value(
                cython.cast(cython.pointer[PyObject], value)
            )
    return row


@cython.cfunc
def _ordered_coords(coords: Sequence[Coord]) -> list[Coord]:
    selected = sorted(set(coords))
    for coord in selected:
        core_fraction.fraction(Fraction(coord))
    return selected


@cython.cclass
class _DatasetOwner:
    _dataset: unique_ptr[core_dataset.Dataset]
    _readable: cython.bint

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
            core_fraction.python_fraction(sample.value().timestamp),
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
    """High-level dataset with direct Cython-to-core storage access."""

    def __init__(
        self,
        _dataset: _DatasetOwner,
        *,
        _source: "Dataset[Coord, Key, Value] | None" = None,
        _selection: Selection[Coord, Key] | None = None,
        _transform: Transform[Coord, Key, Value] | None = None,
        _name: Any | None = None,
    ) -> None:
        if _dataset is None:
            raise TypeError("Dataset requires a native owner")
        self._dataset = _dataset
        self._source = _source
        self._selection = _selection
        self._transform = _transform
        self.__mpdataset_name__ = _name

    @property
    def __mpdataset_spec__(self) -> DatasetSpec[Key]:
        spec: core_dataset.DatasetSpec
        if self._source is not None:
            source_spec = self._source.__mpdataset_spec__
            if self._selection is None or self._selection.keys is None:
                return source_spec
            return {
                **source_spec,
                "columns": {
                    key: dtype
                    for key, dtype in source_spec["columns"].items()
                    if key in self._selection.keys
                },
            }
        spec = _native_dataset(self).spec()
        spec = spec.normalize_v2()
        return json.loads(spec.serialize())

    @classmethod
    def create(
        cls,
        resource: str | os.PathLike[str] | BinaryIO,
        options: Mapping[str, Any] | CreateOptions | None = None,
        **options_kwds: Any,
    ) -> Self:
        """Create a dataset at a path or on a seekable binary stream.

        Streams must support reading, writing at arbitrary offsets, truncation
        and flushing. Close the dataset to finalize it. The stream stays open.
        """
        native_options: CreateOptions
        if isinstance(options, CreateOptions):
            if options_kwds:
                raise TypeError("keyword options cannot override CreateOptions")
            native_options = options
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
        """Open a dataset at a path or from byte zero of a seekable binary stream.

        Keep the stream open and available to the dataset while reading.
        Dataset operations may move the stream cursor.
        """
        native_options: OpenOptions
        if isinstance(options, OpenOptions):
            if options_kwds:
                raise TypeError("keyword options cannot override OpenOptions")
            native_options = options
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
        owner._readable = True
        return cls(_dataset=owner, _name=name)

    def _read_range_native(
        self, selection: Selection[Coord, Key] | None
    ) -> _DatasetIterator:
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        selected: _NativeSelection = _NativeSelection(selection)
        result: _DatasetIterator = _DatasetIterator.__new__(_DatasetIterator)
        with cython.nogil:
            result._iterator = make_unique[core_dataset.DatasetIterator](
                native.read_range(
                    selected.begin,
                    selected.end,
                    selected.columns,
                    selected.include_begin,
                    selected.include_end,
                )
            )
        result._owner = self._dataset
        return result

    def __mpdataset_read__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Iterable[DatasetSample[Coord, Key, Value]]:
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_read__(selected)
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
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.keys
        if coords is None or isinstance(coords, Interval):
            return self._read_range_native(selection)
        return self._read_discrete(coords, columns)

    def _read_point_native(
        self, coord: Coord, columns: Sequence[Key] | None
    ) -> list[DatasetSample[Coord, Key, Value]]:
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        timestamp: core_fraction.Fraction = core_fraction.fraction(
            Fraction(coord)
        )
        selected: optional[vector[string]] = optional[vector[string]]()
        if columns is not None:
            selected = cython.cast(vector[string], columns)
        row: core_dataset.Row
        with cython.nogil:
            row = native.read(timestamp, selected, core_dataset.Exact).get()
        result = []
        python_coord = core_fraction.python_fraction(timestamp)
        entry: core_dataset.Row.const_iterator = row.cbegin()
        while entry != row.cend():
            result.append(
                DatasetSample(
                    python_coord,
                    dereference(entry).first,
                    core_dataset.to_python_value(dereference(entry).second),
                )
            )
            preincrement(entry)
        return result

    def _read_discrete(
        self, coords: Sequence[Coord], columns: Sequence[Key] | None
    ) -> Iterator[DatasetSample[Coord, Key, Value]]:
        for coord in _ordered_coords(coords):
            yield from self._read_point_native(coord, columns)

    def _count_native(
        self, selection: Selection[Coord, Key] | None
    ) -> dict[Key, int]:
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        selected: _NativeSelection = _NativeSelection(selection)
        counts: cppmap[string, size_t]
        with cython.nogil:
            counts = native.count(
                selected.begin,
                selected.end,
                selected.include_begin,
                selected.include_end,
                selected.columns,
            )
        return counts

    def __mpdataset_count__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Mapping[Key, int]:
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_count__(selected)
            counts = {
                key: 0
                for key in self.__mpdataset_spec__["columns"]
                if selected.keys is None or key in selected.keys
            }
            for sample in self.__mpdataset_read__(selection):
                counts[sample.key] += 1
            return counts
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.keys
        if coords is None or isinstance(coords, Interval):
            return self._count_native(selection)
        result = {
            name: 0 for name in self._count_native(Selection(keys=columns))
        }
        for coord in _ordered_coords(coords):
            for name, count in self._count_native(
                Selection(Interval(coord, coord), columns)
            ).items():
                result[name] += count
        return result

    def _coord_range_native(
        self, selection: Selection[Coord, Key] | None
    ) -> dict[Key, Interval[Coord]]:
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        selected: _NativeSelection = _NativeSelection(selection)
        ranges: cppmap[
            string, pair[core_fraction.Fraction, core_fraction.Fraction]
        ]
        entry: pair[
            string, pair[core_fraction.Fraction, core_fraction.Fraction]
        ]
        with cython.nogil:
            ranges = native.get_coord_range(
                selected.begin,
                selected.end,
                selected.include_begin,
                selected.include_end,
                selected.columns,
            )
        result = {}
        for entry in ranges:
            result[entry.first] = Interval(
                core_fraction.python_fraction(entry.second.first),
                core_fraction.python_fraction(entry.second.second),
            )
        return result

    def __mpdataset_get_coord_range__(
        self, selection: Selection[Coord, Key] | None = None
    ) -> Mapping[Key, Interval[Coord]]:
        owner: _DatasetOwner = self._dataset
        if not owner._readable:
            raise RuntimeError(
                "index is only available on datasets opened for reading"
            )
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_get_coord_range__(selected)
            ranges = {}
            for sample in self.__mpdataset_read__(selection):
                previous = ranges.get(sample.key)
                ranges[sample.key] = (
                    Interval(
                        min(previous.begin, sample.coord),
                        max(previous.end, sample.coord),
                    )
                    if previous is not None
                    else Interval(sample.coord, sample.coord)
                )
            return ranges
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.keys
        if coords is None or isinstance(coords, Interval):
            return self._coord_range_native(selection)
        result = {}
        for coord in _ordered_coords(coords):
            for name, interval in self._coord_range_native(
                Selection(Interval(coord, coord), columns)
            ).items():
                previous = result.get(name)
                result[name] = (
                    Interval(previous.begin, interval.end)
                    if previous is not None
                    else interval
                )
        return result

    def __mpdataset_view__(
        self,
        selection: Selection[Coord, Key] | None = None,
        transform: Transform[Coord, Key, Value] | None = None,
    ) -> Self:
        return type(self)(
            _dataset=self._dataset,
            _source=self,
            _selection=selection,
            _transform=transform,
            _name=self.name,
        )

    def __mpdataset_write__(
        self, coord: Coord, values: Mapping[Key, Value]
    ) -> None:
        if self._source is not None:
            raise TypeError("cannot write to a dataset view")
        native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
        row: core_dataset.Row = _to_native_row(
            dict(values), cython.address(native.spec())
        )
        timestamp: core_fraction.Fraction = core_fraction.fraction(
            Fraction(coord)
        )
        with cython.nogil:
            native.write(timestamp, row).get()

    def __mpdataset_finalize__(self) -> None:
        if self._source is None:
            native: cython.pointer[core_dataset.Dataset] = _native_dataset(self)
            with cython.nogil:
                native.close().get()
