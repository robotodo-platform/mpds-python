# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8
"""Typed Cython binding for the native MPDS Dataset."""

import json
import os
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any, BinaryIO, TypedDict
from typing_extensions import Self

import cython
from cython.cimports.cpython.ref import PyObject
from cython.cimports.libc.stddef import size_t
from cython.cimports.libcpp.map import map as cppmap
from cython.cimports.libcpp.memory import make_unique, unique_ptr
from cython.cimports.libcpp.optional import optional
from cython.cimports.libcpp.string import string
from cython.cimports.libcpp.utility import pair
from cython.cimports.libcpp.vector import vector

from cython.cimports.mpds import _core
from cython.cimports.mpds.datatypes.image import Image
from cython.cimports.mpds.datatypes.tensor import Tensor
from cython.cimports.mpds._bindings.fraction import _fraction, _python_fraction
from cython.cimports.mpds.codecs._native import _codec_registry
from cython.cimports.mpds.device import Device
from mpds.device import DeviceType
from mpds.codecs import DatasetCodecRegistry
from mpds_generic.primitives.interval import Interval
from mpds_generic.dataset.base import BaseDataset, Transform
from mpds_generic.dataset.protocol import (
    Coord, Key, Value, DatasetSample, DatasetSpec, Selection, compose_selections,
)


@cython.cclass
class ColumnCreateOptions:
    _value: _core.ColumnCreateOptions

    def __init__(self, *, encoder: str | None = None,
                 encoder_options: Mapping[str, str] | None = None,
                 device: Device | None = None,
                 time_base: Fraction | int | float | str | None = None) -> None:
        self._value = _core.ColumnCreateOptions()
        if encoder is not None:
            self._value.encoder = optional[string](cython.cast(string, encoder))
        if encoder_options is not None:
            self._value.encoder_options = encoder_options
        if device is not None:
            self._value.device = optional[_core.Device](device._value)
        if time_base is not None:
            if isinstance(time_base, float):
                warnings.warn("float time_base may lose precision; use Fraction or a rational string",
                              RuntimeWarning, stacklevel=2)
            self._value.time_base = optional[_core.Fraction](_fraction(Fraction(str(time_base))))

    @property
    def encoder(self) -> str | None:
        return self._value.encoder.value() if self._value.encoder.has_value() else None

    @property
    def encoder_options(self) -> dict[str, str]:
        return self._value.encoder_options

    @property
    def device(self) -> Device | None:
        if not self._value.device.has_value():
            return None
        device: _core.Device = self._value.device.value()
        return Device(DeviceType(device.type), device.index)

    @property
    def time_base(self) -> Fraction | None:
        if not self._value.time_base.has_value():
            return None
        return _python_fraction(self._value.time_base.value())


class _ColumnCreateSettings(TypedDict, total=False):
    encoder: str | None
    encoder_options: Mapping[str, str]
    device: Device | None
    time_base: Fraction | int | float | str | None


@cython.cclass
class ColumnOpenOptions:
    _value: _core.ColumnOpenOptions

    def __init__(self, *, decoder: str | None = None,
                 decoder_options: Mapping[str, str] | None = None,
                 device: Device | None = None) -> None:
        self._value = _core.ColumnOpenOptions()
        if decoder is not None:
            self._value.decoder = optional[string](cython.cast(string, decoder))
        if decoder_options is not None:
            self._value.decoder_options = decoder_options
        if device is not None:
            self._value.device = optional[_core.Device](device._value)

    @property
    def decoder(self) -> str | None:
        return self._value.decoder.value() if self._value.decoder.has_value() else None

    @property
    def decoder_options(self) -> dict[str, str]:
        return self._value.decoder_options

    @property
    def device(self) -> Device | None:
        if not self._value.device.has_value():
            return None
        device: _core.Device = self._value.device.value()
        return Device(DeviceType(device.type), device.index)


@cython.cclass
class CreateOptions:
    _value: _core.CreateOptions

    def __init__(self, spec: DatasetSpec[Key], *,
                 column_options: Mapping[Key, ColumnCreateOptions | _ColumnCreateSettings] | None = None,
                 codec_registry: DatasetCodecRegistry | None = None,
                 default_device: Device | None = None) -> None:
        if not isinstance(spec, dict):
            raise TypeError("spec must be a schema dictionary")
        native_setting: ColumnCreateOptions
        self._value = _core.CreateOptions()
        self._value.spec = _core.DatasetSpec.parse(json.dumps(spec, separators=(",", ":")))
        self._value.codec_registry = _codec_registry(codec_registry)
        if default_device is not None:
            self._value.default_device = optional[_core.Device](default_device._value)
        if column_options is not None:
            for name, setting in column_options.items():
                native_setting = (
                    ColumnCreateOptions(**setting)
                    if isinstance(setting, Mapping) else setting
                )
                self._value.column_options[name] = native_setting._value

    @property
    def default_device(self) -> Device | None:
        if not self._value.default_device.has_value():
            return None
        value: _core.Device = self._value.default_device.value()
        return Device(DeviceType(value.type), value.index)


@cython.cclass
class OpenOptions:
    _value: _core.OpenOptions

    def __init__(self, *,
                 column_options: Mapping[Key, ColumnOpenOptions] | None = None,
                 codec_registry: DatasetCodecRegistry | None = None,
                 default_device: Device | None = None) -> None:
        native_setting: ColumnOpenOptions
        self._value = _core.OpenOptions()
        self._value.codec_registry = _codec_registry(codec_registry)
        if default_device is not None:
            self._value.default_device = optional[_core.Device](default_device._value)
        if column_options is not None:
            for name, setting in column_options.items():
                native_setting = setting
                self._value.column_options[name] = native_setting._value

    @property
    def default_device(self) -> Device | None:
        if not self._value.default_device.has_value():
            return None
        value: _core.Device = self._value.default_device.value()
        return Device(DeviceType(value.type), value.index)


@cython.cfunc
def _to_native_value(value: object, dtype: _core.DataType) -> _core.Value:
    image: Image
    tensor: Tensor
    if dtype == _core.ImageType:
        image = Image.cast(value)
        return _core.Value(image._value)
    if dtype == _core.TensorType:
        tensor = Tensor.cast(value)
        return _core.Value(tensor._value)
    return _core.python_value(cython.cast(cython.pointer[PyObject], value))


@cython.cclass
class _NativeSelection:
    begin: optional[_core.Fraction]
    end: optional[_core.Fraction]
    columns: optional[vector[string]]
    include_begin: cython.bint
    include_end: cython.bint

    def __init__(self, selection: Selection[Coord, Key] | None) -> None:
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.keys
        self.begin = optional[_core.Fraction]()
        self.end = optional[_core.Fraction]()
        self.columns = optional[vector[string]]()
        self.include_begin = True
        self.include_end = True
        if coords is not None:
            if not isinstance(coords, Interval):
                raise TypeError("native range selection requires an Interval")
            if coords.begin is not None:
                self.begin = optional[_core.Fraction](_fraction(Fraction(coords.begin)))
            if coords.end is not None:
                self.end = optional[_core.Fraction](_fraction(Fraction(coords.end)))
            self.include_begin, self.include_end = coords.inclusive
        if columns is not None:
            self.columns = optional[vector[string]](cython.cast(vector[string], columns))


@cython.cfunc
def _to_native_row(values: dict[Key, Value], spec: cython.pointer[cython.const[_core.DatasetSpec]]) -> _core.Row:
    row: _core.Row = _core.Row()
    dtype: optional[_core.DataType]
    for name, value in values.items():
        dtype = _core.column_type(spec[0], name)
        if dtype.has_value():
            row[name] = _to_native_value(value, dtype.value())
        else:
            row[name] = _core.python_value(cython.cast(cython.pointer[PyObject], value))
    return row


@cython.cfunc
def _ordered_coords(coords: Sequence[Coord]) -> list[Coord]:
    selected = sorted(set(coords))
    for coord in selected:
        _fraction(Fraction(coord))
    return selected


@cython.cclass
class _DatasetOwner:
    _dataset: unique_ptr[_core.Dataset]
    _readable: cython.bint

    def __cinit__(self) -> None:
        self._dataset = unique_ptr[_core.Dataset]()


@cython.cfunc
def _native_dataset(dataset: object) -> cython.pointer[_core.Dataset]:
    owner: _DatasetOwner = getattr(dataset, "_dataset", None)
    if owner is None or owner._dataset.get() == cython.NULL:
        raise RuntimeError("Dataset is not initialized")
    return owner._dataset.get()


@cython.cclass
class _DatasetIterator:
    _iterator: unique_ptr[_core.DatasetIterator]
    _owner: _DatasetOwner

    def __cinit__(self) -> None:
        self._iterator = unique_ptr[_core.DatasetIterator]()

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> DatasetSample[Fraction, str, Any]:
        if self._iterator.get() == cython.NULL:
            raise RuntimeError("Dataset iterator is not initialized")
        sample: optional[_core.DatasetSample]
        with cython.nogil:
            sample = self._iterator.get().next().get()
        if not sample.has_value():
            raise StopIteration
        return DatasetSample(
            _python_fraction(sample.value().timestamp),
            sample.value().key,
            _core.to_python_value(sample.value().value),
        )


def _resource_path(resource: str | os.PathLike[str] | BinaryIO) -> str:
    if isinstance(resource, (str, os.PathLike)):
        return os.fspath(resource)
    if callable(getattr(resource, "read", None)) or callable(getattr(resource, "write", None)):
        raise NotImplementedError("Dataset file-like I/O is not implemented")
    raise TypeError("Dataset resource must be a path or binary file-like object")


class Dataset(BaseDataset[Coord, Key, Value]):
    """High-level dataset with direct Cython-to-core storage access."""

    def __init__(self, _dataset: _DatasetOwner, *,
                 _source: "Dataset[Coord, Key, Value] | None" = None,
                 _selection: Selection[Coord, Key] | None = None,
                 _transform: Transform[Coord, Key, Value] | None = None,
                 _name: Any | None = None) -> None:
        if _dataset is None:
            raise TypeError("Dataset requires a native owner")
        self._dataset = _dataset
        self._source = _source
        self._selection = _selection
        self._transform = _transform
        self.__mpdataset_name__ = _name

    @property
    def __mpdataset_spec__(self) -> DatasetSpec[Key]:
        spec: _core.DatasetSpec
        if self._source is not None:
            source_spec = self._source.__mpdataset_spec__
            if self._selection is None or self._selection.keys is None:
                return source_spec
            return {
                **source_spec,
                "columns": {key: dtype for key, dtype in source_spec["columns"].items()
                            if key in self._selection.keys},
            }
        spec = _native_dataset(self).spec()
        spec = spec.normalize_v2()
        return json.loads(spec.serialize())

    @classmethod
    def create(cls, resource: str | os.PathLike[str] | BinaryIO,
               spec: DatasetSpec[Key] | CreateOptions, *,
               column_options: Mapping[Key, ColumnCreateOptions | _ColumnCreateSettings] | None = None,
               codec_registry: DatasetCodecRegistry | None = None,
               default_device: Device | None = None) -> Self:
        path = _resource_path(resource)
        native_options: CreateOptions
        if isinstance(spec, CreateOptions):
            if column_options is not None or codec_registry is not None or default_device is not None:
                raise TypeError("factory options cannot override CreateOptions")
            native_options = spec
        else:
            native_options = CreateOptions(
                spec, column_options=column_options, codec_registry=codec_registry,
                default_device=default_device,
            )
        native_path: _core.Path = _core.Path(path)
        owner: _DatasetOwner = _DatasetOwner()
        with cython.nogil:
            owner._dataset = _core.Dataset.create(native_path, native_options._value).get()
        return cls(_dataset=owner, _name=path)

    @classmethod
    def open(cls, resource: str | os.PathLike[str] | BinaryIO,
             options: OpenOptions | None = None, *,
             default_device: Device | None = None) -> Self:
        path = _resource_path(resource)
        native_path: _core.Path = _core.Path(path)
        owner: _DatasetOwner = _DatasetOwner()
        if options is None:
            options = OpenOptions(default_device=default_device)
        elif default_device is not None:
            raise TypeError("default_device cannot override OpenOptions")
        with cython.nogil:
            owner._dataset = _core.Dataset.open(native_path, options._value).get()
        owner._readable = True
        return cls(_dataset=owner, _name=path)

    def _read_range_native(self, selection: Selection[Coord, Key] | None) -> _DatasetIterator:
        native: cython.pointer[_core.Dataset] = _native_dataset(self)
        selected: _NativeSelection = _NativeSelection(selection)
        result: _DatasetIterator = _DatasetIterator.__new__(_DatasetIterator)
        with cython.nogil:
            result._iterator = make_unique[_core.DatasetIterator](
                native.read_range(
                    selected.begin, selected.end, selected.columns,
                    selected.include_begin, selected.include_end,
                )
            )
        result._owner = self._dataset
        return result

    def __mpdataset_read__(self, selection: Selection[Coord, Key] | None = None) -> Iterable[DatasetSample[Coord, Key, Value]]:
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_read__(selected)
            stream = self._source.__mpdataset_read__(Selection(keys=selected.keys))
            if selected.coords is not None and not isinstance(selected.coords, Interval):
                selected = Selection(sorted(set(selected.coords)), selected.keys)
            return (
                sample for sample in self._transform(selected, stream)
                if selected.contains(sample.coord, [sample.key])
            )
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.keys
        if coords is None or isinstance(coords, Interval):
            return self._read_range_native(selection)
        return self._read_discrete(coords, columns)

    def _read_point_native(self, coord: Coord,
                           columns: Sequence[Key] | None) -> list[DatasetSample[Coord, Key, Value]]:
        native: cython.pointer[_core.Dataset] = _native_dataset(self)
        timestamp: _core.Fraction = _fraction(Fraction(coord))
        selected: optional[vector[string]] = optional[vector[string]]()
        if columns is not None:
            selected = optional[vector[string]](cython.cast(vector[string], columns))
        row: _core.Row
        with cython.nogil:
            row = native.read(timestamp, selected, _core.Exact).get()
        result = []
        python_coord = _python_fraction(timestamp)
        name: string
        for name in _core.row_keys(row):
            result.append(DatasetSample(python_coord, name, _core.to_python_value(row.at(name))))
        return result

    def _read_discrete(self, coords: Sequence[Coord],
                       columns: Sequence[Key] | None) -> Iterator[DatasetSample[Coord, Key, Value]]:
        for coord in _ordered_coords(coords):
            yield from self._read_point_native(coord, columns)

    def _count_native(self, selection: Selection[Coord, Key] | None) -> dict[Key, int]:
        native: cython.pointer[_core.Dataset] = _native_dataset(self)
        selected: _NativeSelection = _NativeSelection(selection)
        counts: cppmap[string, size_t]
        entry: pair[string, size_t]
        with cython.nogil:
            counts = native.count(
                selected.begin, selected.end,
                selected.include_begin, selected.include_end, selected.columns
            )
        return {entry.first: entry.second for entry in counts}

    def __mpdataset_count__(self, selection: Selection[Coord, Key] | None = None) -> Mapping[Key, int]:
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_count__(selected)
            counts = {key: 0 for key in self.__mpdataset_spec__["columns"]
                      if selected.keys is None or key in selected.keys}
            for sample in self.__mpdataset_read__(selection):
                counts[sample.key] += 1
            return counts
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.keys
        if coords is None or isinstance(coords, Interval):
            return self._count_native(selection)
        result = {name: 0 for name in self._count_native(Selection(keys=columns))}
        for coord in _ordered_coords(coords):
            for name, count in self._count_native(
                Selection(Interval(coord, coord), columns)
            ).items():
                result[name] += count
        return result

    def _coord_range_native(self, selection: Selection[Coord, Key] | None) -> dict[Key, Interval[Coord]]:
        native: cython.pointer[_core.Dataset] = _native_dataset(self)
        selected: _NativeSelection = _NativeSelection(selection)
        ranges: cppmap[string, pair[_core.Fraction, _core.Fraction]]
        entry: pair[string, pair[_core.Fraction, _core.Fraction]]
        with cython.nogil:
            ranges = native.get_coord_range(
                selected.begin, selected.end,
                selected.include_begin, selected.include_end, selected.columns
            )
        return {
            entry.first: Interval(
                _python_fraction(entry.second.first),
                _python_fraction(entry.second.second),
            )
            for entry in ranges
        }

    def __mpdataset_get_coord_range__(self, selection: Selection[Coord, Key] | None = None) -> Mapping[Key, Interval[Coord]]:
        owner: _DatasetOwner = self._dataset
        if not owner._readable:
            raise RuntimeError("index is only available on datasets opened for reading")
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_get_coord_range__(selected)
            ranges = {}
            for sample in self.__mpdataset_read__(selection):
                previous = ranges.get(sample.key)
                ranges[sample.key] = (
                    Interval(min(previous.begin, sample.coord), max(previous.end, sample.coord))
                    if previous is not None else Interval(sample.coord, sample.coord)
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
                    if previous is not None else interval
                )
        return result

    def __mpdataset_view__(self, selection: Selection[Coord, Key] | None = None,
                           transform: Transform[Coord, Key, Value] | None = None) -> Self:
        return type(self)(
            _dataset=self._dataset, _source=self,
            _selection=selection, _transform=transform, _name=self.name,
        )

    def __mpdataset_write__(self, coord: Coord, values: Mapping[Key, Value]) -> None:
        if self._source is not None:
            raise TypeError("cannot write to a dataset view")
        native: cython.pointer[_core.Dataset] = _native_dataset(self)
        row: _core.Row = _to_native_row(dict(values), cython.address(native.spec()))
        timestamp: _core.Fraction = _fraction(Fraction(coord))
        with cython.nogil:
            native.write(timestamp, row).get()

    def __mpdataset_finalize__(self) -> None:
        if self._source is None:
            self._close_native()

    def _close_native(self) -> None:
        native: cython.pointer[_core.Dataset] = _native_dataset(self)
        with cython.nogil:
            native.close().get()
