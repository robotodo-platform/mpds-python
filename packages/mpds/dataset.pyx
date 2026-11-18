# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

import json

from cpython.ref cimport PyObject
from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_IsValid, PyCapsule_New
from libc.stdint cimport uint32_t
from libcpp.map cimport map as cppmap
from libcpp.memory cimport unique_ptr
from libcpp.optional cimport optional
from libcpp.string cimport string
from libcpp.utility cimport pair
from libcpp.vector cimport vector
from cython.operator cimport dereference as deref

from mpds cimport _core as core
from mpds.datatypes cimport Device, Image, Tensor, _fraction, _python_fraction
from mpds.datatypes import DeviceType
from mpds.codecs._native cimport _codec_registry
from mpds_generic.primitives.interval import Interval
from mpds_generic.dataset.base import BaseDataset
from mpds_generic.dataset.protocol import DatasetSample, Selection, compose_selections


# Native Dataset schema, options and result records.

cdef class DatasetVersion:
    cdef core.DatasetVersion _value

    def __cinit__(self):
        self._value = core.DatasetVersion()

    def __init__(self, major=2, minor=0, patch=0):
        if min(major, minor, patch) < 0:
            raise ValueError("dataset version components must be nonnegative")
        self._value.major = major
        self._value.minor = minor
        self._value.patch = patch

    @staticmethod
    def parse(str text):
        cdef core.DatasetVersion version = core.DatasetVersion.parse(text)
        return DatasetVersion(version.major, version.minor, version.patch)

    @property
    def major(self):
        return self._value.major

    @property
    def minor(self):
        return self._value.minor

    @property
    def patch(self):
        return self._value.patch

    def __str__(self):
        return self._value.to_string()

    def __repr__(self):
        return f"DatasetVersion({self.major}, {self.minor}, {self.patch})"

    def __eq__(self, other):
        if not isinstance(other, DatasetVersion):
            return NotImplemented
        return (self.major, self.minor, self.patch) == (
            other.major, other.minor, other.patch)


cdef class DatasetSpec:
    cdef core.DatasetSpec _spec

    def __init__(self, schema):
        if not isinstance(schema, dict):
            raise TypeError("DatasetSpec expects an MPDS schema dictionary")
        self._spec = core.DatasetSpec.parse(json.dumps(schema, separators=(",", ":")))

    @staticmethod
    cdef DatasetSpec _from_cpp(const core.DatasetSpec& value):
        cdef DatasetSpec result = DatasetSpec.__new__(DatasetSpec)
        result._spec = value
        return result

    @property
    def version(self):
        return DatasetVersion(
            self._spec.version.major, self._spec.version.minor, self._spec.version.patch
        )

    def serialize(self):
        return self._spec.serialize()

    def to_dict(self):
        return json.loads(self.serialize())


cdef class ColumnCreateOptions:
    cdef core.ColumnCreateOptions _value

    def __init__(self, *, encoder=None, encoder_options=None,
                 Device device=None, timescale=None):
        self._value = core.ColumnCreateOptions()
        if encoder is not None:
            self._value.encoder = optional[string](<string>encoder)
        if encoder_options is not None:
            self._value.encoder_options = encoder_options
        if device is not None:
            self._value.device = optional[core.Device](device._value)
        if timescale is not None:
            self._value.timescale = optional[uint32_t](<uint32_t>timescale)

    @property
    def encoder(self):
        return self._value.encoder.value() if self._value.encoder.has_value() else None

    @property
    def encoder_options(self):
        return self._value.encoder_options

    @property
    def device(self):
        if not self._value.device.has_value():
            return None
        cdef core.Device device = self._value.device.value()
        return Device(DeviceType(device.type), device.index)

    @property
    def timescale(self):
        return self._value.timescale.value() if self._value.timescale.has_value() else None


cdef class ColumnOpenOptions:
    cdef core.ColumnOpenOptions _value

    def __init__(self, *, decoder=None, decoder_options=None, Device device=None):
        self._value = core.ColumnOpenOptions()
        if decoder is not None:
            self._value.decoder = optional[string](<string>decoder)
        if decoder_options is not None:
            self._value.decoder_options = decoder_options
        if device is not None:
            self._value.device = optional[core.Device](device._value)

    @property
    def decoder(self):
        return self._value.decoder.value() if self._value.decoder.has_value() else None

    @property
    def decoder_options(self):
        return self._value.decoder_options

    @property
    def device(self):
        if not self._value.device.has_value():
            return None
        cdef core.Device device = self._value.device.value()
        return Device(DeviceType(device.type), device.index)


cdef class CreateOptions:
    cdef core.CreateOptions _value

    def __init__(self, spec, *, column_options=None, codec_registry=None):
        cdef DatasetSpec schema = spec if isinstance(spec, DatasetSpec) else DatasetSpec(spec)
        cdef ColumnCreateOptions native_setting
        self._value = core.CreateOptions()
        self._value.spec = schema._spec
        self._value.codec_registry = _codec_registry(codec_registry)
        if column_options is not None:
            for name, setting in column_options.items():
                native_setting = setting
                self._value.column_options[name] = native_setting._value


cdef class OpenOptions:
    cdef core.OpenOptions _value

    def __init__(self, *, column_options=None, codec_registry=None):
        cdef ColumnOpenOptions native_setting
        self._value = core.OpenOptions()
        self._value.codec_registry = _codec_registry(codec_registry)
        if column_options is not None:
            for name, setting in column_options.items():
                native_setting = setting
                self._value.column_options[name] = native_setting._value


cdef core.Value _to_native_value(object value, core.DataType dtype) except *:
    cdef Image image
    cdef Tensor tensor
    if dtype == core.ImageType:
        image = Image.cast(value)
        return core.Value(image._value)
    if dtype == core.TensorType:
        tensor = Tensor.cast(value)
        return core.Value(tensor._value)
    return core.python_value(<PyObject*>value)


cdef optional[vector[string]] _optional_columns(object columns) except *:
    if columns is None:
        return optional[vector[string]]()
    return optional[vector[string]](<vector[string]>columns)



cdef optional[core.Fraction] _optional_fraction(object value) except *:
    if value is None:
        return optional[core.Fraction]()
    return optional[core.Fraction](_fraction(value))


cdef core.Row _to_native_row(dict values, const core.DatasetSpec& spec) except *:
    cdef core.Row row = core.Row()
    cdef optional[core.DataType] dtype
    for name, value in values.items():
        dtype = core.column_type(spec, name)
        if dtype.has_value():
            row[name] = _to_native_value(value, dtype.value())
        else:
            row[name] = core.python_value(<PyObject*>value)
    return row


cdef list _ordered_coords(object coords) except *:
    selected = sorted(set(coords))
    for coord in selected:
        _fraction(coord)
    return selected


cdef void _dataset_capsule_destructor(object capsule) noexcept:
    cdef core.Dataset* native
    if PyCapsule_IsValid(capsule, "mpds.Dataset"):
        native = <core.Dataset*>PyCapsule_GetPointer(capsule, "mpds.Dataset")
        with nogil:
            del native


cdef core.Dataset* _native_dataset(object dataset) except *:
    if not hasattr(dataset, "_dataset"):
        raise RuntimeError("Dataset is not initialized")
    return <core.Dataset*>PyCapsule_GetPointer(dataset._dataset, "mpds.Dataset")


cdef object _new_dataset(object cls, unique_ptr[core.Dataset]& native, str name):
    result = cls.__new__(cls)
    result._dataset = PyCapsule_New(
        <void*>native.get(), "mpds.Dataset", _dataset_capsule_destructor
    )
    native.release()
    result._source = None
    result._selection = None
    result._transform = None
    result.__mpdataset_name__ = name
    return result


class Dataset(BaseDataset):
    """High-level dataset with direct Cython-to-core storage access."""

    def __init__(self):
        raise TypeError("construct Dataset with create() or open()")

    @property
    def spec(self):
        return DatasetSpec._from_cpp(_native_dataset(self).spec())

    @property
    def __mpdataset_spec__(self):
        cdef core.DatasetSpec spec
        if self._source is not None:
            source_spec = self._source.__mpdataset_spec__
            if self._selection is None or self._selection.columns is None:
                return source_spec
            return {
                **source_spec,
                "columns": {key: dtype for key, dtype in source_spec["columns"].items()
                            if key in self._selection.columns},
            }
        spec = _native_dataset(self).spec()
        spec = spec.normalize_v2()
        return json.loads(spec.serialize())

    @classmethod
    def create(cls, str path, CreateOptions options not None):
        cdef core.Path native_path = core.Path(path)
        cdef unique_ptr[core.Dataset] native_dataset
        with nogil:
            native_dataset = core.Dataset.create(native_path, options._value).get()
        return _new_dataset(cls, native_dataset, path)

    @classmethod
    def open(cls, str path, OpenOptions options=None):
        cdef core.Path native_path = core.Path(path)
        cdef unique_ptr[core.Dataset] native_dataset
        if options is None:
            options = OpenOptions()
        with nogil:
            native_dataset = core.Dataset.open(native_path, options._value).get()
        return _new_dataset(cls, native_dataset, path)

    def read_range(self, begin=None, end=None, columns=None):
        if self._source is not None:
            if begin is None and end is None:
                return self.__mpdataset_read__(Selection(columns=columns))
            return (sample for sample in self.__mpdataset_read__(Selection(columns=columns))
                    if (begin is None or sample.coord >= begin)
                    and (end is None or sample.coord < end))
        return self._read_range_native(begin, end, columns, True, False)

    def _read_range_native(self, begin, end, columns, bint include_begin, bint include_end):
        cdef core.Dataset* native = _native_dataset(self)
        cdef optional[core.Fraction] first = _optional_fraction(begin)
        cdef optional[core.Fraction] last = _optional_fraction(end)
        cdef optional[vector[string]] selected = _optional_columns(columns)
        cdef _DatasetIterator result = _DatasetIterator.__new__(_DatasetIterator)
        with nogil:
            result._iterator.reset(new core.DatasetIterator(
                native.read_range(
                    first, last, selected, include_begin, include_end
                )
            ))
        result._owner = self
        return result

    def __mpdataset_read__(self, selection=None):
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_read__(selected)
            # A transform may need neighboring source samples outside requested output coords.
            stream = self._source.__mpdataset_read__(Selection(columns=selected.columns))
            if selected.coords is not None and not isinstance(selected.coords, Interval):
                selected = Selection(sorted(set(selected.coords)), selected.columns)
            return (
                sample for sample in self._transform(selected, stream)
                if selected.contains(sample.coord, [sample.column])
            )
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.columns
        if coords is None:
            return self._read_range_native(None, None, columns, True, False)
        if isinstance(coords, Interval):
            return self._read_range_native(
                coords.begin, coords.end, columns,
                coords.inclusive[0], coords.inclusive[1],
            )
        return self._read_discrete(coords, columns)

    def _read_discrete(self, coords, columns):
        for coord in _ordered_coords(coords):
            yield from self._read_range_native(coord, coord, columns, True, True)

    def _count_native(self, begin, end, columns, bint include_begin, bint include_end):
        cdef core.Dataset* native = _native_dataset(self)
        cdef optional[core.Fraction] first = _optional_fraction(begin)
        cdef optional[core.Fraction] last = _optional_fraction(end)
        cdef optional[vector[string]] selected = _optional_columns(columns)
        cdef cppmap[string, size_t] counts
        cdef pair[string, size_t] entry
        with nogil:
            counts = native.count(
                first, last, include_begin, include_end, selected
            )
        return {entry.first: entry.second for entry in counts}

    def __mpdataset_count__(self, selection=None):
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_count__(selected)
            counts = {key: 0 for key in self.__mpdataset_spec__["columns"]
                      if selected.columns is None or key in selected.columns}
            for sample in self.__mpdataset_read__(selection):
                counts[sample.column] += 1
            return counts
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.columns
        if coords is None:
            return self._count_native(None, None, columns, True, True)
        if isinstance(coords, Interval):
            return self._count_native(
                coords.begin, coords.end, columns,
                coords.inclusive[0], coords.inclusive[1],
            )
        result = {name: 0 for name in self._count_native(
            None, None, columns, True, True
        )}
        for coord in _ordered_coords(coords):
            for name, count in self._count_native(
                coord, coord, columns, True, True
            ).items():
                result[name] += count
        return result

    def _coord_range_native(self, begin, end, columns, bint include_begin, bint include_end):
        cdef core.Dataset* native = _native_dataset(self)
        cdef optional[core.Fraction] first = _optional_fraction(begin)
        cdef optional[core.Fraction] last = _optional_fraction(end)
        cdef optional[vector[string]] selected = _optional_columns(columns)
        cdef cppmap[string, pair[core.Fraction, core.Fraction]] ranges
        cdef pair[string, pair[core.Fraction, core.Fraction]] entry
        with nogil:
            ranges = native.get_coord_range(
                first, last, include_begin, include_end, selected
            )
        return {
            entry.first: Interval(
                _python_fraction(entry.second.first),
                _python_fraction(entry.second.second),
            )
            for entry in ranges
        }

    def __mpdataset_get_coord_range__(self, selection=None):
        if self._source is not None:
            selected = compose_selections(self._selection, selection)
            if self._transform is None:
                return self._source.__mpdataset_get_coord_range__(selected)
            ranges = {}
            for sample in self.__mpdataset_read__(selection):
                previous = ranges.get(sample.column)
                ranges[sample.column] = (
                    Interval(min(previous.begin, sample.coord), max(previous.end, sample.coord))
                    if previous is not None else Interval(sample.coord, sample.coord)
                )
            return ranges
        coords = None if selection is None else selection.coords
        columns = None if selection is None else selection.columns
        if coords is None:
            return self._coord_range_native(None, None, columns, True, True)
        if isinstance(coords, Interval):
            return self._coord_range_native(
                coords.begin, coords.end, columns,
                coords.inclusive[0], coords.inclusive[1],
            )
        result = {}
        for coord in _ordered_coords(coords):
            for name, interval in self._coord_range_native(
                coord, coord, columns, True, True
            ).items():
                previous = result.get(name)
                result[name] = (
                    Interval(previous.begin, interval.end)
                    if previous is not None else interval
                )
        return result

    def __mpdataset_view__(self, selection=None, transform=None):
        return type(self)._from_view(
            self, selection=selection, transform=transform,
            name=self.name,
        )


    @classmethod
    def _from_view(cls, source, *, selection=None, transform=None, name=None):
        result = cls.__new__(cls)
        result._dataset = source._dataset
        result._source = source
        result._selection = selection
        result._transform = transform
        result.__mpdataset_name__ = name
        return result

    def __mpdataset_write__(self, coord, values):
        if self._source is not None:
            raise TypeError("cannot write to a dataset view")
        cdef core.Dataset* native = _native_dataset(self)
        cdef core.Row row = _to_native_row(dict(values), native.spec())
        cdef core.Fraction timestamp = _fraction(coord)
        with nogil:
            native.write(timestamp, row).get()

    def __mpdataset_finalize__(self):
        if self._source is None:
            self._close_native()

    def _close_native(self):
        cdef core.Dataset* native = _native_dataset(self)
        with nogil:
            native.close().get()




cdef class _DatasetIterator:
    cdef unique_ptr[core.DatasetIterator] _iterator
    cdef object _owner

    def __cinit__(self):
        self._iterator = unique_ptr[core.DatasetIterator]()

    def __iter__(self):
        return self

    def __next__(self):
        if self._iterator.get() == NULL:
            raise RuntimeError("Dataset iterator is not initialized")
        cdef optional[core.DatasetSample] sample
        with nogil:
            sample = self._iterator.get().next().get()
        if not sample.has_value():
            raise StopIteration
        return DatasetSample(
            _python_fraction(sample.value().timestamp),
            sample.value().column,
            core.to_python_value(sample.value().value),
        )
