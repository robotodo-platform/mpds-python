"""Native option and result conversion; core owns Dataset algorithms."""

import gc
from fractions import Fraction

import pytest

from mpds import (
    ColumnCreateOptions,
    ColumnOpenOptions,
    CreateOptions,
    Dataset,
    OpenOptions,
)
from mpds.codecs import DatasetCodecRegistry
from mpds_generic.dataset.protocol import DatasetSample
from mpds.device import Device, DeviceType
from mpds.codecs.common import DataSample
from mpds.codecs.data_json import JsonDecoder, JsonEncoder
from mpds_generic.dataset.protocol import Selection


def test_public_modules_follow_api_boundaries():
    import mpds
    import mpds.datatypes as datatypes
    from mpds.dataset import Dataset as DatasetModule
    from mpds.device import Device as DeviceModule, DeviceType as DeviceTypeModule

    assert set(mpds.__all__) == {
        "Dataset", "DatasetSpec", "CreateOptions", "OpenOptions",
        "ColumnCreateOptions", "ColumnOpenOptions",
    }
    from mpds.datatypes.image import Image, ImageFormat, TensorImage
    from mpds.datatypes.tensor import Tensor

    assert Image.__module__ == "mpds.datatypes.image"
    assert Tensor.__module__ == "mpds.datatypes.tensor"
    assert DatasetModule is mpds.Dataset
    assert DeviceModule is Device
    assert DeviceTypeModule is DeviceType
    assert not hasattr(datatypes, "Device")
    assert not hasattr(datatypes, "DeviceType")
    for name in (
        "Image", "Tensor", "TensorImage", "DataType", "ImageFormat",
        "Device", "DeviceType", "DatasetSample", "DatasetCodecRegistry",
        "CodecState", "DataConfig", "DataSample", "EncodedDataSample",
        "Packet", "PacketType", "PythonDataEncoder", "PythonDataDecoder",
    ):
        assert not hasattr(mpds, name), name


def test_plugin_options_are_forwarded_to_native_registry(tmp_path):
    class TaggedEncoder(JsonEncoder):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def encode(self, frame):
            super().encode(DataSample(
                {**frame.value, "tag": self.tag}, frame.timestamp, frame.duration
            ))

    registry = DatasetCodecRegistry()
    registry.register_encoder("tagged", TaggedEncoder, ["urn:ietf:rfc:8259"])
    registry.register_decoder("tagged", JsonDecoder, ["urn:ietf:rfc:8259"])
    setting = ColumnCreateOptions(
        encoder="tagged", encoder_options={"tag": "plugin-owned"}, timescale=1000,
    )
    assert setting.encoder == "tagged"
    assert setting.encoder_options == {"tag": "plugin-owned"}
    assert setting.timescale == 1000
    assert setting.device is None
    path = str(tmp_path / "options.mp4")
    writer = Dataset.create(path, CreateOptions(
        {"index": {"type": "fraction"}, "columns": {"value": {"type": "object"}}},
        column_options={"value": setting}, codec_registry=registry,
    ))
    writer.__mpdataset_write__(Fraction(0), {"value": {"label": "bound"}})
    writer.close()
    reader = Dataset.open(path, OpenOptions(
        column_options={"value": ColumnOpenOptions(decoder="tagged")},
        codec_registry=registry,
    ))
    try:
        assert reader[Fraction(0)]["value"] == {
            "label": "bound", "tag": "plugin-owned",
        }
    finally:
        reader.close()


def test_native_option_fields_preserve_missing_and_empty():
    create = ColumnCreateOptions(encoder="", encoder_options={}, timescale=0)
    assert create.encoder == ""
    assert create.encoder_options == {}
    assert create.timescale == 0
    assert ColumnCreateOptions().encoder is None
    assert ColumnCreateOptions().timescale is None
    open_options = ColumnOpenOptions(decoder="", decoder_options={})
    assert open_options.decoder == ""
    assert open_options.decoder_options == {}
    assert ColumnOpenOptions().decoder is None
    selected = Device(DeviceType.CUDA, 2)
    device = ColumnOpenOptions(device=selected).device
    assert (device.type, device.index) == (DeviceType.CUDA, 2)
    with pytest.raises(TypeError):
        CreateOptions({"index": {"type": "fraction"}, "columns": {}}, column_options={"x": "json"})
    with pytest.raises(TypeError):
        OpenOptions(column_options={"x": "json"})
    with pytest.raises(OverflowError):
        ColumnCreateOptions(timescale=2**32)


def test_protocol_arguments_and_native_iterator_lifetime(tmp_path):
    path = str(tmp_path / "read-api.mp4")
    writer = Dataset.create(path, CreateOptions({
        "index": {"type": "fraction"},
        "columns": {"value": {"type": "object"}},
    }))
    with pytest.raises(TypeError):
        writer.__mpdataset_write__(None, {})
    with pytest.raises(TypeError):
        writer.__mpdataset_write__(Fraction(0), None)
    writer.__mpdataset_write__(Fraction(3, 25), {"value": {"label": "retained"}})
    writer.close()
    writer.close()  # Native close owns idempotence.
    reader = Dataset.open(path)
    with pytest.raises(TypeError):
        list(reader.__mpdataset_read__(Selection([None])))
    with pytest.raises(TypeError):
        reader.__mpdataset_count__(Selection([None]))
    with pytest.raises(TypeError):
        reader.__mpdataset_get_coord_range__(Selection([None]))
    expected = {"value": {"label": "retained"}}
    assert reader[Fraction(3, 25)] == expected
    assert [(sample.key, sample.value) for sample in
            reader.__mpdataset_read__(Selection([Fraction(3, 25)], ["value"]))] == [
                ("value", expected["value"]),
            ]
    assert list(reader.__mpdataset_read__(Selection([Fraction(3, 25)], []))) == []
    assert list(reader.__mpdataset_read__(Selection([]))) == []
    iterator = reader.__mpdataset_read__(Selection(keys=["value"]))
    del reader
    gc.collect()
    sample = next(iterator)
    assert isinstance(sample, DatasetSample)
    assert sample.key == "value"
    assert not hasattr(sample, "column")
    assert (sample.coord.numerator, sample.coord.denominator) == (3, 25)
    assert not hasattr(sample, "timestamp")
    assert sample.value == expected["value"]
    with pytest.raises(StopIteration):
        next(iterator)
    del iterator
    gc.collect()
    assert sample.value == expected["value"]
