# SPDX-License-Identifier: Apache-2.0
"""Native option and result conversion; core owns Dataset algorithms."""

from fractions import Fraction

import pytest

from mpds import (
    ColumnCreateOptions,
    ColumnOpenOptions,
    CreateOptions,
    Dataset,
    OpenOptions,
)
from mpds.codecs.common import DatasetCodecRegistry
from mpds.device import Device, DeviceType
from mpds.codecs.common import DataSample
from mpds.codecs.data_json.codec import JsonDecoder, JsonEncoder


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
        encoder="tagged", encoder_options={"tag": "plugin-owned"}, time_base=Fraction(1, 1000),
    )
    assert setting.encoder == "tagged"
    assert setting.encoder_options == {"tag": "plugin-owned"}
    assert setting.time_base == Fraction(1, 1000)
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
    create = ColumnCreateOptions(encoder="", encoder_options={}, time_base=0)
    assert create.encoder == ""
    assert create.encoder_options == {}
    assert create.time_base == 0
    assert ColumnCreateOptions().encoder is None
    assert ColumnCreateOptions().time_base is None
    open_options = ColumnOpenOptions(decoder="", decoder_options={})
    assert open_options.decoder == ""
    assert open_options.decoder_options == {}
    assert ColumnOpenOptions().decoder is None
    selected = Device(DeviceType.CUDA, 2)
    device = ColumnOpenOptions(device=selected).device
    assert (device.type, device.index) == (DeviceType.CUDA, 2)
    default = Device(DeviceType.CPU)
    create_options = CreateOptions(
        {"index": {"type": "fraction"}, "columns": {}},
        default_device=default,
    )
    assert create_options.default_device.type == DeviceType.CPU
    assert CreateOptions({"index": {"type": "fraction"}, "columns": {}}).default_device is None
    open_default = OpenOptions(default_device=Device(DeviceType.AUTO))
    assert open_default.default_device.type == DeviceType.AUTO
    assert OpenOptions().default_device is None
    with pytest.raises(TypeError):
        CreateOptions({"index": {"type": "fraction"}, "columns": {}}, column_options={"x": "json"})
    with pytest.raises(TypeError):
        OpenOptions(column_options={"x": "json"})


def test_dataset_default_device_is_forwarded(tmp_path):
    spec = {"index": {"type": "fraction"}, "columns": {
        "value": {"type": "object"},
    }}
    path = tmp_path / "default-device.mpds.mp4"
    with Dataset.create(path, spec, default_device=Device(DeviceType.CPU)) as writer:
        writer.append({"value": {"x": 1}}, time=Fraction(0))
    with Dataset.open(path, default_device=Device(DeviceType.CPU)) as reader:
        assert reader[Fraction(0)]["value"] == {"x": 1}
    with pytest.raises(ValueError):
        Dataset.create(tmp_path / "cuda-python-codec.mpds.mp4", spec,
                       default_device=Device(DeviceType.CUDA))


@pytest.mark.parametrize("value", [Fraction(1001, 30000), "1001/30000", 0, -3])
def test_time_base_preserves_exact_inputs(value):
    options = ColumnCreateOptions(time_base=value)
    assert options.time_base == Fraction(value)
    assert isinstance(options.time_base, Fraction)


def test_time_base_float_policy_and_native_width():
    with pytest.warns(RuntimeWarning, match="float time_base"):
        options = ColumnCreateOptions(time_base=0.1)
    assert options.time_base == Fraction(1, 10)
    with pytest.raises(OverflowError):
        ColumnCreateOptions(time_base=Fraction(1 << 64))
    with pytest.raises(OverflowError):
        ColumnCreateOptions(time_base=Fraction(1, 1 << 64))
