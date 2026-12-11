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
from mpds.device import DeviceSpec, DeviceType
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
        {"coords": {"type": "fraction"}, "columns": {"value": {"type": "object"}}},
        column_options={"value": setting}, codec_registry=registry,
    ))
    writer.__mpdataset_write__(Fraction(0), {"value": {"label": "bound"}})
    writer.close()
    reader = Dataset.open(path, {
        "column_options": {"value": {"decoder": "tagged"}},
        "codec_registry": registry,
    })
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
    assert not ColumnCreateOptions().time_rounding
    assert ColumnCreateOptions(time_rounding=True).time_rounding
    open_options = ColumnOpenOptions(decoder="", decoder_options={})
    assert open_options.decoder == ""
    assert open_options.decoder_options == {}
    assert ColumnOpenOptions().decoder is None
    selected = DeviceSpec(DeviceType.CUDA, 2)
    device = ColumnOpenOptions(device=selected).device
    assert (device.type, device.id) == (DeviceType.CUDA, 2)
    selected = DeviceSpec(DeviceType.CPU)
    create_options = CreateOptions(
        {"coords": {"type": "fraction"}, "columns": {}},
        device=selected,
    )
    assert create_options.device.type == DeviceType.CPU
    assert CreateOptions({"coords": {"type": "fraction"}, "columns": {}}).device is None
    open_options = OpenOptions(device=DeviceSpec(DeviceType.AUTO))
    assert open_options.device.type == DeviceType.AUTO
    assert OpenOptions().device is None
    with pytest.raises(TypeError):
        CreateOptions({"coords": {"type": "fraction"}, "columns": {}}, column_options={"x": "json"})
    with pytest.raises(TypeError):
        OpenOptions(column_options={"x": "json"})


def test_dataset_device_is_forwarded(tmp_path):
    spec = {"coords": {"type": "fraction"}, "columns": {
        "value": {"type": "object"},
    }}
    path = tmp_path / "device.mpds.mp4"
    with Dataset.create(path, {"spec": spec}, device="cpu") as writer:
        writer.append({"value": {"x": 1}}, coord=Fraction(0))
    with Dataset.open(path, {"device": DeviceSpec(DeviceType.AUTO)},
                      device="cpu") as reader:
        assert reader[Fraction(0)]["value"] == {"x": 1}
    with pytest.raises(ValueError):
        Dataset.create(tmp_path / "cuda-python-codec.mpds.mp4", spec=spec,
                       device=DeviceSpec(DeviceType.CUDA))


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


@pytest.mark.parametrize("value,canonical,kind,id", [
    ("cpu", "cpu", DeviceType.CPU, 0),
    ("cpu:0", "cpu", DeviceType.CPU, 0),
    ("cuda", "cuda:0", DeviceType.CUDA, 0),
    ("cuda:1", "cuda:1", DeviceType.CUDA, 1),
    ("webgpu:2", "webgpu:2", DeviceType.WebGPU, 2),
    ("auto", "auto", DeviceType.AUTO, 0),
])
def test_device_spec(value, canonical, kind, id):
    device = DeviceSpec.parse(value)
    assert DeviceSpec(value) == device
    assert device == DeviceSpec(kind, id)
    assert (device.type, device.id) == (kind, id)
    assert device.serialize() == canonical
    assert DeviceSpec.parse(canonical) == device
    assert ColumnCreateOptions(device=value).device == device
    assert ColumnOpenOptions(device=value).device == device
    assert CreateOptions({"coords": {"type": "fraction"}, "columns": {}}, device=value).device == device
    assert OpenOptions(device=value).device == device


@pytest.mark.parametrize("value", ["", "unknown", "cuda:", "cuda:-1", "cuda:+1", "cuda:abc", "cuda:1:2", "cuda:9999999999999999999", "cpu:1", "auto:1"])
def test_invalid_device_spec(value):
    with pytest.raises(ValueError):
        DeviceSpec.parse(value)
    with pytest.raises(ValueError):
        DeviceSpec(value)
    with pytest.raises(ValueError):
        OpenOptions(device=value)


def test_device_spec_constructor():
    assert DeviceSpec() == DeviceSpec("cpu")
    assert DeviceSpec(type=DeviceType.CUDA, id=1) == DeviceSpec("cuda:1")
    with pytest.raises(TypeError):
        DeviceSpec("cuda:1", id=2)
