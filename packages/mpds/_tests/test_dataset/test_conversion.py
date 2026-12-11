# SPDX-License-Identifier: Apache-2.0
from fractions import Fraction

import numpy as np
import pytest

from mpds import (
    Dataset,
    CreateOptions,
    OpenOptions,
    ColumnCreateOptions,
    ColumnOpenOptions,
    DatasetSpec,
)
from mpds.codecs.common import DatasetCodecRegistry
from mpds.datatypes.image import Image, ImageFormat, TensorImage
from mpds.datatypes.tensor import Tensor
from mpds.codecs.data_json.codec import JsonDecoder, JsonEncoder
from mpds_generic.errors import UnsupportedError


def test_dataset_spec_and_unicode_values_cross_binding(tmp_path):
    name = "méta_数据"
    path = str(tmp_path / "données-数据.mp4")
    spec = DatasetSpec({
        "coords": {"type": "fraction"},
        "columns": {name: {"type": "object"}},
    })
    writer = Dataset.create(path, CreateOptions(spec, userdata={"session": "数据"}))
    assert writer.raw_fields is None
    userdata = {"session": "数据", "tags": [None, True, 3.5]}
    writer.userdata = userdata
    assert writer.userdata == userdata
    writer.__mpdataset_write__(Fraction(0), {name: {"étiquette": "好的"}})
    writer.close()

    reader = Dataset.open(path)
    try:
        assert reader[Fraction(0)][name] == {"étiquette": "好的"}
        retained_spec = reader.spec
        assert reader.userdata == userdata
        assert reader.raw_fields is None
    finally:
        reader.close()
    assert retained_spec == {"version": "2.0.0", **spec}


@pytest.mark.parametrize("key", [1, 1.5, True, None, b"value", ("value",)])
def test_create_options_rejects_non_string_schema_keys(key):
    with pytest.raises(TypeError, match="Column keys must be strings"):
        CreateOptions({
            "coords": {"type": "fraction"},
            "columns": {key: {"type": "object"}},
        })


def test_dataset_create_accepts_schema_dictionary(tmp_path):
    schema = {
        "coords": {"type": "fraction"},
        "columns": {
            "value": {"type": "object"},
            "status": {"type": "object"},
        },
    }
    path = tmp_path / "dict-spec.mp4"
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        Dataset.create(path, schema)
    writer = Dataset.create(path, {"spec": schema}, column_options={
        "value": {"time_base": "1001/30000"},
        "status": {"time_base": Fraction(7, 150)},
    })
    writer.__mpdataset_write__(Fraction(2002, 30000), {"value": {"label": "ok"}})
    writer.__mpdataset_write__(Fraction(7, 150), {"status": {"ready": True}})
    writer.close()

    reader = Dataset.open(path)
    try:
        assert reader[Fraction(2002, 30000)]["value"] == {"label": "ok"}
        assert reader[Fraction(7, 150)]["status"] == {"ready": True}
        assert reader.spec == {"version": "2.0.0", **schema}
    finally:
        reader.close()


def test_image_and_python_object_values_cross_binding(tmp_path):
    spec = DatasetSpec({
        "coords": {"type": "fraction"},
        "columns": {
            "camera": {
                "type": "image",
                "format": "gray",
            },
            "annotations": {"type": "object"},
        },
    })
    path = str(tmp_path / "mixed.mp4")

    pixels = np.full((64, 64), 70, dtype=np.uint8)
    image = TensorImage(Tensor(pixels), ImageFormat.GRAY8)
    writer = Dataset.create(path, CreateOptions(spec))
    writer.__mpdataset_write__(Fraction(0), {
        "camera": image,
        "annotations": {"label": "first"},
    })
    writer.close()

    reader = Dataset.open(path)
    try:
        result = reader[Fraction(0)]
        camera = result["camera"]
        assert isinstance(camera, Image)
        assert isinstance(camera.to_tensor(), Tensor)
        assert result["annotations"] == {"label": "first"}
        assert np.asarray(camera).shape == (64, 64)
    finally:
        reader.close()

    # The Python Image wrapper retains native storage after Dataset close.
    assert np.asarray(camera).shape == (64, 64)


@pytest.mark.parametrize(
    "encoder,decoder",
    [
        ("gstreamer:x264enc", "gstreamer:avdec_h264"),
        ("gstreamer:x265enc", "gstreamer:avdec_h265"),
        ("gstreamer:svtav1enc", "gstreamer:dav1ddec"),
    ],
)
@pytest.mark.parametrize("time_base", [None, Fraction(1, 30)])
def test_baseline_video_roundtrip(tmp_path, encoder, decoder, time_base):
    path = tmp_path / "baseline.mp4"
    spec = {
        "coords": {"type": "fraction"},
        "columns": {"camera": {"type": "image"}},
    }
    pixels = np.full((64, 96, 3), 80, dtype=np.uint8)
    create = CreateOptions(
        spec,
        column_options={
            "camera": ColumnCreateOptions(
                encoder=encoder,
                time_base=time_base,
            )
        },
    )
    try:
        with Dataset.create(path, create) as writer:
            writer.append({"camera": pixels}, coord=0)
            writer.append({"camera": pixels + 40})
            writer.append({"camera": pixels + 80})
        options = OpenOptions(
            column_options={"camera": ColumnOpenOptions(decoder=decoder)}
        )
        with Dataset.open(path, options) as reader:
            assert reader.spec["columns"]["camera"] == {"type": "image"}
            step = time_base if time_base is not None else Fraction(1, 1000000)
            expected = [i * step for i in range(3)]
            assert reader.coords.to_list() == expected
            for i, coord in enumerate(expected):
                decoded = np.asarray(reader[coord, "camera"])
                assert decoded.shape == pixels.shape
                np.testing.assert_allclose(decoded, pixels + 40 * i, atol=12)
    except UnsupportedError as exc:
        pytest.xfail(str(exc))


@pytest.mark.parametrize("reverse", [False, True])
def test_native_tensor_with_python_numpy_codec(tmp_path, reverse):
    original = np.arange(12, dtype=np.int16).reshape(3, 4)
    if reverse:
        original = original[::-1, ::-1]
    path = str(tmp_path / "native-tensor.mp4")
    spec = {
        "coords": {"type": "fraction"},
        "columns": {"array": {"type": "tensor"}},
    }
    writer = Dataset.create(path, CreateOptions(spec))
    writer.__mpdataset_write__(Fraction(0), {"array": Tensor(original)})
    writer.close()

    reader = Dataset.open(path)
    try:
        np.testing.assert_array_equal(reader[Fraction(0)]["array"], original)
    finally:
        reader.close()


@pytest.mark.parametrize("reverse", [False, True])
def test_dataset_auto_converts_tensor_and_image_arrays(tmp_path, reverse):
    array = np.arange(12, dtype=np.int16).reshape(3, 4)
    if reverse:
        array = array[::-1, ::-1]
    pixels = np.full((32, 32, 3), 67, dtype=np.uint8)
    gray_pixels = np.full((32, 32), 91, dtype=np.uint8)
    metadata = {"label": "front"}
    path = str(tmp_path / "auto-conversion.mp4")
    spec = {
        "coords": {"type": "fraction"},
        "columns": {
            "array": {"type": "tensor"},
            "camera": {"type": "image"},
            "gray_camera": {
                "type": "image", "format": "gray",
            },
            "metadata": {"type": "object"},
        },
    }
    writer = Dataset.create(path, CreateOptions(spec, column_options={"array": ColumnCreateOptions(encoder="arraycodec")}))
    writer.__mpdataset_write__(Fraction(0), {
        "array": array,
        "camera": pixels,
        "gray_camera": gray_pixels,
        "metadata": metadata,
    })
    writer.close()

    reader = Dataset.open(path)
    try:
        result = reader[Fraction(0)]
        assert isinstance(result["array"], Tensor)
        np.testing.assert_array_equal(np.asarray(result["array"]), array)
        assert isinstance(result["camera"], Image)
        assert np.asarray(result["camera"]).shape == pixels.shape
        assert isinstance(result["gray_camera"], Image)
        assert np.asarray(result["gray_camera"]).shape == gray_pixels.shape
        assert result["metadata"] == metadata
    finally:
        reader.close()


def test_dataset_accepts_image_and_tensor_interchangeably(tmp_path):
    pixels = np.full((32, 32), 63, dtype=np.uint8)
    path = str(tmp_path / "image-tensor.mp4")
    spec = {
        "coords": {"type": "fraction"},
        "columns": {
            "camera": {"type": "image", "format": "gray"},
            "array": {"type": "tensor"},
        },
    }
    writer = Dataset.create(path, CreateOptions(spec, column_options={"array": ColumnCreateOptions(encoder="arraycodec")}))
    writer.__mpdataset_write__(Fraction(0), {
        "camera": Tensor(pixels),
        "array": Image.from_tensor(pixels),
    })
    writer.close()
    reader = Dataset.open(path)
    try:
        row = reader[Fraction(0)]
        assert isinstance(row["camera"], Image)
        assert np.asarray(row["camera"]).shape == pixels.shape
        assert isinstance(row["array"], Tensor)
        np.testing.assert_array_equal(np.asarray(row["array"]), pixels)
    finally:
        reader.close()


def test_object_column_uses_selected_numpy_plugin(tmp_path):
    original = np.arange(6, dtype=np.int16)
    path = str(tmp_path / "numpy-as-object.mp4")
    spec = {
        "coords": {"type": "fraction"},
        "columns": {"value": {"type": "object"}},
    }
    writer = Dataset.create(path, CreateOptions(spec, column_options={"value": ColumnCreateOptions(encoder="numpy")}))
    writer.__mpdataset_write__(Fraction(0), {"value": original})
    writer.close()

    reader = Dataset.open(path)
    try:
        np.testing.assert_array_equal(reader[Fraction(0)]["value"], original)
    finally:
        reader.close()


def test_python_registered_codec_through_dataset_binding(tmp_path):
    registry = DatasetCodecRegistry()
    registry.register_encoder("python-json", JsonEncoder, ["urn:ietf:rfc:8259"])
    registry.register_decoder("python-json", JsonDecoder, ["urn:ietf:rfc:8259"])
    path = str(tmp_path / "registered.mpds.mp4")
    spec = DatasetSpec({
        "coords": {"type": "fraction"},
        "columns": {"annotations": {"type": "object"}},
    })
    original = {"label": "café", "values": [1, None, True]}
    writer = Dataset.create(path, CreateOptions(spec, codec_registry=registry, column_options={"annotations": ColumnCreateOptions(encoder="python-json")}))
    writer.__mpdataset_write__(Fraction(0), {"annotations": original})
    writer.close()
    reader = Dataset.open(path, OpenOptions(codec_registry=registry, column_options={"annotations": ColumnOpenOptions(decoder="python-json")}))
    try:
        assert reader[Fraction(0)]["annotations"] == original
    finally:
        reader.close()
