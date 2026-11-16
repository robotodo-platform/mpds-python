import numpy as np
import pytest

from mpds import (
    Dataset,
    DatasetCodecRegistry,
    DatasetSpec,
    DatasetVersion,
    Fraction,
    Image,
    PixelFormat,
    Tensor,
    TensorImage,
)
from mpds.codecs.data_json import JsonDecoder, JsonEncoder


def test_dataset_spec_and_unicode_values_cross_binding(tmp_path):
    name = "méta_数据"
    path = str(tmp_path / "données-数据.mp4")
    spec = DatasetSpec({
        "index": {"type": "fraction", "user_data": {"unit": "seconds"}},
        "columns": {name: {"type": "object", "user_data": {"label": "étiquette"}}},
        "user_data": {"session": "数据", "tags": [None, True, 3.5]},
    })
    serialized = spec.serialize()
    assert isinstance(serialized, str)
    assert name in serialized
    assert spec.version == DatasetVersion(2, 0, 0)
    assert spec.to_dict()["columns"][name]["type"] == "object"
    assert DatasetVersion.parse("2.0.0") == spec.version

    writer = Dataset.create(path, spec)
    writer.write(Fraction(0), {name: {"étiquette": "好的"}})
    writer.close()

    reader = Dataset.open(path)
    try:
        assert reader.read(Fraction(0))[name] == {"étiquette": "好的"}
        retained_spec = reader.spec
    finally:
        reader.close()
    assert retained_spec.version == spec.version
    assert retained_spec.to_dict() == spec.to_dict()


def test_dataset_create_accepts_schema_dictionary(tmp_path):
    schema = {
        "index": {"type": "fraction", "user_data": {"unit": "seconds"}},
        "columns": {"value": {"type": "object", "user_data": {"label": "记录"}}},
        "user_data": {"session": "demo"},
    }
    path = str(tmp_path / "dict-spec.mp4")
    writer = Dataset.create(path, spec=schema)
    writer.write(Fraction(0), {"value": {"label": "ok"}})
    writer.close()

    reader = Dataset.open(path)
    try:
        assert reader.read(Fraction(0))["value"] == {"label": "ok"}
        assert reader.spec.to_dict() == {"version": "2.0.0", **schema}
    finally:
        reader.close()


def test_image_and_python_object_values_cross_binding(tmp_path):
    spec = DatasetSpec({
        "version": "2.0.0",
        "index": {"type": "fraction"},
        "columns": {
            "camera": {
                "type": "image",
                "shape": [64, 64],
                "pixel_format": "gray",
            },
            "annotations": {"type": "object"},
        },
    })
    path = str(tmp_path / "mixed.mp4")

    pixels = np.full((64, 64), 70, dtype=np.uint8)
    image = TensorImage(Tensor(pixels), PixelFormat.GRAY8)
    writer = Dataset.create(path, spec)
    writer.write(Fraction(0), {
        "camera": image,
        "annotations": {"label": "first"},
    })
    writer.close()

    reader = Dataset.open(path)
    try:
        result = reader.read(Fraction(0))
        camera = result["camera"]
        assert isinstance(camera, Image)
        assert isinstance(camera.tensor(), Tensor)
        assert result["annotations"] == {"label": "first"}
        assert np.asarray(camera).shape == (64, 64)
    finally:
        reader.close()

    # The Python Image wrapper retains native storage after Dataset close.
    assert np.asarray(camera).shape == (64, 64)


def test_native_tensor_with_python_numpy_codec(tmp_path):
    original = np.arange(12, dtype=np.int16).reshape(3, 4)
    path = str(tmp_path / "native-tensor.mp4")
    spec = {
        "index": {"type": "fraction"},
        "columns": {"array": {"type": "tensor", "shape": [3, 4], "dtype": "int16"}},
    }
    writer = Dataset.create(path, spec=spec)
    writer.write(Fraction(0), {"array": Tensor(original)})
    writer.close()

    reader = Dataset.open(path)
    try:
        np.testing.assert_array_equal(reader.read(Fraction(0))["array"], original)
    finally:
        reader.close()


def test_dataset_auto_converts_tensor_and_image_arrays(tmp_path):
    array = np.arange(12, dtype=np.int16).reshape(3, 4)
    pixels = np.full((32, 32, 3), 67, dtype=np.uint8)
    gray_pixels = np.full((32, 32), 91, dtype=np.uint8)
    metadata = {"label": "front"}
    path = str(tmp_path / "auto-conversion.mp4")
    spec = {
        "index": {"type": "fraction"},
        "columns": {
            "array": {"type": "tensor", "shape": [3, 4], "dtype": "int16"},
            "camera": {"type": "image", "shape": [32, 32, 3]},
            "gray_camera": {
                "type": "image", "shape": [32, 32], "pixel_format": "gray",
            },
            "metadata": {"type": "object"},
        },
    }
    writer = Dataset.create(path, spec, encoders={"array": "arraycodec"})
    writer.write(Fraction(0), {
        "array": array,
        "camera": pixels,
        "gray_camera": gray_pixels,
        "metadata": metadata,
    })
    writer.close()

    reader = Dataset.open(path)
    try:
        result = reader.read(Fraction(0))
        assert isinstance(result["array"], Tensor)
        np.testing.assert_array_equal(np.asarray(result["array"]), array)
        assert isinstance(result["camera"], Image)
        assert np.asarray(result["camera"]).shape == pixels.shape
        assert isinstance(result["gray_camera"], Image)
        assert np.asarray(result["gray_camera"]).shape == gray_pixels.shape
        assert result["metadata"] == metadata
    finally:
        reader.close()


def test_auto_converted_tensor_uses_native_schema_validation(tmp_path):
    path = str(tmp_path / "tensor-validation.mp4")
    spec = {
        "index": {"type": "fraction"},
        "columns": {"array": {"type": "tensor", "shape": [3], "dtype": "int16"}},
    }
    writer = Dataset.create(path, spec)
    with pytest.raises(ValueError, match="tensor shape"):
        writer.write(Fraction(0), {"array": np.arange(4, dtype=np.int16)})
    with pytest.raises(ValueError, match="tensor dtype"):
        writer.write(Fraction(0), {"array": np.arange(3, dtype=np.float32)})
    writer.write(Fraction(0), {"array": np.arange(3, dtype=np.int16)})
    writer.close()


def test_python_registered_codec_through_dataset_binding(tmp_path):
    registry = DatasetCodecRegistry()
    registry.register_encoder("python-json", JsonEncoder, ["urn:ietf:rfc:8259"])
    registry.register_decoder("python-json", JsonDecoder, ["urn:ietf:rfc:8259"])
    path = str(tmp_path / "registered.mpds.mp4")
    spec = DatasetSpec({
        "version": "2.0.0",
        "index": {"type": "fraction"},
        "columns": {"annotations": {"type": "object"}},
    })
    original = {"label": "café", "values": [1, None, True]}
    writer = Dataset.create(
        path, spec, codecs=registry, encoders={"annotations": "python-json"}
    )
    writer.write(Fraction(0), {"annotations": original})
    writer.close()
    reader = Dataset.open(
        path, codecs=registry, decoders={"annotations": "python-json"}
    )
    try:
        assert reader.read(Fraction(0))["annotations"] == original
    finally:
        reader.close()
