import json

import numpy as np
import pytest

from mpds import (
    CodecCategory,
    Dataset,
    DatasetSpec,
    Fraction,
    Image,
    PixelFormat,
    Tensor,
    TensorImage,
)


@pytest.fixture
def object_spec():
    return DatasetSpec(
        {
            "version": "2.0.0",
            "index": {"type": "fraction"},
            "columns": {"annotations": {"type": "object"}},
        }
    )


def test_json_dataset_roundtrip(tmp_path, object_spec):
    path = str(tmp_path / "dataset.mp4")

    writer = Dataset.create(path, object_spec)
    writer.write(Fraction(0, 25), {"annotations": {"label": "car", "score": 0.98}})
    writer.write(Fraction(2, 25), {"annotations": {"label": "bike", "tags": ["road"]}})
    writer.close()

    reader = Dataset.open(path)
    assert reader.read(Fraction(0, 25)) == {
        "annotations": {"label": "car", "score": 0.98}
    }
    assert reader.read(Fraction(1, 25)) == {}
    assert reader.read(Fraction(2, 25)) == {
        "annotations": {"label": "bike", "tags": ["road"]}
    }
    reader.close()


def test_unicode_dataset_names(tmp_path):
    name = "méta_数据"
    path = str(tmp_path / "données-数据.mp4")
    spec = DatasetSpec({
        "version": "2.0.0",
        "index": {"type": "fraction"},
        "columns": {name: {"type": "object"}},
    })
    writer = Dataset.create(path, spec)
    writer.write(Fraction(0), {name: {"étiquette": "好的"}})
    writer.close()
    reader = Dataset.open(path)
    assert reader.read(Fraction(0))[name] == {"étiquette": "好的"}
    reader.close()


def test_spec_roundtrip(object_spec):
    serialized = object_spec.serialize()
    assert DatasetSpec(json.loads(serialized)).serialize() == serialized


def test_image_and_object_dataset_roundtrip(tmp_path):
    spec = DatasetSpec({
        "version": "2.0.0",
        "index": {"type": "fraction"},
        "columns": {
            "camera": {"type": "image", "shape": [64, 64], "pixel_format": "gray"},
            "annotations": {"type": "object"},
        },
    })
    path = str(tmp_path / "mixed.mp4")

    pixels = np.full((64, 64), 70, dtype=np.uint8)
    image = TensorImage(Tensor(pixels), PixelFormat.GRAY8)
    writer = Dataset.create(path, spec)
    writer.write(Fraction(0), {"camera": image, "annotations": {"label": "first"}})
    writer.write(Fraction(1, 25), {
        "camera": TensorImage(np.full_like(pixels, 130), PixelFormat.GRAY8),
        "annotations": {"label": "second"},
    })
    writer.close()

    reader = Dataset.open(path)
    first = reader.read(Fraction(0))
    assert isinstance(first["camera"], Image)
    assert isinstance(first["camera"].tensor(), Tensor)
    assert first["annotations"] == {"label": "first"}
    assert np.asarray(first["camera"]).shape == (64, 64)
    assert abs(int(np.asarray(first["camera"])[0, 0]) - 70) <= 12
    assert reader.read(Fraction(1, 50)) == {}

    second = reader.read(Fraction(1, 25))
    assert second["annotations"] == {"label": "second"}
    assert abs(int(np.asarray(second["camera"])[0, 0]) - 130) <= 12
    reader.close()
    # Returned image retains its decoded storage after Dataset is closed.
    assert np.asarray(first["camera"]).shape == (64, 64)


def test_numpy_tensor_column_roundtrip(tmp_path):
    spec = DatasetSpec({
        "version": "2.0.0",
        "index": {"type": "fraction"},
        "columns": {"state": {"type": "tensor", "shape": [2], "dtype": "float32"}},
    })
    path = str(tmp_path / "tensor.mp4")
    values = np.array([1.25, -4.5], dtype=np.float32)
    writer = Dataset.create(path, spec)
    writer.write(Fraction(0), {"state": values})
    writer.close()

    reader = Dataset.open(path)
    actual = reader.read(Fraction(0))["state"]
    np.testing.assert_array_equal(actual, values)
    assert actual.dtype == np.float32
    reader.close()


def test_tensor_schema_name():
    assert CodecCategory.Tensor.name == "Tensor"
    assert not hasattr(CodecCategory, "Array")
    spec = DatasetSpec({
        "version": "2.0.0",
        "index": {"type": "fraction"},
        "columns": {"tensor": {"type": "tensor", "shape": [3], "dtype": "float32"}},
    })
    assert json.loads(spec.serialize())["columns"]["tensor"]["type"] == "tensor"
    with pytest.raises(ValueError):
        DatasetSpec({
            "version": "2.0.0",
            "index": {"type": "fraction"},
            "columns": {"tensor": {"type": "array", "shape": [3], "dtype": "float32"}},
        })
