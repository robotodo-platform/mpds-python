# SPDX-License-Identifier: Apache-2.0
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from mpds import (
    NA,
    Dataset,
    CreateOptions,
    OpenOptions,
    ColumnCreateOptions,
    ColumnOpenOptions,
    DatasetSpec,
)
from mpds_generic.errors import UnsupportedError
from mpds.codecs.common import DatasetCodecRegistry
from mpds.datatypes.image import Image, ImageFormat, TensorImage
from mpds.datatypes.tensor import Tensor
from mpds.codecs.data_json.codec import JsonDecoder, JsonEncoder


def test_dataset_spec_and_unicode_values_cross_binding(tmp_path):
    name = "méta_数据"
    path = str(tmp_path / "données-数据.mp4")
    spec = DatasetSpec(
        coords={"type": "fraction"},
        columns={name: {"type": "object"}},
    )
    writer = Dataset.create(path, CreateOptions(spec, userdata={"session": "数据"}))
    assert writer.spec.raw_fields is None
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
    finally:
        reader.close()
    assert retained_spec.version == "2.0.0"
    assert retained_spec.coords == spec.coords
    assert retained_spec.columns == spec.columns
    assert retained_spec.raw_fields == {
        "version": "2.0.0",
        "coords": spec.coords,
        "columns": spec.columns,
    }


def test_writer_stamps_implemented_version_and_rejects_nonfinite_json(tmp_path):
    path = tmp_path / "stamped.mpds.mp4"
    spec = MappingProxyType({
        "version": "2.99.0",
        "coords": {"type": "fraction"},
        "columns": MappingProxyType({"value": {"type": "object"}}),
        "future_hint": True,
    })
    with Dataset.create(path, CreateOptions(spec)) as writer:
        assert writer.spec == DatasetSpec(
            version="2.0.0",
            coords={"type": "fraction"},
            columns={"value": {"type": "object"}},
            raw_fields=None,
        )
        with pytest.raises(ValueError):
            writer.userdata = {"bad": float("nan")}
        writer.append({"value": 1}, coord=Fraction(0))

    with Dataset.open(path) as reader:
        assert reader.spec.version == "2.0.0"
        assert reader.spec.raw_fields == {
            "version": "2.0.0",
            "coords": {"type": "fraction"},
            "columns": {"value": {"type": "object"}},
        }
        assert "future_hint" not in reader.spec.raw_fields

    with pytest.raises(ValueError):
        CreateOptions(
            {"coords": {"type": "fraction"}, "columns": {"value": {"type": "object"}}},
            userdata={"bad": float("inf")},
        )


def test_v1_golden_dataset_preserves_version_and_raw_fields(tmp_path):
    fixture = (
        Path(__file__).resolve().parents[5]
        / "mpds-core"
        / "tests"
        / "test_dataset"
        / "fixtures"
        / "dataset_v1.mpds.mp4"
    )
    if not fixture.is_file():
        pytest.skip("sibling mpds-core golden fixture is unavailable")

    with Dataset.open(fixture) as reader:
        assert reader.spec.version == "1.1.0"
        assert reader.spec.coords == {"type": "fraction"}
        assert set(reader.spec.columns) == {"sample_video", "sample_data"}
        assert reader.userdata is NA
        raw = reader.spec.raw_fields
        assert raw is not None
        assert raw["version"] == "1.1.0"
        assert raw["fixture"] == "golden-v1"
        assert raw["unicode_metadata"] == "帧 / π / 😀"
        assert "sample_video" in raw["features"]
        with pytest.raises((ValueError, UnsupportedError)):
            Dataset.create(tmp_path / "from-v1.mpds.mp4", spec=reader.spec)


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
        assert reader.spec == DatasetSpec(
            version="2.0.0",
            coords=schema["coords"],
            columns=schema["columns"],
            raw_fields={"version": "2.0.0", **schema},
        )
    finally:
        reader.close()


def test_image_and_python_object_values_cross_binding(tmp_path):
    spec = DatasetSpec(
        coords={"type": "fraction"},
        columns={
            "camera": {
                "type": "image",
                "format": "gray",
            },
            "annotations": {"type": "object"},
        },
    )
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
    writer = Dataset.create(path, CreateOptions(spec, column_options={"array": ColumnCreateOptions(encoder="numpy")}))
    writer.__mpdataset_write__(Fraction(0), {"array": Tensor(original)})
    writer.close()

    reader = Dataset.open(path)
    try:
        result = reader[Fraction(0)]["array"]
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, original)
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
    writer = Dataset.create(path, CreateOptions(spec))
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
    writer = Dataset.create(path, CreateOptions(spec))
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
    spec = DatasetSpec(
        coords={"type": "fraction"},
        columns={"annotations": {"type": "object"}},
    )
    original = {"label": "café", "values": [1, None, True]}
    writer = Dataset.create(path, CreateOptions(spec, codec_registry=registry, column_options={"annotations": ColumnCreateOptions(encoder="python-json")}))
    writer.__mpdataset_write__(Fraction(0), {"annotations": original})
    writer.close()
    reader = Dataset.open(path, OpenOptions(codec_registry=registry, column_options={"annotations": ColumnOpenOptions(decoder="python-json")}))
    try:
        assert reader[Fraction(0)]["annotations"] == original
    finally:
        reader.close()


def test_dataset_arraycodec_supports_string_bytes_and_temporal_tensors(tmp_path):
    labels = np.array(["hello", "café"], dtype=str)
    raw_bytes = np.array([b"abc", b"xyz"], dtype="S3")
    stamps = np.array(["2026-01-01"], dtype="datetime64[ns]")
    deltas = np.array([10, 20], dtype="timedelta64[ms]")
    complex_vals = np.array([1 + 2j, 3 - 4j], dtype=np.complex128)
    path = str(tmp_path / "v0-parity-arraycodec.mpds.mp4")
    spec = {
        "coords": {"type": "fraction"},
        "columns": {
            "labels": {"type": "tensor", "dtype": "string"},
            "raw": {"type": "tensor", "dtype": "bytes"},
            "stamps": {"type": "tensor"},
            "deltas": {"type": "tensor"},
            "complex": {"type": "tensor"},
        },
    }
    with Dataset.create(path, CreateOptions(spec)) as writer:
        writer.append(
            {
                "labels": labels,
                "raw": raw_bytes,
                "stamps": stamps,
                "deltas": deltas,
                "complex": complex_vals,
            },
            coord=Fraction(0),
        )

    with Dataset.open(path) as reader:
        row = reader[Fraction(0)]
        for key, expected in [
            ("labels", labels),
            ("raw", raw_bytes),
            ("stamps", stamps),
            ("deltas", deltas),
            ("complex", complex_vals),
        ]:
            assert isinstance(row[key], Tensor)
            actual = np.asarray(row[key])
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
