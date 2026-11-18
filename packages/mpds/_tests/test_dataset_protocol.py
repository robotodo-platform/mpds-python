"""Python-facing DatasetProtocol selection and native Fraction conversions."""

from fractions import Fraction

import pytest

from mpds import CreateOptions, Dataset
from mpds.codecs import DataSample, Packet
from mpds_generic.dataset.protocol import DatasetSample as GenericSample, Selection
from mpds_generic.primitives.interval import Interval


@pytest.fixture
def dataset_path(tmp_path):
    path = tmp_path / "dataset-protocol.mp4"
    writer = Dataset.create(str(path), CreateOptions({
        "index": {"type": "fraction"},
        "columns": {"state": {"type": "object"}, "camera": {"type": "object"}},
    }))
    writer.__mpdataset_write__(Fraction(0), {"state": 0, "camera": "start"})
    writer.__mpdataset_write__(Fraction(1, 2), {"state": 1})
    writer.__mpdataset_write__(Fraction(1), {"camera": "end"})
    writer.__mpdataset_finalize__()
    return path


def test_native_fraction_uses_standard_python_fraction():
    import mpds
    import mpds.datatypes

    assert not hasattr(mpds, "Fraction")
    assert not hasattr(mpds.datatypes, "Fraction")
    from mpds.dataset import DatasetSample

    assert DatasetSample is GenericSample
    from mpds_generic.dataset.base import BaseDataset
    from mpds_generic.dataset import protocol

    assert mpds.DatasetSpec is protocol.DatasetSpec
    assert not hasattr(protocol, "DatasetSpecV2")
    assert not hasattr(mpds, "DatasetVersion")
    assert not hasattr(Dataset, "_from_view")
    assert not hasattr(protocol, "DatasetSampleProtocol")
    assert not hasattr(BaseDataset, "metadata")
    assert Dataset.spec is BaseDataset.spec
    assert {name for name in dir(Dataset) if not name.startswith("_")} <= {
        name for name in dir(BaseDataset) if not name.startswith("_")
    }
    for method in ("read", "write", "read_batch", "read_range"):
        assert not hasattr(Dataset, method)
    assert not hasattr(mpds, "ReadMode")
    sample = DataSample("value", Fraction(2, 4), Fraction(1, 4))
    assert type(sample.timestamp) is Fraction
    assert sample.timestamp == Fraction(1, 2)
    assert sample.duration == Fraction(1, 4)
    packet = Packet(b"x", Fraction(2, 4), decode_timestamp=Fraction(1, 4))
    assert packet.timestamp == Fraction(1, 2)
    assert packet.decode_timestamp == Fraction(1, 4)
    with pytest.raises(TypeError, match="fractions.Fraction"):
        DataSample("value", 1)


@pytest.mark.parametrize(
    ("inclusive", "expected"),
    [
        ((True, True), [(Fraction(0), "camera"), (Fraction(0), "state"),
                        (Fraction(1, 2), "state"), (Fraction(1), "camera")]),
        ((True, False), [(Fraction(0), "camera"), (Fraction(0), "state"),
                         (Fraction(1, 2), "state")]),
        ((False, True), [(Fraction(1, 2), "state"), (Fraction(1), "camera")]),
        ((False, False), [(Fraction(1, 2), "state")]),
    ],
)
def test_interval_selection_crosses_native_boundary(dataset_path, inclusive, expected):
    reader = Dataset.open(str(dataset_path))
    try:
        interval = Interval(Fraction(0), Fraction(1), inclusive=inclusive)
        samples = list(reader.__mpdataset_read__(Selection(interval)))
        assert [(sample.coord, sample.key) for sample in samples] == expected
        assert all(isinstance(sample.coord, Fraction) for sample in samples)
        counts = reader.__mpdataset_count__(Selection(interval))
        assert counts == {
            "state": sum(column == "state" for _, column in expected),
            "camera": sum(column == "camera" for _, column in expected),
        }
        extents = reader.__mpdataset_get_coord_range__(Selection(interval))
        for column in ("state", "camera"):
            coords = [coord for coord, selected in expected if selected == column]
            if coords:
                assert extents[column] == Interval(min(coords), max(coords))
            else:
                assert column not in extents
    finally:
        reader.close()


def test_discrete_selection_and_empty_results(dataset_path):
    reader = Dataset.open(str(dataset_path))
    try:
        selected = [Fraction(1), Fraction(0), Fraction(1), Fraction(1, 3)]
        samples = list(reader.__mpdataset_read__(Selection(selected, ["camera"])))
        assert [(sample.coord, sample.value) for sample in samples] == [
            (Fraction(0), "start"), (Fraction(1), "end"),
        ]
        assert reader.__mpdataset_count__(Selection(selected)) == {"state": 1, "camera": 2}
        assert reader.__mpdataset_get_coord_range__(Selection(selected)) == {
            "state": Interval(Fraction(0), Fraction(0)),
            "camera": Interval(Fraction(0), Fraction(1)),
        }
        assert reader.__mpdataset_count__(Selection([])) == {"state": 0, "camera": 0}
        assert reader.__mpdataset_get_coord_range__(Selection([])) == {}
        assert list(reader.__mpdataset_read__(Selection([]))) == []
        assert reader.__mpdataset_count__(Selection(keys=[])) == {}
        assert reader.__mpdataset_get_coord_range__(Selection(keys=[])) == {}
        assert list(reader.__mpdataset_read__(Selection(keys=[]))) == []
        assert list(reader.__mpdataset_read__(Selection(Interval(
            Fraction(0), Fraction(0), (False, False)
        )))) == []
    finally:
        reader.close()


def test_v1_schema_has_normalized_v2_protocol_projection():
    from pathlib import Path

    fixture = (Path(__file__).resolve().parents[4] / "mpds-core" /
               "tests/test_dataset/fixtures/dataset_v1.mpds.mp4")
    reader = Dataset.open(str(fixture))
    try:
        assert reader.spec["version"] == "2.0.0"
        projection = reader.__mpdataset_spec__
        assert projection["version"] == "2.0.0"
        assert projection["index"] == {"type": "fraction"}
        assert projection["columns"]["sample_video"]["type"] == "image"
        assert projection["columns"]["sample_data"]["type"] == "object"
    finally:
        reader.close()


def test_single_public_dataset_class_inherits_generic_api(dataset_path):
    import mpds.dataset as dataset_module

    from mpds_generic.dataset.base import BaseDataset, DatasetColumn, DatasetIndex

    assert not hasattr(dataset_module, "DatasetImpl")
    assert issubclass(Dataset, BaseDataset)

    reader = Dataset.open(str(dataset_path))
    try:
        assert isinstance(reader, BaseDataset)
        assert reader.shape == (3, 2)
        assert isinstance(reader.timeline, DatasetIndex)
        assert reader.timeline.range == Interval(Fraction(0), Fraction(1))
        assert list(reader.enumerate()) == [
            (Fraction(0), {"camera": "start", "state": 0}),
            (Fraction(1, 2), {"state": 1}),
            (Fraction(1), {"camera": "end"}),
        ]
        assert reader[Fraction(0), "camera"] == "start"
        assert reader[Fraction(1, 2)] == {"state": 1}

        column = reader[Interval(Fraction(0), Fraction(1)), "camera"]
        assert isinstance(column, DatasetColumn)
        assert list(column) == ["start", "end"]

        view = reader.__mpdataset_view__(
            Selection(Interval(Fraction(0), Fraction(1, 2)), ["state"])
        )
        assert type(view) is Dataset
        assert view.count() == {"state": 2}
        assert view.to_dict() == {"state": [0, 1]}
        narrowed = view.__mpdataset_view__(Selection([Fraction(1, 2)]))
        assert list(narrowed) == [{"state": 1}]
        narrowed.close()
        view.close()
        assert reader[Fraction(0), "state"] == 0
    finally:
        reader.close()


def test_interpolation_preserves_view_type_and_output_metadata(dataset_path):
    reader = Dataset.open(str(dataset_path))
    try:
        interpolated = reader.interpolate("previous")
        requested = [Fraction(1, 4), Fraction(3, 4)]
        samples = list(interpolated.__mpdataset_read__(Selection(requested, ["state"])))
        assert type(interpolated) is Dataset
        assert [(sample.coord, sample.value) for sample in samples] == [
            (Fraction(1, 4), 0), (Fraction(3, 4), 1),
        ]
        assert interpolated.__mpdataset_count__(Selection(requested, ["state"])) == {"state": 2}
        assert interpolated.__mpdataset_get_coord_range__(
            Selection(requested, ["state"])
        ) == {"state": Interval(Fraction(1, 4), Fraction(3, 4))}
    finally:
        reader.close()


def test_factories_and_views_use_initializer(dataset_path):
    initialized = []

    class CustomDataset(Dataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            initialized.append(self)
            self.initialized = True

    with CustomDataset.create(str(dataset_path.with_name("subclass.mp4")), CreateOptions({
        "index": {"type": "fraction"},
        "columns": {"state": {"type": "object"}},
    })) as writer:
        assert initialized == [writer]
        writer.append({"state": 0}, time=Fraction(0))
    initialized.clear()

    with CustomDataset.open(str(dataset_path)) as reader:
        view = reader[Interval(Fraction(0), Fraction(1)), ["state"]]
        nested = view[[Fraction(1, 2)]]
        assert initialized == [reader, view, nested]
        assert nested.initialized
        assert nested.spec["columns"] == {"state": {"type": "object"}}
        assert nested.to_list() == [{"state": 1}]
        nested.close()
        view.close()
        assert reader[Fraction(0), "state"] == 0


def test_native_dataset_restores_generic_api_and_numeric_time_inputs(tmp_path):
    from mpds_generic.dataset.protocol import Coord, Key, Value

    assert Dataset.__parameters__ == (Coord, Key, Value)
    path = str(tmp_path / "numeric-coordinates.mp4")
    spec = {"index": {"type": "fraction"}, "columns": {"value": {"type": "object"}}}
    with Dataset.create(path, CreateOptions(spec)) as writer:
        for coord, value in [(0, "start"), (0.25, "middle"), (1, "end")]:
            writer.append({"value": value}, time=coord)

    with Dataset.open(path) as reader:
        assert reader[0, "value"] == "start"
        assert reader[0.25, "value"] == "middle"
        assert reader[1.0, "value"] == "end"
        selected = reader.__mpdataset_read__(Selection(Interval(0, 0.5), ["value"]))
        assert [(sample.key, sample.value) for sample in selected] == [
            ("value", "start"), ("value", "middle"),
        ]
        assert reader[[0, 0.25]].count() == {"value": 2}
