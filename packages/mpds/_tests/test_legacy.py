"""Minimal Python binding coverage for core-owned V1/V2 golden fixtures."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from mpds import Dataset
from mpds.datatypes.image import Image


GOLDEN = (
    Path(__file__).resolve().parents[4]
    / "mpds-core"
    / "tests"
    / "test_dataset"
    / "fixtures"
)
EXPECTED = json.loads(
    (GOLDEN / "dataset_expected.json").read_text(encoding="utf-8")
)


def _timestamp(entry):
    numerator, denominator = map(int, entry["time"].split("/"))
    return Fraction(numerator, denominator)


@pytest.mark.parametrize("version", ("v1", "v2"))
def test_core_golden_fixture_opens_through_python_binding(version):
    path = GOLDEN / f"dataset_{version}.mpds.mp4"
    assert path.is_file()
    reader = Dataset.open(str(path))
    try:
        data_sample = EXPECTED["sample_data"]["samples"][0]
        data = reader[_timestamp(data_sample)]
        assert data["sample_data"] == data_sample["json"]

        video_sample = EXPECTED["sample_video"]["samples"][0]
        video = reader[_timestamp(video_sample)]["sample_video"]
        assert isinstance(video, Image)
        assert np.asarray(video).shape == (64, 96, 3)
        assert reader.spec["version"] == "2.0.0"
    finally:
        reader.close()


def test_av1_variable_rate_timestamps():
    with Dataset.open(str(GOLDEN / "dataset_av1_vfr.mpds.mp4")) as reader:
        assert reader.timeline.to_list() == [
            Fraction(0), Fraction(3, 40), Fraction(1, 10),
            Fraction(7, 40), Fraction(1, 5), Fraction(11, 40),
        ]
        assert reader.shape == (6, 1)
        assert np.asarray(reader[Fraction(3, 40), "camera"]).shape == (128, 160, 3)
