"""Golden MPDS compatibility: the same logical VFR/video and JSON data in v1 and v2."""

import json
from pathlib import Path

import numpy as np
import pytest

from mpds import Dataset, Fraction, Image


GOLDEN = Path(__file__).parent / "fixtures" / "golden"
EXPECTED = json.loads((GOLDEN / "dataset_expected.json").read_text(encoding="utf-8"))


def _timestamp(entry):
    numerator, denominator = map(int, entry["time"].split("/"))
    return Fraction(numerator, denominator)


@pytest.mark.parametrize("version", (1, 2))
def test_versioned_golden_dataset(version):
    path = GOLDEN / f"dataset_v{version}.mpds.mp4"
    assert path.is_file()
    reader = Dataset.open(str(path))
    try:
        for sample in EXPECTED["sample_data"]["samples"]:
            timestamp = _timestamp(sample)
            assert reader.read(timestamp)["sample_data"] == sample["json"]

        for sample in EXPECTED["sample_video"]["samples"]:
            timestamp = _timestamp(sample)
            result = reader.read(timestamp)["sample_video"]
            assert isinstance(result, Image)
            pixels = np.asarray(result)
            assert pixels.shape == (64, 96, 3)
            assert int(pixels.max()) - int(pixels.min()) > 120
            marker = sample["marker"]
            assert abs(float(pixels[14:26, 14:26, 1].mean()) - marker) < 45

        first = _timestamp(EXPECTED["sample_video"]["samples"][0])
        assert set(reader.read(first)) == {"sample_data", "sample_video"}
        assert reader.read(Fraction(1, 1000)) == {}
        # Repeated nonsequential seeks must not lose picture identity.
        for index in (12, 0, 18, 2, 23, 12, 4):
            sample = EXPECTED["sample_video"]["samples"][index]
            pixels = np.asarray(reader.read(_timestamp(sample))["sample_video"])
            assert abs(float(pixels[14:26, 14:26, 1].mean()) - sample["marker"]) < 45
    finally:
        reader.close()
