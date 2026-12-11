# SPDX-License-Identifier: Apache-2.0
from fractions import Fraction

import pytest

from mpds import CreateOptions, Dataset


@pytest.fixture
def dataset_path(tmp_path):
    path = tmp_path / "dataset-protocol.mp4"
    writer = Dataset.create(str(path), CreateOptions({
        "coords": {"type": "fraction"},
        "columns": {"state": {"type": "object"}, "camera": {"type": "object"}},
    }))
    writer.__mpdataset_write__(Fraction(0), {"state": 0, "camera": "start"})
    writer.__mpdataset_write__(Fraction(1, 2), {"state": 1})
    writer.__mpdataset_write__(Fraction(1), {"camera": "end"})
    writer.__mpdataset_finalize__()
    return path
