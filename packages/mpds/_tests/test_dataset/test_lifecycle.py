# SPDX-License-Identifier: Apache-2.0
from decimal import Decimal
from fractions import Fraction

import pytest

from mpds import CreateOptions, Dataset
from mpds_generic.dataset.base import DatasetCoords
from mpds_generic.primitives.interval import Interval


def test_coords_construction_and_roundtrip(tmp_path):
    path = str(tmp_path / "index.mp4")
    with Dataset.create(path, CreateOptions({"coords": {"type": "fraction"}, "columns": {"a": {"type": "object"}}})) as writer:
        assert isinstance(writer.coords, DatasetCoords)
        assert isinstance(writer[Interval(Fraction(0), Fraction(1)), "a"].coords, DatasetCoords)
        assert isinstance(writer[[]].coords, DatasetCoords)
        writer.append({"a": 0}, coord=0)
        with pytest.raises(ValueError, match="integer multiple of column time_base"):
            writer.append({"a": 2}, coord=0.1)
        writer.append({"a": 1}, coord=Decimal("0.25"))
        writer.append({"a": 7}, coord=Fraction(1, 2))
    with Dataset.open(path) as reader:
        expected = [Fraction(0), Fraction(1, 4), Fraction(1, 2)]
        assert reader.coords.to_list() == expected
        assert reader[:, "a"].coords.to_list() == expected
        assert reader[[Fraction(1, 2)]].coords.to_list() == [Fraction(1, 2)]


def test_time_rounding_and_progression(tmp_path):
    path = str(tmp_path / "timestamps.mp4")
    spec = {"coords": {"type": "fraction"},
            "columns": {"a": {"type": "object"}, "b": {"type": "object"}}}
    options = CreateOptions(spec, column_options={
        "a": {"time_base": Fraction(1, 30), "time_rounding": True},
        "b": {"time_base": Fraction(1, 10)},
    })
    with Dataset.create(path, options) as writer:
        writer.append({"a": 0, "b": 0})
        writer.append({"a": 1})
        writer.append({"a": 3}, coord=0.1)
        with pytest.raises(ValueError, match="strictly increasing"):
            writer.append({"a": 99}, coord=0.101)
        writer.append({"a": 4, "b": 1}, coord=None)
    with Dataset.open(path) as reader:
        assert reader[:, "a"].coords.to_list() == [
            Fraction(0), Fraction(1, 30), Fraction(1, 10), Fraction(2, 15)]
        assert reader[:, "b"].coords.to_list() == [Fraction(0), Fraction(1, 10)]
        assert reader[Fraction(1, 10), "a"] == 3


def test_context_exit_finalizes_writes_and_preserves_body_exception(tmp_path):
    path = str(tmp_path / "context.mp4")
    with pytest.raises(LookupError, match="body failed"):
        with Dataset.create(path, CreateOptions({"coords": {"type": "fraction"}, "columns": {"a": {"type": "object"}}})) as writer:
            writer.append({"a": "saved"}, coord=0)
            raise LookupError("body failed")
    with Dataset.open(path) as reader:
        assert reader[0, "a"] == "saved"
