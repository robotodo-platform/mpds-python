# SPDX-License-Identifier: Apache-2.0
from decimal import Decimal
from fractions import Fraction

import pytest

from mpds import CreateOptions, Dataset
from mpds_generic.dataset.base import DatasetIndex
from mpds_generic.primitives.interval import Interval


def test_index_construction_and_roundtrip(tmp_path):
    path = str(tmp_path / "index.mp4")
    with Dataset.create(path, CreateOptions({"index": {"type": "fraction"}, "columns": {"a": {"type": "object"}}})) as writer:
        assert isinstance(writer.index, DatasetIndex)
        assert isinstance(writer[Interval(Fraction(0), Fraction(1)), "a"].index, DatasetIndex)
        assert isinstance(writer[[]].index, DatasetIndex)
        writer.append({"a": 0}, time=0)
        with pytest.raises(ValueError, match="integer multiple of column time_base"):
            writer.append({"a": 2}, time=0.1)
        writer.append({"a": 1}, time=Decimal("0.25"))
        writer.append({"a": 7}, time=Fraction(1, 2))
    with Dataset.open(path) as reader:
        expected = [Fraction(0), Fraction(1, 4), Fraction(1, 2)]
        assert reader.index.to_list() == expected
        assert reader[:, "a"].index.to_list() == expected
        assert reader[[Fraction(1, 2)]].index.to_list() == [Fraction(1, 2)]


def test_time_rounding_and_progression(tmp_path):
    path = str(tmp_path / "timestamps.mp4")
    spec = {"index": {"type": "fraction"},
            "columns": {"a": {"type": "object"}, "b": {"type": "object"}}}
    options = CreateOptions(spec, column_options={
        "a": {"time_base": Fraction(1, 30), "time_rounding": True},
        "b": {"time_base": Fraction(1, 10)},
    })
    with Dataset.create(path, options) as writer:
        writer.append({"a": 0, "b": 0})
        writer.append({"a": 1})
        writer.append({"a": 3}, time=0.1)
        with pytest.raises(ValueError, match="strictly increasing"):
            writer.append({"a": 99}, time=0.101)
        writer.append({"a": 4, "b": 1}, time=None)
    with Dataset.open(path) as reader:
        assert reader[:, "a"].index.to_list() == [
            Fraction(0), Fraction(1, 30), Fraction(1, 10), Fraction(2, 15)]
        assert reader[:, "b"].index.to_list() == [Fraction(0), Fraction(1, 10)]
        assert reader[Fraction(1, 10), "a"] == 3


def test_context_exit_finalizes_writes_and_preserves_body_exception(tmp_path):
    path = str(tmp_path / "context.mp4")
    with pytest.raises(LookupError, match="body failed"):
        with Dataset.create(path, CreateOptions({"index": {"type": "fraction"}, "columns": {"a": {"type": "object"}}})) as writer:
            writer.append({"a": "saved"}, time=0)
            raise LookupError("body failed")
    with Dataset.open(path) as reader:
        assert reader[0, "a"] == "saved"
