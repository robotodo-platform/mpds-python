# SPDX-License-Identifier: Apache-2.0
from fractions import Fraction

import pytest

from mpds import CreateOptions, Dataset
from mpds_generic.primitives.interval import Interval


def test_index_is_available_only_after_open(tmp_path):
    path = str(tmp_path / "index.mp4")
    with Dataset.create(path, CreateOptions({"index": {"type": "fraction"}, "columns": {"a": {"type": "object"}}})) as writer:
        with pytest.raises(RuntimeError):
            writer.index
        with pytest.raises(RuntimeError):
            writer[Interval(Fraction(0), Fraction(1)), "a"].index
        with pytest.raises(RuntimeError):
            writer[[]].index
        writer.append({"a": 7}, time=Fraction(1, 2))
    with Dataset.open(path) as reader:
        assert reader.index.to_list() == [Fraction(1, 2)]
        assert reader[:, "a"].index.to_list() == [Fraction(1, 2)]
        assert reader[[Fraction(1, 2)]].index.to_list() == [Fraction(1, 2)]


def test_context_exit_finalizes_writes_and_preserves_body_exception(tmp_path):
    path = str(tmp_path / "context.mp4")
    with pytest.raises(LookupError, match="body failed"):
        with Dataset.create(path, CreateOptions({"index": {"type": "fraction"}, "columns": {"a": {"type": "object"}}})) as writer:
            writer.append({"a": "saved"}, time=Fraction(0))
            raise LookupError("body failed")
    with Dataset.open(path) as reader:
        assert reader[Fraction(0), "a"] == "saved"
