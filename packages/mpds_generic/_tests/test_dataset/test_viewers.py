# SPDX-License-Identifier: Apache-2.0
import html

import pytest

from mpds_generic.dataset.protocol import DatasetSample


def test_dataset_viewer_preserves_generic_keys_and_escapes_html(dataset_type):
    dataset = dataset_type.open([DatasetSample(0, 7, "<b>unsafe</b>")])
    rendered = dataset._repr_html_()
    assert html.escape("<b>unsafe</b>") in rendered
    assert "<b>unsafe</b>" not in rendered
    pytest.importorskip("rich")
    text = str(dataset.show())
    assert "7" in text
    assert "<b>unsafe</b>" in text


def test_aligned_viewer_handles_missing_rows(dataset):
    view = dataset[[0, 1, 2]]
    assert "NA" in view._repr_html_()
    assert "3 rows" in view[:, "a"]._repr_html_()
    pytest.importorskip("rich")
    assert "NA" in str(view.show())
    assert "3 rows" in " ".join(str(view[:, "a"].show()).split())
