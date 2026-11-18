import html

import numpy as np

from mpds.datatypes.image import Image
from mpds.datatypes.tensor import Tensor


def test_html_summary_and_display_details():
    from mpds.options import mp_set_options

    for value in (Tensor(np.arange(4)), Image.cast(np.zeros((2, 3, 3), dtype=np.uint8))):
        summary = f"<summary>{html.escape(repr(value))}</summary>"
        assert value._repr_html_().startswith(f"<details>{summary}")
        with mp_set_options(display_details=True):
            assert value._repr_html_().startswith(f"<details open>{summary}")
        assert value._repr_html_().startswith(f"<details>{summary}")
