from __future__ import annotations

import html
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mpds.datatypes.tensor import Tensor


class TensorViewer:
    def __init__(self, tensor: Tensor) -> None:
        self._tensor = tensor

    def __repr__(self) -> str:
        return repr(self._tensor)

    def _repr_html_(self) -> str:
        return f"<pre>{html.escape(repr(self))}</pre>"
