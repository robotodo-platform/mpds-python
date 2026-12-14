# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import base64
import html
import io
from typing import TYPE_CHECKING

from mpds._utils.imports import OptionalImportError

if TYPE_CHECKING:
    from mpds.datatypes.image import Image


class ImageViewer:
    def __init__(self, image: Image) -> None:
        self._image = image

    def __repr__(self) -> str:
        return repr(self._image)

    def _repr_png_(self) -> bytes:
        with io.BytesIO() as output:
            self._image.to_pil().save(output, format="PNG")
            return output.getvalue()

    def _repr_jpeg_(self) -> bytes:
        with io.BytesIO() as output:
            self._image.to_pil().save(output, format="JPEG")
            return output.getvalue()

    def _repr_html_(self) -> str:
        try:
            encoded = base64.b64encode(self._repr_png_()).decode("ascii")
        except OptionalImportError:
            return html.escape(repr(self))
        return f'<img src="data:image/png;base64,{encoded}" />'
