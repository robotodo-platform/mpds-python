from __future__ import annotations

import base64
import html
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage
    from mpds.datatypes.image import Image


class ImageViewer:
    def __init__(self, image: Image) -> None:
        self._image = image

    def __repr__(self) -> str:
        return repr(self._image)

    def to_pil(self) -> PILImage:
        import numpy as np
        from PIL import Image

        return Image.fromarray(np.asarray(self._image))

    def _repr_png_(self) -> bytes:
        import io

        with io.BytesIO() as output:
            self.to_pil().save(output, format="PNG")
            return output.getvalue()

    def _repr_jpeg_(self) -> bytes:
        import io

        with io.BytesIO() as output:
            self.to_pil().save(output, format="JPEG")
            return output.getvalue()

    def _repr_html_(self) -> str:
        try:
            encoded = base64.b64encode(self._repr_png_()).decode("ascii")
        except ModuleNotFoundError as error:
            if error.name != "PIL":
                raise
            return f"<pre>{html.escape(repr(self))}</pre>"
        return f'<img src="data:image/png;base64,{encoded}" />'
