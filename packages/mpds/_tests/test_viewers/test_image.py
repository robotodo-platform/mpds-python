import html
import io

import numpy as np
import pytest

from mpds.datatypes.image import Image, ImageFormat, TensorImage
from mpds.datatypes.tensor import Tensor
from mpds.viewers.image import ImageViewer
from mpds.viewers.tensor import TensorViewer


@pytest.mark.parametrize('shape,format', [((3, 4), ImageFormat.GRAY8), ((3, 4, 3), ImageFormat.RGB24)])
def test_image_viewer_roundtrip(shape, format):
    PIL = pytest.importorskip('PIL.Image')
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    image = TensorImage(pixels, format)
    assert image.shape == shape
    assert image.dtype == pixels.dtype
    assert format.name in repr(image)
    viewer = image.show()
    assert isinstance(viewer, ImageViewer)
    assert isinstance(image.to_pil(), PIL.Image)
    del image, pixels
    encoded = viewer._repr_png_()
    decoded = np.asarray(PIL.open(io.BytesIO(encoded)))
    np.testing.assert_array_equal(decoded, np.arange(np.prod(shape), dtype=np.uint8).reshape(shape))
    assert viewer._repr_jpeg_().startswith(b'\xff\xd8')
    assert '<img src="data:image/png;base64,' in viewer._repr_html_()


def test_image_metadata_and_missing_optional_pillow(monkeypatch):
    import sys

    class MetadataImage(TensorImage):
        def tensor(self):
            raise AssertionError('repr must not map pixels')

    image = MetadataImage(np.zeros((2, 3, 3), dtype=np.uint8))
    assert repr(image) == f'<{type(image).__qualname__} 2x3xRGB24 uint8>'
    assert repr(image.show()) == repr(image)
    image = Image.cast(np.zeros((2, 3, 3), dtype=np.uint8))
    monkeypatch.setitem(sys.modules, 'PIL', None)
    assert '<summary>' in image._repr_html_()
    assert '<pre' not in image._repr_html_()
    with pytest.raises(ModuleNotFoundError):
        image.to_pil()
