import io
import html

import numpy as np
import pytest

from mpds.datatypes.image import Image, ImageFormat, TensorImage
from mpds.datatypes.tensor import Tensor
from mpds.viewers.image import ImageViewer
from mpds.viewers.tensor import TensorViewer


@pytest.mark.parametrize('array', [np.asarray(7, dtype=np.int32), np.empty((0, 3), dtype=np.float64), np.arange(12, dtype=np.int16).reshape(3, 4)[:, ::2]])
def test_tensor_metadata(array):
    tensor = Tensor(array)
    assert tensor.shape == array.shape
    assert tensor.dtype == array.dtype
    text = repr(tensor)
    assert f'shape={array.shape}' in text
    assert f'dtype={array.dtype.name}' in text


def test_tensor_repr_does_not_read_content():
    class MetadataTensor(Tensor):
        def __array__(self, *args, **kwargs):
            raise AssertionError('repr must not materialize content')

        def to_cpu(self):
            raise AssertionError('repr must not transfer content')

    tensor = MetadataTensor(np.array([918273], dtype=np.int32))
    assert '918273' not in repr(tensor)
    assert repr(tensor.show()) == repr(tensor)
    assert '918273' not in tensor._repr_html_()


def test_tensor_viewer_retains_owner_and_summary():
    tensor = Tensor(np.arange(10000, dtype=np.int32))
    summary = repr(tensor)
    viewer = tensor.show()
    assert isinstance(viewer, TensorViewer)
    del tensor
    assert viewer._repr_html_() == f"<pre>{html.escape(summary)}</pre>"
    assert '9999' not in repr(viewer)
    assert 'device=' not in repr(viewer)


def test_html_summary_and_display_details():
    from mpds.options import mp_set_options

    for value in (Tensor(np.arange(4)), Image.cast(np.zeros((2, 3, 3), dtype=np.uint8))):
        summary = f"<summary>{html.escape(repr(value))}</summary>"
        assert value._repr_html_().startswith(f"<details>{summary}")
        with mp_set_options(display_details=True):
            assert value._repr_html_().startswith(f"<details open>{summary}")
        assert value._repr_html_().startswith(f"<details>{summary}")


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
    with pytest.raises(ModuleNotFoundError):
        image.to_pil()
