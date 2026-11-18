import html
import io

import numpy as np
import pytest

from mpds.datatypes.image import Image, ImageFormat, TensorImage
from mpds.datatypes.tensor import Tensor
from mpds.viewers.image import ImageViewer
from mpds.viewers.tensor import TensorViewer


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
