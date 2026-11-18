import html

import numpy as np
import pytest

from mpds.datatypes.tensor import Tensor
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


def test_tensor_viewer_retains_owner_and_summary():
    tensor = Tensor(np.arange(10000, dtype=np.int32))
    summary = repr(tensor)
    viewer = tensor.show()
    assert isinstance(viewer, TensorViewer)
    del tensor
    content = viewer._repr_html_()
    assert '[   0    1    2 ... 9997 9998 9999]' in content
    assert '<pre' not in content
    assert repr(viewer) == summary
    assert '9999' not in repr(viewer)
    assert 'device=' not in repr(viewer)


@pytest.mark.parametrize('array', [
    np.asarray(7, dtype=np.int32),
    np.empty((0, 3), dtype=np.float64),
    np.arange(48, dtype=np.int16).reshape(6, 8)[:, ::2],
])
def test_tensor_expanded_content_uses_numpy_display_options(array):
    tensor = Tensor(array)
    with np.printoptions(threshold=6, edgeitems=1):
        content = html.escape(np.array2string(array))
        rendered = tensor._repr_html_()
    assert f'<summary>{html.escape(repr(tensor))}</summary>' in rendered
    assert content in rendered
    assert '<pre' not in rendered
