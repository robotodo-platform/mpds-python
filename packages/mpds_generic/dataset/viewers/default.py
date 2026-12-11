# SPDX-License-Identifier: Apache-2.0

from mpds_generic.dataset.viewers.text import (
    DatasetTextViewer,
    DatasetColumnTextViewer,
    DatasetCoordsTextViewer,
)
from mpds_generic.dataset.viewers.html import (
    DatasetHTMLViewer,
    DatasetColumnHTMLViewer,
    DatasetCoordsHTMLViewer,
)


class DatasetViewer(DatasetTextViewer, DatasetHTMLViewer):
    pass

    # TODO impl
    # - jupyter interactive display
    # - .serve("http://localhost:8080") to serve a web-based viewer
    # - .save("some/path/to/viewer.html") to save a static HTML viewer
    # - .save("some/path/to/viewer.svg") to save a static SVG viewer etc


class DatasetColumnViewer(DatasetColumnTextViewer, DatasetColumnHTMLViewer):
    pass


class DatasetCoordsViewer(DatasetCoordsTextViewer, DatasetCoordsHTMLViewer):
    pass
