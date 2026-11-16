# SPDX-License-Identifier: Apache-2.0

from mpds_generic.dataset.viewers.text import (
    MPDatasetTextViewer,
    MPDatasetColumnTextViewer,
    MPDatasetTimelineTextViewer,
)
from mpds_generic.dataset.viewers.html import (
    MPDatasetHTMLViewer,
    MPDatasetColumnHTMLViewer,
    MPDatasetTimelineHTMLViewer,
)


class MPDatasetViewer(MPDatasetTextViewer, MPDatasetHTMLViewer):
    pass

    # TODO impl 
    # - jupyter interactive display
    # - .serve("http://localhost:8080") to serve a web-based viewer
    # - .save("some/path/to/viewer.html") to save a static HTML viewer
    # - .save("some/path/to/viewer.svg") to save a static SVG viewer etc


class MPDatasetColumnViewer(MPDatasetColumnTextViewer, MPDatasetColumnHTMLViewer):
    pass


class MPDatasetTimelineViewer(MPDatasetTimelineTextViewer, MPDatasetTimelineHTMLViewer):
    pass
