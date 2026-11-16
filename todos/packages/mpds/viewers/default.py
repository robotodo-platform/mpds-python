# SPDX-License-Identifier: Apache-2.0

from mpds.viewers.text import (
    MPDatasetTextViewer,
    MPDataSequenceTextViewer,
    MPDataTimelineTextViewer,
)
from mpds.viewers.html import (
    MPDatasetHTMLViewer,
    MPDataSequenceHTMLViewer,
    MPDataTimelineHTMLViewer,
)


class MPDatasetViewer(MPDatasetTextViewer, MPDatasetHTMLViewer):
    pass

    # TODO impl jupyter interactive display

    # TODO later: .serve("http://localhost:8080") to serve a web-based viewer
    # TODO later: .save("some/path/to/viewer.html") to save a static HTML viewer
    # TODO later: .save("some/path/to/viewer.svg") to save a static SVG viewer etc


class MPDataSequenceViewer(MPDataSequenceTextViewer, MPDataSequenceHTMLViewer):
    pass


class MPDataTimelineViewer(MPDataTimelineTextViewer, MPDataTimelineHTMLViewer):
    pass
