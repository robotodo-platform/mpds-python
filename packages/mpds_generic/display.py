# SPDX-License-Identifier: Apache-2.0
"""Optional notebook representation for dataset objects."""

import abc
import html


class ViewableMixin(abc.ABC):
    @abc.abstractmethod
    def show(self, **viewer_kwds):
        ...

    def _repr_html_(self, *, display_details: bool = False) -> str:
        viewer = self.show()
        if hasattr(viewer, "_repr_html_"):
            body = viewer._repr_html_()
            opened = " open" if display_details else ""
            return f"<details{opened}><summary>{html.escape(repr(self))}</summary>{body}</details>"
        return html.escape(repr(self))
