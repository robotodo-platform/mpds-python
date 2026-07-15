# SPDX-License-Identifier: Apache-2.0

import html
from typing import Any
from typing_extensions import Unpack

from mpds._utils.imports import check_imports
from mpds.dataset.base import ProtoMPDataSequence, ProtoMPDataTimeline, ProtoMPDataset
from mpds.errors import MPUnsupportedOperationError
from mpds.display import MPDisplayOptions


def _ipython_format_html(value: Any) -> str:
    with check_imports(["ipython"]):
        import IPython

    ipython = IPython.get_ipython()

    if ipython is not None:
        data, _ = ipython.display_formatter.format(
            value,
            include={"text/html"},
        )

        if "text/html" in data:
            return str(data["text/html"])

    return html.escape(str(value))


class MPDatasetHTMLViewer:
    def __init__(
        self,
        dataset: ProtoMPDataset,
        options: MPDisplayOptions | None = None,
        **options_kwds: Unpack[MPDisplayOptions],
    ):
        self._dataset = dataset
        self._options = MPDisplayOptions({
            **(options or {}),
            **options_kwds,
        })

    def _repr_html_(self) -> str:
        try:
            num_rows = max(self._dataset.count().values())
        except MPUnsupportedOperationError:
            num_rows = "?"

        num_columns = len(self._dataset.metadata["features"])
        feature_keys = tuple(self._dataset.metadata["features"].keys())

        display_rows = 0
        display_max_rows = self._options.get("display_max_rows", 10)

        parts: list[str] = []

        parts.append("<table>")

        parts.append('<caption style="text-align: left;">')
        parts.append(html.escape(str(self._dataset.name)))
        parts.append("</caption>")

        parts.append("<thead>")
        parts.append("<tr>")
        parts.append("<th></th>")
        for feature_key in feature_keys:
            parts.append(f"<th>{html.escape(str(feature_key))}</th>")
        parts.append("</tr>")
        parts.append("</thead>")

        parts.append("<tbody>")

        for time_interval, data in self._dataset.enumerate():
            parts.append("<tr>")
            parts.append(f"<td>{_ipython_format_html(time_interval)}</td>")

            for feature_key in feature_keys:
                value = data.get(feature_key, None)
                if value is not None:
                    parts.append(f"<td>{_ipython_format_html(value)}</td>")
                else:
                    parts.append("<td></td>")

            parts.append("</tr>")

            if display_max_rows is not None:
                display_rows += 1
                if display_rows >= display_max_rows:
                    parts.append("<tr>")
                    parts.append("<td>&hellip;</td>")
                    for _ in feature_keys:
                        parts.append("<td>&hellip;</td>")
                    parts.append("</tr>")
                    break

        parts.append("</tbody>")

        parts.append("<tfoot>")
        parts.append("<tr>")
        parts.append(
            f'<td colspan="{num_columns + 1}" style="text-align: left;">'
            f"Shape: ({html.escape(str(num_rows))} rows, "
            f"{html.escape(str(num_columns))} columns)"
            "</td>"
        )
        parts.append("</tr>")
        parts.append("</tfoot>")

        parts.append("</table>")

        return "".join(parts)


class MPDataSequenceHTMLViewer:
    def __init__(
        self,
        data_sequence: ProtoMPDataSequence,
        options: MPDisplayOptions | None = None,
        **options_kwds: Unpack[MPDisplayOptions],
    ):
        self._data_sequence = data_sequence
        self._options = MPDisplayOptions({
            **(options or {}),
            **options_kwds,
        })

    def _repr_html_(self) -> str:
        try:
            num_rows = self._data_sequence.count()
        except MPUnsupportedOperationError:
            num_rows = "?"

        display_rows = 0
        display_max_rows = self._options.get("display_max_rows", 10)

        parts: list[str] = []

        parts.append("<table>")

        parts.append('<caption style="text-align: left;">')
        parts.append(html.escape(str(self._data_sequence.name)))
        parts.append("</caption>")

        parts.append("<tbody>")

        for time_interval, data in self._data_sequence.enumerate():
            parts.append("<tr>")
            parts.append(f"<td>{_ipython_format_html(time_interval)}</td>")
            parts.append(f"<td>{_ipython_format_html(data)}</td>")
            parts.append("</tr>")

            if display_max_rows is not None:
                display_rows += 1
                if display_rows >= display_max_rows:
                    parts.append("<tr>")
                    parts.append("<td>&hellip;</td>")
                    parts.append("<td>&hellip;</td>")
                    parts.append("</tr>")
                    break

        parts.append("</tbody>")

        parts.append("<tfoot>")
        parts.append("<tr>")
        parts.append(
            '<td colspan="2" style="text-align: left;">'
            f"Shape: {html.escape(str(num_rows))} rows"
            "</td>"
        )
        parts.append("</tr>")
        parts.append("</tfoot>")

        parts.append("</table>")

        return "".join(parts)
    

class MPDataTimelineHTMLViewer:
    def __init__(
        self,
        data_timeline: ProtoMPDataTimeline,
        options: MPDisplayOptions | None = None,
        **options_kwds: Unpack[MPDisplayOptions],
    ):
        self._data_timeline = data_timeline
        self._options = MPDisplayOptions({
            **(options or {}),
            **options_kwds,
        })

    def _repr_html_(self) -> str:
        display_rows = 0
        display_max_rows = self._options.get("display_max_rows", 10)

        parts: list[str] = []

        parts.append("<table>")

        parts.append('<caption style="text-align: left;">')
        parts.append(html.escape(str(self._data_timeline.name)))
        parts.append("</caption>")

        parts.append("<tbody>")
        for timestamp in self._data_timeline:
            parts.append("<tr>")
            parts.append(f"<td>{_ipython_format_html(timestamp)}</td>")
            parts.append("</tr>")

            if display_max_rows is not None:
                display_rows += 1
                if display_rows >= display_max_rows:
                    parts.append("<tr>")
                    parts.append("<td>&hellip;</td>")
                    parts.append("</tr>")
                    break

        parts.append("</tbody>")

        parts.append("<tfoot>")
        parts.append("<tr>")
        parts.append(
            '<td style="text-align: left;">'
            f"Shape: {_ipython_format_html(self._data_timeline.count())} rows"
            "</td>"
        )
        parts.append("</tr>")
        parts.append("<tr>")
        parts.append(
            '<td style="text-align: left;">'
            f"Range: {_ipython_format_html(self._data_timeline.range.math_repr())}"
            "</td>"
        )
        parts.append("</tr>")
        parts.append("</tfoot>")

        parts.append("</table>")

        return "".join(parts)