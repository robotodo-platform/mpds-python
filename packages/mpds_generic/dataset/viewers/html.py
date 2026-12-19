# SPDX-License-Identifier: Apache-2.0

import html
from typing import Any

from mpds_generic._utils.imports import check_imports
from mpds_generic.dataset.base import BaseDataset, DatasetColumn, DatasetCoords
from mpds_generic.errors import UnsupportedError
from mpds_generic.primitives.null import NA



def _ipython_format_html(value: Any) -> str:
    try:
        import IPython
    except ImportError:
        return html.escape(str(value))
    ipython = IPython.get_ipython()

    if ipython is not None:
        data, _ = ipython.display_formatter.format(
            value,
            include={"text/html"},
        )

        if "text/html" in data:
            return str(data["text/html"])

    return html.escape(str(value))


class DatasetHTMLViewer:
    def __init__(
        self,
        dataset: BaseDataset,
    ):
        self._dataset = dataset

    def _repr_html_(self) -> str:
        try:
            num_rows = self._dataset.coords.count()
        except UnsupportedError:
            num_rows = "?"

        num_columns = len(self._dataset.spec.columns)
        keys = tuple(self._dataset.spec.columns.keys())

        display_rows = 0
        display_max_rows = 10

        parts: list[str] = []

        parts.append("<table>")

        parts.append('<caption style="text-align: left;">')
        parts.append(html.escape(str(self._dataset.name)))
        parts.append("</caption>")

        parts.append("<thead>")
        parts.append("<tr>")
        parts.append("<th></th>")
        for key in keys:
            parts.append(f"<th>{html.escape(str(key))}</th>")
        parts.append("</tr>")
        parts.append("</thead>")

        parts.append("<tbody>")

        for coord, data in self._dataset.enumerate():
            parts.append("<tr>")
            parts.append(f"<td>{_ipython_format_html(coord)}</td>")

            for key in keys:
                value = data.get(key, NA) if data is not NA else NA
                parts.append(f"<td>{_ipython_format_html(value)}</td>")

            parts.append("</tr>")

            if display_max_rows is not None:
                display_rows += 1
                if display_rows >= display_max_rows:
                    parts.append("<tr>")
                    parts.append("<td>&hellip;</td>")
                    for _ in keys:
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


class DatasetColumnHTMLViewer:
    def __init__(
        self,
        column: DatasetColumn,
    ):
        self._column = column

    def _repr_html_(self) -> str:
        try:
            num_rows = self._column.coords.count()
        except UnsupportedError:
            num_rows = "?"

        display_rows = 0
        display_max_rows = 10

        parts: list[str] = []

        parts.append("<table>")

        parts.append('<caption style="text-align: left;">')
        parts.append(html.escape(str(self._column.name)))
        parts.append("</caption>")

        parts.append("<tbody>")

        for coord, data in self._column.enumerate():
            parts.append("<tr>")
            parts.append(f"<td>{_ipython_format_html(coord)}</td>")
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


class DatasetCoordsHTMLViewer:
    def __init__(
        self,
        coords: DatasetCoords,
    ):
        self._coords = coords

    def _repr_html_(self) -> str:
        display_rows = 0
        display_max_rows = 10

        parts: list[str] = []

        parts.append("<table>")

        parts.append('<caption style="text-align: left;">')
        parts.append(html.escape(str(self._coords.name)))
        parts.append("</caption>")

        parts.append("<tbody>")
        for coord in self._coords:
            parts.append("<tr>")
            parts.append(f"<td>{_ipython_format_html(coord)}</td>")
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
            f"Shape: {_ipython_format_html(self._coords.count())} rows"
            "</td>"
        )
        parts.append("</tr>")
        min_coord = self._coords.min()
        max_coord = self._coords.max()
        bounds = f"[{min_coord}, {max_coord}]" if min_coord is not NA else "∅"
        parts.append("<tr>")
        parts.append(
            '<td style="text-align: left;">'
            f"Range: {_ipython_format_html(bounds)}"
            "</td>"
        )
        parts.append("</tr>")
        parts.append("</tfoot>")

        parts.append("</table>")

        return "".join(parts)
