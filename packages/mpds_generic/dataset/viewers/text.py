# SPDX-License-Identifier: Apache-2.0

from mpds_generic._utils.imports import check_imports
from mpds_generic.dataset.base import BaseDataset, DatasetColumn, DatasetCoords
from mpds_generic.errors import UnsupportedError
from mpds_generic.primitives.null import NA



def _rich_render_to_string(renderable) -> str:
    with check_imports(["rich"]):
        import rich.console

    console = rich.console.Console(
        force_terminal=False,
        force_jupyter=False,
        force_interactive=False,
    )
    with console.capture() as capture:
        console.print(renderable)
    return capture.get()


class DatasetTextViewer:
    def __init__(
        self,
        dataset: BaseDataset,
    ):
        self._dataset = dataset

    def __rich__(self):
        with check_imports(["rich"]):
            import rich.table
            import rich.text

        try: num_rows = self._dataset.coords.count()
        except UnsupportedError:
            num_rows = "?"
        num_columns = len(self._dataset.spec.columns)

        keys = self._dataset.spec.columns.keys()

        rendered_table = rich.table.Table(
            title=rich.text.Text(str(self._dataset.name)),
            title_justify="left",
            caption=f"Shape: ({num_rows} rows, {num_columns} columns)",
            caption_justify="left",
        )

        rendered_table.add_column(no_wrap=True)
        for key in keys:
            rendered_table.add_column(rich.text.Text(str(key)), no_wrap=False)

        _display_rows = 0
        _display_max_rows = 10

        if None is not None:
            raise NotImplementedError

        for coord, data in self._dataset.enumerate():
            rendered_table.add_row(
                rich.text.Text(str(coord)),
                *[
                    rich.text.Text(str(data.get(key, NA) if data is not NA else NA))
                    for key in keys
                ]
            )

            if _display_max_rows is not None:
                _display_rows += 1
                if _display_rows >= _display_max_rows:
                    rendered_table.add_row(
                        rich.text.Text("..."),
                        *[
                            rich.text.Text("...")
                            for _ in keys
                        ]
                    )
                    break

        return rendered_table

    def __str__(self):
        return _rich_render_to_string(self.__rich__())

    def __repr__(self):
        return self.__str__()


class DatasetColumnTextViewer:
    def __init__(
        self,
        column: DatasetColumn,
    ):
        self._column = column

    def __rich__(self):
        with check_imports(["rich"]):
            import rich.table
            import rich.text

        try: num_rows = self._column.coords.count()
        except UnsupportedError:
            num_rows = "?"

        rendered_table = rich.table.Table(
            title=str(self._column.name),
            title_justify="left",
            caption=f"Shape: {num_rows} rows",
            caption_justify="left",
            show_header=False,
        )

        rendered_table.add_column(no_wrap=True)
        rendered_table.add_column(no_wrap=False)

        _display_rows = 0
        _display_max_rows = 10

        for coord, data in self._column.enumerate():
            rendered_table.add_row(
                rich.text.Text(str(coord)),
                rich.text.Text(str(data)),
            )

            if _display_max_rows is not None:
                _display_rows += 1
                if _display_rows >= _display_max_rows:
                    rendered_table.add_row(
                        rich.text.Text("..."),
                        rich.text.Text("..."),
                    )
                    break

        return rendered_table

    def __str__(self):
        return _rich_render_to_string(self.__rich__())

    def __repr__(self):
        return self.__str__()


class DatasetCoordsTextViewer:
    def __init__(
        self,
        coords: DatasetCoords,
    ):
        self._coords = coords

    def __rich__(self):
        with check_imports(["rich"]):
            import rich.table
            import rich.text

        try: num_rows = self._coords.count()
        except UnsupportedError:
            num_rows = "?"

        try:
            min_coord = self._coords.min()
            max_coord = self._coords.max()
            bounds = f"[{min_coord}, {max_coord}]" if min_coord is not NA else "∅"
        except UnsupportedError:
            bounds = "?"

        rendered_table = rich.table.Table(
            title=str(self._coords.name),
            title_justify="left",
            caption="\n".join((
                f"Shape: {num_rows} rows",
                f"Range: {bounds}",
            )),
            caption_justify="left",
            show_header=False,
        )

        rendered_table.add_column(no_wrap=True)

        _display_rows = 0
        _display_max_rows = 10

        for coord in self._coords:
            rendered_table.add_row(
                rich.text.Text(str(coord)),
            )

            if _display_max_rows is not None:
                _display_rows += 1
                if _display_rows >= _display_max_rows:
                    rendered_table.add_row(
                        rich.text.Text("..."),
                    )
                    break

        return rendered_table

    def __str__(self):
        return _rich_render_to_string(self.__rich__())

    def __repr__(self):
        return self.__str__()
