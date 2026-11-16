# SPDX-License-Identifier: Apache-2.0

from mpds._utils.imports import check_imports
from mpds.dataset.base import ProtoMPDataSequence, ProtoMPDataTimeline, ProtoMPDataset
from mpds.errors import MPUnsupportedOperationError
from mpds.options import mp_set_options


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


class MPDatasetTextViewer:
    def __init__(
        self, 
        dataset: ProtoMPDataset,
    ):
        self._dataset = dataset

    def __rich__(self):
        with check_imports(["rich"]):
            import rich.table
            import rich.text

        try: num_rows = max(self._dataset.count().values())
        except MPUnsupportedOperationError:
            num_rows = "?"
        num_columns = len(self._dataset.metadata["features"])

        feature_keys = self._dataset.metadata["features"].keys()

        rendered_table = rich.table.Table(
            title=rich.text.Text(str(self._dataset.name)),
            title_justify="left",
            caption=f"Shape: ({num_rows} rows, {num_columns} columns)",
            caption_justify="left",
        )

        rendered_table.add_column(no_wrap=True)
        for feature_key in feature_keys:
            rendered_table.add_column(rich.text.Text(feature_key), no_wrap=False)

        _display_rows = 0
        _display_max_rows = mp_set_options._current.get().get("display_max_rows", 10)

        if mp_set_options._current.get().get("display_max_columns", None) is not None:
            raise NotImplementedError

        for timestamp, data in self._dataset.enumerate():
            rendered_table.add_row(
                rich.text.Text(str(timestamp)),
                *[
                    rich.text.Text(str(data.get(feature_key, None))) 
                    if data.get(feature_key, None) is not None else None
                    for feature_key in feature_keys
                ]
            )

            if _display_max_rows is not None:
                _display_rows += 1
                if _display_rows >= _display_max_rows:
                    rendered_table.add_row(
                        rich.text.Text("..."),
                        *[
                            rich.text.Text("...")
                            for _ in feature_keys
                        ]
                    )
                    break

        return rendered_table
    
    def __str__(self):
        return _rich_render_to_string(self.__rich__())
        
    def __repr__(self):
        return self.__str__()


class MPDataSequenceTextViewer:
    def __init__(
        self, 
        data_sequence: ProtoMPDataSequence,
    ):
        self._data_sequence = data_sequence

    def __rich__(self):
        with check_imports(["rich"]):
            import rich.table
            import rich.text

        try: num_rows = self._data_sequence.count()
        except MPUnsupportedOperationError:
            num_rows = "?"

        rendered_table = rich.table.Table(
            title=str(self._data_sequence.name),
            title_justify="left",
            caption=f"Shape: {num_rows} rows",
            caption_justify="left",
            show_header=False,
        )

        rendered_table.add_column(no_wrap=True)
        rendered_table.add_column(no_wrap=False)

        _display_rows = 0
        _display_max_rows = mp_set_options._current.get().get("display_max_rows", 10)

        for time_interval, data in self._data_sequence.enumerate():
            rendered_table.add_row(
                rich.text.Text(str(time_interval)),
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
    

class MPDataTimelineTextViewer:
    def __init__(
        self, 
        data_timeline: ProtoMPDataTimeline,
    ):
        self._data_timeline = data_timeline

    def __rich__(self):
        with check_imports(["rich"]):
            import rich.table
            import rich.text

        try: num_rows = self._data_timeline.count()
        except MPUnsupportedOperationError:
            num_rows = "?"

        rendered_table = rich.table.Table(
            title=str(self._data_timeline.name),
            title_justify="left",
            caption="\n".join((
                f"Shape: {num_rows} rows",
                f"Range: {self._data_timeline.range.math_repr()}"
            )),
            caption_justify="left",
            show_header=False,
        )

        rendered_table.add_column(no_wrap=True)
        
        _display_rows = 0
        _display_max_rows = mp_set_options._current.get().get("display_max_rows", 10)

        for timestamp in self._data_timeline:
            rendered_table.add_row(
                rich.text.Text(str(timestamp)),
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