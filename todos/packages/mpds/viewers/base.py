# SPDX-License-Identifier: Apache-2.0

import abc

from mpds.options import mp_set_options


class ViewableMixin(abc.ABC):
    @abc.abstractmethod
    def show(self):
        ...

    def _repr_html_(self):
        import html
        import IPython

        ipython = IPython.get_ipython()

        data, _ = ipython.display_formatter.format(
            # TODO use _repr_html_detailed_ instead!!!!
            self.show(),
            include={"text/html"},
        )

        _summary_html = html.escape(self.__repr__())
        if "text/html" in data:
            _inner_html = str(data["text/html"])
            _options = mp_set_options._current.get()
            return (
                f"""<details {"open" if _options.get("display_details", False) else ""}>"""
                f"""<summary>{_summary_html}</summary>"""
                f"""{_inner_html}"""
                f"""</details>"""
            )
        
        return _summary_html
