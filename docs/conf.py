# SPDX-License-Identifier: Apache-2.0
"""Sphinx configuration for MPDS Python."""

from pathlib import Path

DOCS = Path(__file__).resolve().parent

project = "MPDS Python"
copyright = "MPDS Contributors"
root_doc = "content/front-page"
extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "jupyterlite_sphinx",
]
html_theme = "sphinx_book_theme"
html_title = "MPDS Python"
exclude_patterns = ["_build", "_jupyterlite", "README.md", ".ipynb_checkpoints"]
add_module_names = False
autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True}

# Render notebooks with previously saved outputs, without executing them.
# Native MPDS examples are verified separately when a native environment exists.
nb_execution_mode = "off"

# MyST-NB renders notebooks; JupyterLite supplies the browser runtime.
jupyterlite_bind_ipynb_suffix = False
jupyterlite_dir = str(DOCS / "_jupyterlite")
jupyterlite_config = str(DOCS / "_jupyterlite" / "jupyter_lite_config.json")
jupyterlite_contents = ["content/tutorials/*.ipynb"]
