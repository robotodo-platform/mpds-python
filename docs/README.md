# Building the documentation

After the standard development setup, run from the repository root in the
activated Pixi environment:

```sh
pip install ".[docs]"
jupyter-book build docs
```

Open `docs/_build/html/index.html` to preview the site.

Jupyter Book 1 renders the notebooks without executing them. Sphinx autodoc
and autosummary use the installed MPDS package. Inline browser execution is
reserved for future MPDS WebAssembly support.
