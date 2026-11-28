# Building the documentation

The Sphinx site uses the original documentation sources migrated from
`todos/docs/content/`, rendered with MyST-NB. JupyterLite is packaged with
the site for future in-browser MPDS Python execution.

Build with the native Pixi environment, which also provides the documentation tools:

```sh
pixi run -e native docs
pixi run -e native docs-serve
```

Alternatively, install the `docs` dependency group from `pyproject.toml`
into a dedicated Python environment and run:

```sh
python -m pip install --group docs
python -m sphinx -b html -n -W --keep-going docs docs/_build/html
python -m http.server --directory docs/_build/html 8000
```

The same source tree and dependency group are used by Read the Docs and
documentation CI. The original Sphinx autosummary API reference imports
the installed `mpds` package to generate method documentation. A complete
API reference therefore requires a compatible native MPDS installation in
the documentation build environment.

MyST-NB renders existing notebook source and saved outputs without executing
them (`nb_execution_mode = "off"`). Some archived tutorials still reference
the earlier `MPDataset` API; migrating their examples to the current public
API is a separate documentation-content task.

JupyterLite is built from the migrated notebooks and provides browser-local
Python, but `mpds` is not yet available in that kernel. Future integration
of an MPDS-compatible Python WebAssembly distribution belongs in the
JupyterLite configuration, without a second dataset implementation.

The build is validated with Sphinx warnings treated as errors. No browser
execution proof-of-concept or browser smoke-test script is part of the
documentation workflow.
