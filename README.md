# mpds-python
Motion-Picture DataSet

## Usage
Audience: general public.

Refer to the documentation published 
[here](https://mpds-python.readthedocs.io)
or the `docs` directory.

## Development
Audience: package developers/contributors.

Directory structure:
- `packages`: Package source code.
- `docs`: Package documentation.

Setup:
- Clone this repository and `cd` into it.
- Run `python3 -m pip install --editable .`.
- (Optional) Test: 
    - Run `python3 -m pip install --editable .[test] pytest`.
    - Run `python3 -m pytest packages/`.
    - For test coverage:
        - Run `python3 -m pip install pytest-cov`.
        - Run `python3 -m pytest packages/ --cov`.
    - For memory profiling:
        - Run `python3 -m pip install pytest-memray`.
        - Run `python3 -m pytest packages/ --memray`.
- (Optional) Build the documentation:
    - Run `python3 -m pip install --editable .[doc] jupyter-book`.
    - Run `jupyter-book build docs/`.
- (Optional) Check/format code:
    - Run `python3 -m pip install --editable .[lint] ruff`
    - Run `python3 -m ruff check packages/`
    - Run `python3 -m ruff format packages/`