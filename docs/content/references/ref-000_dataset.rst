=======
Dataset
=======


Lifecycle
~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.Dataset.create
    mpds.Dataset.open
    mpds.Dataset.close
    mpds.Dataset.__enter__
    mpds.Dataset.__exit__


Binary streams
~~~~~~~~~~~~~~

Pass an ``io.BytesIO`` buffer, an open binary file, or another blocking,
seekable binary stream to ``Dataset.create()`` or ``Dataset.open()``.
Both methods use byte zero as the start of the dataset and can move the
stream cursor. For writing, the stream must also support reads, writes
at arbitrary offsets, truncation, and flushing. Open disk files in
``w+b`` mode for writing or ``rb`` mode for reading.

The caller owns the stream. Keep it open and let the dataset use it
exclusively until the dataset is closed. Closing the dataset finalizes
writes and leaves the stream open for reuse.

.. code-block:: python

    from io import BytesIO

    from mpds import Dataset

    buffer = BytesIO()
    spec = {"coords": {"type": "fraction"}, "columns": {"value": {"type": "object"}}}
    with Dataset.create(buffer, spec=spec) as writer:
        writer.append({"value": {"label": "saved"}}, coord=0)

    with Dataset.open(buffer) as reader:
        assert reader[0, "value"] == {"label": "saved"}


Attributes/Analytics
~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.Dataset.name
    mpds.Dataset.spec
    mpds.Dataset.coords
    mpds.Dataset.shape
    
    mpds.Dataset.count


Manipulation/Selection/Retrieval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.Dataset.append

    mpds.Dataset.__getitem__
    mpds.Dataset.__iter__
    mpds.Dataset.enumerate


Conversion
~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.Dataset.to_dict
    mpds.Dataset.to_list
    mpds.Dataset.to_pandas


Visualization
~~~~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.Dataset.show
