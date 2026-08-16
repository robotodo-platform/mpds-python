=======
Dataset
=======


Lifecycle
~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.MPDataset.create
    mpds.MPDataset.open
    mpds.MPDataset.close
    mpds.MPDataset.__enter__
    mpds.MPDataset.__exit__


Attributes
~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.MPDataset.name
    mpds.MPDataset.metadata


Analyses
~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.MPDataset.count


Manipulation/Selection/Retrieval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.MPDataset.append

    mpds.MPDataset.__getitem__
    mpds.MPDataset.__iter__
    mpds.MPDataset.enumerate


Conversion
~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.MPDataset.to_dict
    mpds.MPDataset.to_list
    mpds.MPDataset.to_dataframe


Visualization
~~~~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.MPDataset.show
