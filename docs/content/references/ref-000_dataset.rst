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


Attributes/Analytics
~~~~~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: _autosummary

    mpds.Dataset.name
    mpds.Dataset.spec
    mpds.Dataset.userdata
    mpds.Dataset.raw_fields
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
    mpds.Dataset.interpolate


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
