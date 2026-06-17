1. Introduction
===============

1.1. Purpose
------------

This document defines Version 1, Revision 1 of the MPDS format.

MPDS is a dataset format for storing one or more time-associated features in a
single dataset while preserving feature identity, feature typing, timestamp
semantics, and metadata required for interoperable reading and writing.

This specification defines:

* the MPDS feature type system;
* the rules by which feature types are represented and interpreted; and
* the minimum requirements for interoperable implementations.

1.2. Scope
----------

This specification defines the logical representation of MPDS datasets and the
normative syntax and semantics of MPDS feature types.

This specification does not require a particular implementation language,
library API, or encoder backend, except where necessary to define observable
interoperability behavior.

1.3. Design Goals
-----------------

The design goals of MPDS Version 1 are:

* to provide a stable and explicit type system for dataset features;
* to permit heterogeneous features within a single dataset;
* to preserve sufficient metadata for interoperable decoding and processing;
* to distinguish canonical feature identity from advisory production metadata;
* to support forward-compatible extension of feature types and parameters; and
* to remain sufficiently simple for practical implementation.

1.4. Non-Goals
--------------

The following are outside the scope of Version 1:

* standardization of every possible codec- or encoder-specific option;
* definition of application-layer processing semantics for feature content;
* mandatory support for all possible media or tensor formats; and
* exact reproduction of implementation-specific encoding pipelines.

1.5. Versioning Model
---------------------

This document defines MPDS Specification Version 1.

A conforming implementation:

* MUST interpret the rules in this document according to the version indicated
  by the dataset or implementation context;
* MUST ignore unknown optional feature type parameters unless otherwise stated;
  and
* MUST NOT reinterpret a defined feature type string with semantics that
  contradict this specification.

Future versions of MPDS MAY add new feature types, parameters, and metadata
keys. Unless otherwise stated, such additions SHALL be interpreted in a
forward-compatible manner.

1.6. Normative Character
------------------------

The key words ``MUST``, ``MUST NOT``, ``REQUIRED``, ``SHALL``, ``SHALL NOT``,
``SHOULD``, ``SHOULD NOT``, ``RECOMMENDED``, ``NOT RECOMMENDED``, ``MAY``, and
``OPTIONAL`` in this document are to be interpreted as described in BCP 14 when
they appear in all capitals.
