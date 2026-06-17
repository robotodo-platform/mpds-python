4. Feature Model
================

4.1. Overview
-------------

A feature is the basic data-bearing element of an MPDS dataset.

Each feature combines:

* a feature identity;
* a feature declaration;
* zero or more feature metadata fields;
* exactly one feature data model; and
* exactly one feature type.

The feature data model defines the abstract decoded form of the feature data.
The feature type defines the serialization format used to encode that data.

4.2. Feature Identity
---------------------

Each feature MUST have exactly one identity within a dataset.

A feature identity:

* MUST be unique within the dataset;
* MUST remain stable for the lifetime of the dataset; and
* MUST NOT be reused for a different feature in the same dataset.

This specification does not require a particular identifier syntax unless
otherwise stated by another section or extension.

4.3. Feature Declaration
------------------------

Each feature MUST have a declaration.

A feature declaration binds a feature identity to the information required to
interpret the feature as an MPDS feature.

At minimum, a feature declaration MUST identify:

* the feature identity;
* the feature data model; and
* the feature type.

A feature declaration MAY also associate metadata with the feature.

A conforming reader MUST NOT interpret feature data without a corresponding
feature declaration, except where another section of this specification
explicitly defines a recovery rule.

4.4. Feature Metadata
---------------------

Feature metadata is metadata associated with a feature as a dataset element.

Feature metadata is distinct from:

* dataset-level metadata;
* container-level metadata; and
* metadata embedded within the serialized feature representation itself.

Feature metadata MAY describe properties of the feature, but it MUST NOT
redefine the meaning of the declared feature data model or feature type.

Unless otherwise specified, unknown feature metadata MAY be ignored by a
conforming reader.

The following feature metadata fields are defined by this specification:

``type``
  Required.

  ``type`` identifies the feature type string of the feature.

  The value of ``type`` SHALL be a string.

  The value SHALL be a feature type string as defined by Section 4.6.

``time_base``
  Optional.

  ``time_base`` specifies the time base of the feature in seconds.

  The time base is the smallest representable timestamp step for the feature.

  The value of ``time_base`` SHALL be one of:

  * an integer;
  * a floating-point number; or
  * a string.

  An integer or floating-point value SHALL be interpreted directly as a number
  of seconds.

  A string value SHALL be interpreted as the string representation of one of:

  * an integer;
  * a floating-point number; or
  * a fraction.

  A fraction string SHALL have the form::

      <numerator> "/" <denominator>

  where ``numerator`` and ``denominator`` are positive base-10 integers.

  The parsed time base value SHALL be positive.

  If ``time_base`` is omitted, the default time base is one microsecond,
  equivalent to ``"1/1000000"``.

``index``
  Optional.

  ``index`` specifies the index of the feature.

  The value of ``index`` SHALL be an integer.

  The index MAY correspond to the stream or track index in the underlying
  container.

``lossless``
  Optional.

  ``lossless`` specifies whether the feature is encoded without loss of
  information.

  The value of ``lossless`` SHALL be a boolean.

  The value has the following meaning:

  * When ``lossless`` is ``true``, the writer MUST ensure that decoding the
    serialized representation reproduces the feature data exactly according to
    the declared feature data model.
  * When ``lossless`` is ``false``, the serialized representation MAY be lossy.
  * If ``lossless`` is omitted, the serialized representation MAY be lossy or
    lossless as deemed appropriate by the implementation.

4.5. Feature Data Models
------------------------

Each feature MUST declare exactly one feature data model.

A feature data model defines the abstract decoded form of the feature data,
independently of serialization.

A conforming implementation MAY expose a feature using an implementation-defined
in-memory representation, provided that representation is losslessly
convertible to the canonical form defined for the declared data model.

The following feature data models are defined by this specification:

* Image
* Tensor
* Object

4.5.1. Image
~~~~~~~~~~~~

The Image data model represents raster image data.

Each decoded image sample SHALL have canonical array shape::

    (height, width, channel)

where ``height`` and ``width`` are positive integers and ``channel`` is the
channel dimension.

The canonical axis order is top-to-bottom, left-to-right, then channel.

The following channel counts are standard:

* ``1``: grayscale
* ``2``: grayscale with alpha
* ``3``: RGB
* ``4``: RGBA

Other channel counts are non-standard unless defined by another MPDS extension.

The following dtypes are standard:

* ``uint8``
* ``uint16``
* ``float16``
* ``float32``
* ``float64``

For integer dtypes, channel values represent unsigned samples in the range
supported by the dtype.

For floating-point dtypes, channel values represent normalized samples, where
``0.0`` denotes minimum intensity and ``1.0`` denotes maximum intensity.

If an alpha channel is present, it SHALL use straight alpha.

The Image data model defines decoded raster data only. It does not by itself
define a codec, color space, transfer function, or storage representation.

4.5.2. Tensor
~~~~~~~~~~~~~

The Tensor data model represents dense multidimensional array data.

Each decoded tensor sample SHALL have canonical array shape::

    (dimension_0, dimension_1, ..., dimension_n)

where ``n >= 0`` and each dimension is a non-negative integer.

The following dtypes are standard:

* ``bool``
* ``int8``
* ``int16``
* ``int32``
* ``int64``
* ``uint8``
* ``uint16``
* ``uint32``
* ``uint64``
* ``float16``
* ``float32``
* ``float64``

The Tensor data model defines array structure and element dtype only. It does
not by itself define axis semantics, units, or storage representation.

4.5.3. Object
~~~~~~~~~~~~~

The Object data model represents structured object data.

Each decoded object sample SHALL be composed only of:

* object
* array
* string
* number
* boolean
* null

An object is a mapping from string keys to values.
An array is an ordered sequence of values.

The Object data model defines structured value composition only. It does not by
itself define a schema or storage representation.

4.6. Feature Types
------------------

Each MPDS feature MUST have exactly one feature type string.

A feature type string identifies the serialization format of the feature data.
It does not by itself define the abstract data model, schema, shape, or
application-level semantics of the feature.

MPDS feature type strings use a notation modeled after IETF media types.
Unless explicitly stated otherwise, MPDS feature types are defined by this
specification and the MPDS feature type registry.

The general syntax of a feature type string is::

    <type> "/" <subtype> *( ";" <parameter> )

where each parameter is of the form ``key=value``.

A conforming reader MUST interpret standard feature type strings according to
the Feature Type Registry.

A feature type string not defined by that registry SHALL be regarded as
non-standard unless it is explicitly defined by another MPDS extension.

4.7. Feature Type Registry
--------------------------

This registry is the authoritative source for standard feature types and
format-specific options.

A feature type not defined by this registry SHALL be regarded as non-standard
unless it is explicitly defined by another MPDS extension.

A conforming implementation:

* MUST interpret registry-defined feature types according to this registry;
* MUST NOT assign different semantics to a registry-defined feature type or
  option;
* MAY support non-standard feature types as extensions; and
* MUST treat unsupported non-standard feature types as unsupported.

4.7.1. Image
~~~~~~~~~~~~

``video/av1``
  AV1 video format.

``video/ffv1``
  FFV1 video format.

``video/h264``
  H.264 / AVC video format.

``video/h265``
  H.265 / HEVC video format.

4.7.2. Tensor
~~~~~~~~~~~~~

``application/x-npy``
  NumPy binary serialization format.

4.7.3. Object
~~~~~~~~~~~~~

``application/json``
  JSON serialization format.