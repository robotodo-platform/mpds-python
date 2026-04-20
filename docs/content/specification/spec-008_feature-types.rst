8. Feature Types
================

8.1. Overview
-------------

Each MPDS feature MUST have exactly one feature type string.

MPDS feature type strings use a notation modeled after IETF media types.
Unless explicitly stated otherwise, MPDS feature types are defined by this
specification and the MPDS feature type registry.

8.2. General Syntax
-------------------

The general syntax of a feature type string is::

    <type> "/" <subtype> *( ";" <parameter> )

where each parameter is of the form ``key=value``.

8.3. Registry
-------------

This registry is the authoritative source for standard
feature categories, output formats, and format-specific options.

A feature type not defined by this registry SHALL be regarded as non-standard
unless it is explicitly defined by another MPDS extension.

A conforming implementation:

* MUST interpret registry-defined feature types according to this registry;
* MUST NOT assign different semantics to a registry-defined feature type or
  option;
* MAY support non-standard feature types as extensions; and
* MUST treat unsupported non-standard feature types as unsupported.

8.3.1. Image
~~~~~~~~~~~~

``video/h264``
   ``video/h264`` identifies image data encoded using the H.264 / AVC video
   codec.

   Parameters:

   ``crf=<value:int>`` (Optional)
      ``crf`` specifies an integer CRF (constant-rate-factor) setting used by the
      encoder.

``video/h265``
   ``video/h265`` identifies image data encoded using the H.265 / HEVC video
   codec.

   Parameters:

   ``crf=<value:int>`` (Optional)
      ``crf`` specifies an integer CRF (constant-rate-factor) setting used by the
      encoder.

   ``lossless=<value:bool>`` (Optional)
      ``lossless`` specifies whether the writer ensures that the encoded
      representation is lossless.

      The allowed values are ``true`` and ``false``.

      * When ``lossless=true``, the encoded representation MUST NOT be lossy. 
      * When ``lossless=false``, the encoded representation MAY be lossy.
      * If ``lossless`` is omitted, the encoded representation MAY be lossy 
        or lossless as deemed appropriate by the implementation.

``video/ffv1``
   ``video/ffv1`` identifies image data encoded using the FFV1 codec.

``video/av1``
   ``video/av1`` identifies image data encoded using the AV1 video codec.

   Parameters:

   ``crf=<value:int>`` (Optional)
      ``crf`` specifies an integer CRF (constant-rate-factor) setting used by the
      encoder.

8.3.2. Array
~~~~~~~~~~~~

``application/x-npy``
   ``application/x-npy`` identifies array data serialized in NumPy ``.npy``
   format.

8.3.3. Structured
~~~~~~~~~~~~~~~~~

``application/json``
   ``application/json`` identifies structured data serialized in JSON format.
