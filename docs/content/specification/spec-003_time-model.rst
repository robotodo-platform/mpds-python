3. Time Model
=============

3.1 Timeline
------------

(1) MPDS samples MUST be represented on a continuous, finite timeline.

(2) MPDS MUST NOT declare an explicit timeline duration.

(3) Timeline bounds MUST be derived from resolved sample intervals, meaning:

    * The timeline begins at the earliest sample timestamp.
    * The timeline ends at the latest sample end time.

3.2 Sample Timing
-----------------

(1) A sample timestamp denotes the start of the sample and MUST be finite.

(2) A sample duration denotes the amount of timeline occupied by the sample and MUST be positive and finite.

(3) A sample interval is the half-open interval ``[timestamp, timestamp + duration)``.

(4) A sample MAY omit its duration, in which case it MUST be finalized by the following rules:

    * For a non-final sample in a feature stream, an omitted duration MUST default to the difference between its timestamp and the timestamp of the next sample in that feature stream.
    * For the final sample in a feature stream, an omitted duration MUST default to the feature time base.

(5) Adjacent samples MAY share a boundary.

(6) Sample intervals within the same feature stream MUST NOT overlap.

(7) A feature stream MAY contain gaps unless continuous coverage is required by the feature type.

3.3 Timestamp Order
-------------------

(1) Samples within a feature stream MUST be logically ordered by ascending timestamp.

(2) Out-of-order timestamps MAY be rejected when writing samples to a feature stream.

(3) Different feature streams MAY have different start times, end times, and sampling patterns.

(4) No global ordering is required between different feature streams.