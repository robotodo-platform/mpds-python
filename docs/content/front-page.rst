Introduction
============

Overview
--------

MPDS - **M**\ otion-\ **P**\ icture **D**\ ata\ **S**\ et

MPDS is an API and storage standard for multi-modal tabular data structures.
The design is much similar to dataframes, with a focus on time-series data processing 
and archival efficiency.

Known Issues
------------

* For datasets with a non-uniform timeline (aka. variable frame rate), 
  ``MPDataset.timeline.range.end`` may report less than the actual end of the timeline as written,
  due to https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/23670.
  The issue will be resolved once the upstream ffmpeg makes it into a release, 
  and the MPDS library is updated to use that release.
  