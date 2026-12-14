# SPDX-License-Identifier: Apache-2.0

from typing_extensions import TypedDict, Unpack

from mpds.dataset.base import MPTimeLike, ProtoMPDataset


class MPDatasetResampler:
    class Options(TypedDict, total=False):
        time_base: MPTimeLike | None    

    def __init__(
        self, 
        dataset: ProtoMPDataset,
        options: Options | None = None,
        **options_kwds: Unpack[Options],
    ):
        self._dataset = dataset
        self._options = self.Options({
            **(options or {}),
            **options_kwds,
        })

    # def count(self):
    #     # TODO impl
    #     raise NotImplementedError()

    # # TODO does it make sense to use int index instead of timestamp?
    # def __getitem__(self, subscript: int | slice[int | None]):
    #     # TODO impl
    #     raise NotImplementedError()
    
    # # TODO does it make sense to use linear?
    # def interpolate(self, method="linear"):
    #     # TODO impl
    #     raise NotImplementedError()