# SPDX-License-Identifier: Apache-2.0

import io

import pytest

from mpds_generic._tests.test_dataset.test_base import BaseTestMPDataset
# TODO rm
# from mpds_generic._tests.test_dataset.test_proto import BaseTestProtoMPDataset
# from mpds_generic.dataset.proto import MPDatum, MPMetadata, ProtoMPDataset
from mpds_next.dataset import MPDataset


class TestMPDataset(BaseTestMPDataset):
    @pytest.fixture
    def MPDatasetImpl(self):
        return MPDataset


# TODO rm
# class TestProtoMPDataset(BaseTestProtoMPDataset):
#     @pytest.fixture
#     def proto_dataset(
#         self,
#         metadata: MPMetadata[str],
#         datums: list[MPDatum[int, str, int]],
#     ):
#         resource = io.BytesIO()
#         with MPDataset.create(resource, metadata=metadata) as dataset:
#             dataset.__mpdataset_write__(datums)
#         with MPDataset.open(resource) as dataset:
#             yield dataset
