# SPDX-License-Identifier: Apache-2.0

import pytest

from mpds_generic._tests.test_dataset.test_proto import TestProtoMPDataset
from mpds_next.dataset import MPDataset


class TestMPDataset(TestProtoMPDataset):
    @pytest.fixture
    def MPDatasetImpl(self):
        return MPDataset
