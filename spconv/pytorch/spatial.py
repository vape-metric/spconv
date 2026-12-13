# Copyright 2021 Yan Yan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter

from spconv import pytorch as spconv
from spconv.pytorch import ops
from spconv.pytorch.modules import SparseModule


class RemoveDuplicate(SparseModule):
    """Keeps one row per voxel, its representative (the smallest row, the one the convolutions
    read), in the input's row order."""
    def forward(self, x: spconv.SparseConvTensor):
        rows, offsets = ops.repeated_row_segments(x.indices, x.batch_size, list(x.spatial_shape))
        repeats, _ = ops.repeated_row_pairs(rows, offsets)
        keep = torch.ones(x.indices.shape[0], dtype=torch.bool, device=x.indices.device)
        keep[repeats] = False
        res = spconv.SparseConvTensor(x.features[keep.to(x.features.device)], x.indices[keep],
                                      x.spatial_shape, x.batch_size, x.grid)
        return res
