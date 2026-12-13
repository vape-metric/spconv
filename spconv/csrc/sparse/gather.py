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

import pccm
from cumm.common import TensorView, GemmDTypes, TensorViewKernel, GemmBasic
from cumm.constants import CUMM_CPU_ONLY_BUILD
from spconv.csrc.sparse.cpu_core import OMPLib
from typing import List


class GatherCPU(pccm.Class):
    def __init__(self):
        super().__init__()
        if CUMM_CPU_ONLY_BUILD:
            self.add_dependency(OMPLib)
        self.add_dependency(TensorView, GemmDTypes)
        self.add_include("tensorview/parallel/all.h")

    @pccm.static_function
    def gather(self):
        code = pccm.FunctionCode()
        code.arg("out", "tv::Tensor")
        code.arg("in", "tv::Tensor")
        code.arg("inds", "tv::Tensor")

        code.raw(f"""
        // tv::check_shape(inds, {{out.dim(0)}});

        auto nhot = inds.dim(0);
        int channel = in.dim(1);
        tv::dispatch<float, double, tv::bfloat16_t, tv::half_t>(out.dtype(), [&](auto I){{
            auto indices_data = inds.data_ptr<const int>();
            using T = TV_DECLTYPE(I);
            T *buffer_data = out.data_ptr<T>();
            const T *features_data = in.data_ptr<const T>();
            tv::kernel_1d(out.device(), nhot, [&](int begin, int end, int step){{
                for (int i = begin; i < end; i += step) {{
                    std::memcpy(buffer_data + i * channel,
                                features_data + indices_data[i] * channel,
                                sizeof(T) * channel);
                }}
            }});
        }});
        """)
        return code

    @pccm.static_function
    def scatter_add(self):
        code = pccm.FunctionCode()
        code.arg("out", "tv::Tensor")
        code.arg("in", "tv::Tensor")
        code.arg("inds", "tv::Tensor")
        code.raw(f"""
        // tv::check_shape(inds, {{in.dim(0)}});
        auto nhot = inds.dim(0);
        int channel = in.dim(1);
        tv::dispatch<float, double, tv::bfloat16_t, tv::half_t>(out.dtype(), [&](auto I){{
            using T = TV_DECLTYPE(I);
            auto indices_data = inds.data_ptr<const int>();
            const T *buffer_data = in.data_ptr<const T>();
            T *features_data = out.data_ptr<T>();
            const T *buf = in.data_ptr<const T>();
            T *out_ptr = out.data_ptr<T>();
            tv::kernel_1d(out.device(), nhot, [&](int begin, int end, int step){{
                for (int i = begin; i < end; i += step) {{
                    buf = buffer_data + i * channel;
                    out_ptr = features_data + indices_data[i] * channel;
                    for (int j = 0; j < channel; ++j) {{
                        out_ptr[j] = out_ptr[j] + buf[j];
                    }}
                }}
            }});
        }});
        """)
        return code


class RepeatedRowSum(pccm.Class):
    """Per voxel that several rows share: the sum of the values of its rows other than the
    representative, written at the representative row. The voxels come in CSR form with the
    rows of a voxel ascending, so the first row of every segment is its representative (the
    smallest row index, the one the pair tables name). Every sum runs in a fixed order."""
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorViewKernel, TensorView, GemmBasic)

    @pccm.cuda.cuda_global_function
    def rest_sum_kernel(self):
        code = pccm.FunctionCode()
        code.targ("T")
        code.targ("TAcc")
        code.arg("out", "T*")
        code.arg("values", "const T*")
        code.arg("rows", "const int*")
        code.arg("offsets", "const int*")
        code.arg("num_segments", "int")
        code.arg("num_features", "int")
        code.raw(f"""
        for (int i : tv::KernelLoopX<int>(num_segments * num_features)) {{
            int segment = i / num_features;
            int feature = i % num_features;
            int begin = offsets[segment];
            int end = offsets[segment + 1];
            TAcc acc = TAcc(0);
            for (int j = begin + 1; j < end; ++j) {{
                acc += TAcc(values[rows[j] * num_features + feature]);
            }}
            out[rows[begin] * num_features + feature] = T(acc);
        }}
        """)
        return code

    @pccm.cuda.static_function
    def rest_sum(self):
        code = pccm.FunctionCode()
        code.arg("out", "tv::Tensor")
        code.arg("values", "tv::Tensor")
        code.arg("rows", "tv::Tensor")
        code.arg("offsets", "tv::Tensor")
        code.arg("stream", "std::uintptr_t", "0")
        code.raw(f"""
        TV_ASSERT_RT_ERR(out.ndim() == 2 && values.ndim() == 2, "out and values must be [rows, features]");
        TV_ASSERT_RT_ERR(out.dim(0) == values.dim(0) && out.dim(1) == values.dim(1), "out and values must have the same shape");
        TV_ASSERT_RT_ERR(out.dtype() == values.dtype(), "out and values must have the same dtype");
        TV_ASSERT_RT_ERR(rows.dtype() == tv::int32 && offsets.dtype() == tv::int32, "rows and offsets must be int32");
        TV_ASSERT_RT_ERR(rows.ndim() == 1 && offsets.ndim() == 1 && offsets.dim(0) >= 1, "offsets must be [segments + 1]");
        int num_segments = offsets.dim(0) - 1;
        int num_features = values.dim(1);
        if (num_segments == 0 || num_features == 0){{
            return;
        }}
        auto custream = reinterpret_cast<cudaStream_t>(stream);
        tv::cuda::Launch launcher(int64_t(num_segments) * num_features, custream);
        tv::dispatch<float, double, tv::half_t, tv::bfloat16_t>(values.dtype(), [&](auto I){{
            using T = TV_DECLTYPE(I);
            using TAcc = std::conditional_t<std::is_same<T, double>::value, double, float>;
            launcher(rest_sum_kernel<T, TAcc>, out.data_ptr<T>(), values.data_ptr<const T>(),
                rows.data_ptr<const int>(), offsets.data_ptr<const int>(), num_segments, num_features);
        }});
        TV_CHECK_CUDA_ERR_V2("repeated row sum failed");
        """)
        return code
