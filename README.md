<!--
 Copyright 2021 Yan Yan
 
 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at
 
     http://www.apache.org/licenses/LICENSE-2.0
 
 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
-->
[pypi-ver-cpu]: https://img.shields.io/pypi/v/spconv
[pypi-ver-114]: https://img.shields.io/pypi/v/spconv-cu114
[pypi-ver-111]: https://img.shields.io/pypi/v/spconv-cu111
[pypi-ver-117]: https://img.shields.io/pypi/v/spconv-cu117
[pypi-ver-116]: https://img.shields.io/pypi/v/spconv-cu116
[pypi-ver-118]: https://img.shields.io/pypi/v/spconv-cu118

[pypi-ver-113]: https://img.shields.io/pypi/v/spconv-cu113
[pypi-ver-120]: https://img.shields.io/pypi/v/spconv-cu120
[pypi-ver-102]: https://img.shields.io/pypi/v/spconv-cu102

[pypi-url-102]: https://pypi.org/project/spconv-cu102/
[pypi-download-102]: https://img.shields.io/pypi/dm/spconv-cu102
[pypi-url-111]: https://pypi.org/project/spconv-cu111/
[pypi-download-111]: https://img.shields.io/pypi/dm/spconv-cu111
[pypi-url-113]: https://pypi.org/project/spconv-cu113/
[pypi-download-113]: https://img.shields.io/pypi/dm/spconv-cu113
[pypi-url-114]: https://pypi.org/project/spconv-cu114/
[pypi-download-114]: https://img.shields.io/pypi/dm/spconv-cu114
[pypi-url-117]: https://pypi.org/project/spconv-cu117/
[pypi-download-117]: https://img.shields.io/pypi/dm/spconv-cu117
[pypi-url-120]: https://pypi.org/project/spconv-cu120/
[pypi-download-120]: https://img.shields.io/pypi/dm/spconv-cu120
[pypi-url-cpu]: https://pypi.org/project/spconv/
[pypi-download-cpu]: https://img.shields.io/pypi/dm/spconv
[pypi-url-118]: https://pypi.org/project/spconv-cu118/
[pypi-download-118]: https://img.shields.io/pypi/dm/spconv-cu118

[pypi-url-116]: https://pypi.org/project/spconv-cu116/
[pypi-download-116]: https://img.shields.io/pypi/dm/spconv-cu116

# SpConv: Spatially Sparse Convolution Library
[![Build Status](https://github.com/traveller59/spconv/workflows/build/badge.svg)](https://github.com/traveller59/spconv/actions?query=workflow%3Abuild) 
![pypi versions](https://img.shields.io/pypi/pyversions/spconv-cu117)


|                | PyPI   | Install  |Downloads  |
| -------------- |:---------------------:| ---------------------:| ---------------------:| 
| CPU (Linux Only) | [![PyPI Version][pypi-ver-cpu]][pypi-url-cpu] | ```pip install spconv``` | [![pypi monthly download][pypi-download-cpu]][pypi-url-cpu] | 
| CUDA 10.2 | [![PyPI Version][pypi-ver-102]][pypi-url-102] | ```pip install spconv-cu102```| [![pypi monthly download][pypi-download-102]][pypi-url-102]| 
| CUDA 11.3 | [![PyPI Version][pypi-ver-113]][pypi-url-113] | ```pip install spconv-cu113```| [![pypi monthly download][pypi-download-113]][pypi-url-113]| 
| CUDA 11.4 | [![PyPI Version][pypi-ver-114]][pypi-url-114] | ```pip install spconv-cu114```| [![pypi monthly download][pypi-download-114]][pypi-url-114]|
| CUDA 11.6 | [![PyPI Version][pypi-ver-116]][pypi-url-116] | ```pip install spconv-cu116```| [![pypi monthly download][pypi-download-116]][pypi-url-116]|
| CUDA 11.7 | [![PyPI Version][pypi-ver-117]][pypi-url-117] | ```pip install spconv-cu117```| [![pypi monthly download][pypi-download-117]][pypi-url-117]| 
| CUDA 11.8 | [![PyPI Version][pypi-ver-118]][pypi-url-118] | ```pip install spconv-cu118```| [![pypi monthly download][pypi-download-118]][pypi-url-118]| 
| CUDA 12.0 | [![PyPI Version][pypi-ver-120]][pypi-url-120] | ```pip install spconv-cu120```| [![pypi monthly download][pypi-download-120]][pypi-url-120]| 


```spconv``` is a project that provide heavily-optimized sparse convolution implementation with tensor core support. check [benchmark](docs/BENCHMARK.md) to see how fast spconv 2.x runs.

[Spconv 1.x code](https://github.com/traveller59/spconv/tree/v1.2.1). We won't provide any support for spconv 1.x since it's deprecated. use spconv 2.x if possible. <!--remove this message in spconv 2.2-->

Check [spconv 2.x algorithm introduction](docs/spconv2_algo.pdf) to understand sparse convolution algorithm in spconv 2.x!

## Changes in this fork

This fork ([vape-metric/spconv](https://github.com/vape-metric/spconv)) is upstream 2.3.8 plus the
changes below, built from source against [rathaROG's](https://github.com/rathaROG/cumm-gpu)
`cumm-cu130` 0.9.1 for CUDA 13.0 (see the build notes at the end of this section).

### Rows that repeat a voxel

spconv assumes one row per voxel. When several rows of a `SparseConvTensor` share a voxel,
the voxel hash table and the pair tables were filled by races, so the same input gave a
different output and gradient on every call. In the fork every result is a function of the
input. A voxel's representative is its smallest row: the hash table and every pair slot
that several rows reach keep the smallest row (atomic minimum).

- Submanifold convolution: the representative gets the full kernel; a repeated row gets its
  own centre tap plus one half of the offsets, read from the neighbours' representatives:

      Native, CPU:      out[r] = b + W[c] x_r + sum_{f > c} W[f] x[rep(c_r + rel_f)]
      implicit GEMM:    out[r] = b + W[c] x_r + sum_{f < c} W[f] x[rep(c_r + rel_f)]

  with `c` the centre offset and `rel_f` the offset of tap `f`. Each path keeps the half
  its original kernel gave a repeated row. For implicit GEMM that is one of the outcomes of
  the old race; on the Native path the race usually summed the contributions of a voxel's
  rows to its neighbours, while the fork keeps the representative's alone. The Native lists
  keep one count each (the mirrored half used to copy the first half's counts) and the
  centre list records its count.
- Strided, transposed and inverse convolutions and pools read a voxel through its
  representative only, and an inverse convolution gives every row of a voxel the voxel's
  value. A submanifold max pool follows the submanifold rule.
- The backward is the exact gradient of these rules; the old backward kernels lost or
  dropped the terms of repeated rows. The rows of every shared voxel are grouped
  (`ops.repeated_row_segments`) and their output gradients summed in a fixed order
  (`SpconvOps.repeated_rows_rest_sum`): the Native backward routes the sum through the lists
  below the centre (`dout_agg`), the implicit GEMM backward runs a second input-gradient pass
  with it (`dout_rest`). The pure-Python backward (`SPCONV_CPP_GEMM = False`) raises on
  repeated rows.

With unique rows every path computes the ordinary operation, as 2.4.1 does: results agree to
rounding (bitwise where both builds run the same kernels; weight gradients now sum in a fixed
order, and strided implicit GEMM outputs come in key order). A submanifold layer that computes
an input gradient on CUDA, and an inverse convolution, check for repeated rows with one hash
pass; an implicit GEMM strided convolution or pool notes while it builds its pairs whether
two rows of a voxel met (`return_rows_repeat` of `ops.get_indice_pairs_implicit_gemm`), so
its inverse convolution skips the pass.

### Determinism

- The implicit GEMM pair generator of strided convolutions (direct table) numbered its
  outputs in the order in which threads claimed hash slots. The unique output keys are now
  sorted, so the outputs come in key order as on the sort path; a bounded output count keeps
  the smallest keys. The radix sort reads only the key bits the output grid needs; key order
  also keeps the gathers of the layers that read the output local (a submanifold k3 layer on
  the k3s2 output of an s3dis cloud at 2 cm ran 5-7% faster than on the old slot order).
- The Native pair lists are filled by atomic counters, so the order in which the weight
  gradient summed a list changed from call to call. Lists built with gradients enabled are
  ordered by output row (`ops.order_native_pairs`); the forward and the input gradient do not
  depend on the order, so inference skips it, and a layer that reuses lists built without
  gradients orders them first.
- `SparseGlobalAvgPool` and `SparseGlobalMaxPool` sort each batch's rows before reducing.
- `SparseConvTensor.dense()` wrote the rows of a voxel in an arbitrary order; a voxel now holds
  its representative's features, and only the representative gets the voxel's gradient.
- Every convolution and pool result is bitwise reproducible within a process.
- The C++ tuners pick each layer's kernel by timing it at first use, so two processes can
  run kernels that sum in a different order. With `SPCONV_DETERMINISTIC_TUNER=1` (or
  `set_deterministic(True)` on `spconv.algo.CONV_CPP` and `GEMM_CPP`) they time only the
  kernels that reduce like a canonical one (prebuilt, newest architecture, smallest tile,
  name): the same MMA instruction, accumulator and compute types, K iteration order, K split
  inside the CTA (and warp K when it splits; nothing splits when one warp K step covers the
  reduction) and split-K mode. The weight gradient's split-K count follows from the problem
  shape: the smallest power of two up to 32 that gives 4096 CTAs. On an RTX 3090 every kernel
  of such a class gave the same bits (implicit GEMM fp16 and fp32 forward, input and weight
  gradient; the Native GEMMs of a 6->72 stem), within the timing noise of the timed tuner.

### Fixes

- Implicit GEMM with a kernel volume above 32 (`large_kernel_fast_algo=True` or an explicit
  `ConvAlgo.MaskImplicitGemm`): the C++ ops looked the tuned kernel up without the
  dynamic-mask flag it is stored under, so after a small-kernel layer with the same channels
  a large-kernel layer ran the small-kernel GEMM and returned wrong features (once, on a 2 cm
  s3e cloud, it did not return). Without such a layer every call missed the cache and timed
  the kernels again: a k5 layer on that cloud took 0.008 s forward and 0.23 s backward per
  call instead of 0.001 s and 0.002 s, and its kernel, with it the result, changed between
  calls.
- The C++ implicit GEMM tuner (the default path) overrode the fp16 accumulator choice, so
  `fp32_accum=True` and the automatic fp32 accumulator for `C * kv > 3456` (CHANGELOG 2.1.21,
  still applied by the Python tuner) had no effect and fp16 layers ran whichever accumulator
  timed faster. On an RTX 3090 the fp32 accumulator cuts the error of a k3 layer against
  float64 from 4.9e-3 to 2.9e-4 at 144 channels and from 8.1e-3 to 2.7e-4 at 288, for 12-17%
  more forward and backward time of that layer. As upstream, the tuned kernel is cached per
  channel count, not per accumulator.
- Native strided and transposed convolutions cut the 64-bit output keys to 32 bits when they
  mapped the pairs to outputs, so on output grids of more than 2^32 cells (batch included)
  pairs were lost or sent to the wrong output: on a nuScenes cloud at 2 cm (9.2e9 output
  cells) 9,524 of 72,214 outputs stayed zero and the error was half the output scale.
- The CPU index generators (submanifold, strided, transposed, pools) kept voxel and output keys
  in 32-bit hash maps, and the size check before them multiplied the grid dimensions in 32
  bits, so it passed: on grids of more than 2^32 cells, keys that differ by a multiple of 2^32
  merged. CPU submanifold convolution on a nuScenes cloud voxelised from its minimum at 2 cm
  (7.4e10 cells) was off by 0.4 of the output scale, and two point clusters whose strided
  output keys differ by 2^32 got one set of outputs. The maps now keep 64-bit keys.
- The index generators read `indices` as rows of `ndim + 1` ints, so indices in another memory
  layout, such as the strides `(1, N)` that `torch.nonzero` returns, gave pairs of the wrong
  coordinates without an error: on 20,000 voxels a k3 submanifold convolution was off by 0.9 of
  the output scale and a k3 stride-2 convolution returned 666 outputs instead of 25,154. The CUDA
  `PointToVoxel` read points the same way (a column slice `points[:, :4]` of 50,000 points gave
  26,583 voxels instead of 47,014), and so did `HashTable` (half of 5,000 strided keys missed).
  Max pool backward allocated the input gradient with `zeros_like(features)`, which keeps the
  strides of features stored densely in another order (a transpose; a column slice gets a
  contiguous one), and wrote it as rows. These inputs are made contiguous first; contiguous ones
  take the same path.
- `SparseAvgPool`, `SparseMaxPool`: the kernel-volume check read the raw `kernel_size`, an
  int for a cubic kernel, so it checked `k` instead of `k^3`
  (upstream [#643](https://github.com/traveller59/spconv/pull/643)); the average pool limit
  is 128 like the convolution's.
- `SparseAvgPool` backward multiplied the output gradient by the number of averaged inputs
  instead of dividing by it.
- `SparseMaxPool(subm=True)` on the Native path built strided pairs and so pooled over a
  larger output grid.
- Native submanifold convolution at inference returned before its fused bias and activation
  when no point had a neighbour inside the kernel; with the centre list's count recorded it
  no longer takes that exit.
- `SparseGlobalAvgPool` returned the first channel of the mean instead of the mean
  (upstream [#709](https://github.com/traveller59/spconv/pull/709),
  [#714](https://github.com/traveller59/spconv/pull/714)).
- Fused activation of a regular convolution at inference received `act_type` where
  `act_alpha` belongs (upstream [#631](https://github.com/traveller59/spconv/pull/631)).
- Quantized `SparseConvReLU` passed the stream positionally to cumm's `measure_and_print`,
  which takes it by keyword since cumm 0.7
  (upstream [#742](https://github.com/traveller59/spconv/pull/742)).
- `spconv.pytorch.spatial.RemoveDuplicate` raised on every input, after adding into the
  input's indices in place; it now keeps every voxel's representative.

Not taken from the open upstream pull requests: #616 (macOS CPU builds), #634 (an example
script), #728 (superseded by upstream's own `torch.amp` change), #749 and #762 (version pins
and README).

### Build notes for CUDA 13.0

- `cumm-cu130` 0.9.1 bundles libcudacxx from CCCL 3.0.3. If the toolkit's thrust and cub
  are older (CUDA 13.0.1 ships 3.0.1) their version asserts fail; point
  `CUMM_THRUST_INCLUDE` at an include root with `thrust`, `cub`, `cuda` and `nv` from the
  CCCL `v3.0.3` tag.
- cumm adds triton's bundled CUDA 12 headers to the compiler flags when triton can be
  imported; build where it cannot (PyTorch not yet installed, or a stub `triton` package
  first on `PYTHONPATH`).
- `SPCONV_DISABLE_JIT=1 CUMM_CUDA_VERSION=130 CUMM_CUDA_ARCH_LIST="8.6;8.7" python setup.py bdist_wheel`

## WARNING

Use spconv >= cu114 if possible. cuda 11.4 can compile greatly faster kernel in some situation.

Update Spconv: you **MUST UNINSTALL** all spconv/cumm/spconv-cuxxx/cumm-cuxxx first, use ```pip list | grep spconv``` and ```pip list | grep cumm``` to check all installed package. then use pip to install new spconv.

## NEWS

* spconv 2.3: int8 quantization support. see docs and examples for more details.

* spconv 2.2: ampere feature support (by [EvernightAurora](https://github.com/EvernightAurora)), pure c++ code generation, nvrtc, drop python 3.6

## Spconv 2.2 vs Spconv 2.1

* faster fp16 conv kernels (~5-30%) in ampere GPUs (tested in RTX 3090)
* greatly faster int8 conv kernels (~1.2x-2.7x) in ampere GPUs (tested in RTX 3090)
* drop python 3.6 support
* nvrtc support: kernel in old GPUs will be compiled in runtime.
* [libspconv](docs/PURE_CPP_BUILD.md): pure c++ build of all spconv ops. see [example](example/libspconv/run_build.sh)
* tf32 kernels, faster fp32 training, disabled by default. set ```import spconv as spconv_core; spconv_core.constants.SPCONV_ALLOW_TF32 = True``` to enable them.
* all weights are KRSC layout, some old model can't be loaded anymore.


## Spconv 2.1 vs Spconv 1.x

* spconv now can be installed by **pip**. see install section in readme for more details. Users don't need to build manually anymore!
* Microsoft Windows support (only windows 10 has been tested).
* fp32 (not tf32) training/inference speed is increased (+50~80%)
* fp16 training/inference speed is greatly increased when your layer support tensor core (channel size must be multiple of 8).
* int8 op is ready, but we still need some time to figure out how to run int8 in pytorch.
* [doesn't depend on pytorch binary](docs/FAQ.md#What-does-no-dependency-on-pytorch-mean), but you may need at least pytorch >= 1.5.0 to run spconv 2.x.
* since spconv 2.x doesn't depend on pytorch binary (never in future), it's impossible to support torch.jit/libtorch inference.

## Usage

Firstly you need to use ```import spconv.pytorch as spconv``` in spconv 2.x.

Then see [this](docs/USAGE.md).

Don't forget to check [performance guide](docs/PERFORMANCE_GUIDE.md).

### Common Solution for Some Bugs

see [common problems](docs/COMMON_PROBLEMS.md).

## Install

You need to install python >= 3.7 first to use spconv 2.x.

You need to install CUDA toolkit first before using prebuilt binaries or build from source.

You need at least CUDA 11.0 to build and run spconv 2.x. We won't offer any support for CUDA < 11.0.

### Prebuilt

We offer python 3.7-3.11 and cuda 10.2/11.3/11.4/11.7/12.0 prebuilt binaries for linux (manylinux).

We offer python 3.7-3.11 and cuda 10.2/11.4/11.7/12.0 prebuilt binaries for windows 10/11.

For Linux users, you need to install pip >= 20.3 first to install prebuilt.

**WARNING**: spconv-cu117 may require CUDA Driver >= 515.

```pip install spconv``` for CPU only (**Linux Only**). you should only use this for debug usage, the performance isn't optimized due to manylinux limit (no omp support).

```pip install spconv-cu102``` for CUDA 10.2

```pip install spconv-cu113``` for CUDA 11.3 (**Linux Only**)

```pip install spconv-cu114``` for CUDA 11.4

```pip install spconv-cu117``` for CUDA 11.7

```pip install spconv-cu120``` for CUDA 12.0

**NOTE** It's safe to have different **minor** cuda version between system and conda (pytorch) in **CUDA >= 11.0** because of [CUDA Minor Version Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/#minor-version-compatibility). For example, you can use spconv-cu114 with anaconda version of pytorch cuda 11.1 in a OS with CUDA 11.2 installed.

**NOTE** In Linux, you can install spconv-cuxxx without install CUDA to system! only suitable NVIDIA driver is required. for CUDA 11, we need driver >= 450.82. You may need newer driver if you use newer CUDA. for cuda 11.8, you need to have driver >= 520 installed.

#### Prebuilt GPU Support Matrix

See [this page](https://arnon.dk/matching-sm-architectures-arch-and-gencode-for-various-nvidia-cards/) to check supported GPU names by arch.

If you use a GPU architecture that isn't compiled in prebuilt, spconv will use NVRTC to compile a slightly slower kernel.

| CUDA version | GPU Arch List  |
| -------------- |:---------------------:|
| 11.1~11.7       | 52,60,61,70,75,80,86     | 
| 11.8+       | 60,70,75,80,86,89,90     | 

### Build from source for development (JIT, recommend)

The c++ code will be built automatically when you change c++ code in project.

For NVIDIA Embedded Platforms, you need to specify cuda arch before build: ```export CUMM_CUDA_ARCH_LIST="7.2"``` for xavier, ```export CUMM_CUDA_ARCH_LIST="6.2"``` for TX2, ```export CUMM_CUDA_ARCH_LIST="8.7"``` for orin.

You need to remove ```cumm``` in ```requires``` section in pyproject.toml after install editable ```cumm``` and before install spconv due to pyproject limit (can't find editable installed ```cumm```).

You need to ensure ```pip list | grep spconv``` and ```pip list | grep cumm``` show nothing before install editable spconv/cumm.

#### Linux

0. uninstall spconv and cumm installed by pip
1. install build-essential, install CUDA
2. ```git clone https://github.com/FindDefinition/cumm```, ```cd ./cumm```, ```pip install -e .```
3. ```git clone https://github.com/traveller59/spconv```, ```cd ./spconv```, ```pip install -e .```
4. in python, ```import spconv``` and wait for build finish.

#### Windows
0. uninstall spconv and cumm installed by pip
1. install visual studio 2019 or newer. make sure C++ development component is installed. install CUDA
2. set [powershell script execution policy](https://docs.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies?view=powershell-7.1)
3. start a new powershell, run ```tools/msvc_setup.ps1```
4. ```git clone https://github.com/FindDefinition/cumm```, ```cd ./cumm```, ```pip install -e .```
5. ```git clone https://github.com/traveller59/spconv```, ```cd ./spconv```, ```pip install -e .```
6. in python, ```import spconv``` and wait for build finish.

### Build wheel from source (not recommend, this is done in CI.)

You need to rebuild ```cumm``` first if you are build along a CUDA version that not provided in prebuilts.

#### Linux

1. install build-essential, install CUDA
2. run ```export SPCONV_DISABLE_JIT="1"```
3. run ```pip install pccm cumm wheel```
4. run ```python setup.py bdist_wheel```+```pip install dists/xxx.whl```

#### Windows

1. install visual studio 2019 or newer. make sure C++ development component is installed. install CUDA
2. set [powershell script execution policy](https://docs.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies?view=powershell-7.1)
3. start a new powershell, run ```tools/msvc_setup.ps1```
4. run ```$Env:SPCONV_DISABLE_JIT = "1"```
5. run ```pip install pccm cumm wheel```
6. run ```python setup.py bdist_wheel```+```pip install dists/xxx.whl```

## Citation

If you find this project useful in your research, please consider cite:

```latex
@misc{spconv2022,
    title={Spconv: Spatially Sparse Convolution Library},
    author={Spconv Contributors},
    howpublished = {\url{https://github.com/traveller59/spconv}},
    year={2022}
}
```
## Contributers

* [EvernightAurora](https://github.com/EvernightAurora): add ampere feature.

## Note

The work is done when the author is an employee at [Tusimple](https://www.tusimple.com/).

## LICENSE

Apache 2.0
