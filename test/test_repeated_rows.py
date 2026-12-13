"""Rows that repeat a voxel: every convolution and pool path must follow the rule in the
README ("Changes in this fork"), match a float64 reference of it, forward and backward,
and be bitwise reproducible, including the order of the output rows.

Submanifold convolution: a representative row (the smallest row at its voxel) gets the full
kernel; a repeated row gets its own centre tap plus one half of the offsets, read from the
neighbouring voxels' representatives: the second half on the Native and CPU paths, the first
half on the implicit GEMM paths. Strided and transposed convolutions and pools read a voxel
through its representative; an inverse convolution gives every row of a voxel the voxel's
value; a submanifold max pool follows the submanifold rule; dense() writes a voxel's
representative. With unique rows every path is the ordinary operation.

Run from outside the repository root, like test_conv.py, so the installed package is used.
"""
import numpy as np
import torch

import spconv.pytorch as spconv
from spconv.core import ConvAlgo
from spconv.pytorch.pool import SparseMaxPool
from spconv.pytorch.spatial import RemoveDuplicate

SHAPE = [40, 40, 24]
# an output grid of more than 2^32 cells: the pair generators hash keys that need 64 bits
LARGE_SHAPE = [40000, 40000, 64]


def make_cloud(seed, n, dup_frac, shape=SHAPE):
    g = torch.Generator().manual_seed(seed)
    coords = torch.unique(torch.stack([torch.randint(0, s, (n,), generator=g) for s in shape], 1), dim=0)
    extra = torch.randint(0, coords.shape[0], (int(coords.shape[0] * dup_frac),), generator=g)
    coords = torch.cat([coords, coords[extra], coords[extra[: len(extra) // 4]]])
    coords = coords[torch.randperm(coords.shape[0], generator=g)]
    feats = torch.randn(coords.shape[0], 16, generator=g)
    return coords, feats


def encode(coords):
    """One key per voxel; the stride exceeds every extent plus the kernel reach, so a
    neighbour outside the grid never aliases a voxel inside it."""
    c = coords.astype(np.int64)
    return (c[:, 0] * (1 << 21) + c[:, 1]) * (1 << 21) + c[:, 2]


def voxels(coords):
    """Sorted voxel keys, the smallest row of every voxel, and every row's voxel."""
    keys, inverse = np.unique(encode(coords.numpy()), return_inverse=True)
    smallest = np.full(len(keys), coords.shape[0], dtype=np.int64)
    np.minimum.at(smallest, inverse, np.arange(coords.shape[0]))
    return keys, smallest, inverse


def representatives(coords):
    """The representative (smallest row) of every row's voxel."""
    _, smallest, inverse = voxels(coords)
    return torch.from_numpy(smallest[inverse])


def lookup(sorted_keys, keys):
    pos = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return pos, sorted_keys[pos] == keys


def to_indices(coords, device):
    return torch.cat([torch.zeros(coords.shape[0], 1, dtype=torch.int32), coords.int()], 1).to(device)


def assert_close(got, want, what):
    err = float((got.double() - want).abs().max())
    assert err <= 2e-5 * max(float(want.abs().max()), 1.0), f"{what}: error {err}"


def subm_pairs(coords, k, repeat_half):
    """Per offset other than the centre: (rows that read at the offset, representative rows
    they read); repeat_half ("hi" or "lo") is the half of the offsets a repeated row reads."""
    keys, smallest, inverse = voxels(coords)
    is_rep = smallest[inverse] == np.arange(coords.shape[0])
    centre = k ** 3 // 2
    pairs = {}
    for f in range(k ** 3):
        if f == centre:
            continue
        rel = np.array([f // (k * k), (f // k) % k, f % k]) - k // 2
        pos, found = lookup(keys, encode(coords.numpy() + rel))
        repeats_read = f > centre if repeat_half == "hi" else f < centre
        rows = np.nonzero(found & (is_rep | repeats_read))[0]
        pairs[f] = (torch.from_numpy(rows), torch.from_numpy(smallest[pos[rows]]))
    return pairs


def strided_pairs(coords, out_coords, k, stride, padding, transposed):
    """Per offset: (input rows, output rows) of a strided or transposed convolution in which
    only the representative of a voxel's rows feeds the outputs."""
    c = coords.numpy().astype(np.int64)
    out_keys = encode(out_coords.numpy())
    order = np.argsort(out_keys)
    is_rep = representatives(coords).numpy() == np.arange(c.shape[0])
    pairs = {}
    for f in range(k ** 3):
        tap = np.array([f // (k * k), (f // k) % k, f % k])
        if transposed:
            p = c * stride - padding + tap
            valid = np.ones(c.shape[0], dtype=bool)
        else:
            q = c + padding - tap
            valid = (q % stride == 0).all(1)
            p = q // stride
        pos, found = lookup(out_keys[order], encode(p))
        rows = np.nonzero(valid & found & is_rep)[0]
        pairs[f] = (torch.from_numpy(rows), torch.from_numpy(order[pos[rows]]))
    return pairs


def float64_leaf(t):
    t = t.double().clone()
    t.requires_grad = True
    return t


def check_subm(dup_frac):
    coords, feats = make_cloud(2026, 3000, dup_frac)
    grad_out = torch.randn(coords.shape[0], 24, generator=torch.Generator().manual_seed(0))
    for k in (3, 5):
        torch.manual_seed(0)
        weight = torch.randn(24, k, k, k, 16) * 0.1
        refs = {}
        for half in ("hi", "lo"):
            x, w = float64_leaf(feats), float64_leaf(weight)
            wf = w.reshape(24, k ** 3, 16)
            out = x @ wf[:, k ** 3 // 2].T
            for f, (rows, src) in subm_pairs(coords, k, half).items():
                out = out.index_add(0, rows, x[src] @ wf[:, f].T)
            (out * grad_out.double()).sum().backward()
            refs[half] = (out.detach(), x.grad, w.grad)
        paths = [(ConvAlgo.Native, "cpu"), (ConvAlgo.Native, "cuda"), (ConvAlgo.MaskImplicitGemm, "cuda")]
        if k == 3:
            paths.append((ConvAlgo.MaskSplitImplicitGemm, "cuda"))
        for algo, device in paths:
            runs = []
            for _ in range(3):
                conv = spconv.SubMConv3d(16, 24, k, padding=k // 2, bias=False, indice_key="subm", algo=algo)
                conv.weight = torch.nn.Parameter(weight.clone())
                conv = conv.to(device)
                x = feats.to(device).clone()
                x.requires_grad = True
                out = conv(spconv.SparseConvTensor(x, to_indices(coords, device), SHAPE, 1)).features
                (out * grad_out.to(device)).sum().backward()
                runs.append((out.detach().cpu(), x.grad.cpu(), conv.weight.grad.cpu()))
            what = f"subm k={k} {algo.name} {device}"
            for j in (0, 1, 2):
                assert all(torch.equal(r[j], runs[0][j]) for r in runs[1:]), f"{what}: result {j} not reproducible"
            ref = refs["hi" if algo == ConvAlgo.Native else "lo"]
            for name, got, want in zip(("output", "feature gradient", "weight gradient"), runs[0], ref):
                assert_close(got, want, f"{what}: {name}")


def check_strided(dup_frac, shape=SHAPE):
    coords, feats = make_cloud(2026, 3000, dup_frac, shape)
    is_rep = representatives(coords) == torch.arange(coords.shape[0])
    for transposed, k, stride, padding in ((False, 3, 2, 1), (False, 2, 2, 0), (True, 3, 2, 1)):
        torch.manual_seed(0)
        weight = torch.randn(24, k, k, k, 16) * 0.1
        bias = torch.randn(24) * 0.1
        paths = [(ConvAlgo.Native, "cpu"), (ConvAlgo.Native, "cuda"), (ConvAlgo.MaskImplicitGemm, "cuda")]
        if not transposed:
            paths.append((ConvAlgo.MaskSplitImplicitGemm, "cuda"))
        for algo, device in paths:
            runs = []
            for _ in range(2):
                cls = spconv.SparseConvTranspose3d if transposed else spconv.SparseConv3d
                conv = cls(16, 24, k, stride=stride, padding=padding, bias=True, algo=algo)
                conv.weight = torch.nn.Parameter(weight.clone())
                conv.bias = torch.nn.Parameter(bias.clone())
                conv = conv.to(device)
                x = feats.to(device).clone()
                x.requires_grad = True
                y = conv(spconv.SparseConvTensor(x, to_indices(coords, device), shape, 1))
                grad_out = torch.randn(y.features.shape, generator=torch.Generator().manual_seed(0))
                (y.features * grad_out.to(device)).sum().backward()
                runs.append((y.indices.cpu(), y.features.detach().cpu(), x.grad.cpu(), conv.weight.grad.cpu(),
                             conv.bias.grad.cpu(), grad_out))
            what = f"{'transposed' if transposed else 'strided'} k={k} {algo.name} {device}"
            for j in range(5):
                assert torch.equal(runs[0][j], runs[1][j]), f"{what}: result {j} not reproducible"
            x, w, b = float64_leaf(feats), float64_leaf(weight), float64_leaf(bias)
            out_coords = runs[0][0][:, 1:]
            out = torch.zeros(out_coords.shape[0], 24, dtype=torch.float64)
            for f, (rows, outs) in strided_pairs(coords, out_coords, k, stride, padding, transposed).items():
                out = out.index_add(0, outs, x[rows] @ w.reshape(24, k ** 3, 16)[:, f].T)
            out = out + b
            (out * runs[0][5].double()).sum().backward()
            names = ("output", "feature gradient", "weight gradient", "bias gradient")
            for name, got, want in zip(names, runs[0][1:5], (out.detach(), x.grad, w.grad, b.grad)):
                assert_close(got, want, f"{what}: {name}")
            assert int(torch.count_nonzero(runs[0][2][~is_rep])) == 0, f"{what}: repeated rows got a gradient"


def check_inverse(dup_frac, shape=SHAPE):
    coords, feats = make_cloud(2026, 3000, dup_frac, shape)
    torch.manual_seed(0)
    w1 = torch.randn(24, 3, 3, 3, 16) * 0.1
    w2 = torch.randn(16, 3, 3, 3, 24) * 0.1
    grad_out = torch.randn(coords.shape[0], 16, generator=torch.Generator().manual_seed(0))
    for algo, device in ((ConvAlgo.Native, "cpu"), (ConvAlgo.Native, "cuda"), (ConvAlgo.MaskImplicitGemm, "cuda"),
                         (ConvAlgo.MaskSplitImplicitGemm, "cuda")):
        runs = []
        for _ in range(2):
            down = spconv.SparseConv3d(16, 24, 3, stride=2, padding=1, bias=False, indice_key="down", algo=algo)
            up = spconv.SparseInverseConv3d(24, 16, 3, indice_key="down", bias=False, algo=algo)
            down.weight = torch.nn.Parameter(w1.clone())
            up.weight = torch.nn.Parameter(w2.clone())
            down, up = down.to(device), up.to(device)
            x = feats.to(device).clone()
            x.requires_grad = True
            mid = down(spconv.SparseConvTensor(x, to_indices(coords, device), shape, 1))
            y = up(mid)
            (y.features * grad_out.to(device)).sum().backward()
            runs.append((y.features.detach().cpu(), x.grad.cpu(), down.weight.grad.cpu(), up.weight.grad.cpu(),
                         mid.indices[:, 1:].cpu()))
        what = f"inverse {algo.name} {device}"
        for j in range(4):
            assert torch.equal(runs[0][j], runs[1][j]), f"{what}: result {j} not reproducible"
        x, a, b = float64_leaf(feats), float64_leaf(w1), float64_leaf(w2)
        pairs = strided_pairs(coords, runs[0][4], 3, 2, 1, False)
        mid = torch.zeros(runs[0][4].shape[0], 24, dtype=torch.float64)
        for f, (rows, outs) in pairs.items():
            mid = mid.index_add(0, outs, x[rows] @ a.reshape(24, 27, 16)[:, f].T)
        y = torch.zeros(coords.shape[0], 16, dtype=torch.float64)
        for f, (rows, outs) in pairs.items():
            y = y.index_add(0, rows, mid[outs] @ b.reshape(16, 27, 24)[:, f].T)
        y = y[representatives(coords)]  # every row of a voxel takes the voxel's value
        (y * grad_out.double()).sum().backward()
        names = ("output", "feature gradient", "weight gradient", "inverse weight gradient")
        for name, got, want in zip(names, runs[0][:4], (y.detach(), x.grad, a.grad, b.grad)):
            assert_close(got, want, f"{what}: {name}")


def check_pools(dup_frac):
    coords, feats = make_cloud(2026, 3000, dup_frac)
    for kind, algo, device, k, stride, padding, subm in (
            ("max", ConvAlgo.Native, "cpu", 3, 2, 1, False), ("max", ConvAlgo.Native, "cuda", 3, 2, 1, False),
            ("max", ConvAlgo.MaskImplicitGemm, "cuda", 3, 2, 1, False),
            ("max", ConvAlgo.Native, "cpu", 3, 1, 1, True), ("max", ConvAlgo.Native, "cuda", 3, 1, 1, True),
            ("max", ConvAlgo.MaskImplicitGemm, "cuda", 3, 1, 1, True),
            ("avg", ConvAlgo.MaskImplicitGemm, "cuda", 3, 2, 1, False),
            ("avg", ConvAlgo.MaskImplicitGemm, "cuda", 2, 2, 0, False)):
        runs = []
        for _ in range(2):
            if kind == "max":
                pool = SparseMaxPool(3, k, stride, padding, subm=subm, algo=algo)
            else:
                pool = spconv.SparseAvgPool3d(k, stride, padding)
            x = feats.to(device).clone()
            x.requires_grad = True
            y = pool.to(device)(spconv.SparseConvTensor(x, to_indices(coords, device), SHAPE, 1))
            grad_out = torch.randn(y.features.shape, generator=torch.Generator().manual_seed(0))
            (y.features * grad_out.to(device)).sum().backward()
            runs.append((y.indices.cpu(), y.features.detach().cpu(), x.grad.cpu(), grad_out))
        what = f"{kind} pool k={k} stride={stride}{' subm' if subm else ''} {algo.name} {device}"
        for j in (0, 1, 2):
            assert torch.equal(runs[0][j], runs[1][j]), f"{what}: result {j} not reproducible"
        out_coords = runs[0][0][:, 1:]
        x = float64_leaf(feats)
        n = out_coords.shape[0]
        if subm:
            layers = [x]  # every row reads itself at the centre
            for rows, src in subm_pairs(coords, k, "hi" if algo == ConvAlgo.Native else "lo").values():
                layers.append(torch.full((n, 16), float("-inf"), dtype=torch.float64).index_put((rows,), x[src]))
        else:
            layers = [torch.full((n, 16), float("-inf"), dtype=torch.float64).index_put((outs,), x[rows])
                      for rows, outs in strided_pairs(coords, out_coords, k, stride, padding, False).values()]
        stack = torch.stack(layers)
        if kind == "max":
            out = torch.cat([stack, torch.zeros(1, n, 16, dtype=torch.float64)]).max(0).values  # floors at 0
        else:
            valid = torch.isfinite(stack)
            out = torch.where(valid, stack, torch.zeros_like(stack)).sum(0) / valid.sum(0)
        (out * runs[0][3].double()).sum().backward()
        assert_close(runs[0][1], out.detach(), f"{what}: output")
        assert_close(runs[0][2], x.grad, f"{what}: feature gradient")


def check_dense(dup_frac):
    """dense() gives a voxel its representative's features and the representative the voxel's
    gradient; RemoveDuplicate keeps the representatives in row order."""
    coords, feats = make_cloud(2026, 3000, dup_frac)
    rep = representatives(coords)
    is_rep = rep == torch.arange(coords.shape[0])
    c = coords.long()
    grad_out = torch.randn(1, *SHAPE, 16, generator=torch.Generator().manual_seed(0))
    for device in ("cpu", "cuda"):
        runs = []
        for _ in range(2):
            x = feats.to(device).clone()
            x.requires_grad = True
            t = spconv.SparseConvTensor(x, to_indices(coords, device), SHAPE, 1)
            y = t.dense(channels_first=False)
            (y * grad_out.to(device)).sum().backward()
            runs.append((y.detach().cpu(), x.grad.cpu()))
        assert all(torch.equal(a, b) for a, b in zip(*runs)), f"dense {device}: not reproducible"
        assert torch.equal(runs[0][0][0, c[:, 0], c[:, 1], c[:, 2]], feats[rep]), f"dense {device}: values"
        want = torch.where(is_rep[:, None], grad_out[0, c[:, 0], c[:, 1], c[:, 2]], torch.zeros(()))
        assert torch.equal(runs[0][1], want), f"dense {device}: gradient"
        t = spconv.SparseConvTensor(feats.to(device), to_indices(coords, device), SHAPE, 1)
        y = RemoveDuplicate()(t)
        assert torch.equal(y.features.cpu(), feats[is_rep]), f"RemoveDuplicate {device}"


def test_subm_unique_rows():
    check_subm(0.0)


def test_subm_repeated_rows():
    check_subm(0.3)


def test_strided_unique_rows():
    check_strided(0.0)
    check_inverse(0.0)


def test_strided_repeated_rows():
    check_strided(0.3)
    check_inverse(0.3)


def test_strided_large_grid():
    check_strided(0.3, LARGE_SHAPE)
    check_inverse(0.3, LARGE_SHAPE)


def test_pools_unique_rows():
    check_pools(0.0)


def test_pools_repeated_rows():
    check_pools(0.3)


def test_dense_repeated_rows():
    check_dense(0.3)


if __name__ == "__main__":
    test_subm_unique_rows()
    test_subm_repeated_rows()
    test_strided_unique_rows()
    test_strided_repeated_rows()
    test_strided_large_grid()
    test_pools_unique_rows()
    test_pools_repeated_rows()
    test_dense_repeated_rows()
    print("ok")
