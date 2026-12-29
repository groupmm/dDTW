"""Tests of the CUDA backend: the tiled dDTW kernels, the local cost kernels and the input checks.

1. Bit-identical to the untiled reference kernel (test/reference_implementations/ddtw_cuda_untiled) for softmin
   and hardmin, which that kernel computes correctly: cost, grad_C and the store_debug matrices.
2. smoothmin and sparsemin against a float64 computation (the untiled kernel loses accuracy there for long
   sequences, see sparsemin_device in ddtw_cuda.cu).
3. Sizes beyond the untiled kernel (min(N, M) > 1024) against the Numba CPU backend.
4. Independence of the tile size (bit-identical), edge cases of the launch configuration and boundary
   conditions, and 64-bit indexing (slow: needs ~18 GB of GPU memory, run with --runslow).
5. Local cost kernels against PyTorch in float64.
6. Invalid inputs are rejected (lengths on every backend).
"""

import functools
import importlib.util
import warnings
from pathlib import Path

import pytest
import torch

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"torch\.utils\.cpp_extension")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"pkg_resources(\.|$)")

from ddtw import CTC, dDTW, partial_matching, subSDTW
from ddtw.backend.backend_cuda_cpp import _backend_CUDA_CPP as TiledBackend

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

STEPS = {
    "default": ([[1, 0], [0, 1], [1, 1]], [1.0, 1.0, 1.0]),
    "sym2": ([[1, 1], [2, 1], [1, 2]], [1.0, 1.5, 1.5]),
    "five": ([[1, 0], [0, 1], [1, 1], [2, 1], [1, 2]], [1.0, 1.0, 2.0, 3.0, 3.0]),
    "seven": ([[1, 0], [0, 1], [1, 1], [2, 1], [1, 2], [3, 1], [1, 3]], [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]),
    "many": ([[1, 0], [0, 1], [1, 1], [2, 1], [1, 2], [3, 1], [1, 3], [2, 3]],
             [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0]),
    "big": ([[1, 1], [5, 1], [1, 7]], [1.0, 1.0, 1.0]),
    "only_m": ([[0, 1], [1, 1]], [1.0, 1.0]),
}
DEBUG_MATRICES = ("D_matrix", "E_matrix", "G_matrix", "GE_matrix", "C_start_matrix", "H_matrix")


@functools.lru_cache(maxsize=None)
def _untiled_backend():
    path = Path(__file__).resolve().parent / "reference_implementations" / "ddtw_cuda_untiled" / "backend.py"
    spec = importlib.util.spec_from_file_location("ddtw_cuda_untiled_backend", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.get_extension()  # build once, up front
    return module.UntiledCudaBackend


def run(make_model, inputs, impl, store_debug=False, tile=None, dtype=torch.float32):
    """Loss inputs -> per-item cost, grad of C (or X) and debug matrices, on the CPU.

    impl: "tiled" (current CUDA backend), "untiled" (reference kernel) or "numba".
    """
    backend = "cpu_numba" if impl == "numba" else "cuda_cpp"
    model = make_model(backend=backend, store_debug=store_debug, dtype_float=dtype)
    if impl == "tiled":
        core = TiledBackend
    elif impl == "untiled":
        core = _untiled_backend()
    else:
        core = model.core
    captured = {}

    def compute(*args):
        out = core.apply(*args)
        captured["cost"] = out.detach().cpu()
        return out

    model.compute_dDTW = compute
    device = "cpu" if impl == "numba" else "cuda"
    kwargs, leaf = {}, None
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            value = value.to(device)
            if key in ("C", "X"):
                value = value.to(dtype).detach().clone().requires_grad_(True)
                leaf = value
        kwargs[key] = value
    previous_tile = TiledBackend.tile_size
    if tile is not None:
        TiledBackend.tile_size = tile
    try:
        model(**kwargs).backward()
    finally:
        TiledBackend.tile_size = previous_tile
    result = {"cost": captured["cost"].float(), "grad": leaf.grad.detach().cpu().float()}
    if store_debug:
        for name in DEBUG_MATRICES:
            result[name] = getattr(core, name).detach().cpu()
    return result


def bitwise_equal(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def relative_error(a, b):
    finite = torch.isfinite(b)
    assert torch.equal(torch.isfinite(a), finite), "different cells are infinite"
    return ((a[finite] - b[finite]).abs().max() / b[finite].abs().max().clamp_min(1e-30)).item()


def masked(t, list_N, list_M):
    """Cells outside the active lengths are not part of the result."""
    t = t.clone()
    for b in range(t.shape[0]):
        t[b, int(list_N[b]):, :] = 0
        t[b, :, int(list_M[b]):] = 0
    return t


def assert_bitwise_like_untiled(make_model, inputs, lengths, debug=True, tiles=(None,)):
    reference = run(make_model, inputs, "untiled", store_debug=debug)
    for tile in tiles:
        for store_debug in ((True, False) if debug else (False,)):
            result = run(make_model, inputs, "tiled", store_debug=store_debug, tile=tile)
            names = ("cost", "grad") + (DEBUG_MATRICES if store_debug else ())
            for name in names:
                a, b = result[name], reference[name]
                if name in DEBUG_MATRICES:
                    a, b = masked(a, *lengths), masked(b, *lengths)
                assert bitwise_equal(a, b), f"{name} differs (tile={tile}, store_debug={store_debug})"


def dtw_model(min_function, gamma, steps="default"):
    step_sizes, weights = STEPS[steps]
    return functools.partial(dDTW, min_function=min_function, gamma=gamma, step_sizes=step_sizes,
                             global_step_weights=weights, normalization="none")


def full_lengths(B, N, M):
    return torch.full((B,), N), torch.full((B,), M)


# 1. bit-identical to the untiled kernel ------------------------------------------------------------------

SHAPES = [(1, 1, 1), (2, 1, 40), (2, 40, 1), (3, 37, 53), (3, 53, 37), (4, 64, 64), (2, 7, 300), (2, 300, 7),
          (1, 1024, 1024), (2, 900, 1024)]
BITWISE_CASES = [(shape, min_function, steps) for shape in SHAPES for min_function in ("softmin", "hardmin")
                 for steps in STEPS if shape[1] * shape[2] < 100_000 or steps in ("default", "big")]


@pytest.mark.parametrize("shape,min_function,steps", BITWISE_CASES,
                         ids=[f"{B}x{N}x{M}-{mf}-{st}" for (B, N, M), mf, st in BITWISE_CASES])
def test_bitwise_like_untiled(shape, min_function, steps):
    torch.manual_seed(0)
    C = torch.rand(*shape) * 3
    small = shape[1] * shape[2] <= 5000
    assert_bitwise_like_untiled(dtw_model(min_function, 0.7, steps), {"C": C}, full_lengths(*shape),
                                tiles=(None, 1, 8, 32) if small else (None,))


@pytest.mark.parametrize("min_function", ["softmin", "hardmin"])
def test_bitwise_variable_lengths_and_local_weights(min_function):
    torch.manual_seed(1)
    B, N, M = 5, 97, 131
    C = torch.rand(B, N, M)
    list_N = torch.tensor([97, 1, 50, 96, 33])
    list_M = torch.tensor([131, 70, 1, 129, 33])
    inputs = {"C": C, "list_N": list_N, "list_M": list_M}
    assert_bitwise_like_untiled(dtw_model(min_function, 0.3), inputs, (list_N, list_M), tiles=(None, 5, 13, 64))
    inputs["local_step_weights"] = torch.rand(B, N, M, 3) + 0.5
    assert_bitwise_like_untiled(dtw_model(min_function, 0.3), inputs, (list_N, list_M), tiles=(None, 7))


@pytest.mark.parametrize("min_function", ["softmin", "hardmin"])
@pytest.mark.parametrize("gamma", [1e-3, 10.0])
def test_bitwise_extreme_gamma(min_function, gamma):
    torch.manual_seed(2)
    C = torch.rand(2, 70, 90) * 100
    assert_bitwise_like_untiled(dtw_model(min_function, gamma, "sym2"), {"C": C}, full_lengths(2, 70, 90))


@pytest.mark.parametrize("min_function", ["softmin", "hardmin"])
def test_bitwise_boundary_conditions(min_function):
    torch.manual_seed(3)
    B, N, M = 2, 40, 50
    inputs = {
        "C": torch.rand(B, N, M),
        # distinct start conditions (the untiled kernel races on duplicates), padded second item
        "B_start": torch.tensor([[[0, 0], [3, 0], [0, 4], [5, 0]], [[0, 0], [1, 1], [0, 0], [0, 0]]]),
        "start_penalty": torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 1.5, 0.0, 0.0]]),
        "num_start_conditions": torch.tensor([4, 2]),
        # duplicate end condition in the second item
        "B_end": torch.tensor([[[39, 49], [39, 40], [30, 49]], [[39, 49], [39, 49], [0, 0]]]),
        "end_penalty": torch.tensor([[0.0, 1.0, 2.0], [0.0, 5.0, 0.0]]),
        "num_end_conditions": torch.tensor([3, 2]),
    }
    assert_bitwise_like_untiled(dtw_model(min_function, 0.5), inputs, full_lengths(B, N, M), tiles=(None, 8))


@pytest.mark.parametrize("min_function", ["softmin", "hardmin"])
@pytest.mark.parametrize("shape", [(3, 50, 20), (2, 400, 1024), (2, 15, 15)])
def test_bitwise_subsequence(min_function, shape):
    # more than 32 end conditions: the large endpoint kernel
    torch.manual_seed(4)
    B, N, M = shape
    list_N = torch.tensor([N] + [max(1, N // 2)] * (B - 1))
    list_M = torch.full((B,), M)
    make_model = functools.partial(subSDTW, min_function=min_function, gamma=0.5, normalization="none")
    assert_bitwise_like_untiled(make_model, {"C": torch.rand(B, N, M), "list_N": list_N, "list_M": list_M},
                                (list_N, list_M))


@pytest.mark.parametrize("B,T,L", [(4, 64, 10), (2, 1024, 200), (3, 50, 1)])
def test_bitwise_ctc(B, T, L):
    torch.manual_seed(5)
    X = torch.log_softmax(torch.randn(B, T, 6), -1)
    Y = torch.randint(1, 6, (B, L))
    Y[:, 1::3] = Y[:, ::3][:, :Y[:, 1::3].shape[1]]  # repeated labels
    list_N = torch.tensor([T] + [T // 2] * (B - 1))
    list_M = torch.tensor([L] + [max(1, L // 2)] * (B - 1))
    make_model = functools.partial(CTC, blank_index=0, gamma=1.0)
    assert_bitwise_like_untiled(make_model, {"X": X, "Y": Y, "list_N": list_N, "list_M": list_M},
                                (list_N, 2 * list_M + 1), debug=False)


def test_bitwise_partial_matching():
    torch.manual_seed(6)
    list_N, list_M = torch.tensor([60, 30, 1]), torch.tensor([45, 45, 20])
    make_model = functools.partial(partial_matching, normalization="none")
    assert_bitwise_like_untiled(make_model, {"C": torch.randn(3, 60, 45), "list_N": list_N, "list_M": list_M},
                                (list_N, list_M), debug=False)


@pytest.mark.parametrize("min_function", ["softmin", "hardmin"])
@pytest.mark.parametrize("steps", ["default", "sym2", "five", "big"])
def test_bitwise_fused_backward(min_function, steps):
    # enough tiles to fill the GPU: the backward writes grad_C directly (no finalize pass); not for "big" steps,
    # whose edge strips would be too large
    torch.manual_seed(14)
    B, N, M = 200, 97, 131
    list_N = torch.randint(1, N + 1, (B,))
    list_M = torch.randint(1, M + 1, (B,))
    list_N[0], list_M[0] = N, M
    inputs = {"C": torch.rand(B, N, M), "list_N": list_N, "list_M": list_M}
    assert_bitwise_like_untiled(dtw_model(min_function, 0.4, steps), inputs, (list_N, list_M), debug=False,
                                tiles=(None, 16, 32))


@pytest.mark.parametrize("min_function", ["softmin", "smoothmin", "sparsemin", "hardmin"])
def test_fused_backward_like_unfused(min_function):
    # store_debug needs E and uses the unfused backward
    torch.manual_seed(15)
    B, N, M = 300, 60, 75
    inputs = {"C": torch.rand(B, N, M), "list_N": torch.randint(1, N + 1, (B,)), "list_M": torch.randint(1, M + 1, (B,))}
    make_model = dtw_model(min_function, 0.5)
    fused = run(make_model, inputs, "tiled")
    unfused = run(make_model, inputs, "tiled", store_debug=True)
    assert bitwise_equal(fused["grad"], unfused["grad"])


# 2. smoothmin and sparsemin against float64 --------------------------------------------------------------

@pytest.mark.parametrize("min_function", ["smoothmin", "sparsemin"])
@pytest.mark.parametrize("n", [256, 1500])
@pytest.mark.parametrize("variant", ["dDTW", "subSDTW"])
def test_smooth_and_sparse_min_against_float64(min_function, n, variant):
    torch.manual_seed(7)
    C = torch.rand(2, n, n)
    cls = dDTW if variant == "dDTW" else subSDTW
    make_model = functools.partial(cls, min_function=min_function, gamma=0.5, normalization="none")
    reference = run(make_model, {"C": C}, "numba", dtype=torch.float64)
    result = run(make_model, {"C": C}, "tiled")
    # float32 accuracy (the untiled kernel had sparsemin gradient errors of ~1e-1 at n = 1024)
    assert relative_error(result["cost"], reference["cost"]) < 1e-5
    assert relative_error(result["grad"], reference["grad"]) < 2e-3


@pytest.mark.parametrize("gamma", [0.1, 100.0])  # few and many end cells in the support of sparsemin
def test_sparsemin_many_ends_variable_lengths(gamma):
    torch.manual_seed(9)
    inputs = {"C": torch.rand(3, 300, 50), "list_N": torch.tensor([300, 33, 7]), "list_M": torch.tensor([50, 20, 3])}
    make_model = functools.partial(subSDTW, min_function="sparsemin", gamma=gamma, normalization="none")
    reference = run(make_model, inputs, "numba", dtype=torch.float64)
    result = run(make_model, inputs, "tiled")
    assert relative_error(result["cost"], reference["cost"]) < 1e-5
    assert relative_error(result["grad"], reference["grad"]) < 2e-3


@pytest.mark.parametrize("min_function", ["smoothmin", "sparsemin"])
def test_smooth_and_sparse_min_tile_independent(min_function):
    torch.manual_seed(8)
    C = torch.rand(2, 150, 170)
    make_model = dtw_model(min_function, 0.5, "five")
    reference = run(make_model, {"C": C}, "tiled", tile=16)
    for tile in (1, 7, 32):
        result = run(make_model, {"C": C}, "tiled", tile=tile)
        assert bitwise_equal(result["cost"], reference["cost"]) and bitwise_equal(result["grad"], reference["grad"])


# 3. beyond the untiled kernel: against Numba -------------------------------------------------------------

LARGE_CASES = {
    "softmin-varlen": (dtw_model("softmin", 0.5),
                       lambda: {"C": torch.rand(3, 2500, 3000), "list_N": torch.tensor([2500, 1100, 2400]),
                                "list_M": torch.tensor([3000, 2999, 1025])}),
    "hardmin-varlen": (dtw_model("hardmin", 0.5),
                       lambda: {"C": torch.rand(2, 2000, 2500), "list_N": torch.tensor([2000, 1500])}),
    "softmin-sym2-local-weights": (dtw_model("softmin", 0.3, "sym2"),
                                   lambda: {"C": torch.rand(2, 1500, 2500),
                                            "local_step_weights": torch.rand(2, 1500, 2500, 3) + 0.5}),
    "softmin-1x1x20000": (dtw_model("softmin", 1.0), lambda: {"C": torch.rand(1, 1, 20000)}),
    "softmin-1x20000x3": (dtw_model("softmin", 1.0), lambda: {"C": torch.rand(1, 20000, 3)}),
    "subSDTW-softmin": (functools.partial(subSDTW, gamma=0.5, normalization="none"),
                        lambda: {"C": torch.rand(2, 2000, 1500), "list_N": torch.tensor([2000, 1800])}),
    "CTC": (functools.partial(CTC, blank_index=0, gamma=1.0),
            lambda: {"X": torch.log_softmax(torch.randn(2, 4000, 30), -1), "Y": torch.randint(1, 30, (2, 800)),
                     "list_N": torch.tensor([4000, 3000]), "list_M": torch.tensor([800, 700])}),
}


@pytest.mark.parametrize("case", list(LARGE_CASES))
def test_large_against_numba(case):
    make_model, make_inputs = LARGE_CASES[case]
    torch.manual_seed(9)
    inputs = make_inputs()
    reference = run(make_model, inputs, "numba")
    result = run(make_model, inputs, "tiled")
    # float32 accumulation along paths of thousands of cells (Numba accumulates partly in float64)
    assert relative_error(result["cost"], reference["cost"]) < 5e-5
    assert relative_error(result["grad"], reference["grad"]) < 1e-3
    for tile in (5, 32):
        tiled = run(make_model, inputs, "tiled", tile=tile)
        assert bitwise_equal(tiled["grad"], result["grad"]), f"tile {tile} differs"


# 4. edge cases -------------------------------------------------------------------------------------------

def test_out_of_range_start_conditions_are_ignored():
    # a start condition with m >= M must not alias to cell (n + 1, m - M)
    torch.manual_seed(10)
    inputs = {"C": torch.rand(2, 40, 50), "B_start": torch.tensor([[[0, 0], [0, 55]]] * 2),
              "start_penalty": torch.ones(2, 2), "num_start_conditions": torch.tensor([2, 2])}
    make_model = dtw_model("softmin", 0.5)
    without = run(make_model, {"C": inputs["C"]}, "tiled")
    result = run(make_model, inputs, "tiled")
    assert bitwise_equal(result["cost"], without["cost"]) and bitwise_equal(result["grad"], without["grad"])


def test_duplicate_start_conditions_use_the_last_one():
    # like the Numba backend (the untiled kernel raced on duplicates)
    torch.manual_seed(11)
    inputs = {"C": torch.rand(2, 40, 50), "B_start": torch.tensor([[[0, 0], [3, 0], [3, 0]]] * 2),
              "start_penalty": torch.tensor([[1.0, 2.0, 4.0]] * 2), "num_start_conditions": torch.tensor([3, 3])}
    make_model = dtw_model("softmin", 0.5)
    reference = run(make_model, inputs, "numba")
    result = run(make_model, inputs, "tiled")
    assert relative_error(result["cost"], reference["cost"]) < 1e-6
    assert relative_error(result["grad"], reference["grad"]) < 1e-5


def test_batch_larger_than_grid_y_limit():
    # the batch is on gridDim.x; gridDim.y (tiles per anti-diagonal) is limited to 65535
    torch.manual_seed(12)
    inputs = {"C": torch.rand(70000, 9, 6)}
    make_model = dtw_model("softmin", 0.5)
    reference = run(make_model, inputs, "untiled")
    result = run(make_model, inputs, "tiled")
    assert bitwise_equal(result["cost"], reference["cost"]) and bitwise_equal(result["grad"], reference["grad"])


@pytest.mark.parametrize("case", ["1x3x40000", "1x40000x3", "varlen", "subSDTW"])
def test_sequences_longer_than_int16(case):
    # lengths and boundary conditions are int32 beyond the int16 range
    torch.manual_seed(16)
    if case == "subSDTW":
        make_model = functools.partial(subSDTW, gamma=0.5, normalization="none")
        inputs = {"C": torch.rand(2, 5, 40000), "list_M": torch.tensor([40000, 33000])}
    elif case == "varlen":
        make_model = dtw_model("softmin", 1.0)
        inputs = {"C": torch.rand(2, 4, 40000), "list_N": torch.tensor([4, 3]), "list_M": torch.tensor([40000, 32800])}
    else:
        B, N, M = (int(v) for v in case.split("x"))
        make_model = dtw_model("softmin", 1.0)
        inputs = {"C": torch.rand(B, N, M)}
    result = run(make_model, inputs, "tiled")
    reference = run(make_model, inputs, "numba")
    assert relative_error(result["cost"], reference["cost"]) < 1e-5
    assert relative_error(result["grad"], reference["grad"]) < 1e-3


def test_core_accepts_int16_index_tensors():
    # callers of the autograd function that pass int16 lengths and conditions get the same results
    torch.manual_seed(17)
    B, N, M = 3, 40, 50
    C = torch.rand(B, N, M, device="cuda")
    outputs = []
    for dtype in (torch.int16, torch.int32, torch.int64):
        steps = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=dtype, device="cuda")
        W = torch.ones(3, device="cuda").expand(B, N, M, -1)
        list_N = torch.tensor([40, 31, 7], dtype=dtype, device="cuda")
        list_M = torch.tensor([50, 12, 50], dtype=dtype, device="cuda")
        B_start = torch.zeros(B, 1, 2, dtype=dtype, device="cuda")
        B_end = torch.stack([list_N - 1, list_M - 1], -1)[:, None]
        ones = torch.ones(B, dtype=torch.int32, device="cuda")
        c = C.clone().requires_grad_()
        cost = TiledBackend.apply(c, 1, torch.tensor(0.5), steps, W, list_N, list_M, B_start, B_end, ones, ones,
                                  torch.ones(B, 1, device="cuda"), torch.zeros(B, 1, device="cuda"), False)
        cost.sum().backward()
        outputs.append((cost.detach(), c.grad))
    for cost, grad in outputs[1:]:
        assert bitwise_equal(cost, outputs[0][0]) and bitwise_equal(grad, outputs[0][1])


@pytest.mark.slow
def test_64_bit_indexing():
    # B * N * M > 2^31: the last batch item must give the same cost as on its own
    if torch.cuda.mem_get_info()[0] < 20 * 2**30:
        pytest.skip("needs ~20 GB of free GPU memory")
    B, N, M = 3, 27000, 27000
    torch.manual_seed(13)
    C = torch.rand(B, N, M, device="cuda")
    model = dDTW(gamma=1.0, normalization="none", backend="cuda_cpp")
    costs = {}
    original = model.compute_dDTW
    model.compute_dDTW = lambda *args: costs.setdefault(len(costs), original(*args))
    with torch.no_grad():
        model(C=C)
        last = C[B - 1:].clone()
        del C
        torch.cuda.empty_cache()
        model(C=last)
    assert torch.equal(costs[0][B - 1], costs[1][0])


# ---------------------------------------------------------------------------------------------------------
# Local cost functions of the CUDA backend (matrix products) against the element-wise ones in float64
# ---------------------------------------------------------------------------------------------------------

COST_SHAPES = [(1, 1, 1, 1, 1), (3, 70, 133, 5, 1), (2, 64, 64, 16, 1), (2, 130, 65, 3, 7), (1, 200, 300, 100, 1),
               (300, 5, 7, 2, 1), (1, 1000, 17, 1, 1)]


def _torch_cost(name, X, Y):
    from ddtw.cost_function import get_cost_function
    return get_cost_function(name, use_cuda=False)(X, Y)


@pytest.mark.parametrize("name", ["MSE", "CTC", "BCE"])
@pytest.mark.parametrize("shape", COST_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_cost_function_against_torch(name, shape):
    from ddtw.cost_function import get_cost_function
    B, N, M, D, Q = shape
    g = torch.Generator().manual_seed(0)
    if name == "MSE":
        X, Y = torch.randn(B, N, D, Q, generator=g), torch.randn(B, M, D, Q, generator=g)
    elif name == "CTC":
        X, Y = torch.rand(B, N, D, Q, generator=g).log(), torch.rand(B, M, D, Q, generator=g)
    else:  # probabilities away from 0 and 1, where BCE's gradient is steep
        X, Y = 0.05 + 0.9 * torch.rand(B, N, D, Q, generator=g), torch.rand(B, M, D, Q, generator=g)
    grad_C = torch.randn(B, N, M, generator=g)

    results = []
    for impl in ("cuda", "torch"):
        device, dtype = ("cuda", torch.float32) if impl == "cuda" else ("cpu", torch.float64)
        x = X.to(device, dtype).requires_grad_()
        y = Y.to(device, dtype).requires_grad_()
        C = get_cost_function(name, use_cuda=True)(x, y) if impl == "cuda" else _torch_cost(name, x, y)
        C.backward(grad_C.to(device, dtype))
        results.append([t.detach().cpu().double() for t in (C, x.grad, y.grad)])
    for label, ours, ref in zip(("C", "grad X", "grad Y"), *results):
        scale = ref.abs().max().clamp(min=1.0)
        assert ((ours - ref).abs().max() / scale) < 1e-5, f"{name} {label}"


@pytest.mark.parametrize("name", ["MSE", "CTC", "BCE"])
def test_cost_function_stays_float32_under_autocast(name):
    from ddtw.cost_function import get_cost_function
    X, Y = torch.rand(2, 9, 4, 1, device="cuda"), torch.rand(2, 5, 4, 1, device="cuda")
    cost = get_cost_function(name, use_cuda=True)
    with torch.autocast("cuda"):
        C = cost(X, Y)
    assert C.dtype == torch.float32 and torch.equal(C, cost(X, Y))


@pytest.mark.parametrize("y", [0.0, 1.0])
@pytest.mark.parametrize("x", [0.0, 1.0])
def test_bce_cost_is_finite_at_0_and_1(x, y):
    from ddtw.cost_function import get_cost_function
    X = torch.full((1, 1, 1, 1), x, device="cuda", requires_grad=True)
    C = get_cost_function("BCE", use_cuda=True)(X, torch.full((1, 1, 1, 1), y, device="cuda"))
    C.sum().backward()
    assert torch.isfinite(C).all() and torch.isfinite(X.grad).all()


@pytest.mark.parametrize("length", [30, 0])
@pytest.mark.parametrize("backend", ["cuda_cpp", "cpu_numba", "torch"])
@pytest.mark.parametrize("name", ["list_N", "list_M"])
@pytest.mark.parametrize("cls", ["dDTW", "SDTW", "DTW", "smoothDTW", "sparseDTW", "subSDTW", "partial_matching", "CTC"])
def test_lengths_outside_the_input_are_rejected(cls, name, backend, length):
    import ddtw
    model = getattr(ddtw, cls)(backend=backend)
    device = "cuda" if backend == "cuda_cpp" else "cpu"
    X, Y = torch.rand(2, 24, 4, device=device), torch.rand(2, 12, 4, device=device)
    if cls == "CTC":
        Y = torch.randint(1, 4, (2, 12), device=device)
    with pytest.raises(ValueError, match=name):
        model(X, Y, **{name: [length, 8]})


def test_more_penalties_than_boundary_conditions_are_rejected():
    model = dDTW(backend="cuda_cpp")
    X, Y = torch.rand(2, 24, 4, device="cuda"), torch.rand(2, 12, 4, device="cuda")
    with pytest.raises(ValueError, match="num_conditions"):
        model(X, Y, B_end=torch.tensor([[[23, 11]], [[23, 11]]]), end_penalty=[[0.0] * 3, [0.0] * 3])
