"""Benchmark of the CUDA dDTW core: the tiled kernels against the untiled reference kernel.

Times forward and backward of the autograd function alone (no cost function), on a precomputed cost matrix,
with default steps and boundary conditions, and reports the peak GPU memory allocated during them (on top
of C). The reference kernel supports min(N, M) <= 1024 only.

    python test/benchmark_old_vs_new_cuda_kernel.py                          # default shapes
    python test/benchmark_old_vs_new_cuda_kernel.py --shapes 1x4096x4096,32x1024x1024 --min-function hardmin
    python test/benchmark_old_vs_new_cuda_kernel.py --tile 8 --out results.json
"""

import argparse
import importlib.util
import json
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore", category=DeprecationWarning)

from ddtw.backend.backend_cuda_cpp import _backend_CUDA_CPP as TiledBackend

MIN_FUNCTIONS = {"softmin": 1, "sparsemin": 2, "smoothmin": 3, "hardmin": 4}
DEFAULT_SHAPES = ([(B, n, n) for B in (1, 32) for n in (64, 256, 512, 1024)]
                  + [(1, n, n) for n in (2048, 4096, 8192, 16384)]
                  + [(32, 2048, 2048), (8, 4096, 4096), (256, 128, 128), (2048, 32, 32), (16, 4096, 512)])


def untiled_backend():
    path = Path(__file__).resolve().parent / "reference_implementations" / "ddtw_cuda_untiled" / "backend.py"
    spec = importlib.util.spec_from_file_location("ddtw_cuda_untiled_backend", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UntiledCudaBackend


def make_inputs(B, N, M):
    device = "cuda"
    C = torch.rand(B, N, M, device=device, requires_grad=True)
    steps = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.int32, device=device)
    W = torch.ones(3, device=device).expand(B, N, M, -1)
    list_N = torch.full((B,), N, dtype=torch.int32, device=device)
    list_M = torch.full((B,), M, dtype=torch.int32, device=device)
    B_start = torch.zeros(B, 1, 2, dtype=torch.int32, device=device)
    B_end = torch.tensor([[[N - 1, M - 1]]] * B, dtype=torch.int32, device=device)
    ones = torch.ones(B, dtype=torch.int32, device=device)
    rest = (steps, W, list_N, list_M, B_start, B_end, ones, ones,
            torch.ones(B, 1, device=device), torch.zeros(B, 1, device=device))
    return C, rest


def benchmark(core, B, N, M, min_function, repetitions):
    C, rest = make_inputs(B, N, M)
    gamma = torch.tensor(1.0)

    def forward():
        return core.apply(C, min_function, gamma, *rest, False)

    forward().sum().backward()  # warm-up
    torch.cuda.synchronize()
    C.grad = None
    forward_ms, backward_ms = [], []
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for _ in range(repetitions):
        start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        out = forward()
        middle.record()
        out.sum().backward()
        end.record()
        torch.cuda.synchronize()
        forward_ms.append(start.elapsed_time(middle))
        backward_ms.append(middle.elapsed_time(end))
        C.grad = None
    median = lambda values: sorted(values)[len(values) // 2]
    return {"fwd_ms": median(forward_ms), "bwd_ms": median(backward_ms),
            "peak_mib": (torch.cuda.max_memory_allocated() - base) / 2**20}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shapes", help="comma-separated BxNxM, e.g. 1x1024x1024,32x256x256")
    parser.add_argument("--min-function", default="softmin", choices=list(MIN_FUNCTIONS))
    parser.add_argument("--tile", type=int, help="tile size of the tiled kernels (default: 16)")
    parser.add_argument("--no-reference", action="store_true", help="skip the untiled reference kernel")
    parser.add_argument("--out", help="write the results as JSON")
    args = parser.parse_args()

    shapes = ([tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",")] if args.shapes
              else DEFAULT_SHAPES)
    if args.tile:
        TiledBackend.tile_size = args.tile
    implementations = {"tiled": TiledBackend}
    if not args.no_reference:
        implementations["untiled"] = untiled_backend()

    print(f"{torch.cuda.get_device_name()}, {args.min_function}, fwd + bwd (median), peak memory above C")
    results = []
    for B, N, M in shapes:
        repetitions = max(3, min(50, int(4e7 / (B * N * M))))
        row = {"B": B, "N": N, "M": M}
        line = f"B={B:5d} N={N:6d} M={M:6d}"
        for name, core in implementations.items():
            if name == "untiled" and min(N, M) > 1024:
                line += f" | {name}: {'(min(N, M) > 1024)':>34}"
                continue
            r = benchmark(core, B, N, M, MIN_FUNCTIONS[args.min_function], repetitions)
            row[name] = r
            line += f" | {name}: {r['fwd_ms']:8.2f} + {r['bwd_ms']:8.2f} ms {r['peak_mib']:7.0f} MiB"
            torch.cuda.empty_cache()
        if "untiled" in row:
            speedup = ((row["untiled"]["fwd_ms"] + row["untiled"]["bwd_ms"])
                       / (row["tiled"]["fwd_ms"] + row["tiled"]["bwd_ms"]))
            line += f" | speedup {speedup:5.1f}x"
        print(line, flush=True)
        results.append(row)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
