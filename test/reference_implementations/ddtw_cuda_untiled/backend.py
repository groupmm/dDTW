"""dDTW CUDA backend before the tiled kernels (commit 436fdda, ddtw 0.1.2), kept as a test reference.

One thread block per batch item computes the matrix anti-diagonal by anti-diagonal, one thread per cell, in
global memory (so min(N, M) <= 1024), and stores the local gradients K, G and GE for the backward pass.
test_cuda_backend.py checks that the current tiled kernels give bit-identical results for softmin and hardmin.
(smoothmin and sparsemin of this version suffer from float32 cancellation for long sequences, which the
current kernels fix, so they are compared with a float64 computation instead.)

The sources ddtw_cuda.cu and ddtw_extension.cpp are unmodified copies; this module builds them as a separate
extension, ddtw_cuda_untiled_ext.
"""

import sys
from pathlib import Path

import torch
from torch.autograd import Function

from ddtw._cuda_config import build_environment

_EXTENSION = None


def get_extension():
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    source_dir = Path(__file__).resolve().parent
    build_dir = (Path(sys.prefix) / "var" / "cache" / "ddtw" /
                 f"py{sys.version_info.major}{sys.version_info.minor}-torch{torch.__version__}-untiled-reference")
    build_dir.mkdir(parents=True, exist_ok=True)
    with build_environment() as cuda_home:
        from torch.utils import cpp_extension
        previous_home = cpp_extension.CUDA_HOME
        if cuda_home is not None:
            cpp_extension.CUDA_HOME = cuda_home
        try:
            _EXTENSION = cpp_extension.load(
                name="ddtw_cuda_untiled_ext",
                sources=[str(source_dir / "ddtw_extension.cpp"), str(source_dir / "ddtw_cuda.cu")],
                build_directory=str(build_dir),
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                verbose=False,
            )
        finally:
            cpp_extension.CUDA_HOME = previous_home
    return _EXTENSION


def _clear_debug_matrices(cls):
    cls.C_matrix = None
    cls.D_matrix = None
    cls.E_matrix = None
    cls.G_matrix = None
    cls.H_matrix = None
    cls.GE_matrix = None
    cls.C_start_matrix = None


def _min_func_id(min_function):
    return int(min_function)


class UntiledCudaBackend(Function):
    C_matrix = None
    D_matrix = None
    E_matrix = None
    G_matrix = None
    H_matrix = None
    GE_matrix = None
    C_start_matrix = None

    @staticmethod
    def forward(
        ctx,
        C,
        min_function,
        gamma,
        step_sizes,
        W,
        list_N,
        list_M,
        B_start,
        B_end,
        num_start_conditions,
        num_end_conditions,
        W_start,
        W_end,
        store_debug,
        partial_matching=False,  # unused: the frozen reference always searches its lists
    ):
        ext = get_extension()
        gamma_value = float(gamma.item())
        # this kernel reads step sizes, lengths and boundary conditions as int16; the front-end now passes int32
        step_sizes, list_N, list_M, B_start, B_end = (t.to(torch.int16)
                                                      for t in (step_sizes, list_N, list_M, B_start, B_end))
        step_sizes = step_sizes.to(C.device)  # this kernel needs them on the GPU; the front-end keeps them on the CPU

        cost_out, G, K, GE, D, C_start = ext.ddtw_forward(
            C,
            _min_func_id(min_function),
            gamma_value,
            step_sizes,
            W,
            list_N,
            list_M,
            B_start,
            B_end,
            num_start_conditions,
            num_end_conditions,
            W_start,
            W_end,
        )

        ctx.list_N = list_N
        ctx.list_M = list_M
        ctx.step_sizes = step_sizes
        ctx.store_debug = store_debug
        ctx.save_for_backward(G.detach(), K.detach(), GE.detach())

        if store_debug:
            UntiledCudaBackend.C_matrix = C.detach()
            UntiledCudaBackend.D_matrix = D.detach()
            UntiledCudaBackend.G_matrix = G.detach()
            UntiledCudaBackend.GE_matrix = GE.detach()
            UntiledCudaBackend.C_start_matrix = C_start.detach()
            UntiledCudaBackend.E_matrix = None
            UntiledCudaBackend.H_matrix = None
        else:
            _clear_debug_matrices(UntiledCudaBackend)

        return cost_out

    @staticmethod
    def backward(ctx, grad_output):
        ext = get_extension()
        G, K, GE = ctx.saved_tensors
        grad_C, E = ext.ddtw_backward(
            G,
            K,
            GE,
            grad_output,
            ctx.list_N,
            ctx.list_M,
            ctx.step_sizes,
        )

        if ctx.store_debug:
            UntiledCudaBackend.E_matrix = E.detach()
            UntiledCudaBackend.H_matrix = (E * G).detach()

        return (
            grad_C,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
