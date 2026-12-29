##################################################################################
#                                dDTW Toolbox                                    #
##################################################################################
#                                                                                #
# Authors: Johannes Zeitler and Meinard Müller, 2026                             #
#                                                                                #
# If you use this toolbox, please cite the accompanying paper:                   #
# Johannes Zeitler and Meinard Müller. dDTW: A Unified and Efficient Toolbox for #
#  Differentiable Sequence Alignment. Submitted 2026.                            #
#                                                                                #
# Code based on:                                                                 #
# Mehran Maghoumi et al. "DeepNAG: Deep Non-Adversarial Gesture Generation".     #
#  International Conference on Intelligent User Interfaces, 2021.                #
#  https://github.com/Maghoumi/pytorch-softdtw-cuda/                             #
##################################################################################


##################################################################################
# MIT License                                                                    #
#                                                                                #
# Copyright 2026 Johannes Zeitler and Meinard Müller                             #
#                                                                                #
# Permission is hereby granted, free of charge, to any person obtaining a copy   #
# of this software and associated documentation files (the "Software"), to deal  #
# in the Software without restriction, including without limitation the rights   #
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell      #
# copies of the Software, and to permit persons to whom the Software is          #
# furnished to do so, subject to the following conditions:                       #
#                                                                                #
# The above copyright notice and this permission notice shall be included in all #
# copies or substantial portions of the Software.                                #
#                                                                                #
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR     #
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,       #
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE    #
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER         #
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,  #
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE  #
# SOFTWARE.                                                                      #
##################################################################################

"""CUDA C++ extension backend for differentiable DTW.

The minimum-function implementations live in the CUDA extension sources under
``ddtw/backend/csrc``. This Python wrapper forwards the configured minimum
function id to the extension.
"""

import torch
from torch.autograd import Function

from .cpp_extension import get_extension


MINFUNC_SOFTMIN = 1
MINFUNC_SPARSEMIN = 2
MINFUNC_SMOOTHMIN = 3
MINFUNC_HARDMIN = 4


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


def compute_ctc_initialization(
    X,
    targets,
    list_N,
    list_M,
    global_step_weights,
    blank_penalty,
    blank_index,
):
    return get_extension().ctc_initialize(
        X,
        targets,
        list_N,
        list_M,
        global_step_weights,
        blank_penalty,
        blank_index,
    )


def compute_subseq_initialization(
    list_N,
    list_M,
    global_step_weights,
    N_max,
    M_max,
    sub_X,
    sub_Y,
    compensate_subseq,
):
    return get_extension().subseq_initialize(
        list_N,
        list_M,
        global_step_weights,
        N_max,
        M_max,
        sub_X,
        sub_Y,
        compensate_subseq,
    )


def _dense_from_keys(keys, values, shape, fill):
    """Dense [B, N, M] matrix from sparse boundary conditions (sorted keys n * M + m per batch item, as returned
    by the forward kernel). Of duplicate keys, the last one is used, as in the kernels."""
    B, N, M = shape
    out = torch.full((B * N * M,), fill, dtype=values.dtype, device=values.device)
    used = keys != torch.iinfo(torch.int64).max
    used[:, :-1] &= keys[:, :-1] != keys[:, 1:]
    flat = (torch.arange(B, device=keys.device)[:, None] * (N * M) + keys)[used]
    in_range = (flat >= 0) & (flat < B * N * M)
    out[flat[in_range]] = values[used][in_range]
    return out.view(B, N, M)


def _dense_boundary_matrices(C, start_keys, start_weights, end_keys, end_grads):
    """Dense C_start and GE matrices for store_debug (the kernels store boundary conditions sparsely)."""
    B = C.shape[0]
    start_values = C.reshape(B, -1).gather(1, start_keys.clamp(max=C[0].numel() - 1)) * start_weights
    C_start = _dense_from_keys(start_keys, start_values, C.shape, float("inf"))
    GE = _dense_from_keys(end_keys, end_grads, C.shape, 0.0)
    return C_start, GE


class _backend_CUDA_CPP(Function):
    # tiled wavefront with tiles of tile_size x tile_size cells (one block per tile). Whatever the tile size, the
    # chain of dependent wavefront steps is about 2 (N + M) long: larger tiles need fewer launches but give fewer
    # blocks per launch and more shared memory per block, smaller tiles the opposite. 16 is a middle value
    # (about 6 KB of shared memory with the default steps). Tiles whose shared memory exceeds 48 KB (large tiles or
    # steps) are halved. All tile sizes give bit-identical results.
    tile_size = 16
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
        partial_matching=False,
    ):
        ext = get_extension()
        ctx.min_func_id = _min_func_id(min_function)
        gamma_value = float(gamma.item())
        tile_size = int(_backend_CUDA_CPP.tile_size)
        ctx.tile_size = tile_size
        # the kernels need the step sizes on the host; copy once here, not again in backward
        step_sizes = step_sizes.cpu()

        cost_out, D, start_keys, start_weights, end_keys, end_grads, G = ext.ddtw_forward(
            C,
            ctx.min_func_id,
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
            tile_size,
            bool(store_debug),
            partial_matching,
        )

        ctx.partial_matching = partial_matching
        ctx.list_N = list_N
        ctx.list_M = list_M
        ctx.step_sizes = step_sizes
        ctx.store_debug = store_debug
        # the backward pass recomputes the local gradients from C, D and W
        ctx.gamma = gamma_value
        ctx.save_for_backward(C.detach(), D, W, start_keys, start_weights, end_keys, end_grads)

        if store_debug:
            ctx.G = G
            C_start, GE = _dense_boundary_matrices(C.detach(), start_keys, start_weights, end_keys, end_grads)
            _backend_CUDA_CPP.C_matrix = C.detach()
            _backend_CUDA_CPP.D_matrix = D.detach()
            _backend_CUDA_CPP.G_matrix = G.detach()
            _backend_CUDA_CPP.GE_matrix = GE.detach()
            _backend_CUDA_CPP.C_start_matrix = C_start.detach()
            _backend_CUDA_CPP.E_matrix = None
            _backend_CUDA_CPP.H_matrix = None
        else:
            _clear_debug_matrices(_backend_CUDA_CPP)

        return cost_out

    @staticmethod
    def backward(ctx, grad_output):
        ext = get_extension()
        C, D, W, start_keys, start_weights, end_keys, end_grads = ctx.saved_tensors
        grad_C, E = ext.ddtw_backward(
            C,
            D,
            W,
            ctx.min_func_id,
            ctx.gamma,
            start_keys,
            start_weights,
            end_keys,
            end_grads,
            grad_output,
            ctx.list_N,
            ctx.list_M,
            ctx.step_sizes,
            ctx.tile_size,
            bool(ctx.store_debug),
            ctx.partial_matching,
        )

        if ctx.store_debug:
            _backend_CUDA_CPP.E_matrix = E.detach()
            _backend_CUDA_CPP.H_matrix = (E * ctx.G).detach()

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
