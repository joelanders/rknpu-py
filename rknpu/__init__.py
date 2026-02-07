# SPDX-License-Identifier: GPL-3.0-or-later
"""Python driver for the RK3588 NPU (no closed-source blobs).

Quick start::

    import numpy as np
    from rknpu import Device
    from rknpu.compute import matmul_f32, prepare_weights_fp16

    with Device() as dev:
        K, N = 64, 32
        weights = np.random.randn(K, N).astype(np.float32)
        wbuf = prepare_weights_fp16(dev, weights, K, N)

        A = np.random.randn(4, K).astype(np.float32)
        C = matmul_f32(dev, A, wbuf, N)

        dev.free(wbuf)
"""
from .device import Device, Buffer, MEM_DEFAULT, MEM_TASK
from .layout import (
    feature_index, weight_index_fp16, weight_index_int8,
    weight_index_bf16, weight_index_int16,
)
from .regcmd import pad_m, patch_pc_chain, REGCMD_COUNT, REGCMD_COUNT_PPU, REGCMD_COUNT_EW
from .compute import (
    MatmulContext,
    matmul_f32,
    matmul_fp16,
    matmul_int8,
    matmul_bf16,
    matmul_int16,
    matmul_int8_requant,
    linear_f32,
    linear_npu_f32,
    elementwise_add_f32,
    elementwise_mul_f32,
    elementwise_sub_f32,
    elementwise_div_f32,
    elementwise_add_vec_f32,
    elementwise_mul_vec_f32,
    elementwise_sub_vec_f32,
    elementwise_div_vec_f32,
    scalar_mul_f32,
    tanh_f32,
    gelu_f32,
    gelu_npu_f32,
    silu_f32,
    sigmoid_f32,
    exp_f32,
    relu_f32,
    leaky_relu_f32,
    elu_f32,
    rms_norm_f32,
    layer_norm_f32,
    softmax_f32,
    softmax_npu_f32,
    prepare_weights_fp16,
    prepare_weights_bf16,
    prepare_weights_int16,
    conv2d_f32,
    conv2d_f32_mode6,
    prepare_conv2d_weights_fp16,
    pool_f32,
    sdpa_f32,
)
from .tiling import MTilingStrategy, NTilingStrategy, apply_pc_chaining, _compute_m_tile
from .jit import CapturedJit, CPURunner, NPURunner, ExecItem

__all__ = [
    "Device", "Buffer", "MEM_DEFAULT", "MEM_TASK",
    "feature_index", "weight_index_fp16", "weight_index_int8",
    "weight_index_bf16", "weight_index_int16",
    "pad_m", "patch_pc_chain",
    "MatmulContext",
    "matmul_f32", "matmul_fp16", "matmul_int8",
    "matmul_bf16", "matmul_int16", "matmul_int8_requant",
    "linear_f32", "linear_npu_f32",
    "elementwise_add_f32", "elementwise_mul_f32",
    "elementwise_sub_f32", "elementwise_div_f32",
    "elementwise_add_vec_f32", "elementwise_mul_vec_f32",
    "elementwise_sub_vec_f32", "elementwise_div_vec_f32",
    "scalar_mul_f32", "tanh_f32", "gelu_f32", "gelu_npu_f32",
    "silu_f32",
    "sigmoid_f32", "exp_f32", "relu_f32", "leaky_relu_f32", "elu_f32",
    "rms_norm_f32", "layer_norm_f32",
    "softmax_f32", "softmax_npu_f32",
    "prepare_weights_fp16", "prepare_weights_bf16", "prepare_weights_int16",
    "conv2d_f32", "conv2d_f32_mode6", "prepare_conv2d_weights_fp16",
    "pool_f32",
    "sdpa_f32",
    "CapturedJit", "CPURunner", "NPURunner", "ExecItem",
    "MTilingStrategy", "NTilingStrategy", "apply_pc_chaining", "_compute_m_tile",
]
