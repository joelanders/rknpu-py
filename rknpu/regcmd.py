# SPDX-License-Identifier: GPL-3.0-or-later
"""Layer 1: Register command generation for the RK3588 NPU.

Each task is a sequence of register commands (64 bits each) that configure
the NPU pipeline: CNA (convolution accelerator), CORE (MAC array), and
DPU (data processing unit).

Matrix multiplication is performed as a 1x1 direct convolution.

Ported from rknpu (GPL-3.0, Jasbir Matharu <jasjnuk@gmail.com>).
"""
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Task constants
# ---------------------------------------------------------------------------

REGCMD_COUNT = 112          # 64-bit register commands per CNA+DPU task
REGCFG_AMOUNT = 108         # data commands (kernel adds 4 extra)

REGCMD_COUNT_MODE6 = 130    # mode 6 Conv: CNA+CORE+DPU+DPU_RDMA+PC (sparse registers)
REGCFG_AMOUNT_MODE6 = 126   # data commands for mode 6 (kernel adds 4 extra)
TASK_ENABLE_MASK_MODE6 = 0x001D  # CNA + DPU + DPU_RDMA + PC (includes bit 4 for DPU_RDMA)
TASK_INT_MASK_MODE6 = 0x0300     # DPU group 0+1
TASK_INT_CLEAR_MODE6 = 0x1FFFF   # clear all

REGCMD_COUNT_CONT = 16      # continuation M-tile: 12 data + 4 PC tail
REGCFG_AMOUNT_CONT = 12     # data commands for continuation tile

TASK_ENABLE_MASK = 0x000D   # CNA + DPU + PC
TASK_INT_MASK = 0x0300      # DPU group 0+1
TASK_INT_CLEAR = 0x1FFFF    # clear all

REGCMD_COUNT_PPU = 32       # register commands per PPU task
REGCFG_AMOUNT_PPU = 26      # PPU data commands
TASK_PPU_ENABLE_MASK = 0x0060  # PPU + PPU_RDMA (bits 5,6)
TASK_PPU_INT_MASK = 0x0C00    # PPU done (bits 10,11)
TASK_PPU_INT_CLEAR = 0x1FFFF

REGCMD_COUNT_EW = 73        # register commands per DPU+DPU_RDMA elementwise task
REGCFG_AMOUNT_EW = 69       # data commands (kernel adds 4 extra)
TASK_EW_ENABLE_MASK = 0x0018  # DPU (bit 3) + DPU_RDMA (bit 4)
TASK_EW_INT_MASK = 0x0300     # DPU group 0+1
TASK_EW_INT_CLEAR = 0x1FFFF

# Hardware limits
NPU_MAX_N_PER_SUBMIT = 8192  # Max output channels (N) per single CNA+DPU task.
                              # Empirically verified: N_aligned=8192 PASS, 8208 FAIL.
                              # The 14-bit weight_kernels register can ENCODE up to
                              # 16383, but the hardware silently produces wrong results
                              # beyond 8192.  Software N-tiling is required for larger N.
NPU_CBUF_BANK_SIZE = 32768   # 32 KB per CBUF bank
NPU_CBUF_BANKS = 12          # 12 banks per core

# Register field limits
NPU_MAX_DPU_DIM = 8192      # 13-bit fields (0x1FFF): max dim when stored as dim-1
NPU_MAX_CNA_DIM = 2048      # 11-bit CNA datain height/width (0x7FF)

# EW-specific limits (probed empirically)
NPU_MAX_EW_WIDTH = 8176     # Max EW cube_w+1 dimension.  cube_w=8175 (C=8176) PASS,
                             # cube_w=8176 (C=8177) times out.  cube_c (channel dim)
                             # works up to 8192 — only cube_w has this lower limit.

# ---------------------------------------------------------------------------
# Hardware register offsets
# ---------------------------------------------------------------------------

# PC (Register File Fetch Unit)
PC_OPERATION_ENABLE = 0x0008
PC_BASE_ADDRESS = 0x0010
PC_REGISTER_AMOUNTS = 0x0014

# CNA (Convolution Neural-network Accelerator)
CNA_CONV_CON1 = 0x100C
CNA_CONV_CON2 = 0x1010
CNA_CONV_CON3 = 0x1014
CNA_DATA_SIZE0 = 0x1020
CNA_DATA_SIZE1 = 0x1024
CNA_DATA_SIZE2 = 0x1028
CNA_DATA_SIZE3 = 0x102C
CNA_WEIGHT_SIZE0 = 0x1030
CNA_WEIGHT_SIZE1 = 0x1034
CNA_WEIGHT_SIZE2 = 0x1038
CNA_CBUF_CON0 = 0x1040
CNA_CBUF_CON1 = 0x1044
CNA_CVT_CON0 = 0x104C
CNA_CVT_CON1 = 0x1050
CNA_CVT_CON2 = 0x1054
CNA_CVT_CON3 = 0x1058
CNA_CVT_CON4 = 0x105C
CNA_FC_CON0 = 0x1060
CNA_FC_CON1 = 0x1064
CNA_PAD_CON0 = 0x1068
CNA_FEATURE_DATA_ADDR = 0x1070
CNA_FC_CON2 = 0x1074
CNA_DMA_CON0 = 0x1078
CNA_DMA_CON1 = 0x107C
CNA_DMA_CON2 = 0x1080
CNA_FC_DATA_SIZE0 = 0x1084
CNA_FC_DATA_SIZE1 = 0x1088
CNA_DCOMP_CTRL = 0x1100
CNA_DCOMP_REGNUM = 0x1104
CNA_DCOMP_ADDR0 = 0x1110
CNA_DCOMP_AMOUNT = 0x1140
CNA_DCOMP_AMOUNT1 = 0x1144
CNA_DCOMP_AMOUNT2 = 0x1148
CNA_DCOMP_AMOUNT3 = 0x114C
CNA_DCOMP_AMOUNT4 = 0x1150
CNA_DCOMP_AMOUNT5 = 0x1154
CNA_DCOMP_AMOUNT6 = 0x1158
CNA_DCOMP_AMOUNT7 = 0x115C
CNA_DCOMP_AMOUNT8 = 0x1160
CNA_DCOMP_AMOUNT9 = 0x1164
CNA_DCOMP_AMOUNT10 = 0x1168
CNA_DCOMP_AMOUNT11 = 0x116C
CNA_DCOMP_AMOUNT12 = 0x1170
CNA_DCOMP_AMOUNT13 = 0x1174
CNA_DCOMP_AMOUNT14 = 0x1178
CNA_DCOMP_AMOUNT15 = 0x117C
CNA_CVT_CON5 = 0x1180
CNA_PAD_CON1 = 0x1184

# CORE (MAC Array)
CORE_MISC_CFG = 0x3010
CORE_DATAOUT_SIZE_0 = 0x3014
CORE_DATAOUT_SIZE_1 = 0x3018
CORE_CLIP_TRUNCATE = 0x301C
CORE_3030 = 0x3030

# DPU (Data Processing Unit)
DPU_S_POINTER = 0x4004
DPU_FEATURE_MODE_CFG = 0x400C
DPU_DATA_FORMAT = 0x4010
DPU_OFFSET_PEND = 0x4014
DPU_DST_BASE_ADD = 0x4020
DPU_DST_SURF_STRIDE = 0x4024
DPU_DATA_CUBE_WIDTH = 0x4030
DPU_DATA_CUBE_HEIGHT = 0x4034
DPU_DATA_CUBE_NOTCH = 0x4038
DPU_DATA_CUBE_CHANNEL = 0x403C
DPU_BS_CFG = 0x4040
DPU_BS_ALU_CFG = 0x4044
DPU_BS_MUL_CFG = 0x4048
DPU_BS_RELUX_CMP = 0x404C
DPU_BS_OW_CFG = 0x4050
DPU_BS_OW_OP = 0x4054
DPU_WDMA_SIZE_0 = 0x4058
DPU_WDMA_SIZE_1 = 0x405C
DPU_BN_CFG = 0x4060
DPU_BN_ALU_CFG = 0x4064
DPU_BN_MUL_CFG = 0x4068
DPU_BN_RELUX_CMP = 0x406C
DPU_EW_CFG = 0x4070
DPU_EW_CVT_OFFSET = 0x4074
DPU_EW_CVT_SCALE = 0x4078
DPU_EW_RELUX_CMP = 0x407C
DPU_OUT_CVT_OFFSET = 0x4080
DPU_OUT_CVT_SCALE = 0x4084
DPU_OUT_CVT_SHIFT = 0x4088
DPU_EW_OP_VALUE_0 = 0x4090
DPU_EW_OP_VALUE_1 = 0x4094
DPU_EW_OP_VALUE_2 = 0x4098
DPU_EW_OP_VALUE_3 = 0x409C
DPU_EW_OP_VALUE_4 = 0x40A0
DPU_EW_OP_VALUE_5 = 0x40A4
DPU_EW_OP_VALUE_6 = 0x40A8
DPU_EW_OP_VALUE_7 = 0x40AC
DPU_SURFACE_ADD = 0x40C0
DPU_40C4 = 0x40C4
DPU_LUT_ACCESS_CFG = 0x4100
DPU_LUT_ACCESS_DATA = 0x4104
DPU_LUT_CFG = 0x4108
DPU_LUT_INFO = 0x410C
DPU_LUT_LE_START = 0x4110
DPU_LUT_LE_END = 0x4114
DPU_LUT_LO_START = 0x4118
DPU_LUT_LO_END = 0x411C
DPU_LUT_LE_SLOPE_SCALE = 0x4120
DPU_LUT_LE_SLOPE_SHIFT = 0x4124
DPU_LUT_LO_SLOPE_SCALE = 0x4128
DPU_LUT_LO_SLOPE_SHIFT = 0x412C

# DPU_RDMA (DPU Read DMA — used for DPU-only elementwise ops)
DPU_RDMA_S_POINTER = 0x5004
DPU_RDMA_500C = 0x500C          # cube width (add mode)
DPU_RDMA_5010 = 0x5010          # cube height
DPU_RDMA_5014 = 0x5014          # cube channel
DPU_RDMA_SRC_A_ADDR = 0x5018    # source A DMA address
DPU_RDMA_501C = 0x501C
DPU_RDMA_5020 = 0x5020
DPU_RDMA_5028 = 0x5028
DPU_RDMA_502C = 0x502C
DPU_RDMA_5034 = 0x5034          # RDMA config / enable flags
DPU_RDMA_EW_SRC_ADDR = 0x5038   # EW operand (source B) DMA address
DPU_RDMA_EW_SURF_STRIDE = 0x5040  # EW surface stride
DPU_RDMA_LINE_STRIDE = 0x5044
DPU_RDMA_SURF_STRIDE = 0x5048
DPU_RDMA_504C = 0x504C
DPU_RDMA_5064 = 0x5064
DPU_RDMA_BURST_CFG = 0x5068
DPU_RDMA_506C = 0x506C

# PPU (Post Processing Unit)
PPU_S_POINTER = 0x6004
PPU_DATA_CUBE_IN_WIDTH = 0x600C
PPU_DATA_CUBE_IN_HEIGHT = 0x6010
PPU_DATA_CUBE_IN_CHANNEL = 0x6014
PPU_DATA_CUBE_OUT_WIDTH = 0x6018
PPU_DATA_CUBE_OUT_HEIGHT = 0x601C
PPU_DATA_CUBE_OUT_CHANNEL = 0x6020
PPU_OPERATION_MODE_CFG = 0x6024
PPU_POOLING_KERNEL_CFG = 0x6034
PPU_RECIP_KERNEL_WIDTH = 0x6038
PPU_RECIP_KERNEL_HEIGHT = 0x603C
PPU_POOLING_PADDING_CFG = 0x6040
PPU_PADDING_VALUE_1_CFG = 0x6044
PPU_PADDING_VALUE_2_CFG = 0x6048
PPU_DST_BASE_ADDR = 0x6070
PPU_DST_SURF_STRIDE = 0x607C
PPU_DATA_FORMAT = 0x6084
PPU_MISC_CTRL = 0x60DC

# PPU_RDMA (PPU Read DMA)
PPU_RDMA_S_POINTER = 0x7004
PPU_RDMA_CUBE_IN_WIDTH = 0x700C
PPU_RDMA_CUBE_IN_HEIGHT = 0x7010
PPU_RDMA_CUBE_IN_CHANNEL = 0x7014
PPU_RDMA_SRC_BASE_ADDR = 0x701C
PPU_RDMA_SRC_LINE_STRIDE = 0x7024
PPU_RDMA_SRC_SURF_STRIDE = 0x7028
PPU_RDMA_DATA_FORMAT = 0x7030

# ---------------------------------------------------------------------------
# Block IDs and op codes
# ---------------------------------------------------------------------------

BLOCK_PC = 0x0100
BLOCK_CNA = 0x0200
BLOCK_CORE = 0x0800
BLOCK_DPU = 0x1000
BLOCK_DPU_RDMA = 0x2000
BLOCK_PPU = 0x4000
BLOCK_PPU_RDMA = 0x8000

OP_01 = 0x01
OP_40 = 0x41       # bit 6 + bit 0
OP_ENABLE = 0x81   # bit 7 + bit 0

OP_REG_PC = BLOCK_PC | OP_01
OP_REG_CNA = BLOCK_CNA | OP_01
OP_REG_CORE = BLOCK_CORE | OP_01
OP_REG_DPU = BLOCK_DPU | OP_01
OP_REG_DPU_RDMA = BLOCK_DPU_RDMA | OP_01
OP_REG_PPU = BLOCK_PPU | OP_01
OP_REG_PPU_RDMA = BLOCK_PPU_RDMA | OP_01
OP_NONE = 0x0000

# PC_OPERATION_ENABLE flags
PC_ENABLE = 0x01
PC_ENABLE_CNA = 0x04
PC_ENABLE_DPU = 0x08
PC_ENABLE_DPU_RDMA = 0x10
PC_ENABLE_PPU = 0x10

# ---------------------------------------------------------------------------
# Precision codes
# ---------------------------------------------------------------------------

PREC_INT8 = 0
PREC_INT16 = 1
PREC_FLOAT16 = 2
PREC_BFLOAT16 = 3
PREC_INT32 = 4
PREC_FLOAT32 = 5

DIRECT_CONV = 0
# RKNN uses mode 6 for standard Conv (direct spatial convolution)
RKNN_CONV_MODE = 6

# ---------------------------------------------------------------------------
# Precision configuration
# ---------------------------------------------------------------------------


@dataclass
class PrecisionConfig:
    cna_precision: int
    out_precision: int
    elem_size: int      # bytes per element (2 for FP16, 1 for INT8)
    k_align: int        # K alignment (32 for FP16, 64 for INT8)
    n_align: int        # N alignment (16 for FP16, 32 for INT8)
    c2_divisor: int     # for data_entries (32 for FP16, 64 for INT8)
    core_qd_en: int     # quantize-disable (1 for FP16, 0 for INT8)
    size_e: int         # output element code (3=FP32, 7=INT32, 1=FP16)
    surf_multiplier: int  # 4 for FP32 out, 2 for FP16, 8 for INT32


PREC_FP16_CFG = PrecisionConfig(
    cna_precision=PREC_FLOAT16, out_precision=PREC_FLOAT32,
    elem_size=2, k_align=32, n_align=16, c2_divisor=32,
    core_qd_en=1, size_e=3, surf_multiplier=4,
)

PREC_I8_CFG = PrecisionConfig(
    cna_precision=PREC_INT8, out_precision=PREC_INT32,
    elem_size=1, k_align=64, n_align=32, c2_divisor=64,
    core_qd_en=0, size_e=7, surf_multiplier=8,
)

PREC_BF16_CFG = PrecisionConfig(
    cna_precision=PREC_BFLOAT16, out_precision=PREC_FLOAT32,
    elem_size=2, k_align=32, n_align=16, c2_divisor=32,
    core_qd_en=1, size_e=3, surf_multiplier=4,
)

PREC_INT16_CFG = PrecisionConfig(
    cna_precision=PREC_INT16, out_precision=PREC_FLOAT32,
    elem_size=2, k_align=32, n_align=16, c2_divisor=32,
    core_qd_en=1, size_e=3, surf_multiplier=4,
)

# ---------------------------------------------------------------------------
# Internal descriptors
# ---------------------------------------------------------------------------


@dataclass
class CnaDesc:
    conv_mode: int = 0
    in_precision: int = 0
    proc_precision: int = 0
    kernel_groups: int = 0
    feature_grains: int = 0
    conv_x_stride: int = 1
    conv_y_stride: int = 1
    datain_width: int = 0
    datain_height: int = 0
    datain_channel: int = 0
    dataout_width: int = 0
    dataout_height: int = 0
    dataout_atomics: int = 0
    weight_bytes: int = 0
    weight_bytes_per_kernel: int = 0
    weight_width: int = 1
    weight_height: int = 1
    weight_kernels: int = 0
    weight_bank: int = 0
    data_bank: int = 0
    data_entries: int = 0
    data_sign: int = 0
    cvt_type: int = 0
    cvt_bypass: int = 0
    cvt_scale0: int = 0
    cvt_scale1: int = 0
    cvt_scale2: int = 0
    cvt_scale3: int = 0
    cvt_offset0: int = 0
    cvt_offset1: int = 0
    cvt_offset2: int = 0
    cvt_offset3: int = 0
    cvt_truncate: int = 0
    fc_skip_en: int = 0
    data_offset: int = 0
    pad_left: int = 0
    pad_top: int = 0
    pad_right: int = 0
    pad_bottom: int = 0
    feature_base_addr: int = 0
    weight_offset: int = 0
    weight_burst_len: int = 0
    data_burst_len: int = 0
    line_stride: int = 0
    surf_stride: int = 0
    dma_width: int = 0
    dma_height: int = 0
    dma_channel: int = 0
    decompress_addr0: int = 0


@dataclass
class CoreDesc:
    proc_precision: int = 0
    qd_en: int = 0
    dataout_height: int = 0
    dataout_width: int = 0
    dataout_channel: int = 0
    clip_truncate: int = 0
    clip_round_type: int = 0


@dataclass
class DpuDesc:
    burst_len: int = 0
    conv_mode: int = 0
    output_mode: int = 0
    flying_mode: int = 0
    out_precision: int = 0
    in_precision: int = 0
    proc_precision: int = 0
    dst_base_addr: int = 0
    dst_surf_stride: int = 0
    width: int = 0
    height: int = 0
    channel: int = 0
    bs_bypass: int = 1
    bs_alu_bypass: int = 1
    bs_mul_bypass: int = 1
    bs_relu_bypass: int = 1
    od_bypass: int = 1
    size_e_2: int = 0
    size_e_1: int = 0
    size_e_0: int = 0
    channel_wdma: int = 0
    height_wdma: int = 0
    width_wdma: int = 0
    bn_relu_bypass: int = 1
    bn_mul_bypass: int = 1
    bn_alu_bypass: int = 1
    bn_bypass: int = 1
    ew_bypass: int = 1
    ew_op_bypass: int = 1
    ew_lut_bypass: int = 1
    ew_op_cvt_bypass: int = 1
    ew_relu_bypass: int = 1
    fp32tofp16_en: int = 0
    out_cvt_offset: int = 0
    out_cvt_scale: int = 1
    out_cvt_shift: int = 0
    out_cvt_type: int = 0
    surf_add: int = 0
    # BN stage fields (used for LUT pre-scaling in sigmoid/tanh fusion)
    bn_mul_cfg: int = 0
    bn_alu_cfg: int = 0
    # LUT configuration (used when ew_lut_bypass=0)
    lut_cfg: int = 0
    lut_info: int = 0
    lut_le_start: int = 0
    lut_le_end: int = 0
    lut_lo_start: int = 0
    lut_lo_end: int = 0
    lut_le_slope_scale: int = 0
    lut_le_slope_shift: int = 0
    lut_lo_slope_scale: int = 0
    lut_lo_slope_shift: int = 0
    # S_POINTER override (0x30 when DPU_RDMA is active for BS per-channel)
    s_pointer: int = 0x0E


# ---------------------------------------------------------------------------
# NPUOP encoding
# ---------------------------------------------------------------------------

def npuop(op, value, reg):
    """Encode a 64-bit NPU register command."""
    return (
        ((op & 0xFFFF) << 48)
        | ((value & 0xFFFFFFFF) << 16)
        | (reg & 0xFFFF)
    )


# ---------------------------------------------------------------------------
# Dimension helpers
# ---------------------------------------------------------------------------

def pad_m(M):
    """Pad M to the next multiple of 4 (NPU processes height in groups of 4)."""
    if M <= 1:
        return M
    return ((M + 3) // 4) * 4


def _align_up(val, align):
    return ((val + align - 1) // align) * align


# ---------------------------------------------------------------------------
# gen_cna_dpu_regcmds: fill all 112 register commands
# ---------------------------------------------------------------------------

def gen_cna_dpu_regcmds(ops, cna, core, dpu):
    """Write 112 register commands for CNA + CORE + DPU into *ops*.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT
    cna : CnaDesc
    core : CoreDesc
    dpu : DpuDesc
    """
    # ---- CNA preamble (ops[0..3]) ----
    v = ((cna.weight_bank & 0xF) << 4) | (cna.data_bank & 0xF)
    ops[0] = npuop(OP_REG_CNA, v, CNA_CBUF_CON0)
    ops[1] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM)
    ops[2] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL)
    v = ((cna.proc_precision & 0x7) << 7) | ((cna.in_precision & 0x7) << 4) | (cna.conv_mode & 0xF)
    ops[3] = npuop(OP_REG_CNA, v, CNA_CONV_CON1)

    # ---- DPU pointer (ops[4]) ----
    ops[4] = npuop(OP_REG_DPU, dpu.s_pointer, DPU_S_POINTER)

    # ---- CNA configuration (ops[5..52]) ----
    v = ((cna.proc_precision & 0x7) << 7) | ((cna.in_precision & 0x7) << 4) | (cna.conv_mode & 0xF)
    ops[5] = npuop(OP_REG_CNA, v, CNA_CONV_CON1)

    v = ((cna.kernel_groups & 0xFF) << 16) | ((cna.feature_grains & 0x3FF) << 4)
    ops[6] = npuop(OP_REG_CNA, v, CNA_CONV_CON2)

    v = ((cna.conv_y_stride & 0x7) << 3) | (cna.conv_x_stride & 0x7)
    ops[7] = npuop(OP_REG_CNA, v, CNA_CONV_CON3)

    v = ((cna.datain_width & 0x7FF) << 16) | (cna.datain_height & 0x7FF)
    ops[8] = npuop(OP_REG_CNA, v, CNA_DATA_SIZE0)

    v = (((cna.datain_channel - 1) & 0xFFFF) << 16) | (cna.datain_channel & 0xFFFF)
    ops[9] = npuop(OP_REG_CNA, v, CNA_DATA_SIZE1)

    ops[10] = npuop(OP_REG_CNA, cna.dataout_width & 0x7FF, CNA_DATA_SIZE2)
    ops[11] = npuop(OP_REG_CNA, cna.dataout_atomics & 0x3FFFF, CNA_DATA_SIZE3)
    ops[12] = npuop(OP_REG_CNA, cna.weight_bytes & 0xFFFFFFFF, CNA_WEIGHT_SIZE0)
    ops[13] = npuop(OP_REG_CNA, cna.weight_bytes_per_kernel & 0x7FFFF, CNA_WEIGHT_SIZE1)

    v = ((cna.weight_width & 0x1F) << 24) | ((cna.weight_height & 0x1F) << 16) | (cna.weight_kernels & 0x3FFF)
    ops[14] = npuop(OP_REG_CNA, v, CNA_WEIGHT_SIZE2)

    v = ((cna.weight_bank & 0xF) << 4) | (cna.data_bank & 0xF)
    ops[15] = npuop(OP_REG_CNA, v, CNA_CBUF_CON0)

    ops[16] = npuop(OP_REG_CNA, cna.data_entries & 0x1FFF, CNA_CBUF_CON1)

    v = (((cna.cvt_truncate & 0x3F) << 4)
         | ((cna.data_sign & 0x1) << 3)
         | ((cna.cvt_type & 0x1) << 1)
         | (cna.cvt_bypass & 0x1))
    ops[17] = npuop(OP_REG_CNA, v, CNA_CVT_CON0)

    ops[18] = npuop(OP_REG_CNA, ((cna.cvt_scale0 & 0xFFFF) << 16) | (cna.cvt_offset0 & 0xFFFF), CNA_CVT_CON1)
    ops[19] = npuop(OP_REG_CNA, ((cna.cvt_scale1 & 0xFFFF) << 16) | (cna.cvt_offset1 & 0xFFFF), CNA_CVT_CON2)
    ops[20] = npuop(OP_REG_CNA, ((cna.cvt_scale2 & 0xFFFF) << 16) | (cna.cvt_offset2 & 0xFFFF), CNA_CVT_CON3)
    ops[21] = npuop(OP_REG_CNA, ((cna.cvt_scale3 & 0xFFFF) << 16) | (cna.cvt_offset3 & 0xFFFF), CNA_CVT_CON4)

    ops[22] = npuop(OP_REG_CNA, cna.fc_skip_en & 0x1, CNA_FC_CON0)
    ops[23] = npuop(OP_REG_CNA, cna.data_offset & 0x1FFFF, CNA_FC_CON1)

    v = ((cna.pad_left & 0xF) << 4) | (cna.pad_top & 0xF)
    ops[24] = npuop(OP_REG_CNA, v, CNA_PAD_CON0)

    ops[25] = npuop(OP_REG_CNA, cna.feature_base_addr & 0xFFFFFFFF, CNA_FEATURE_DATA_ADDR)
    ops[26] = npuop(OP_REG_CNA, cna.weight_offset & 0x1FFFF, CNA_FC_CON2)

    v = ((cna.weight_burst_len & 0xF) << 16) | (cna.data_burst_len & 0xF)
    ops[27] = npuop(OP_REG_CNA, v, CNA_DMA_CON0)

    ops[28] = npuop(OP_REG_CNA, cna.line_stride & 0xFFFFFFF, CNA_DMA_CON1)
    ops[29] = npuop(OP_REG_CNA, cna.surf_stride & 0xFFFFFFF, CNA_DMA_CON2)

    v = ((cna.dma_width & 0x7FF) << 16) | (cna.dma_height & 0x7FF)
    ops[30] = npuop(OP_REG_CNA, v, CNA_FC_DATA_SIZE0)

    ops[31] = npuop(OP_REG_CNA, cna.dma_channel & 0xFFFF, CNA_FC_DATA_SIZE1)

    # Weight decompression (unused — all zeros)
    ops[32] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL)
    ops[33] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM)
    ops[34] = npuop(OP_REG_CNA, cna.decompress_addr0 & 0xFFFFFFFF, CNA_DCOMP_ADDR0)
    for i, reg in enumerate(range(CNA_DCOMP_AMOUNT, CNA_DCOMP_AMOUNT15 + 4, 4)):
        ops[35 + i] = npuop(OP_REG_CNA, 0, reg)
    ops[51] = npuop(OP_REG_CNA, 0, CNA_CVT_CON5)

    v = ((cna.pad_right & 0xF) << 4) | (cna.pad_bottom & 0xF)
    ops[52] = npuop(OP_REG_CNA, v, CNA_PAD_CON1)

    # ---- CORE configuration (ops[53..57]) ----
    v = ((core.proc_precision & 0x7) << 8) | (core.qd_en & 0x1)
    ops[53] = npuop(OP_REG_CORE, v, CORE_MISC_CFG)

    v = ((core.dataout_height & 0xFFFF) << 16) | (core.dataout_width & 0xFFFF)
    ops[54] = npuop(OP_REG_CORE, v, CORE_DATAOUT_SIZE_0)

    ops[55] = npuop(OP_REG_CORE, core.dataout_channel & 0xFFFF, CORE_DATAOUT_SIZE_1)
    v = ((core.clip_round_type & 0x1) << 6) | (core.clip_truncate & 0x1F)
    ops[56] = npuop(OP_REG_CORE, v, CORE_CLIP_TRUNCATE)
    ops[57] = npuop(OP_REG_CORE, 0, CORE_3030)

    # ---- DPU configuration (ops[58..107]) ----
    v = ((dpu.burst_len & 0xF) << 5) | ((dpu.conv_mode & 0x3) << 3) | ((dpu.output_mode & 0x3) << 1) | (dpu.flying_mode & 0x1)
    ops[58] = npuop(OP_REG_DPU, v, DPU_FEATURE_MODE_CFG)

    v = ((dpu.out_precision & 0x7) << 29) | ((dpu.in_precision & 0x7) << 26) | (dpu.proc_precision & 0x7)
    ops[59] = npuop(OP_REG_DPU, v, DPU_DATA_FORMAT)

    ops[60] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND)
    ops[61] = npuop(OP_REG_DPU, dpu.dst_base_addr & 0xFFFFFFFF, DPU_DST_BASE_ADD)

    ops[62] = npuop(OP_REG_DPU, (dpu.dst_surf_stride & 0xFFFFFFF) << 4, DPU_DST_SURF_STRIDE)

    ops[63] = npuop(OP_REG_DPU, dpu.width & 0x1FFF, DPU_DATA_CUBE_WIDTH)
    ops[64] = npuop(OP_REG_DPU, dpu.height & 0x1FFF, DPU_DATA_CUBE_HEIGHT)
    ops[65] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH)

    v = ((dpu.channel & 0x1FFF) << 16) | (dpu.channel & 0x1FFF)
    ops[66] = npuop(OP_REG_DPU, v, DPU_DATA_CUBE_CHANNEL)

    # BS (Batch Scale) — configurable for ReLU fusion
    v = ((dpu.bs_relu_bypass & 0x1) << 6) | ((dpu.bs_mul_bypass & 0x1) << 4) | ((dpu.bs_alu_bypass & 0x1) << 1) | (dpu.bs_bypass & 0x1)
    ops[67] = npuop(OP_REG_DPU, v, DPU_BS_CFG)
    ops[68] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG)
    ops[69] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG)
    ops[70] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP)

    v = ((dpu.size_e_2 & 0x7) << 8) | ((dpu.size_e_1 & 0x7) << 5) | ((dpu.size_e_0 & 0x7) << 2) | ((dpu.od_bypass & 0x1) << 1)
    ops[71] = npuop(OP_REG_DPU, v, DPU_BS_OW_CFG)
    ops[72] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP)

    ops[73] = npuop(OP_REG_DPU, dpu.channel_wdma & 0x1FFF, DPU_WDMA_SIZE_0)

    v = ((dpu.height_wdma & 0x1FFF) << 16) | (dpu.width_wdma & 0x1FFF)
    ops[74] = npuop(OP_REG_DPU, v, DPU_WDMA_SIZE_1)

    # BN (Batch Norm) — bypassed unless LUT activation is fused
    if dpu.bn_bypass:
        v = ((dpu.bn_relu_bypass & 0x1) << 6) | ((dpu.bn_mul_bypass & 0x1) << 4) | ((dpu.bn_alu_bypass & 0x1) << 1) | (dpu.bn_bypass & 0x1)
    else:
        # Active BN: use full 32-bit config (includes bit 17 for per-channel flag)
        v = ((dpu.bn_relu_bypass & 0x1) << 6) | ((dpu.bn_mul_bypass & 0x1) << 4) | ((dpu.bn_alu_bypass & 0x1) << 1) | (dpu.bn_bypass & 0x1)
        v |= 0x00020000  # bit 17: per-channel data format flag
    ops[75] = npuop(OP_REG_DPU, v, DPU_BN_CFG)
    ops[76] = npuop(OP_REG_DPU, dpu.bn_alu_cfg, DPU_BN_ALU_CFG)
    ops[77] = npuop(OP_REG_DPU, dpu.bn_mul_cfg, DPU_BN_MUL_CFG)
    ops[78] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP)

    # EW (Element-Wise) — all bypassed
    v = (
        ((dpu.ew_relu_bypass & 0x1) << 9) | ((dpu.ew_op_cvt_bypass & 0x1) << 8)
        | ((dpu.ew_lut_bypass & 0x1) << 7) | ((dpu.ew_op_bypass & 0x1) << 1)
        | (dpu.ew_bypass & 0x1)
    )
    ops[79] = npuop(OP_REG_DPU, v, DPU_EW_CFG)
    ops[80] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET)
    ops[81] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE)
    ops[82] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP)

    # Output conversion
    ops[83] = npuop(OP_REG_DPU, dpu.out_cvt_offset & 0xFFFFFFFF, DPU_OUT_CVT_OFFSET)
    v = ((dpu.fp32tofp16_en & 0x1) << 16) | (dpu.out_cvt_scale & 0xFFFF)
    ops[84] = npuop(OP_REG_DPU, v, DPU_OUT_CVT_SCALE)
    ops[85] = npuop(OP_REG_DPU, dpu.out_cvt_shift & 0xFFFF, DPU_OUT_CVT_SHIFT)

    # EW operand values (all zero)
    for i, reg in enumerate(range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4)):
        ops[86 + i] = npuop(OP_REG_DPU, 0, reg)

    ops[94] = npuop(OP_REG_DPU, (dpu.surf_add & 0xFFFFFFF) << 4, DPU_SURFACE_ADD)
    ops[95] = npuop(OP_REG_DPU, 0, DPU_40C4)

    # LUT configuration
    ops[96] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_CFG)
    ops[97] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_DATA)
    ops[98] = npuop(OP_REG_DPU, dpu.lut_cfg, DPU_LUT_CFG)
    ops[99] = npuop(OP_REG_DPU, dpu.lut_info, DPU_LUT_INFO)
    ops[100] = npuop(OP_REG_DPU, dpu.lut_le_start, DPU_LUT_LE_START)
    ops[101] = npuop(OP_REG_DPU, dpu.lut_le_end, DPU_LUT_LE_END)
    ops[102] = npuop(OP_REG_DPU, dpu.lut_lo_start, DPU_LUT_LO_START)
    ops[103] = npuop(OP_REG_DPU, dpu.lut_lo_end, DPU_LUT_LO_END)
    ops[104] = npuop(OP_REG_DPU, dpu.lut_le_slope_scale, DPU_LUT_LE_SLOPE_SCALE)
    ops[105] = npuop(OP_REG_DPU, dpu.lut_le_slope_shift, DPU_LUT_LE_SLOPE_SHIFT)
    ops[106] = npuop(OP_REG_DPU, dpu.lut_lo_slope_scale, DPU_LUT_LO_SLOPE_SCALE)
    ops[107] = npuop(OP_REG_DPU, dpu.lut_lo_slope_shift, DPU_LUT_LO_SLOPE_SHIFT)

    # ---- PC control tail (ops[108..111]) ----
    ops[108] = npuop(OP_NONE, 0, 0)
    ops[109] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS)
    ops[110] = npuop(OP_40, 0, 0)
    ops[111] = npuop(OP_ENABLE, PC_ENABLE_DPU | PC_ENABLE_CNA | PC_ENABLE, PC_OPERATION_ENABLE)


def patch_pc_chain(ops, next_dma_addr, next_n_cmds=REGCMD_COUNT):
    """Patch PC tail of a CNA+DPU task to chain to the next task.

    The PC_BASE_ADDRESS regcmd (ops[108]) directly updates the hardware's
    PC data fetch address — it must be an absolute DMA address.
    PC_REGISTER_AMOUNTS (ops[109]) encodes the command count as
    ``next_n_cmds // 2 - 1`` (matching kernel PC_DATA_AMOUNT formula).

    Parameters
    ----------
    ops : numpy uint64 array (length REGCMD_COUNT)
        Register commands for this task (already generated).
    next_dma_addr : int
        Absolute DMA address of the next task's regcmd blob.
    next_n_cmds : int
        Number of 64-bit register commands in the next task (default 112).
    """
    ops[108] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[109] = npuop(OP_REG_PC, next_n_cmds // 2 - 1, PC_REGISTER_AMOUNTS)


def patch_pc_chain_ew(ops, next_dma_addr, next_regcfg_amount=REGCFG_AMOUNT_EW):
    """Patch PC tail of a DPU-only EW task to chain to the next task.

    Same mechanism as :func:`patch_pc_chain` but for the 73-command EW
    regcmd format (PC tail at indices 69-70 instead of 108-109).

    Parameters
    ----------
    ops : numpy uint64 array (length REGCMD_COUNT_EW)
    next_dma_addr : int
        Absolute DMA address of the next task's regcmd blob.
    next_regcfg_amount : int
        ``regcfg_amount`` of the next task (default 69 for EW).
    """
    pc_amt = (next_regcfg_amount + 4 + 1) // 2 - 1
    ops[REGCFG_AMOUNT_EW] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[REGCFG_AMOUNT_EW + 1] = npuop(OP_REG_PC, pc_amt, PC_REGISTER_AMOUNTS)


# ---------------------------------------------------------------------------
# fill_matmul_descriptors
# ---------------------------------------------------------------------------

def fill_matmul_descriptors(M, K, N, input_dma, weights_dma, output_dma,
                            relu, pc):
    """Compute CNA/CORE/DPU descriptors for a matmul task.

    Returns ``(cna, core, dpu)`` or raises ``ValueError`` on CBUF overflow.
    """
    Mp = pad_m(M)

    cna = CnaDesc()
    cna.conv_mode = DIRECT_CONV
    cna.in_precision = pc.cna_precision
    cna.proc_precision = pc.cna_precision

    # feature_grains is encoded in 10 bits (& 0x3FF), max value 1023.
    # feature_grains = Mp + 1, so Mp must be <= 1022.
    # Use MatmulContext for larger M (it handles M-tiling internally).
    if Mp + 1 > 1023:
        raise ValueError(
            f"M_padded={Mp}: feature_grains={Mp+1} exceeds 10-bit register max "
            f"(1023). Use MatmulContext for M > 1020."
        )
    cna.feature_grains = Mp + 1
    cna.conv_x_stride = 1
    cna.conv_y_stride = 1
    cna.datain_width = 1
    cna.datain_height = Mp
    cna.datain_channel = K
    cna.dataout_width = 1
    cna.dataout_height = Mp
    cna.dataout_atomics = 1 * Mp
    cna.weight_width = 1
    cna.weight_height = 1
    cna.weight_kernels = N
    cna.weight_bytes_per_kernel = K * pc.elem_size
    cna.weight_bytes = cna.weight_bytes_per_kernel * N

    # CBUF bank allocation
    fd_bytes = Mp * K * pc.elem_size
    fd_banks = (fd_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    # Cap fd_banks at available banks (for large operations like Conv)
    # The NPU will handle tiling/streaming automatically
    if fd_banks > NPU_CBUF_BANKS - 1:
        fd_banks = NPU_CBUF_BANKS - 1
    if cna.weight_bytes_per_kernel > NPU_CBUF_BANK_SIZE:
        raise ValueError("Weight bytes per kernel exceeds one CBUF bank")
    weight_banks = NPU_CBUF_BANKS - fd_banks

    cna.weight_bank = weight_banks
    cna.data_bank = fd_banks

    # kernel_groups: how many weight passes
    weight_capacity = weight_banks * NPU_CBUF_BANK_SIZE
    kernels_per_group = weight_capacity // cna.weight_bytes_per_kernel
    if kernels_per_group == 0:
        raise ValueError("Zero kernels per group — N too large for CBUF")
    num_groups = (N + kernels_per_group - 1) // kernels_per_group
    cna.kernel_groups = num_groups - 1

    # Multi-pass double-buffering constraint
    if num_groups > 1:
        if 32 * K + NPU_CBUF_BANK_SIZE // 2 > weight_banks * NPU_CBUF_BANK_SIZE:
            raise ValueError("Multi-pass double-buffering constraint violated")

    cna.data_entries = (K + pc.c2_divisor - 1) // pc.c2_divisor
    cna.data_sign = 1
    cna.cvt_type = 1
    cna.cvt_bypass = 1
    cna.cvt_scale0 = 1
    cna.cvt_scale1 = 1
    cna.cvt_scale2 = 1
    cna.cvt_scale3 = 1
    cna.fc_skip_en = 0
    cna.feature_base_addr = input_dma
    cna.weight_burst_len = 0xF
    cna.data_burst_len = 0xF
    cna.line_stride = 1 * 4  # datain_width * 4
    surf = cna.line_stride * (Mp // 4 - 1)
    if surf < 0:
        surf += 1
    cna.surf_stride = surf
    cna.dma_width = 1
    cna.dma_height = Mp
    cna.dma_channel = K
    cna.decompress_addr0 = weights_dma

    core = CoreDesc()
    core.proc_precision = pc.cna_precision
    core.qd_en = pc.core_qd_en
    core.dataout_height = Mp - 1
    core.dataout_width = 0   # 1 - 1
    core.dataout_channel = N - 1

    dpu = DpuDesc()
    dpu.burst_len = 0xF
    dpu.conv_mode = DIRECT_CONV
    dpu.output_mode = 2
    dpu.out_precision = pc.out_precision
    dpu.in_precision = pc.cna_precision
    dpu.proc_precision = pc.cna_precision
    dpu.dst_base_addr = output_dma
    dpu.dst_surf_stride = Mp * 1  # dataout_height * dataout_width
    dpu.width = core.dataout_width
    dpu.height = core.dataout_height
    dpu.channel = core.dataout_channel

    dpu.bs_bypass = 0 if relu else 1
    dpu.bs_alu_bypass = 1
    dpu.bs_mul_bypass = 1
    dpu.bs_relu_bypass = 0 if relu else 1
    dpu.out_cvt_scale = 1

    dpu.size_e_2 = pc.size_e
    dpu.size_e_1 = pc.size_e
    dpu.size_e_0 = pc.size_e
    dpu.width_wdma = core.dataout_width
    dpu.height_wdma = core.dataout_height
    dpu.channel_wdma = core.dataout_channel
    dpu.surf_add = dpu.dst_surf_stride * pc.surf_multiplier

    return cna, core, dpu


# ---------------------------------------------------------------------------
# Public: gen_matmul_fp16 / gen_matmul_int8
# ---------------------------------------------------------------------------

def gen_matmul_fp16(ops, M, K, N, input_dma, weights_dma, output_dma,
                    fp16_output=False, relu=False, sigmoid=False,
                    cna_surf_stride=None, dst_surf_stride=None):
    """Generate 112 register commands for FP16 matmul.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT
    M, K, N : int
        Matmul dimensions (K should be aligned to 32).
    input_dma, weights_dma, output_dma : int
        DMA addresses.
    fp16_output : bool
        If True, output is FP16 instead of FP32.
    relu : bool
        Fuse ReLU activation.
    sigmoid : bool
        Fuse sigmoid activation via DPU LUT.  Requires prior LUT upload
        via :func:`gen_lut_upload` with sigmoid tables.  Implies fp16_output.
    cna_surf_stride : int or None
        Override CNA input surface stride (for reading tiles from a larger
        buffer).  If None, computed from M as usual.
    dst_surf_stride : int or None
        Override DPU output surface stride (for writing tiles into a larger
        buffer).  If None, computed from M as usual.
    """
    cna, core, dpu = fill_matmul_descriptors(
        M, K, N, input_dma, weights_dma, output_dma, relu, PREC_FP16_CFG,
    )
    if cna_surf_stride is not None:
        cna.surf_stride = cna_surf_stride
    if dst_surf_stride is not None:
        dpu.dst_surf_stride = dst_surf_stride
        dpu.surf_add = dst_surf_stride * PREC_FP16_CFG.surf_multiplier
    if sigmoid:
        fp16_output = True
        # Sigmoid LUT configuration — values from RKNN trace (probe_sigmoid)
        # BN pre-scales input for LUT domain mapping
        dpu.bn_bypass = 0
        dpu.bn_alu_bypass = 0
        dpu.bn_mul_bypass = 0
        dpu.bn_relu_bypass = 1
        dpu.bn_alu_cfg = 0x80000000
        dpu.bn_mul_cfg = 0x69120000
        # EW LUT active
        dpu.ew_bypass = 0
        dpu.ew_op_bypass = 1
        dpu.ew_lut_bypass = 0
        dpu.ew_op_cvt_bypass = 1
        dpu.ew_relu_bypass = 1
        # Output converter for sigmoid
        dpu.out_cvt_offset = 0x00000001
        dpu.out_cvt_shift = 0x0000F000
        # LUT params
        dpu.lut_cfg = 0x00000068
        dpu.lut_info = 0x00050500
        dpu.lut_le_start = 0xFFFFC000
        dpu.lut_lo_end = 0x00004000
        # S_POINTER must be 0x30 for sigmoid (from probe trace D_matmul_sigmoid)
        dpu.s_pointer = 0x30
    if fp16_output:
        dpu.out_precision = PREC_FLOAT16
        dpu.fp32tofp16_en = 1
        dpu.size_e_2 = 1
        dpu.size_e_1 = 1
        dpu.size_e_0 = 1
        dpu.surf_add = dpu.dst_surf_stride * 2
    gen_cna_dpu_regcmds(ops, cna, core, dpu)


def gen_matmul_continuation_fp16(ops, M, K, N, input_dma, weights_dma,
                                  output_dma, fp16_output=False,
                                  sigmoid=False):
    """Generate 16 register commands for a continuation M-tile (FP16).

    Continuation tiles reuse the CBUF weight partition from the preceding
    full tile via bit 13 of CNA_CBUF_CON0.  Only 12 registers are set
    (plus 4 PC tail = 16 total).  The remaining hardware register state
    persists from the prior PC-chained task.

    Must be PC-chained after a ``gen_matmul_fp16`` task with identical
    K, N, weight, precision, and stride-override settings.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT_CONT (16)
    M : int
        Tile height (must match the M_tile used for all tiles).
    K : int
        Inner dimension (already aligned to 32).
    N : int
        Output channels (already aligned to 16).
    input_dma : int
        DMA address for this tile's input data.
    weights_dma : int
        DMA address for weights (same for all tiles).
    output_dma : int
        DMA address for this tile's output data.
    fp16_output : bool
        Must match the preceding full tile.
    sigmoid : bool
        Must match the preceding full tile.
    """
    pc = PREC_FP16_CFG
    Mp = pad_m(M)

    # Bank allocation (same logic as fill_matmul_descriptors)
    fd_bytes = Mp * K * pc.elem_size
    fd_banks = (fd_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if fd_banks > NPU_CBUF_BANKS - 1:
        fd_banks = NPU_CBUF_BANKS - 1
    weight_banks = NPU_CBUF_BANKS - fd_banks

    # 0: CNA_CBUF_CON0 — bit 13 (0x2000) = reuse CBUF weights
    v = ((weight_banks & 0xF) << 4) | (fd_banks & 0xF) | 0x2000
    ops[0] = npuop(OP_REG_CNA, v, CNA_CBUF_CON0)

    # 1: CNA_DCOMP_REGNUM
    ops[1] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM)

    # 2: CNA_DCOMP_CTRL
    ops[2] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL)

    # 3: CNA_CONV_CON1 — precision + mode
    v = ((pc.cna_precision & 0x7) << 7) | ((pc.cna_precision & 0x7) << 4) | DIRECT_CONV
    ops[3] = npuop(OP_REG_CNA, v, CNA_CONV_CON1)

    # 4: DPU_S_POINTER
    s_pointer = 0x30 if sigmoid else 0x0E
    ops[4] = npuop(OP_REG_DPU, s_pointer, DPU_S_POINTER)

    # 5: CNA_FEATURE_DATA_ADDR — input DMA (varies per tile)
    ops[5] = npuop(OP_REG_CNA, input_dma & 0xFFFFFFFF, CNA_FEATURE_DATA_ADDR)

    # 6: CNA_FC_DATA_SIZE0 — (dma_width << 16) | dma_height
    ops[6] = npuop(OP_REG_CNA, ((1 & 0x7FF) << 16) | (Mp & 0x7FF), CNA_FC_DATA_SIZE0)

    # 7: CNA_FC_DATA_SIZE1 — dma_channel
    ops[7] = npuop(OP_REG_CNA, K & 0xFFFF, CNA_FC_DATA_SIZE1)

    # 8: CNA_DCOMP_ADDR0 — weight DMA address
    ops[8] = npuop(OP_REG_CNA, weights_dma & 0xFFFFFFFF, CNA_DCOMP_ADDR0)

    # 9: DPU_DST_BASE_ADD — output DMA (varies per tile)
    ops[9] = npuop(OP_REG_DPU, output_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD)

    # 10: DPU_WDMA_SIZE_0 — channel_wdma = N-1
    ops[10] = npuop(OP_REG_DPU, (N - 1) & 0x1FFF, DPU_WDMA_SIZE_0)

    # 11: DPU_WDMA_SIZE_1 — ((height_wdma << 16) | width_wdma)
    v = (((Mp - 1) & 0x1FFF) << 16) | (0 & 0x1FFF)
    ops[11] = npuop(OP_REG_DPU, v, DPU_WDMA_SIZE_1)

    # PC tail (12-15)
    ops[12] = npuop(OP_NONE, 0, 0)
    ops[13] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS)
    ops[14] = npuop(OP_40, 0, 0)
    ops[15] = npuop(OP_ENABLE, PC_ENABLE_DPU | PC_ENABLE_CNA | PC_ENABLE,
                    PC_OPERATION_ENABLE)


def patch_pc_chain_cont(ops, next_dma_addr, next_regcfg_amount=REGCFG_AMOUNT_CONT):
    """Patch PC tail of a continuation tile to chain to the next task.

    Parameters
    ----------
    ops : numpy uint64 array (length REGCMD_COUNT_CONT)
    next_dma_addr : int
        Absolute DMA address of the next task's regcmd blob.
    next_regcfg_amount : int
        ``regcfg_amount`` of the next task.
    """
    pc_amt = (next_regcfg_amount + 4 + 1) // 2 - 1
    ops[REGCFG_AMOUNT_CONT] = npuop(
        OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[REGCFG_AMOUNT_CONT + 1] = npuop(
        OP_REG_PC, pc_amt, PC_REGISTER_AMOUNTS)


def gen_matmul_int8(ops, M, K, N, input_dma, weights_dma, output_dma,
                    relu=False):
    """Generate 112 register commands for INT8 matmul.

    Output is always INT32.  Zero-point subtraction is handled in software
    (the CNA input converter does not appear to function for INT8 on this
    hardware — both bypass=0 and bypass=1 produce identical results).
    """
    cna, core, dpu = fill_matmul_descriptors(
        M, K, N, input_dma, weights_dma, output_dma, relu, PREC_I8_CFG,
    )
    gen_cna_dpu_regcmds(ops, cna, core, dpu)


def gen_matmul_bf16(ops, M, K, N, input_dma, weights_dma, output_dma,
                    fp16_output=False, relu=False):
    """Generate 112 register commands for BF16 matmul.

    BF16 x BF16 -> FP32 (or BF16 if fp16_output=True).

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT
    M, K, N : int
        Matmul dimensions (K should be aligned to 32).
    fp16_output : bool
        If True, output is BF16 instead of FP32.
    relu : bool
        Fuse ReLU activation.
    """
    cna, core, dpu = fill_matmul_descriptors(
        M, K, N, input_dma, weights_dma, output_dma, relu, PREC_BF16_CFG,
    )
    if fp16_output:
        dpu.out_precision = PREC_BFLOAT16
        dpu.fp32tofp16_en = 1
        dpu.size_e_2 = 1
        dpu.size_e_1 = 1
        dpu.size_e_0 = 1
        dpu.surf_add = dpu.dst_surf_stride * 2
    gen_cna_dpu_regcmds(ops, cna, core, dpu)


def gen_matmul_int16(ops, M, K, N, input_dma, weights_dma, output_dma,
                     relu=False):
    """Generate 112 register commands for INT16 matmul.

    INT16 x INT16 -> INT32.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT
    M, K, N : int
        Matmul dimensions (K should be aligned to 32).
    relu : bool
        Fuse ReLU activation.
    """
    cna, core, dpu = fill_matmul_descriptors(
        M, K, N, input_dma, weights_dma, output_dma, relu, PREC_INT16_CFG,
    )
    gen_cna_dpu_regcmds(ops, cna, core, dpu)


def gen_matmul_int8_requant(ops, M, K, N, input_dma, weights_dma, output_dma,
                            truncate=0, round_type=0,
                            out_offset=0, out_scale=1, out_shift=0,
                            relu=False):
    """Generate 112 register commands for INT8 matmul with INT8 output requantization.

    NOTE: This function is currently unused — matmul_int8_requant() uses the
    tested matmul_int8 path (INT32 output) with CPU-side requantization.
    Kept for future use once INT8 output surface configuration is validated
    with codebook traces.

    The full pipeline is:
    INT8 input x INT8 weight -> INT32 accumulator
    -> clip_truncate (right-shift by *truncate* bits)
    -> DPU out_cvt (offset/scale/shift)
    -> INT8 output

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT
    truncate : int
        5-bit right-shift applied to the INT32 accumulator (0-31).
    round_type : int
        Rounding mode for truncation (0=truncate, 1=round).
    out_offset : int
        Output converter offset (signed 32-bit).
    out_scale : int
        Output converter scale (16-bit unsigned).
    out_shift : int
        Output converter right-shift (6-bit).
    relu : bool
        Fuse ReLU activation.
    """
    cna, core, dpu = fill_matmul_descriptors(
        M, K, N, input_dma, weights_dma, output_dma, relu, PREC_I8_CFG,
    )
    # Override output to INT8
    dpu.out_precision = PREC_INT8
    dpu.size_e_2 = 0
    dpu.size_e_1 = 0
    dpu.size_e_0 = 0
    dpu.surf_add = dpu.dst_surf_stride * 1

    # CORE clip_truncate
    core.clip_truncate = truncate & 0x1F
    core.clip_round_type = round_type & 0x1

    # DPU output converter
    dpu.out_cvt_offset = out_offset
    dpu.out_cvt_scale = out_scale
    dpu.out_cvt_shift = out_shift

    # NOTE: CNA input converter for zero-point does not function for INT8
    # on this hardware (both bypass=0 and bypass=1 produce identical results).
    # Zero-point is handled in software by matmul_int8 / matmul_int8_requant.

    gen_cna_dpu_regcmds(ops, cna, core, dpu)


# ---------------------------------------------------------------------------
# Public: gen_conv_fp16 / gen_conv_int8
# ---------------------------------------------------------------------------

def gen_conv_fp16(ops, M, K, N, input_dma, weights_dma, output_dma,
                  fp16_output=False, relu=False):
    """Generate 112 register commands for FP16 conv (via im2col+matmul path).

    Conv2d is flattened to matmul: M = H_out*W_out, K = C*kH*kW (aligned).
    Uses DIRECT_CONV (mode 0) since input is already im2col'd.
    For direct spatial convolution, use gen_conv_fp16_mode6 instead.
    """
    cna, core, dpu = fill_matmul_descriptors(
        M, K, N, input_dma, weights_dma, output_dma, relu, PREC_FP16_CFG,
    )
    if fp16_output:
        dpu.out_precision = PREC_FLOAT16
        dpu.fp32tofp16_en = 1
        dpu.size_e_2 = 1
        dpu.size_e_1 = 1
        dpu.size_e_0 = 1
        dpu.surf_add = dpu.dst_surf_stride * 2
    gen_cna_dpu_regcmds(ops, cna, core, dpu)


def gen_conv_int8(ops, M, K, N, input_dma, weights_dma, output_dma,
                  relu=False):
    """Generate 112 register commands for INT8 conv (via matmul path)."""
    cna, core, dpu = fill_matmul_descriptors(
        M, K, N, input_dma, weights_dma, output_dma, relu, PREC_I8_CFG,
    )
    gen_cna_dpu_regcmds(ops, cna, core, dpu)


def gen_conv_fp16_mode6(ops, M, K, N, input_dma, weights_dma, output_dma,
                        kH, kW, stride, H_out, W_out, H_in=32, W_in=32,
                        rdma_dma=None, fp16_output=False, relu=False):
    """Generate register commands for FP16 conv using RKNN's mode 6.

    Mode 6 is the direct spatial convolution path used by RKNN.  Register
    formulas were decoded by comparing 5 conv traces with varying kH, kW,
    N, and stride (all with C=3, H_in=W_in=32).

    Parameters
    ----------
    M : int  — H_out * W_out
    K : int  — C_aligned * kH * kW (aligned to 32)
    N : int  — output channels
    input_dma, weights_dma, output_dma : int  — DMA addresses
    kH, kW : int  — kernel size
    stride : int  — stride (both H and W)
    H_out, W_out : int  — output spatial dims
    H_in, W_in : int  — input spatial dims (default 32)
    """
    import math
    N_aligned = _align_up(N, 16)
    M_padded = pad_m(M)

    # Decoded formulas (verified against 5 RKNN traces)
    conv_con2 = 0x200 | (math.ceil(kH / stride) << 4)
    conv_con3 = 9 * stride
    data_size0 = (H_in << 16) | (H_in - stride + 1 if stride > 1 else H_in)
    cbuf_con1 = W_in * (W_in - stride + 1)

    # CNA registers
    ops[0] = npuop(0x0201, 0x000000b1, 0x1040)           # CBUF_CON0
    ops[1] = npuop(0x0201, 0x00000000, 0x1104)           # DCOMP_REGNUM
    ops[2] = npuop(0x0201, 0x00000000, 0x1100)           # DCOMP_CTRL
    ops[3] = npuop(0x0201, 0x6000a120, 0x100c)           # CONV_CON1 (constant for C_aligned=32)
    ops[4] = npuop(0x1001, 0x0000000e, 0x4004)           # DPU S_POINTER
    ops[5] = npuop(0x2001, 0x0000000e, 0x5004)           # DPU_RDMA S_POINTER
    ops[6] = npuop(0x0201, 0x6000a120, 0x100c)           # CONV_CON1 repeat
    ops[7] = npuop(0x0201, conv_con2, 0x1010)             # CONV_CON2
    ops[8] = npuop(0x0201, conv_con3, 0x1014)             # CONV_CON3
    ops[9] = npuop(0x0201, data_size0, 0x1020)            # DATA_SIZE0
    ops[10] = npuop(0x0201, 0x00020008, 0x1024)           # DATA_SIZE1 (constant for C_aligned=32)
    ops[11] = npuop(0x0201, H_out, 0x1028)                # DATA_SIZE2
    ops[12] = npuop(0x0201, M, 0x102c)                    # DATA_SIZE3
    ops[13] = npuop(0x0201, N * K // 2, 0x1030)           # WEIGHT_SIZE0
    ops[14] = npuop(0x0201, K // 2, 0x1034)               # WEIGHT_SIZE1
    ops[15] = npuop(0x0201, (kH << 24) | (kW << 16) | N, 0x1038)  # WEIGHT_SIZE2
    ops[16] = npuop(0x0201, 0x000000b1, 0x1040)           # CBUF_CON0 repeat
    ops[17] = npuop(0x0201, cbuf_con1, 0x1044)            # CBUF_CON1
    ops[18] = npuop(0x0201, 0x0000000b, 0x104c)           # CVT_CON0
    ops[19] = npuop(0x0201, 0x00010000, 0x1050)
    ops[20] = npuop(0x0201, 0x00010000, 0x1054)
    ops[21] = npuop(0x0201, 0x00010000, 0x1058)
    ops[22] = npuop(0x0201, 0x00010000, 0x105c)
    ops[23] = npuop(0x0201, 0x00000000, 0x1060)
    ops[24] = npuop(0x0201, 0x00000000, 0x1064)
    ops[25] = npuop(0x0201, 0x00000000, 0x1068)
    ops[26] = npuop(0x0201, input_dma & 0xFFFFFFFF, 0x1070)   # FEATURE_DATA_ADDR
    ops[27] = npuop(0x0201, 0x00000000, 0x1074)
    ops[28] = npuop(0x0201, 0x000f000f, 0x1078)
    ops[29] = npuop(0x0201, 0x00000020, 0x107c)
    ops[30] = npuop(0x0201, 0x000003e0, 0x1080)
    ops[31] = npuop(0x0201, data_size0, 0x1084)            # mirrors DATA_SIZE0
    ops[32] = npuop(0x0201, 0x00000008, 0x1088)
    ops[33] = npuop(0x0201, 0x00000000, 0x1100)           # DCOMP_CTRL repeat
    ops[34] = npuop(0x0201, 0x00000000, 0x1104)           # DCOMP_REGNUM repeat
    ops[35] = npuop(0x0201, weights_dma & 0xFFFFFFFF, 0x1110)  # WEIGHT_ADDR (same reg as mode 0)
    ops[36] = npuop(0x0201, 0x00000000, 0x1140)
    ops[37] = npuop(0x0201, 0x00000000, 0x1144)
    ops[38] = npuop(0x0201, 0x00000000, 0x1148)
    ops[39] = npuop(0x0201, 0x00000000, 0x114c)
    ops[40] = npuop(0x0201, 0x00000000, 0x1150)
    ops[41] = npuop(0x0201, 0x00000000, 0x1154)
    ops[42] = npuop(0x0201, 0x00000000, 0x1158)
    ops[43] = npuop(0x0201, 0x00000000, 0x115c)
    ops[44] = npuop(0x0201, 0x00000000, 0x1160)
    ops[45] = npuop(0x0201, 0x00000000, 0x1164)
    ops[46] = npuop(0x0201, 0x00000000, 0x1168)
    ops[47] = npuop(0x0201, 0x00000000, 0x116c)
    ops[48] = npuop(0x0201, 0x00000000, 0x1170)
    ops[49] = npuop(0x0201, 0x00000000, 0x1174)
    ops[50] = npuop(0x0201, 0x00000000, 0x1178)
    ops[51] = npuop(0x0201, 0x00000000, 0x117c)
    ops[52] = npuop(0x0201, 0x00000000, 0x1180)
    ops[53] = npuop(0x0201, 0x00000000, 0x1184)

    # CORE registers
    ops[54] = npuop(0x0801, 0x00000200, 0x3010)
    ops[55] = npuop(0x0801, ((H_out - 1) << 16) | (H_out - 1), 0x3014)
    ops[56] = npuop(0x0801, N_aligned - 1, 0x3018)
    ops[57] = npuop(0x0801, 0x00000000, 0x301c)
    ops[58] = npuop(0x0801, 0x00000000, 0x3030)

    # DPU registers
    ops[59] = npuop(0x1001, 0x000001e4, 0x400c)
    ops[60] = npuop(0x1001, 0x48000002, 0x4010)
    ops[61] = npuop(0x1001, 0x00000000, 0x4014)
    ops[62] = npuop(0x1001, output_dma & 0xFFFFFFFF, 0x4020)  # DPU_DST_BASE_ADD
    ops[63] = npuop(0x1001, M_padded * 16, 0x4024)         # DPU output stride
    ops[64] = npuop(0x1001, W_out - 1, 0x4030)             # COL_O_THD
    ops[65] = npuop(0x1001, H_out - 1, 0x4034)             # ROW_O_THD
    ops[66] = npuop(0x1001, 0x00000000, 0x4038)
    ops[67] = npuop(0x1001, ((N - 1) << 16) | (N_aligned - 1), 0x403c)
    ops[68] = npuop(0x1001, 0x00020150, 0x4040)
    ops[69] = npuop(0x1001, 0x00000000, 0x4044)
    ops[70] = npuop(0x1001, 0x00000000, 0x4048)
    ops[71] = npuop(0x1001, 0x00000000, 0x404c)
    ops[72] = npuop(0x1001, 0x00000126, 0x4050)            # constant (not fully decoded)
    ops[73] = npuop(0x1001, 0x00000000, 0x4054)
    ops[74] = npuop(0x1001, N_aligned - 1, 0x4058)
    ops[75] = npuop(0x1001, ((H_out - 1) << 16) | (H_out - 1), 0x405c)
    ops[76] = npuop(0x1001, 0x00000053, 0x4060)
    ops[77] = npuop(0x1001, 0x00000000, 0x4064)
    ops[78] = npuop(0x1001, 0x00000000, 0x4068)
    ops[79] = npuop(0x1001, 0x00000000, 0x406c)
    ops[80] = npuop(0x1001, 0x00000383, 0x4070)            # constant across traces
    ops[81] = npuop(0x1001, 0x00000000, 0x4074)
    ops[82] = npuop(0x1001, 0x00000001, 0x4078)
    ops[83] = npuop(0x1001, 0x00000000, 0x407c)
    ops[84] = npuop(0x1001, 0x00000000, 0x4080)
    ops[85] = npuop(0x1001, 0x00010001, 0x4084)               # DPU_OUT_CVT_SCALE: fp32tofp16_en=1, scale=1
    ops[86] = npuop(0x1001, 0x00000000, 0x4088)
    ops[87] = npuop(0x1001, 0x00000000, 0x4090)
    ops[88] = npuop(0x1001, 0x00000000, 0x4094)
    ops[89] = npuop(0x1001, 0x00000000, 0x4098)
    ops[90] = npuop(0x1001, 0x00000000, 0x409c)
    ops[91] = npuop(0x1001, 0x00000000, 0x40a0)
    ops[92] = npuop(0x1001, 0x00000000, 0x40a4)
    ops[93] = npuop(0x1001, 0x00000000, 0x40a8)
    ops[94] = npuop(0x1001, 0x00000000, 0x40ac)
    ops[95] = npuop(0x1001, M_padded * 32, 0x40c0)         # C_aligned=32 for now
    ops[96] = npuop(0x1001, 0x00000000, 0x40c4)
    ops[97] = npuop(0x1001, 0x00000000, 0x4100)
    ops[98] = npuop(0x1001, 0x00000000, 0x4104)
    ops[99] = npuop(0x1001, 0x00000000, 0x4108)
    ops[100] = npuop(0x1001, 0x00000000, 0x410c)
    ops[101] = npuop(0x1001, 0x00000000, 0x4110)
    ops[102] = npuop(0x1001, 0x00000000, 0x4114)
    ops[103] = npuop(0x1001, 0x00000000, 0x4118)
    ops[104] = npuop(0x1001, 0x00000000, 0x411c)
    ops[105] = npuop(0x1001, 0x00000000, 0x4120)
    ops[106] = npuop(0x1001, 0x00000000, 0x4124)
    ops[107] = npuop(0x1001, 0x00000000, 0x4128)
    ops[108] = npuop(0x1001, 0x00000000, 0x412c)

    # DPU_RDMA registers
    ops[109] = npuop(0x2001, W_out - 1, 0x500c)
    ops[110] = npuop(0x2001, H_out - 1, 0x5010)
    ops[111] = npuop(0x2001, N_aligned - 1, 0x5014)
    ops[112] = npuop(0x2001, 0x00000000, 0x5018)
    ops[113] = npuop(0x2001, 0x00000002, 0x501c)
    # DPU_RDMA source address + strides — RKNN patches these at runtime.
    # Without a valid DMA address here the pipeline hangs.
    _rdma = (rdma_dma if rdma_dma is not None else output_dma) & 0xFFFFFFFF
    ops[114] = npuop(0x2001, _rdma, 0x5020)
    ops[115] = npuop(0x2001, M_padded * 16, 0x5028)    # line stride (match DPU output)
    ops[116] = npuop(0x2001, M_padded * 16, 0x502c)    # surf stride
    ops[117] = npuop(0x2001, 0x00000001, 0x5034)
    ops[118] = npuop(0x2001, 0x00000000, 0x5038)
    ops[119] = npuop(0x2001, 0x00000000, 0x5040)
    ops[120] = npuop(0x2001, 0x00017850, 0x5044)
    ops[121] = npuop(0x2001, 0x00000000, 0x5048)
    ops[122] = npuop(0x2001, 0x00000000, 0x504c)
    ops[123] = npuop(0x2001, 0x00000000, 0x5064)
    ops[124] = npuop(0x2001, 0x01010101, 0x5068)
    ops[125] = npuop(0x2001, 0x00000000, 0x506c)

    # PC control tail
    ops[126] = npuop(0x0000, 0x00000000, 0x0000)          # OP_NONE
    ops[127] = npuop(0x0101, 0x00000000, 0x0014)          # PC_REGISTER_AMOUNTS
    ops[128] = npuop(0x0041, 0x00000000, 0x0000)          # OP_40
    ops[129] = npuop(0x0081, 0x0000001d, 0x0008)          # OP_ENABLE


# ---------------------------------------------------------------------------
# Public: gen_pool (PPU standalone)
# ---------------------------------------------------------------------------

def gen_pool(ops, H, W, C, kH, kW, stride_h, stride_w,
             pad_top, pad_bottom, pad_left, pad_right,
             method, input_dma, output_dma, precision=PREC_FLOAT16):
    """Generate register commands for standalone PPU pooling.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT_PPU
    method : int
        0=avg, 1=max, 2=min.
    precision : int
        PREC_FLOAT16 or PREC_INT8.
    """
    if stride_h < 1 or stride_w < 1:
        raise ValueError(f"Strides must be >= 1, got stride_h={stride_h}, stride_w={stride_w}")
    if kH < 1 or kW < 1:
        raise ValueError(f"Kernel dims must be >= 1, got kH={kH}, kW={kW}")
    H_out = (H + pad_top + pad_bottom - kH) // stride_h + 1
    W_out = (W + pad_left + pad_right - kW) // stride_w + 1
    if H_out < 1 or W_out < 1:
        raise ValueError(f"Pool output dims must be >= 1, got H_out={H_out}, W_out={W_out}")
    if C > NPU_MAX_DPU_DIM:
        raise ValueError(f"C={C}: max {NPU_MAX_DPU_DIM} (13-bit register)")
    c2 = 8 if precision == PREC_FLOAT16 else 16
    elem = 2 if precision == PREC_FLOAT16 else 1
    i = 0

    # S_POINTER registers
    ops[i] = npuop(OP_REG_PPU, 0x0E, PPU_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_PPU_RDMA, 0x0E, PPU_RDMA_S_POINTER); i += 1

    # PPU: input/output cube dimensions
    ops[i] = npuop(OP_REG_PPU, (W - 1) & 0x1FFF, PPU_DATA_CUBE_IN_WIDTH); i += 1
    ops[i] = npuop(OP_REG_PPU, (H - 1) & 0x1FFF, PPU_DATA_CUBE_IN_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_PPU, (C - 1) & 0x1FFF, PPU_DATA_CUBE_IN_CHANNEL); i += 1
    ops[i] = npuop(OP_REG_PPU, (W_out - 1) & 0x1FFF, PPU_DATA_CUBE_OUT_WIDTH); i += 1
    ops[i] = npuop(OP_REG_PPU, (H_out - 1) & 0x1FFF, PPU_DATA_CUBE_OUT_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_PPU, (C - 1) & 0x1FFF, PPU_DATA_CUBE_OUT_CHANNEL); i += 1

    # Operation mode
    mode = (method & 0x3) | (1 << 4)  # bit4 = flying mode
    ops[i] = npuop(OP_REG_PPU, mode, PPU_OPERATION_MODE_CFG); i += 1

    # Kernel config
    kernel_cfg = (
        (((stride_h - 1) & 0xF) << 20) | (((stride_w - 1) & 0xF) << 16)
        | (((kH - 1) & 0xFF) << 8) | ((kW - 1) & 0xFF)
    )
    ops[i] = npuop(OP_REG_PPU, kernel_cfg, PPU_POOLING_KERNEL_CFG); i += 1

    # Reciprocal kernel dims for average pooling
    recip_w = 0
    recip_h = 0
    if method == 0:
        recip_w = int(np.float16(65536.0 / kW).view(np.uint16))
        recip_h = int(np.float16(65536.0 / kH).view(np.uint16))
    ops[i] = npuop(OP_REG_PPU, recip_w, PPU_RECIP_KERNEL_WIDTH); i += 1
    ops[i] = npuop(OP_REG_PPU, recip_h, PPU_RECIP_KERNEL_HEIGHT); i += 1

    # Padding
    pad_cfg = (
        ((pad_bottom & 0xF) << 12) | ((pad_top & 0xF) << 8)
        | ((pad_right & 0xF) << 4) | (pad_left & 0xF)
    )
    ops[i] = npuop(OP_REG_PPU, pad_cfg, PPU_POOLING_PADDING_CFG); i += 1
    ops[i] = npuop(OP_REG_PPU, 0, PPU_PADDING_VALUE_1_CFG); i += 1
    ops[i] = npuop(OP_REG_PPU, 0, PPU_PADDING_VALUE_2_CFG); i += 1

    # Output destination
    ops[i] = npuop(OP_REG_PPU, output_dma & 0xFFFFFFFF, PPU_DST_BASE_ADDR); i += 1
    out_surf = H_out * W_out * c2 * elem
    ops[i] = npuop(OP_REG_PPU, out_surf, PPU_DST_SURF_STRIDE); i += 1

    # Data format
    data_fmt = out_surf | (precision & 0x7)
    ops[i] = npuop(OP_REG_PPU, data_fmt, PPU_DATA_FORMAT); i += 1
    ops[i] = npuop(OP_REG_PPU, 0x3, PPU_MISC_CTRL); i += 1

    # PPU_RDMA: source read DMA
    ops[i] = npuop(OP_REG_PPU_RDMA, (W - 1) & 0x1FFF, PPU_RDMA_CUBE_IN_WIDTH); i += 1
    ops[i] = npuop(OP_REG_PPU_RDMA, (H - 1) & 0x1FFF, PPU_RDMA_CUBE_IN_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_PPU_RDMA, (C - 1) & 0x1FFF, PPU_RDMA_CUBE_IN_CHANNEL); i += 1
    ops[i] = npuop(OP_REG_PPU_RDMA, input_dma & 0xFFFFFFFF, PPU_RDMA_SRC_BASE_ADDR); i += 1

    in_line_stride = W * c2 * elem
    in_surf_stride = in_line_stride * H
    ops[i] = npuop(OP_REG_PPU_RDMA, in_line_stride, PPU_RDMA_SRC_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_PPU_RDMA, in_surf_stride, PPU_RDMA_SRC_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_PPU_RDMA, precision & 0x7, PPU_RDMA_DATA_FORMAT); i += 1

    # PC control tail
    ops[i] = npuop(OP_NONE, 0, 0); i += 1
    ops[i] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS); i += 1
    ops[i] = npuop(OP_40, 0, 0); i += 1
    ops[i] = npuop(OP_ENABLE, TASK_PPU_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

    # Zero remaining slots
    while i < REGCMD_COUNT_PPU:
        ops[i] = npuop(OP_NONE, 0, 0)
        i += 1


# ---------------------------------------------------------------------------
# gen_ew_op: parameterized DPU-only element-wise operation (73 register cmds)
# ---------------------------------------------------------------------------

# Per-operation register values from codebook RE scans and RKNN-Lite probes.
_EW_OP_TABLE = {
    'add': {
        'feature_mode_cfg': 0x000001E5,
        'data_format':      0x48000002,
        'ew_cfg':           0x108202C0,
        'out_cvt_scale':    0x00010001,
        'rdma_5034':        0x40000008,
    },
    'mul': {
        'feature_mode_cfg': 0x000001E5,
        'data_format':      0x48000002,
        'ew_cfg':           0x108003C4,     # from RKNN-Lite Mul probe trace
        'out_cvt_scale':    0x00010001,
        'rdma_5034':        0x40000008,
    },
    'sub': {
        'feature_mode_cfg': 0x000001E5,
        'data_format':      0x48000002,
        'ew_cfg':           0x108402C0,     # bits[19:16]=4 = Sub
        'out_cvt_scale':    0x00010001,
        'rdma_5034':        0x40000008,
    },
}


def gen_ew_op(ops, op, cube_w, cube_h, cube_c,
              src_a_dma, src_b_dma, dst_dma, surf_stride):
    """Generate 73 register commands for DPU+DPU_RDMA elementwise operation.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT_EW
    op : str
        ``'add'``, ``'sub'``, or ``'mul'``.
    cube_w, cube_h, cube_c : int
        0-based cube dimensions (value-1).  E.g. width=C means cube_w=C-1.
    src_a_dma, src_b_dma, dst_dma : int
        DMA addresses for the two inputs and the output.
    surf_stride : int
        Bytes between channel surfaces.
    """
    if op not in _EW_OP_TABLE:
        raise ValueError(f"Unknown op '{op}', expected one of {list(_EW_OP_TABLE)}")
    cfg = _EW_OP_TABLE[op]

    i = 0

    # ---- S_POINTERs ----
    ops[i] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER); i += 1

    # ---- DPU configuration ----
    ops[i] = npuop(OP_REG_DPU, cfg['feature_mode_cfg'], DPU_FEATURE_MODE_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, cfg['data_format'], DPU_DATA_FORMAT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND); i += 1
    ops[i] = npuop(OP_REG_DPU, dst_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_DST_SURF_STRIDE); i += 1

    # Cube dimensions (0-based)
    ops[i] = npuop(OP_REG_DPU, cube_w & 0x1FFF, DPU_DATA_CUBE_WIDTH); i += 1
    ops[i] = npuop(OP_REG_DPU, cube_h & 0x1FFF, DPU_DATA_CUBE_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH); i += 1
    cube_channel = ((cube_c & 0x1FFF) << 16) | (cube_c & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, cube_channel, DPU_DATA_CUBE_CHANNEL); i += 1

    # BS — bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x02, DPU_BS_OW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP); i += 1

    # WDMA size: size_0 = channels, size_1 = height<<16 | width
    ops[i] = npuop(OP_REG_DPU, cube_c & 0xFFFF, DPU_WDMA_SIZE_0); i += 1
    wdma_1 = ((cube_h & 0x1FFF) << 16) | (cube_w & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, wdma_1, DPU_WDMA_SIZE_1); i += 1

    # BN — bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BN_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP); i += 1

    # EW — ACTIVE
    ops[i] = npuop(OP_REG_DPU, cfg['ew_cfg'], DPU_EW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP); i += 1

    # Output conversion
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, cfg['out_cvt_scale'], DPU_OUT_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT); i += 1

    # EW operand values (all zero)
    for reg in range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4):
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # Surface address
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_SURFACE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_40C4); i += 1

    # LUT (unused)
    lut_regs = [
        DPU_LUT_ACCESS_CFG, DPU_LUT_ACCESS_DATA, DPU_LUT_CFG, DPU_LUT_INFO,
        DPU_LUT_LE_START, DPU_LUT_LE_END, DPU_LUT_LO_START, DPU_LUT_LO_END,
        DPU_LUT_LE_SLOPE_SCALE, DPU_LUT_LE_SLOPE_SHIFT,
        DPU_LUT_LO_SLOPE_SCALE, DPU_LUT_LO_SLOPE_SHIFT,
    ]
    for reg in lut_regs:
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # ---- DPU_RDMA configuration (17 registers) ----
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_w & 0x1FFF, DPU_RDMA_500C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_h & 0x1FFF, DPU_RDMA_5010); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_c & 0x1FFF, DPU_RDMA_5014); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_a_dma & 0xFFFFFFFF, DPU_RDMA_SRC_A_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_501C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5020); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cfg['rdma_5034'], DPU_RDMA_5034); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_b_dma & 0xFFFFFFFF, DPU_RDMA_EW_SRC_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, surf_stride & 0xFFFFFFFF, DPU_RDMA_EW_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x17849, DPU_RDMA_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C); i += 1

    # ---- PC control tail (4 commands) ----
    # Match CNA+DPU pattern: OP_NONE for base addr, 0 for register amounts.
    # The original codebook trace had (OP_REG_PC, 0, PC_BASE_ADDRESS) and
    # (OP_REG_PC, REGCFG_AMOUNT_EW, PC_REGISTER_AMOUNTS), but a non-zero
    # PC_REGISTER_AMOUNTS with base=0 leaves the PC in a dirty state that
    # prevents subsequent EW submits from a different regcmd address.
    ops[i] = npuop(OP_NONE, 0, 0); i += 1
    ops[i] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS); i += 1
    ops[i] = npuop(OP_40, 0, 0); i += 1
    ops[i] = npuop(OP_ENABLE, TASK_EW_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

    assert i == REGCMD_COUNT_EW, f"Expected {REGCMD_COUNT_EW} commands, wrote {i}"


# ---------------------------------------------------------------------------
# gen_bs_mul: DPU BS scalar multiply
# ---------------------------------------------------------------------------

def gen_bs_mul(ops, cube_w, cube_h, cube_c,
               src_dma, dst_dma, surf_stride, scalar_fp16):
    """Generate 73 register commands for DPU+DPU_RDMA BS scalar multiply.

    Multiplies every element of the input tensor by a FP16 scalar constant
    using the DPU BS multiply path.  The EW unit is bypassed.

    Derived from codebook scan of ``Mul_1x12x1024x1024`` (attention score
    scaling by 1/sqrt(d_k)).

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT_EW
    cube_w, cube_h, cube_c : int
        0-based cube dimensions (value-1).
    src_dma, dst_dma : int
        DMA addresses for input and output.
    surf_stride : int
        Bytes between channel surfaces.
    scalar_fp16 : int
        FP16 scalar value as uint16 (stored in upper 16 bits of BS_MUL_CFG).
        E.g. ``0x3000`` for 0.125 = 1/sqrt(64).
    """
    i = 0

    # ---- S_POINTERs ----
    ops[i] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER); i += 1

    # ---- DPU configuration ----
    ops[i] = npuop(OP_REG_DPU, 0x000001E5, DPU_FEATURE_MODE_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x48000002, DPU_DATA_FORMAT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND); i += 1
    ops[i] = npuop(OP_REG_DPU, dst_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_DST_SURF_STRIDE); i += 1

    # Cube dimensions (0-based)
    ops[i] = npuop(OP_REG_DPU, cube_w & 0x1FFF, DPU_DATA_CUBE_WIDTH); i += 1
    ops[i] = npuop(OP_REG_DPU, cube_h & 0x1FFF, DPU_DATA_CUBE_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH); i += 1
    cube_channel = ((cube_c & 0x1FFF) << 16) | (cube_c & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, cube_channel, DPU_DATA_CUBE_CHANNEL); i += 1

    # BS — ACTIVE with scalar multiply
    # bs_cfg=0x42: bs_bypass=0, bs_alu_bypass=1, bs_mul_bypass=0, bs_relu_bypass=1
    ops[i] = npuop(OP_REG_DPU, 0x42, DPU_BS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, (scalar_fp16 & 0xFFFF) << 16, DPU_BS_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x02, DPU_BS_OW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP); i += 1

    # WDMA size
    ops[i] = npuop(OP_REG_DPU, cube_c & 0xFFFF, DPU_WDMA_SIZE_0); i += 1
    wdma_1 = ((cube_h & 0x1FFF) << 16) | (cube_w & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, wdma_1, DPU_WDMA_SIZE_1); i += 1

    # BN — bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BN_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP); i += 1

    # EW — BYPASSED (multiply is done by BS, not EW)
    # ew_cfg=0x383: all bypass bits set
    ops[i] = npuop(OP_REG_DPU, 0x383, DPU_EW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP); i += 1

    # Output conversion — fp32tofp16_en=1, scale=1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00010001, DPU_OUT_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT); i += 1

    # EW operand values (all zero)
    for reg in range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4):
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # Surface address
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_SURFACE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_40C4); i += 1

    # LUT (unused)
    lut_regs = [
        DPU_LUT_ACCESS_CFG, DPU_LUT_ACCESS_DATA, DPU_LUT_CFG, DPU_LUT_INFO,
        DPU_LUT_LE_START, DPU_LUT_LE_END, DPU_LUT_LO_START, DPU_LUT_LO_END,
        DPU_LUT_LE_SLOPE_SCALE, DPU_LUT_LE_SLOPE_SHIFT,
        DPU_LUT_LO_SLOPE_SCALE, DPU_LUT_LO_SLOPE_SHIFT,
    ]
    for reg in lut_regs:
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # ---- DPU_RDMA configuration (17 registers) ----
    # Single-operand mode: only src_a, no EW source
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_w & 0x1FFF, DPU_RDMA_500C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_h & 0x1FFF, DPU_RDMA_5010); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_c & 0x1FFF, DPU_RDMA_5014); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_dma & 0xFFFFFFFF, DPU_RDMA_SRC_A_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_501C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5020); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x00000001, DPU_RDMA_5034); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SRC_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x17849, DPU_RDMA_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C); i += 1

    # ---- PC control tail (4 commands) ----
    ops[i] = npuop(OP_REG_PC, 0, PC_BASE_ADDRESS); i += 1
    ops[i] = npuop(OP_REG_PC, REGCFG_AMOUNT_EW, PC_REGISTER_AMOUNTS); i += 1
    ops[i] = npuop(OP_40, 0, 0); i += 1
    ops[i] = npuop(OP_ENABLE, TASK_EW_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

    assert i == REGCMD_COUNT_EW, f"Expected {REGCMD_COUNT_EW} commands, wrote {i}"


# ---------------------------------------------------------------------------
# LUT task constants
# ---------------------------------------------------------------------------

REGCMD_COUNT_LUT_UPLOAD = 1101      # 69 preamble + 1028 LUT data + 4 PC tail
REGCFG_AMOUNT_LUT_UPLOAD = 1097     # data commands (kernel adds 4 extra)


def gen_lut_upload(ops, le_table, lo_table, dummy_dma=0):
    """Generate 1101 register commands to upload LUT tables to the DPU.

    Uploads two lookup tables (LE and LO, 513 entries each) used for
    activation functions like tanh.  The preamble configures a minimal
    dummy cube (1x1x16) -- the real cube dimensions are set in the
    subsequent ``gen_lut_execute`` task.

    Derived from codebook scan of ``Tanh_1x1024x3072`` (Task 1).

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT_LUT_UPLOAD
    le_table : sequence of 513 uint32 values
        LE (Linear/Exponential) table entries.
    lo_table : sequence of 513 uint32 values
        LO (Linear Only) table entries.
    dummy_dma : int
        Valid DMA address for the dummy cube src/dst (must be a valid
        buffer address even though no real data is read/written).
    """
    if len(le_table) != 513 or len(lo_table) != 513:
        raise ValueError("LUT tables must have exactly 513 entries each")

    i = 0

    # ---- S_POINTERs ----
    ops[i] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER); i += 1

    # ---- DPU configuration (minimal dummy cube) ----
    ops[i] = npuop(OP_REG_DPU, 0x000001E5, DPU_FEATURE_MODE_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00000000, DPU_DATA_FORMAT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND); i += 1
    ops[i] = npuop(OP_REG_DPU, dummy_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x10, DPU_DST_SURF_STRIDE); i += 1

    # Minimal cube: width=1, height=1, channels=16
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_WIDTH); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x000F000F, DPU_DATA_CUBE_CHANNEL); i += 1

    # BS -- bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x02, DPU_BS_OW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP); i += 1

    # WDMA -- minimal
    ops[i] = npuop(OP_REG_DPU, 0x0F, DPU_WDMA_SIZE_0); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_WDMA_SIZE_1); i += 1

    # BN -- bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BN_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP); i += 1

    # EW -- passthrough
    ops[i] = npuop(OP_REG_DPU, 0x383, DPU_EW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP); i += 1

    # Output conversion -- minimal (no fp32tofp16_en)
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00000001, DPU_OUT_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT); i += 1

    # EW operand values (all zero)
    for reg in range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4):
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # Surface address -- minimal
    ops[i] = npuop(OP_REG_DPU, 0x10, DPU_SURFACE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_40C4); i += 1

    # LUT registers -- all zero (preamble clear)
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_DATA); i += 1
    lut_config_regs = [
        DPU_LUT_CFG, DPU_LUT_INFO,
        DPU_LUT_LE_START, DPU_LUT_LE_END, DPU_LUT_LO_START, DPU_LUT_LO_END,
        DPU_LUT_LE_SLOPE_SCALE, DPU_LUT_LE_SLOPE_SHIFT,
        DPU_LUT_LO_SLOPE_SCALE, DPU_LUT_LO_SLOPE_SHIFT,
    ]
    for reg in lut_config_regs:
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # ---- DPU_RDMA (minimal cube) ----
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_500C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5010); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x0F, DPU_RDMA_5014); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, dummy_dma & 0xFFFFFFFF, DPU_RDMA_SRC_A_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_501C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5020); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01, DPU_RDMA_5034); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SRC_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x7801, DPU_RDMA_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C); i += 1

    assert i == 69, f"Expected 69 preamble commands, wrote {i}"

    # ---- LUT data upload ----
    # Select LE table for write
    ops[i] = npuop(OP_REG_DPU, 0x00020000, DPU_LUT_ACCESS_CFG); i += 1

    # Write 513 LE table entries
    for entry in le_table:
        ops[i] = npuop(OP_REG_DPU, int(entry) & 0xFFFFFFFF, DPU_LUT_ACCESS_DATA); i += 1

    # Select LO table for write
    ops[i] = npuop(OP_REG_DPU, 0x00030000, DPU_LUT_ACCESS_CFG); i += 1

    # Write 513 LO table entries
    for entry in lo_table:
        ops[i] = npuop(OP_REG_DPU, int(entry) & 0xFFFFFFFF, DPU_LUT_ACCESS_DATA); i += 1

    # ---- PC control tail (4 commands) ----
    ops[i] = npuop(OP_REG_PC, 0, PC_BASE_ADDRESS); i += 1
    ops[i] = npuop(OP_REG_PC, REGCFG_AMOUNT_LUT_UPLOAD, PC_REGISTER_AMOUNTS); i += 1
    ops[i] = npuop(OP_40, 0, 0); i += 1
    ops[i] = npuop(OP_ENABLE, TASK_EW_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

    assert i == REGCMD_COUNT_LUT_UPLOAD, \
        f"Expected {REGCMD_COUNT_LUT_UPLOAD} commands, wrote {i}"


def gen_lut_execute(ops, cube_w, cube_h, cube_c,
                    src_dma, dst_dma, surf_stride,
                    bn_mul_cfg=0x6D4C0000,
                    ew_cfg=0x00000302,
                    out_cvt_offset=0x00000001,
                    out_cvt_scale=0x00010001,
                    out_cvt_shift=0x0000F000,
                    lut_le_slope_scale=0,
                    lut_le_slope_shift=0,
                    lut_lo_slope_scale=0,
                    lut_lo_slope_shift=0):
    """Generate 73 register commands for DPU+DPU_RDMA LUT activation.

    Applies the previously uploaded LUT to the input data.  The BN stage
    pre-scales inputs to map the activation domain to the LUT index range,
    the EW stage performs the LUT lookup, and the output conversion produces
    the final FP16 result.

    Must be submitted after a :func:`gen_lut_upload` task.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT_EW
    cube_w, cube_h, cube_c : int
        0-based cube dimensions (value-1).
    src_dma, dst_dma : int
        DMA addresses for input and output.
    surf_stride : int
        Bytes between channel surfaces.
    bn_mul_cfg : int
        BN pre-scaling config. Default 0x6D4C0000 for tanh.
        Use 0x69120000 for sigmoid.
    ew_cfg : int
        EW config. Default 0x302 for tanh. Use 0x300 for sigmoid.
    out_cvt_offset, out_cvt_scale, out_cvt_shift : int
        Output conversion parameters. Defaults work for both tanh and sigmoid.
    lut_le_slope_scale, lut_le_slope_shift : int
        LE slope parameters. Default 0 for tanh. Sigmoid uses 0x5A43/0x16.
    lut_lo_slope_scale, lut_lo_slope_shift : int
        LO slope parameters. Default 0 works for both tanh and sigmoid.
    """
    i = 0

    # ---- S_POINTERs ----
    ops[i] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER); i += 1

    # ---- DPU configuration ----
    ops[i] = npuop(OP_REG_DPU, 0x000001E5, DPU_FEATURE_MODE_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x48000002, DPU_DATA_FORMAT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND); i += 1
    ops[i] = npuop(OP_REG_DPU, dst_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_DST_SURF_STRIDE); i += 1

    # Cube dimensions (0-based)
    ops[i] = npuop(OP_REG_DPU, cube_w & 0x1FFF, DPU_DATA_CUBE_WIDTH); i += 1
    ops[i] = npuop(OP_REG_DPU, cube_h & 0x1FFF, DPU_DATA_CUBE_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH); i += 1
    cube_channel = ((cube_c & 0x1FFF) << 16) | (cube_c & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, cube_channel, DPU_DATA_CUBE_CHANNEL); i += 1

    # BS -- bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x02, DPU_BS_OW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP); i += 1

    # WDMA size
    ops[i] = npuop(OP_REG_DPU, cube_c & 0xFFFF, DPU_WDMA_SIZE_0); i += 1
    wdma_1 = ((cube_h & 0x1FFF) << 16) | (cube_w & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, wdma_1, DPU_WDMA_SIZE_1); i += 1

    # BN -- ACTIVE (pre-scaling for LUT input mapping)
    # bn_cfg=0x20040: bn_bypass=0, bn_alu_bypass=0, bn_mul_bypass=0,
    #                 bn_relu_bypass=1, plus bit 17
    ops[i] = npuop(OP_REG_DPU, 0x00020040, DPU_BN_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x80000000, DPU_BN_ALU_CFG); i += 1
    # bn_mul_cfg upper 16 bits = FP16 scale mapping input domain to LUT range
    ops[i] = npuop(OP_REG_DPU, bn_mul_cfg, DPU_BN_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP); i += 1

    # EW -- LUT mode active
    # ew_cfg=0x302: ew_bypass=0, ew_op_bypass=1, ew_lut_bypass=0,
    #               ew_op_cvt_bypass=1, ew_relu_bypass=1
    # Sigmoid uses 0x300 (bit 1 differs from tanh's 0x302).
    ops[i] = npuop(OP_REG_DPU, ew_cfg, DPU_EW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP); i += 1

    # Output conversion -- activation-specific
    ops[i] = npuop(OP_REG_DPU, out_cvt_offset, DPU_OUT_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, out_cvt_scale, DPU_OUT_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, out_cvt_shift, DPU_OUT_CVT_SHIFT); i += 1

    # EW operand values (all zero)
    for reg in range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4):
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # Surface address
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_SURFACE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_40C4); i += 1

    # LUT configuration
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_DATA); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00000068, DPU_LUT_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00050500, DPU_LUT_INFO); i += 1
    ops[i] = npuop(OP_REG_DPU, 0xFFFFC000, DPU_LUT_LE_START); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_LE_END); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_LO_START); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00004000, DPU_LUT_LO_END); i += 1
    ops[i] = npuop(OP_REG_DPU, lut_le_slope_scale, DPU_LUT_LE_SLOPE_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, lut_le_slope_shift, DPU_LUT_LE_SLOPE_SHIFT); i += 1
    ops[i] = npuop(OP_REG_DPU, lut_lo_slope_scale, DPU_LUT_LO_SLOPE_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, lut_lo_slope_shift, DPU_LUT_LO_SLOPE_SHIFT); i += 1

    # ---- DPU_RDMA (single operand) ----
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_w & 0x1FFF, DPU_RDMA_500C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_h & 0x1FFF, DPU_RDMA_5010); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_c & 0x1FFF, DPU_RDMA_5014); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_dma & 0xFFFFFFFF, DPU_RDMA_SRC_A_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_501C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5020); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01, DPU_RDMA_5034); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SRC_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x17849, DPU_RDMA_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C); i += 1

    # ---- PC control tail (4 commands) ----
    ops[i] = npuop(OP_REG_PC, 0, PC_BASE_ADDRESS); i += 1
    ops[i] = npuop(OP_REG_PC, REGCFG_AMOUNT_EW, PC_REGISTER_AMOUNTS); i += 1
    ops[i] = npuop(OP_40, 0, 0); i += 1
    ops[i] = npuop(OP_ENABLE, TASK_EW_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

    assert i == REGCMD_COUNT_EW, f"Expected {REGCMD_COUNT_EW} commands, wrote {i}"


# ---------------------------------------------------------------------------
# gen_elementwise: backwards-compatible wrapper for add mode
# ---------------------------------------------------------------------------

def gen_elementwise(ops, H, C, src_a_dma, src_b_dma, dst_dma):
    """Generate 73 register commands for DPU+DPU_RDMA element-wise add.

    Thin wrapper around :func:`gen_ew_op` with ``op='add'`` and the
    ``[H/8, 1, C, 8]`` transposed feature layout (H as channels, C as width).

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT_EW
    H, C : int
        Tensor dimensions. H must be aligned to 8.
    src_a_dma, src_b_dma, dst_dma : int
        DMA addresses for the two inputs and the output.
    """
    if H % 8 != 0:
        raise ValueError(f"H must be a multiple of 8, got {H}")
    if H > NPU_MAX_DPU_DIM:
        raise ValueError(f"H={H}: max {NPU_MAX_DPU_DIM} (13-bit register)")
    if C > NPU_MAX_EW_WIDTH:
        raise ValueError(f"C={C}: max {NPU_MAX_EW_WIDTH} (EW cube_w hardware limit)")

    C2 = 8  # FP16 channel group
    surf_stride = C * C2 * 2  # C_width * 8_channels * 2_bytes

    gen_ew_op(ops, 'add',
              cube_w=C - 1, cube_h=0, cube_c=H - 1,
              src_a_dma=src_a_dma, src_b_dma=src_b_dma, dst_dma=dst_dma,
              surf_stride=surf_stride)


# ---------------------------------------------------------------------------
# max_k helpers
# ---------------------------------------------------------------------------

def _max_k_impl(M, N, elem_size, k_align):
    Mp = pad_m(M)
    best = 0
    for fb in range(1, NPU_CBUF_BANKS):
        wb = NPU_CBUF_BANKS - fb
        k_fd = (fb * NPU_CBUF_BANK_SIZE) // (Mp * elem_size)
        k_wbpk = NPU_CBUF_BANK_SIZE // elem_size
        k_fd = min(k_fd, k_wbpk)
        k_fd = (k_fd // k_align) * k_align
        if k_fd <= 0:
            continue
        # Single-pass
        k_s = (wb * NPU_CBUF_BANK_SIZE) // (N * elem_size)
        k_s = (k_s // k_align) * k_align
        k_s = min(k_s, k_fd)
        best = max(best, k_s)
        # Multi-pass
        k_m = wb * (NPU_CBUF_BANK_SIZE // 32) - (NPU_CBUF_BANK_SIZE // 64)
        k_m = (k_m // k_align) * k_align
        k_m = min(k_m, k_fd)
        best = max(best, k_m)
    return best


def max_k_for_submit_fp16(M, N):
    return _max_k_impl(M, N, 2, 32)


def max_k_for_submit_int8(M, N):
    return _max_k_impl(M, N, 1, 64)
