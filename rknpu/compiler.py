# SPDX-License-Identifier: GPL-3.0-or-later
"""C JIT compiler for CPU kernels.

Mirrors tinygrad's ``ClangJITCompiler`` / ``CPUProgram`` pattern: compile C
source to a shared library with clang, load it via ctypes, and cache by
source hash so the same kernel is never recompiled twice in a session.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

# ---------------------------------------------------------------------------
# ClangProgram — compile-once, call-many C function wrapper
# ---------------------------------------------------------------------------

_SO_CACHE: dict[str, ctypes.CDLL] = {}
_CACHE_DIR = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
    "rknpu", "jit")


class ClangProgram:
    """A single C function compiled to a shared library and loaded via ctypes.

    Parameters
    ----------
    name : str
        The C function name to extract from the compiled .so.
    src : str
        Complete C source code containing the function.
    argtypes : list[ctypes type]
        ctypes argument types for the function.
    restype : ctypes type or None
        ctypes return type (default ``None`` → ``void``).
    """

    def __init__(self, name: str, src: str, argtypes, restype=None):
        self.name = name
        key = hashlib.sha256(src.encode()).hexdigest()[:16]
        lib = _SO_CACHE.get(key)
        if lib is None:
            os.makedirs(_CACHE_DIR, exist_ok=True)
            so_path = os.path.join(_CACHE_DIR, f"rknpu_{key}.so")
            if not os.path.exists(so_path):
                # Build in a private temp dir, then rename into place so an
                # interrupted build never leaves a broken .so in the cache.
                with tempfile.TemporaryDirectory(dir=_CACHE_DIR) as tmp:
                    src_path = os.path.join(tmp, "k.c")
                    tmp_so = os.path.join(tmp, "k.so")
                    with open(src_path, "w") as f:
                        f.write(src)
                    subprocess.check_call(
                        ["clang", "-O2", "-shared", "-fPIC",
                         "-march=native", "-o", tmp_so, src_path])
                    os.replace(tmp_so, so_path)
            lib = ctypes.CDLL(so_path)
            _SO_CACHE[key] = lib
        self._fn = getattr(lib, name)
        self._fn.argtypes = argtypes
        self._fn.restype = restype

    def __call__(self, *args):
        return self._fn(*args)


# ---------------------------------------------------------------------------
# C kernel source strings
# ---------------------------------------------------------------------------

_F = ctypes.c_float
_FP = ctypes.POINTER(ctypes.c_float)
_I = ctypes.c_int
_I64 = ctypes.c_int64
_U16P = ctypes.POINTER(ctypes.c_uint16)
_I64P = ctypes.POINTER(ctypes.c_int64)

KERNEL_EMBEDDING_COPY = ClangProgram("embedding_copy", r"""
#include <string.h>
void embedding_copy(float *dst, const float *table, int token, int dim) {
    memcpy(dst, table + (long)token * dim, (long)dim * sizeof(float));
}
""", [_FP, _FP, _I, _I])

KERNEL_RMSNORM = ClangProgram("rmsnorm", r"""
#include <math.h>
void rmsnorm(float *out, const float *x, const float *weight, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = weight[i] * (x[i] * ss);
}
""", [_FP, _FP, _FP, _I])

KERNEL_ROPE = ClangProgram("rope", r"""
void rope(float *q, float *k,
          const float *cos_tbl, const float *sin_tbl,
          int pos, int n_heads, int n_kv_heads, int head_size) {
    int half = head_size / 2;
    /* rotate q */
    for (int h = 0; h < n_heads; h++) {
        float *qh = q + h * head_size;
        for (int i = 0; i < half; i++) {
            float c = cos_tbl[pos * half + i];
            float s = sin_tbl[pos * half + i];
            float q0 = qh[2*i], q1 = qh[2*i+1];
            qh[2*i]   = q0 * c - q1 * s;
            qh[2*i+1] = q0 * s + q1 * c;
        }
    }
    /* rotate k */
    for (int h = 0; h < n_kv_heads; h++) {
        float *kh = k + h * head_size;
        for (int i = 0; i < half; i++) {
            float c = cos_tbl[pos * half + i];
            float s = sin_tbl[pos * half + i];
            float k0 = kh[2*i], k1 = kh[2*i+1];
            kh[2*i]   = k0 * c - k1 * s;
            kh[2*i+1] = k0 * s + k1 * c;
        }
    }
}
""", [_FP, _FP, _FP, _FP, _I, _I, _I, _I])

KERNEL_KV_CACHE_STORE = ClangProgram("kv_cache_store", r"""
#include <string.h>
void kv_cache_store(float *kc, float *vc,
                    const float *k, const float *v,
                    int pos, int kv_dim, int seq_len, int layer) {
    long offset = (long)layer * seq_len * kv_dim + (long)pos * kv_dim;
    memcpy(kc + offset, k, (long)kv_dim * sizeof(float));
    memcpy(vc + offset, v, (long)kv_dim * sizeof(float));
}
""", [_FP, _FP, _FP, _FP, _I, _I, _I, _I])

KERNEL_ATTENTION = ClangProgram("attention", r"""
#include <math.h>
#include <string.h>
void attention(float *out, float *scratch,
               const float *q, const float *kc, const float *vc,
               int pos, int n_heads, int n_kv_heads, int head_size,
               int kv_mul, int seq_len, int kv_dim, int layer) {
    long kv_base = (long)layer * seq_len * kv_dim;
    float scale = 1.0f / sqrtf((float)head_size);
    int T = pos + 1;

    for (int h = 0; h < n_heads; h++) {
        const float *qh = q + h * head_size;
        int kv_h = h / kv_mul;

        /* scores: dot(q_h, k_t) for t in [0, pos] */
        float max_score = -1e30f;
        for (int t = 0; t < T; t++) {
            const float *kt = kc + kv_base + (long)t * kv_dim + kv_h * head_size;
            float s = 0.0f;
            for (int d = 0; d < head_size; d++) s += qh[d] * kt[d];
            s *= scale;
            scratch[t] = s;
            if (s > max_score) max_score = s;
        }

        /* softmax */
        float sum = 0.0f;
        for (int t = 0; t < T; t++) {
            scratch[t] = expf(scratch[t] - max_score);
            sum += scratch[t];
        }
        float inv_sum = 1.0f / sum;
        for (int t = 0; t < T; t++) scratch[t] *= inv_sum;

        /* weighted sum of values */
        float *oh = out + h * head_size;
        memset(oh, 0, head_size * sizeof(float));
        for (int t = 0; t < T; t++) {
            const float *vt = vc + kv_base + (long)t * kv_dim + kv_h * head_size;
            float a = scratch[t];
            for (int d = 0; d < head_size; d++) oh[d] += a * vt[d];
        }
    }
}
""", [_FP, _FP, _FP, _FP, _FP, _I, _I, _I, _I, _I, _I, _I, _I])

KERNEL_SILU_MUL = ClangProgram("silu_mul", r"""
#include <math.h>
void silu_mul(float *hb, const float *hb2, int n) {
    for (int i = 0; i < n; i++) {
        hb[i] = (hb[i] / (1.0f + expf(-hb[i]))) * hb2[i];
    }
}
""", [_FP, _FP, _I])

KERNEL_RESIDUAL_ADD = ClangProgram("residual_add", r"""
void residual_add(float *x, const float *y, int n) {
    for (int i = 0; i < n; i++) x[i] += y[i];
}
""", [_FP, _FP, _I])

# -- NPU scatter / gather kernels -----------------------------------------

KERNEL_SCATTER_F32_TO_FP16 = ClangProgram("scatter_f32_to_fp16", r"""
#include <stdint.h>
#include <string.h>

/* Minimal FP32 -> FP16 conversion (matches numpy's truncation). */
static inline uint16_t f32_to_f16(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t x = v.u;
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t frac = (x >> 13) & 0x03FF;
    if (exp <= 0) return sign;           /* underflow -> +-0 */
    if (exp >= 31) return sign | 0x7C00; /* overflow  -> +-inf */
    return sign | ((uint32_t)exp << 10) | frac;
}

void scatter_f32_to_fp16(uint16_t *dst, int dst_count,
                         const float *src, const int64_t *idx,
                         int src_count) {
    memset(dst, 0, (long)dst_count * 2);
    for (int i = 0; i < src_count; i++) {
        dst[idx[i]] = f32_to_f16(src[i]);
    }
}
""", [_U16P, _I, _FP, _I64P, _I])

KERNEL_GATHER_F32 = ClangProgram("gather_f32", r"""
#include <stdint.h>
void gather_f32(float *dst, const float *src,
                const int64_t *idx, int count) {
    for (int i = 0; i < count; i++) {
        dst[i] = src[idx[i]];
    }
}
""", [_FP, _FP, _I64P, _I])
