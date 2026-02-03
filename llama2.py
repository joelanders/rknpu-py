#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Adapted from llama2.c (https://github.com/karpathy/llama2.c). Original license:
#
# MIT License
#
# Copyright (c) 2023 Andrej
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Llama-2 inference on the RK3588 NPU.

Adapted from Andrej Karpathy's llama2.c, ported to use the rknpu Python driver.

Uses a JIT execution plan (CapturedJit) that pre-compiles CPU kernels (rmsnorm,
rope, attention, silu, etc.) and pre-bakes NPU register commands, replaying the
forward pass with minimal Python overhead per token.

Usage::

    python llama2.py stories15M.bin -z tokenizer.bin -i "Once upon a time"
    python llama2.py stories110M.bin -z tokenizer.bin -n 128 -t 0.8
"""
import argparse
import ctypes
import math
import mmap
import struct
import sys
import time

import numpy as np

from rknpu import Device
from rknpu.compute import MatmulContext, prepare_weights_fp16
from rknpu.compiler import (
    KERNEL_EMBEDDING_COPY,
    KERNEL_RMSNORM,
    KERNEL_ROPE,
    KERNEL_KV_CACHE_STORE,
    KERNEL_ATTENTION,
    KERNEL_SILU_MUL,
    KERNEL_RESIDUAL_ADD,
)
from rknpu.jit import CPURunner, NPURunner, ExecItem, CapturedJit


# ---------------------------------------------------------------------------
# Checkpoint / model config
# ---------------------------------------------------------------------------

CONFIG_FIELDS = ("dim", "hidden_dim", "n_layers", "n_heads",
                 "n_kv_heads", "vocab_size", "seq_len")
CONFIG_SIZE = 7 * 4  # 7 x int32


def read_checkpoint(path):
    """Memory-map a checkpoint file and return (config, weights_data, shared, mm)."""
    with open(path, "rb") as f:
        header = f.read(CONFIG_SIZE)

    vals = struct.unpack("7i", header)
    config = dict(zip(CONFIG_FIELDS, vals))

    shared_weights = config["vocab_size"] > 0
    config["vocab_size"] = abs(config["vocab_size"])

    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    f.close()

    all_floats = np.frombuffer(mm, dtype=np.float32)
    weights_data = all_floats[CONFIG_SIZE // 4:]

    return config, weights_data, shared_weights, mm


def map_weights(cfg, data, shared_weights):
    """Slice the flat weight data into named numpy arrays (views, no copy)."""
    dim = cfg["dim"]
    hidden_dim = cfg["hidden_dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    vocab_size = cfg["vocab_size"]
    seq_len = cfg["seq_len"]
    head_size = dim // n_heads
    kv_dim = (dim * n_kv_heads) // n_heads

    w = {}
    off = 0

    def take(shape):
        nonlocal off
        n = 1
        for s in shape:
            n *= s
        arr = data[off:off + n].reshape(shape)
        off += n
        return arr

    w["token_embedding_table"] = take((vocab_size, dim))
    w["rms_att_weight"] = take((n_layers, dim))
    # C matmul(xout, x, w, n, d) treats W as [d, n] row-major.
    # Shapes here must match that interpretation of the flat checkpoint data.
    w["wq"] = take((n_layers, dim, n_heads * head_size))          # [dim, dim]
    w["wk"] = take((n_layers, kv_dim, dim))                       # [kv_dim, dim]
    w["wv"] = take((n_layers, kv_dim, dim))                       # [kv_dim, dim]
    w["wo"] = take((n_layers, dim, n_heads * head_size))          # [dim, dim]
    w["rms_ffn_weight"] = take((n_layers, dim))
    w["w1"] = take((n_layers, hidden_dim, dim))                   # [hidden_dim, dim]
    w["w2"] = take((n_layers, dim, hidden_dim))                   # [dim, hidden_dim]
    w["w3"] = take((n_layers, hidden_dim, dim))                   # [hidden_dim, dim]
    w["rms_final_weight"] = take((dim,))
    # skip freq_cis (RoPE precomputed values from old format)
    off += seq_len * head_size // 2
    off += seq_len * head_size // 2
    w["wcls"] = w["token_embedding_table"] if shared_weights else take((vocab_size, dim))

    return w


# ---------------------------------------------------------------------------
# NPU weight preparation + matmul contexts
# ---------------------------------------------------------------------------

def prepare_npu(dev, cfg, w):
    """Prepare NPU weight buffers and MatmulContexts.

    Returns (npu_w, contexts) where contexts is a dict of MatmulContext objects.
    """
    dim = cfg["dim"]
    kv_dim = (cfg["dim"] * cfg["n_kv_heads"]) // cfg["n_heads"]
    hidden_dim = cfg["hidden_dim"]
    n_layers = cfg["n_layers"]
    vocab_size = cfg["vocab_size"]

    npu_w = {}
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        npu_w[name] = []

    for l in range(n_layers):
        npu_w["wq"].append(prepare_weights_fp16(dev, w["wq"][l].T.copy(), dim, dim))
        npu_w["wk"].append(prepare_weights_fp16(dev, w["wk"][l].T.copy(), dim, kv_dim))
        npu_w["wv"].append(prepare_weights_fp16(dev, w["wv"][l].T.copy(), dim, kv_dim))
        npu_w["wo"].append(prepare_weights_fp16(dev, w["wo"][l].T.copy(), dim, dim))
        npu_w["w1"].append(prepare_weights_fp16(dev, w["w1"][l].T.copy(), dim, hidden_dim))
        npu_w["w2"].append(prepare_weights_fp16(dev, w["w2"][l].T.copy(), hidden_dim, dim))
        npu_w["w3"].append(prepare_weights_fp16(dev, w["w3"][l].T.copy(), dim, hidden_dim))
        sys.stderr.write(f"\rpreparing weights: layer {l+1}/{n_layers}")
        sys.stderr.flush()

    npu_w["wcls"] = prepare_weights_fp16(dev, w["wcls"].T.copy(), dim, vocab_size)
    sys.stderr.write("\n")

    # Pre-allocated matmul contexts (one per distinct K,N shape, max_M=1).
    ctx = {
        "qo":       MatmulContext(dev, dim, dim, max_M=1),
        "kv":       MatmulContext(dev, dim, kv_dim, max_M=1),
        "ffn_up":   MatmulContext(dev, dim, hidden_dim, max_M=1),
        "ffn_down": MatmulContext(dev, hidden_dim, dim, max_M=1),
        "cls":      MatmulContext(dev, dim, vocab_size, max_M=1),
    }

    return npu_w, ctx


def free_npu(dev, npu_w, ctx):
    for c in ctx.values():
        c.free()
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        for buf in npu_w[name]:
            dev.free(buf)
    dev.free(npu_w["wcls"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FP = ctypes.POINTER(ctypes.c_float)
_I = ctypes.c_int


def _fptr(arr):
    """Get a ctypes float pointer from a contiguous numpy float32 array."""
    return arr.ctypes.data_as(_FP)


def softmax(x):
    x_max = np.max(x)
    e = np.exp(x - x_max)
    return e / np.sum(e)


# ---------------------------------------------------------------------------
# JIT forward pass builder
# ---------------------------------------------------------------------------

def make_forward_jit(dev, cfg, w, npu_w, ctx, state):
    """Build a CapturedJit for the forward pass.

    Pre-allocates all intermediate numpy buffers and compiles the execution
    plan as a list of ExecItems.  The returned CapturedJit replays the plan
    with ``jit(token=token, pos=pos)`` and returns the logits array.
    """
    dim = cfg["dim"]
    n_heads = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    kv_dim = (dim * n_kv_heads) // n_heads
    kv_mul = n_heads // n_kv_heads
    hidden_dim = cfg["hidden_dim"]
    head_size = dim // n_heads
    seq_len = cfg["seq_len"]
    n_layers = cfg["n_layers"]
    vocab_size = cfg["vocab_size"]

    key_cache = state["key_cache"]
    value_cache = state["value_cache"]
    rope_cos = state["rope_cos"]
    rope_sin = state["rope_sin"]

    # Pre-allocate ALL intermediate buffers (persistent across calls)
    x = np.zeros(dim, dtype=np.float32)
    xb = np.zeros(dim, dtype=np.float32)
    xb2 = np.zeros(dim, dtype=np.float32)
    q = np.zeros(dim, dtype=np.float32)
    k = np.zeros(kv_dim, dtype=np.float32)
    v = np.zeros(kv_dim, dtype=np.float32)
    hb = np.zeros(hidden_dim, dtype=np.float32)
    hb2 = np.zeros(hidden_dim, dtype=np.float32)
    att_out = np.zeros(dim, dtype=np.float32)
    logits = np.zeros(vocab_size, dtype=np.float32)
    scratch = np.zeros(seq_len, dtype=np.float32)

    # 2D views for NPU matmul input/output
    xb_2d = xb.reshape(1, -1)
    q_2d = q.reshape(1, -1)
    k_2d = k.reshape(1, -1)
    v_2d = v.reshape(1, -1)
    att_out_2d = att_out.reshape(1, -1)
    xb2_2d = xb2.reshape(1, -1)
    hb_2d = hb.reshape(1, -1)
    hb2_2d = hb2.reshape(1, -1)
    logits_2d = logits.reshape(1, -1)

    # ctypes pointers to persistent buffers
    x_ptr = _fptr(x)
    xb_ptr = _fptr(xb)
    xb2_ptr = _fptr(xb2)
    q_ptr = _fptr(q)
    k_ptr = _fptr(k)
    v_ptr = _fptr(v)
    hb_ptr = _fptr(hb)
    hb2_ptr = _fptr(hb2)
    att_out_ptr = _fptr(att_out)
    scratch_ptr = _fptr(scratch)
    embed_ptr = _fptr(w["token_embedding_table"])
    rms_final_ptr = _fptr(w["rms_final_weight"])
    kc_ptr = _fptr(key_cache)
    vc_ptr = _fptr(value_cache)
    cos_ptr = _fptr(rope_cos)
    sin_ptr = _fptr(rope_sin)

    jit_cache = []

    # --- Embedding: x = token_embedding_table[token] ---
    class EmbeddingRunner(CPURunner):
        def __call__(self, var_vals):
            KERNEL_EMBEDDING_COPY(x_ptr, embed_ptr,
                                  _I(var_vals["token"]), _I(dim))

    jit_cache.append(ExecItem(EmbeddingRunner("embedding", None, ())))

    for l in range(n_layers):
        rms_att_ptr = _fptr(w["rms_att_weight"][l])
        rms_ffn_ptr = _fptr(w["rms_ffn_weight"][l])

        # --- Attention RMSNorm: xb = rmsnorm(x, rms_att_weight[l]) ---
        jit_cache.append(ExecItem(CPURunner(
            f"rmsnorm_att_{l}", KERNEL_RMSNORM,
            (xb_ptr, x_ptr, rms_att_ptr, _I(dim)),
        )))

        # --- Q matmul: q = xb @ wq[l] ---
        jit_cache.append(ExecItem(NPURunner(
            f"matmul_q_{l}", ctx["qo"], npu_w["wq"][l], xb_2d, q_2d,
        )))

        # --- K matmul: k = xb @ wk[l] ---
        jit_cache.append(ExecItem(NPURunner(
            f"matmul_k_{l}", ctx["kv"], npu_w["wk"][l], xb_2d, k_2d,
        )))

        # --- V matmul: v = xb @ wv[l] ---
        jit_cache.append(ExecItem(NPURunner(
            f"matmul_v_{l}", ctx["kv"], npu_w["wv"][l], xb_2d, v_2d,
        )))

        # --- RoPE + KV cache store + Attention ---
        _l = l  # capture layer index

        class RopeKVAttnRunner(CPURunner):
            def __init__(self, layer):
                super().__init__(f"rope_kv_attn_{layer}", None, ())
                self.layer = layer

            def __call__(self, var_vals):
                pos = var_vals["pos"]
                # RoPE
                KERNEL_ROPE(q_ptr, k_ptr, cos_ptr, sin_ptr,
                            _I(pos), _I(n_heads), _I(n_kv_heads),
                            _I(head_size))
                # KV cache store
                KERNEL_KV_CACHE_STORE(kc_ptr, vc_ptr, k_ptr, v_ptr,
                                      _I(pos), _I(kv_dim), _I(seq_len),
                                      _I(self.layer))
                # Attention
                KERNEL_ATTENTION(att_out_ptr, scratch_ptr, q_ptr,
                                 kc_ptr, vc_ptr,
                                 _I(pos), _I(n_heads), _I(n_kv_heads),
                                 _I(head_size), _I(kv_mul), _I(seq_len),
                                 _I(kv_dim), _I(self.layer))

        jit_cache.append(ExecItem(RopeKVAttnRunner(_l)))

        # --- Output projection: xb2 = att_out @ wo[l] ---
        jit_cache.append(ExecItem(NPURunner(
            f"matmul_o_{l}", ctx["qo"], npu_w["wo"][l], att_out_2d, xb2_2d,
        )))

        # --- Residual: x += xb2 ---
        jit_cache.append(ExecItem(CPURunner(
            f"residual_att_{l}", KERNEL_RESIDUAL_ADD,
            (x_ptr, xb2_ptr, _I(dim)),
        )))

        # --- FFN RMSNorm: xb = rmsnorm(x, rms_ffn_weight[l]) ---
        jit_cache.append(ExecItem(CPURunner(
            f"rmsnorm_ffn_{l}", KERNEL_RMSNORM,
            (xb_ptr, x_ptr, rms_ffn_ptr, _I(dim)),
        )))

        # --- FFN w1: hb = xb @ w1[l] ---
        jit_cache.append(ExecItem(NPURunner(
            f"matmul_w1_{l}", ctx["ffn_up"], npu_w["w1"][l], xb_2d, hb_2d,
        )))

        # --- FFN w3: hb2 = xb @ w3[l] ---
        jit_cache.append(ExecItem(NPURunner(
            f"matmul_w3_{l}", ctx["ffn_up"], npu_w["w3"][l], xb_2d, hb2_2d,
        )))

        # --- SiLU + multiply: hb = silu(hb) * hb2 ---
        jit_cache.append(ExecItem(CPURunner(
            f"silu_mul_{l}", KERNEL_SILU_MUL,
            (hb_ptr, hb2_ptr, _I(hidden_dim)),
        )))

        # --- FFN w2: xb = hb @ w2[l] ---
        jit_cache.append(ExecItem(NPURunner(
            f"matmul_w2_{l}", ctx["ffn_down"], npu_w["w2"][l], hb_2d, xb_2d,
        )))

        # --- Residual: x += xb ---
        jit_cache.append(ExecItem(CPURunner(
            f"residual_ffn_{l}", KERNEL_RESIDUAL_ADD,
            (x_ptr, xb_ptr, _I(dim)),
        )))

    # --- Final RMSNorm ---
    # Output goes into xb, which is the input for the classifier matmul
    jit_cache.append(ExecItem(CPURunner(
        "rmsnorm_final", KERNEL_RMSNORM,
        (xb_ptr, x_ptr, rms_final_ptr, _I(dim)),
    )))

    # --- Classifier: logits = xb @ wcls ---
    jit_cache.append(ExecItem(NPURunner(
        "matmul_cls", ctx["cls"], npu_w["wcls"], xb_2d, logits_2d,
    )))

    return CapturedJit(jit_cache, logits)


# ---------------------------------------------------------------------------
# Legacy forward pass (kept for reference / fallback)
# ---------------------------------------------------------------------------

def rmsnorm(x, weight):
    ss = np.dot(x, x) / x.shape[0] + 1e-5
    return weight * (x * (1.0 / math.sqrt(ss)))


def forward(ctx, cfg, w, npu_w, state, token, pos):
    dim = cfg["dim"]
    n_heads = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    kv_mul = n_heads // n_kv_heads
    head_size = dim // n_heads

    key_cache = state["key_cache"]
    value_cache = state["value_cache"]
    rope_cos = state["rope_cos"]
    rope_sin = state["rope_sin"]

    # Token embedding
    x = w["token_embedding_table"][token].copy()

    for l in range(cfg["n_layers"]):
        # Attention RMSNorm
        xb = rmsnorm(x, w["rms_att_weight"][l])

        # QKV matmuls (using pre-allocated contexts)
        xb_2d = xb.reshape(1, -1)
        q = ctx["qo"].run(xb_2d, 1, npu_w["wq"][l]).ravel()
        k = ctx["kv"].run(xb_2d, 1, npu_w["wk"][l]).ravel()
        v = ctx["kv"].run(xb_2d, 1, npu_w["wv"][l]).ravel()

        # RoPE (vectorized)
        cos_p = rope_cos[pos]  # [head_size // 2]
        sin_p = rope_sin[pos]

        # Rotate q: tile cos/sin for all query heads
        cos_q = np.tile(cos_p, n_heads)
        sin_q = np.tile(sin_p, n_heads)
        q0 = q[0::2].copy()
        q1 = q[1::2].copy()
        q[0::2] = q0 * cos_q - q1 * sin_q
        q[1::2] = q0 * sin_q + q1 * cos_q

        # Rotate k: tile for KV heads
        cos_k = np.tile(cos_p, n_kv_heads)
        sin_k = np.tile(sin_p, n_kv_heads)
        k0 = k[0::2].copy()
        k1 = k[1::2].copy()
        k[0::2] = k0 * cos_k - k1 * sin_k
        k[1::2] = k0 * sin_k + k1 * cos_k

        # Store into KV cache
        key_cache[l, pos] = k
        value_cache[l, pos] = v

        # Multihead attention (vectorized)
        Q = q.reshape(n_heads, head_size)                                    # [n_heads, head_size]
        K_cache = key_cache[l, :pos + 1].reshape(pos + 1, n_kv_heads, head_size)  # [T, n_kv_heads, hs]
        V_cache = value_cache[l, :pos + 1].reshape(pos + 1, n_kv_heads, head_size)

        # Map each query head to its KV head (GQA)
        kv_idx = np.arange(n_heads) // kv_mul
        K_heads = K_cache[:, kv_idx]  # [T, n_heads, head_size]
        V_heads = V_cache[:, kv_idx]

        # Attention scores: [n_heads, T]
        scores = np.einsum('hd,thd->ht', Q, K_heads) * (1.0 / math.sqrt(head_size))

        # Softmax per head
        scores_max = scores.max(axis=1, keepdims=True)
        scores_exp = np.exp(scores - scores_max)
        att = scores_exp / scores_exp.sum(axis=1, keepdims=True)

        # Weighted sum of values -> [n_heads, head_size] -> [dim]
        xb = np.einsum('ht,thd->hd', att, V_heads).ravel()

        # Output projection
        xb2 = ctx["qo"].run(xb.reshape(1, -1), 1, npu_w["wo"][l]).ravel()

        # Residual
        x += xb2

        # FFN RMSNorm
        xb = rmsnorm(x, w["rms_ffn_weight"][l])

        # FFN: w2(silu(w1(x)) * w3(x))
        xb_2d = xb.reshape(1, -1)
        hb = ctx["ffn_up"].run(xb_2d, 1, npu_w["w1"][l]).ravel()
        hb2 = ctx["ffn_up"].run(xb_2d, 1, npu_w["w3"][l]).ravel()

        # SwiGLU: silu(hb) * hb2
        hb *= 1.0 / (1.0 + np.exp(-hb))
        hb *= hb2

        xb = ctx["ffn_down"].run(hb.reshape(1, -1), 1, npu_w["w2"][l]).ravel()

        # Residual
        x += xb

    # Final RMSNorm
    x = rmsnorm(x, w["rms_final_weight"])

    # Classifier
    logits = ctx["cls"].run(x.reshape(1, -1), 1, npu_w["wcls"]).ravel()

    return logits


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class Tokenizer:
    def __init__(self, path, vocab_size):
        self.vocab_size = vocab_size
        self.vocab = []
        self.vocab_scores = []
        self.sorted_vocab = None
        self.max_token_length = 0
        self.byte_pieces = [bytes([i]) for i in range(256)]

        with open(path, "rb") as f:
            self.max_token_length = struct.unpack("i", f.read(4))[0]
            for _ in range(vocab_size):
                score = struct.unpack("f", f.read(4))[0]
                length = struct.unpack("i", f.read(4))[0]
                token_bytes = f.read(length)
                self.vocab.append(token_bytes.decode("utf-8", errors="replace"))
                self.vocab_scores.append(score)

    def _ensure_sorted(self):
        if self.sorted_vocab is None:
            self.sorted_vocab = sorted(
                [(s, i) for i, s in enumerate(self.vocab)]
            )

    def _str_lookup(self, s):
        self._ensure_sorted()
        lo, hi = 0, len(self.sorted_vocab)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.sorted_vocab[mid][0] < s:
                lo = mid + 1
            elif self.sorted_vocab[mid][0] > s:
                hi = mid
            else:
                return self.sorted_vocab[mid][1]
        return -1

    def decode(self, prev_token, token):
        piece = self.vocab[token]
        if prev_token == 1 and piece and piece[0] == " ":
            piece = piece[1:]
        if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
            try:
                byte_val = int(piece[3:5], 16)
                return chr(byte_val) if byte_val < 128 else piece
            except ValueError:
                pass
        return piece

    def encode(self, text, bos=True, eos=False):
        self._ensure_sorted()
        tokens = []
        if bos:
            tokens.append(1)

        if text:
            dummy = self._str_lookup(" ")
            if dummy != -1:
                tokens.append(dummy)

        buf = ""
        for ch in text:
            buf += ch
            tok_id = self._str_lookup(buf)
            if tok_id != -1:
                tokens.append(tok_id)
            else:
                for b in buf.encode("utf-8"):
                    tokens.append(b + 3)
            buf = ""

        while True:
            best_score = -1e10
            best_id = -1
            best_idx = -1
            for i in range(len(tokens) - 1):
                merged = self.vocab[tokens[i]] + self.vocab[tokens[i + 1]]
                tok_id = self._str_lookup(merged)
                if tok_id != -1 and self.vocab_scores[tok_id] > best_score:
                    best_score = self.vocab_scores[tok_id]
                    best_id = tok_id
                    best_idx = i
            if best_idx == -1:
                break
            tokens[best_idx] = best_id
            tokens.pop(best_idx + 1)

        if eos:
            tokens.append(2)

        return tokens


def safe_print(piece):
    if not piece:
        return
    for ch in piece:
        if ch == "\n" or ch == "\t" or ch == "\r" or (ch >= " " and ch <= "~") or ord(ch) > 127:
            sys.stdout.write(ch)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

class Sampler:
    def __init__(self, vocab_size, temperature=1.0, topp=0.9, seed=0):
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.topp = topp
        self.rng_state = seed if seed > 0 else int(time.time())

    def _random_u32(self):
        s = self.rng_state & 0xFFFFFFFFFFFFFFFF
        s ^= (s >> 12) & 0xFFFFFFFFFFFFFFFF
        s ^= (s << 25) & 0xFFFFFFFFFFFFFFFF
        s ^= (s >> 27) & 0xFFFFFFFFFFFFFFFF
        self.rng_state = s
        return ((s * 0x2545F4914F6CDD1D) >> 32) & 0xFFFFFFFF

    def _random_f32(self):
        return (self._random_u32() >> 8) / 16777216.0

    def sample(self, logits):
        if self.temperature == 0.0:
            return int(np.argmax(logits))

        logits = logits / self.temperature
        probs = softmax(logits)
        coin = self._random_f32()

        if self.topp <= 0 or self.topp >= 1:
            cdf = 0.0
            for i in range(self.vocab_size):
                cdf += probs[i]
                if coin < cdf:
                    return i
            return self.vocab_size - 1
        else:
            cutoff = (1.0 - self.topp) / (self.vocab_size - 1)
            indices = np.where(probs >= cutoff)[0]
            filtered_probs = probs[indices]
            order = np.argsort(-filtered_probs)
            sorted_probs = filtered_probs[order]
            sorted_indices = indices[order]

            cumsum = np.cumsum(sorted_probs)
            mask = cumsum <= self.topp
            last_idx = np.sum(mask)

            r = coin * cumsum[min(last_idx, len(cumsum) - 1)]
            cdf = 0.0
            for i in range(last_idx + 1):
                if i >= len(sorted_probs):
                    break
                cdf += sorted_probs[i]
                if r < cdf:
                    return int(sorted_indices[i])
            return int(sorted_indices[min(last_idx, len(sorted_indices) - 1)])


# ---------------------------------------------------------------------------
# Run state
# ---------------------------------------------------------------------------

def make_state(cfg):
    """Allocate KV caches and pre-compute RoPE tables."""
    dim = cfg["dim"]
    n_heads = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    kv_dim = (dim * n_kv_heads) // n_heads
    head_size = dim // n_heads
    seq_len = cfg["seq_len"]

    # Pre-compute RoPE cos/sin tables [seq_len, head_size // 2]
    freqs = np.arange(0, head_size, 2, dtype=np.float32)
    freqs = 1.0 / (10000.0 ** (freqs / head_size))
    positions = np.arange(seq_len, dtype=np.float32)
    angles = np.outer(positions, freqs)  # [seq_len, head_size // 2]

    return {
        "key_cache": np.zeros((cfg["n_layers"], seq_len, kv_dim), dtype=np.float32),
        "value_cache": np.zeros((cfg["n_layers"], seq_len, kv_dim), dtype=np.float32),
        "rope_cos": np.cos(angles).astype(np.float32),
        "rope_sin": np.sin(angles).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Generation loop
# ---------------------------------------------------------------------------

def generate(ctx, cfg, w, npu_w, tokenizer, sampler, prompt, steps):
    tokens = tokenizer.encode(prompt or "", bos=True, eos=False)
    if not tokens:
        print("error: expected at least 1 prompt token", file=sys.stderr)
        return

    state = make_state(cfg)
    jit = make_forward_jit(dev=None, cfg=cfg, w=w, npu_w=npu_w, ctx=ctx, state=state)
    sys.stderr.write("jit: execution plan compiled\n")

    token = tokens[0]
    start = None
    total_matmul_us = 0
    timed_tokens = 0

    for pos in range(steps):
        t0 = time.monotonic()
        logits = jit(token=token, pos=pos)
        t1 = time.monotonic()

        if start is not None:
            total_matmul_us += int((t1 - t0) * 1e6)
            timed_tokens += 1

        if pos < len(tokens) - 1:
            next_token = tokens[pos + 1]
        else:
            next_token = sampler.sample(logits)

        if next_token == 1:
            break

        piece = tokenizer.decode(token, next_token)
        safe_print(piece)
        sys.stdout.flush()
        token = next_token

        if start is None:
            start = time.time()

    print()

    if timed_tokens > 0:
        elapsed = time.time() - start
        tok_s = timed_tokens / elapsed
        ms_per_tok = total_matmul_us / 1000.0 / timed_tokens
        print(f"achieved tok/s: {tok_s:.2f}", file=sys.stderr)
        print(f"forward: {ms_per_tok:.1f} ms/tok", file=sys.stderr)


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------

def chat(ctx, cfg, w, npu_w, tokenizer, sampler, cli_prompt, cli_system_prompt, steps):
    state = make_state(cfg)
    jit = make_forward_jit(dev=None, cfg=cfg, w=w, npu_w=npu_w, ctx=ctx, state=state)
    sys.stderr.write("jit: execution plan compiled\n")

    user_turn = True
    prompt_tokens = []
    user_idx = 0
    pos = 0
    token = 0
    next_token = 0

    while pos < steps:
        if user_turn:
            if pos == 0:
                if cli_system_prompt is not None:
                    system_prompt = cli_system_prompt
                else:
                    system_prompt = input("Enter system prompt (optional): ")
            if pos == 0 and cli_prompt is not None:
                user_prompt = cli_prompt
            else:
                user_prompt = input("User: ")

            if pos == 0 and system_prompt:
                rendered = f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]"
            else:
                rendered = f"[INST] {user_prompt} [/INST]"

            prompt_tokens = tokenizer.encode(rendered, bos=True, eos=False)
            user_idx = 0
            user_turn = False
            print("Assistant: ", end="", flush=True)

        if user_idx < len(prompt_tokens):
            token = prompt_tokens[user_idx]
            user_idx += 1
        else:
            token = next_token

        if token == 2:
            user_turn = True

        logits = jit(token=token, pos=pos)
        next_token = sampler.sample(logits)
        pos += 1

        if user_idx >= len(prompt_tokens) and next_token != 2:
            piece = tokenizer.decode(token, next_token)
            safe_print(piece)
            sys.stdout.flush()

        if next_token == 2:
            print()

    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Llama-2 inference on RK3588 NPU")
    parser.add_argument("checkpoint", help="Path to model .bin checkpoint")
    parser.add_argument("-z", "--tokenizer", default="tokenizer.bin",
                        help="Path to tokenizer.bin (default: tokenizer.bin)")
    parser.add_argument("-t", "--temperature", type=float, default=1.0)
    parser.add_argument("-p", "--topp", type=float, default=0.9)
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-n", "--steps", type=int, default=256)
    parser.add_argument("-i", "--prompt", type=str, default=None)
    parser.add_argument("-m", "--mode", choices=["generate", "chat"], default="generate")
    parser.add_argument("-y", "--system-prompt", type=str, default=None)
    parser.add_argument("--legacy", action="store_true",
                        help="Use legacy numpy forward pass instead of JIT")
    args = parser.parse_args()

    if args.temperature < 0:
        args.temperature = 0.0
    if args.topp < 0 or args.topp > 1:
        args.topp = 0.9

    # Load model
    cfg, weights_data, shared_weights, mm = read_checkpoint(args.checkpoint)
    w = map_weights(cfg, weights_data, shared_weights)

    if args.steps <= 0 or args.steps > cfg["seq_len"]:
        args.steps = cfg["seq_len"]

    # Load tokenizer
    tokenizer = Tokenizer(args.tokenizer, cfg["vocab_size"])

    # Sampler
    sampler = Sampler(cfg["vocab_size"], args.temperature, args.topp, args.seed)

    # Open NPU, prepare weights, create matmul contexts
    with Device() as dev:
        print(f"model: dim={cfg['dim']}, layers={cfg['n_layers']}, "
              f"heads={cfg['n_heads']}, vocab={cfg['vocab_size']}", file=sys.stderr)
        npu_w, ctx = prepare_npu(dev, cfg, w)

        try:
            if args.legacy:
                # Legacy path: use original numpy forward pass
                if args.mode == "generate":
                    _generate_legacy(ctx, cfg, w, npu_w, tokenizer, sampler,
                                     args.prompt, args.steps)
                else:
                    _chat_legacy(ctx, cfg, w, npu_w, tokenizer, sampler,
                                 args.prompt, args.system_prompt, args.steps)
            else:
                if args.mode == "generate":
                    generate(ctx, cfg, w, npu_w, tokenizer, sampler,
                             args.prompt, args.steps)
                else:
                    chat(ctx, cfg, w, npu_w, tokenizer, sampler,
                         args.prompt, args.system_prompt, args.steps)
        finally:
            free_npu(dev, npu_w, ctx)


# Legacy wrappers (delegate to original forward())

def _generate_legacy(ctx, cfg, w, npu_w, tokenizer, sampler, prompt, steps):
    tokens = tokenizer.encode(prompt or "", bos=True, eos=False)
    if not tokens:
        print("error: expected at least 1 prompt token", file=sys.stderr)
        return

    state = make_state(cfg)

    token = tokens[0]
    start = None
    total_matmul_us = 0
    timed_tokens = 0

    for pos in range(steps):
        t0 = time.monotonic()
        logits = forward(ctx, cfg, w, npu_w, state, token, pos)
        t1 = time.monotonic()

        if start is not None:
            total_matmul_us += int((t1 - t0) * 1e6)
            timed_tokens += 1

        if pos < len(tokens) - 1:
            next_token = tokens[pos + 1]
        else:
            next_token = sampler.sample(logits)

        if next_token == 1:
            break

        piece = tokenizer.decode(token, next_token)
        safe_print(piece)
        sys.stdout.flush()
        token = next_token

        if start is None:
            start = time.time()

    print()

    if timed_tokens > 0:
        elapsed = time.time() - start
        tok_s = timed_tokens / elapsed
        ms_per_tok = total_matmul_us / 1000.0 / timed_tokens
        print(f"achieved tok/s: {tok_s:.2f}", file=sys.stderr)
        print(f"forward: {ms_per_tok:.1f} ms/tok", file=sys.stderr)


def _chat_legacy(ctx, cfg, w, npu_w, tokenizer, sampler, cli_prompt, cli_system_prompt, steps):
    state = make_state(cfg)

    user_turn = True
    prompt_tokens = []
    user_idx = 0
    pos = 0
    token = 0
    next_token = 0

    while pos < steps:
        if user_turn:
            if pos == 0:
                if cli_system_prompt is not None:
                    system_prompt = cli_system_prompt
                else:
                    system_prompt = input("Enter system prompt (optional): ")
            if pos == 0 and cli_prompt is not None:
                user_prompt = cli_prompt
            else:
                user_prompt = input("User: ")

            if pos == 0 and system_prompt:
                rendered = f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]"
            else:
                rendered = f"[INST] {user_prompt} [/INST]"

            prompt_tokens = tokenizer.encode(rendered, bos=True, eos=False)
            user_idx = 0
            user_turn = False
            print("Assistant: ", end="", flush=True)

        if user_idx < len(prompt_tokens):
            token = prompt_tokens[user_idx]
            user_idx += 1
        else:
            token = next_token

        if token == 2:
            user_turn = True

        logits = forward(ctx, cfg, w, npu_w, state, token, pos)
        next_token = sampler.sample(logits)
        pos += 1

        if user_idx >= len(prompt_tokens) and next_token != 2:
            piece = tokenizer.decode(token, next_token)
            safe_print(piece)
            sys.stdout.flush()

        if next_token == 2:
            print()

    print()


if __name__ == "__main__":
    main()
