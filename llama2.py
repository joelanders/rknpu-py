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

Usage::

    python llama2.py stories15M.bin -z tokenizer.bin -i "Once upon a time"
    python llama2.py stories110M.bin -z tokenizer.bin -n 128 -t 0.8
"""
import argparse
import math
import mmap
import struct
import sys
import time

import numpy as np

from rknpu import Device
from rknpu.compute import prepare_weights_fp16, matmul_f32


# ---------------------------------------------------------------------------
# Checkpoint / model config
# ---------------------------------------------------------------------------

CONFIG_FIELDS = ("dim", "hidden_dim", "n_layers", "n_heads",
                 "n_kv_heads", "vocab_size", "seq_len")
CONFIG_SIZE = 7 * 4  # 7 x int32


def read_checkpoint(path):
    """Memory-map a checkpoint file and return (config, weights_data, mmap_obj).

    The config is a dict with the 7 model hyperparameters.
    weights_data is a numpy float32 view starting right after the config header.
    """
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
# NPU weight preparation
# ---------------------------------------------------------------------------

def prepare_npu_weights(dev, cfg, w):
    """Transpose and pack all weight matrices for NPU execution.

    Checkpoint stores weights as [output x input] (row-major).
    prepare_weights_fp16 expects [K x N] = [input x output].
    So we transpose before packing.
    """
    dim = cfg["dim"]
    kv_dim = (cfg["dim"] * cfg["n_kv_heads"]) // cfg["n_heads"]
    hidden_dim = cfg["hidden_dim"]
    n_layers = cfg["n_layers"]

    npu_w = {}
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        npu_w[name] = []

    for l in range(n_layers):
        # wq: [dim, dim] in checkpoint -> transpose to [dim, dim]
        npu_w["wq"].append(prepare_weights_fp16(dev, w["wq"][l].T.copy(), dim, dim))
        # wk: [dim, kv_dim] -> T -> [kv_dim, dim] but NPU wants [K=dim, N=kv_dim]
        npu_w["wk"].append(prepare_weights_fp16(dev, w["wk"][l].T.copy(), dim, kv_dim))
        npu_w["wv"].append(prepare_weights_fp16(dev, w["wv"][l].T.copy(), dim, kv_dim))
        # wo: [dim, dim]
        npu_w["wo"].append(prepare_weights_fp16(dev, w["wo"][l].T.copy(), dim, dim))
        # w1: [dim, hidden_dim] -> T -> [hidden_dim, dim] but K=dim, N=hidden_dim
        npu_w["w1"].append(prepare_weights_fp16(dev, w["w1"][l].T.copy(), dim, hidden_dim))
        # w2: [hidden_dim, dim] -> T -> [dim, hidden_dim] but K=hidden_dim, N=dim
        npu_w["w2"].append(prepare_weights_fp16(dev, w["w2"][l].T.copy(), hidden_dim, dim))
        npu_w["w3"].append(prepare_weights_fp16(dev, w["w3"][l].T.copy(), dim, hidden_dim))

        sys.stderr.write(f"\rpreparing weights: layer {l+1}/{n_layers}")
        sys.stderr.flush()

    # classifier
    npu_w["wcls"] = prepare_weights_fp16(dev, w["wcls"].T.copy(), dim, cfg["vocab_size"])
    sys.stderr.write("\n")

    return npu_w


def free_npu_weights(dev, npu_w):
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        for buf in npu_w[name]:
            dev.free(buf)
    dev.free(npu_w["wcls"])


# ---------------------------------------------------------------------------
# Transformer blocks (numpy)
# ---------------------------------------------------------------------------

def rmsnorm(x, weight):
    ss = np.mean(x * x) + 1e-5
    return weight * (x / math.sqrt(ss))


def softmax(x):
    x_max = np.max(x)
    e = np.exp(x - x_max)
    return e / np.sum(e)


def npu_matmul(dev, x, weight_buf, N):
    """Single-vector matmul: x [dim] -> out [N] via NPU."""
    out = matmul_f32(dev, x.reshape(1, -1), weight_buf, N)
    return out.ravel()


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

def forward(dev, cfg, w, npu_w, state, token, pos):
    dim = cfg["dim"]
    kv_dim = (dim * cfg["n_kv_heads"]) // cfg["n_heads"]
    kv_mul = cfg["n_heads"] // cfg["n_kv_heads"]
    hidden_dim = cfg["hidden_dim"]
    head_size = dim // cfg["n_heads"]
    n_heads = cfg["n_heads"]

    # Token embedding
    x = w["token_embedding_table"][token].copy()

    for l in range(cfg["n_layers"]):
        # Attention RMSNorm
        xb = rmsnorm(x, w["rms_att_weight"][l])

        # KV cache offsets
        key_cache = state["key_cache"]
        value_cache = state["value_cache"]

        # QKV matmuls
        q = npu_matmul(dev, xb, npu_w["wq"][l], dim)
        k = npu_matmul(dev, xb, npu_w["wk"][l], kv_dim)
        v = npu_matmul(dev, xb, npu_w["wv"][l], kv_dim)

        # Store k, v into cache
        key_cache[l, pos, :] = k
        value_cache[l, pos, :] = v

        # RoPE
        for i in range(0, dim, 2):
            head_dim = i % head_size
            freq = 1.0 / (10000.0 ** (head_dim / head_size))
            val = pos * freq
            fcr = math.cos(val)
            fci = math.sin(val)
            # Rotate q
            v0, v1 = q[i], q[i + 1]
            q[i] = v0 * fcr - v1 * fci
            q[i + 1] = v0 * fci + v1 * fcr
            # Rotate k (only up to kv_dim)
            if i < kv_dim:
                v0, v1 = k[i], k[i + 1]
                k[i] = v0 * fcr - v1 * fci
                k[i + 1] = v0 * fci + v1 * fcr

        # Update cache with rotated k
        key_cache[l, pos, :] = k

        # Multihead attention
        xb = np.zeros(dim, dtype=np.float32)
        for h in range(n_heads):
            q_h = q[h * head_size:(h + 1) * head_size]
            att = np.empty(pos + 1, dtype=np.float32)
            for t in range(pos + 1):
                kh_idx = (h // kv_mul) * head_size
                k_t = key_cache[l, t, kh_idx:kh_idx + head_size]
                att[t] = np.dot(q_h, k_t) / math.sqrt(head_size)
            att = softmax(att)
            # Weighted sum of values
            xb_h = np.zeros(head_size, dtype=np.float32)
            for t in range(pos + 1):
                vh_idx = (h // kv_mul) * head_size
                v_t = value_cache[l, t, vh_idx:vh_idx + head_size]
                xb_h += att[t] * v_t
            xb[h * head_size:(h + 1) * head_size] = xb_h

        # Output projection
        xb2 = npu_matmul(dev, xb, npu_w["wo"][l], dim)

        # Residual
        x = x + xb2

        # FFN RMSNorm
        xb = rmsnorm(x, w["rms_ffn_weight"][l])

        # FFN: w2(silu(w1(x)) * w3(x))
        hb = npu_matmul(dev, xb, npu_w["w1"][l], hidden_dim)
        hb2 = npu_matmul(dev, xb, npu_w["w3"][l], hidden_dim)

        # SwiGLU
        hb = hb * (1.0 / (1.0 + np.exp(-hb))) * hb2

        xb = npu_matmul(dev, hb, npu_w["w2"][l], dim)

        # Residual
        x = x + xb

    # Final RMSNorm
    x = rmsnorm(x, w["rms_final_weight"])

    # Classifier
    logits = npu_matmul(dev, x, npu_w["wcls"], cfg["vocab_size"])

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
        # Single-byte pieces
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
        """Binary search for exact string match in sorted vocab."""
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
        # After BOS (1), strip leading whitespace
        if prev_token == 1 and piece and piece[0] == " ":
            piece = piece[1:]
        # Handle raw byte tokens like <0x0A>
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

        # Add dummy prefix (sentencepiece convention)
        if text:
            dummy = self._str_lookup(" ")
            if dummy != -1:
                tokens.append(dummy)

        # Process UTF-8 bytes, building up codepoints
        buf = ""
        for ch in text:
            buf += ch
            # If next char would be a continuation, keep buffering
            # In Python strings are already Unicode, so each char is a codepoint
            tok_id = self._str_lookup(buf)
            if tok_id != -1:
                tokens.append(tok_id)
            else:
                # Byte fallback: encode each UTF-8 byte
                for b in buf.encode("utf-8"):
                    tokens.append(b + 3)
            buf = ""

        # BPE merges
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
    """Print a token piece, skipping non-printable control characters."""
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
        # xorshift64*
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
            # Multinomial sampling
            cdf = 0.0
            for i in range(self.vocab_size):
                cdf += probs[i]
                if coin < cdf:
                    return i
            return self.vocab_size - 1
        else:
            # Top-p (nucleus) sampling
            cutoff = (1.0 - self.topp) / (self.vocab_size - 1)
            indices = np.where(probs >= cutoff)[0]
            filtered_probs = probs[indices]
            order = np.argsort(-filtered_probs)
            sorted_probs = filtered_probs[order]
            sorted_indices = indices[order]

            cumsum = np.cumsum(sorted_probs)
            # Find cutoff index
            mask = cumsum <= self.topp
            last_idx = np.sum(mask)  # include one past threshold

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
# Generation loop
# ---------------------------------------------------------------------------

def generate(dev, cfg, w, npu_w, tokenizer, sampler, prompt, steps):
    tokens = tokenizer.encode(prompt or "", bos=True, eos=False)
    if not tokens:
        print("error: expected at least 1 prompt token", file=sys.stderr)
        return

    kv_dim = (cfg["dim"] * cfg["n_kv_heads"]) // cfg["n_heads"]
    state = {
        "key_cache": np.zeros((cfg["n_layers"], cfg["seq_len"], kv_dim), dtype=np.float32),
        "value_cache": np.zeros((cfg["n_layers"], cfg["seq_len"], kv_dim), dtype=np.float32),
    }

    token = tokens[0]
    start = None
    total_matmul_us = 0
    total_matmul_n = 0
    timed_tokens = 0

    for pos in range(steps):
        t0 = time.monotonic()
        logits = forward(dev, cfg, w, npu_w, state, token, pos)
        t1 = time.monotonic()

        if start is not None:
            total_matmul_us += int((t1 - t0) * 1e6)
            total_matmul_n += 1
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

def chat(dev, cfg, w, npu_w, tokenizer, sampler, cli_prompt, cli_system_prompt, steps):
    kv_dim = (cfg["dim"] * cfg["n_kv_heads"]) // cfg["n_heads"]
    state = {
        "key_cache": np.zeros((cfg["n_layers"], cfg["seq_len"], kv_dim), dtype=np.float32),
        "value_cache": np.zeros((cfg["n_layers"], cfg["seq_len"], kv_dim), dtype=np.float32),
    }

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

        logits = forward(dev, cfg, w, npu_w, state, token, pos)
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

    # Open NPU and prepare weights
    with Device() as dev:
        print(f"model: dim={cfg['dim']}, layers={cfg['n_layers']}, "
              f"heads={cfg['n_heads']}, vocab={cfg['vocab_size']}", file=sys.stderr)
        npu_w = prepare_npu_weights(dev, cfg, w)

        try:
            if args.mode == "generate":
                generate(dev, cfg, w, npu_w, tokenizer, sampler, args.prompt, args.steps)
            else:
                chat(dev, cfg, w, npu_w, tokenizer, sampler,
                     args.prompt, args.system_prompt, args.steps)
        finally:
            free_npu_weights(dev, npu_w)


if __name__ == "__main__":
    main()
