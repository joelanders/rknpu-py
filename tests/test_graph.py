# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the ONNX graph compiler (rknpu.graph)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tempfile
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

import pytest

from rknpu import Device
from rknpu.graph import CompiledGraph


# ---------------------------------------------------------------------------
# ONNX model builders (programmatic, no files needed)
# ---------------------------------------------------------------------------

def _make_matmul_model(M, K, N):
    """Build: input[M,K] @ W[K,N] → output[M,N]."""
    W = np.random.randn(K, N).astype(np.float32) * 0.1
    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [M, N])
    W_init = numpy_helper.from_array(W, name='W')
    node = helper.make_node('MatMul', ['X', 'W'], ['Y'])
    graph = helper.make_graph([node], 'matmul_test', [X], [Y],
                              initializer=[W_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    return model, W


def _make_matmul_add_model(M, K, N):
    """Build: input[M,K] @ W[K,N] + bias[N] → output[M,N]."""
    W = np.random.randn(K, N).astype(np.float32) * 0.1
    bias = np.random.randn(N).astype(np.float32) * 0.1
    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [M, N])
    W_init = numpy_helper.from_array(W, name='W')
    bias_init = numpy_helper.from_array(bias, name='bias')
    mm_node = helper.make_node('MatMul', ['X', 'W'], ['mm_out'])
    add_node = helper.make_node('Add', ['mm_out', 'bias'], ['Y'])
    graph = helper.make_graph([mm_node, add_node], 'matmul_add_test',
                              [X], [Y], initializer=[W_init, bias_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    return model, W, bias


def _make_linear_sigmoid_linear_model(M, K1, N1, N2):
    """Build: X @ W1 + b1 → sigmoid → * (X @ W1 + b1) → @ W2 + b2 → Y.

    This is a simplified MLP-like chain.
    """
    W1 = np.random.randn(K1, N1).astype(np.float32) * 0.1
    b1 = np.random.randn(N1).astype(np.float32) * 0.1
    W2 = np.random.randn(N1, N2).astype(np.float32) * 0.1
    b2 = np.random.randn(N2).astype(np.float32) * 0.1

    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [M, K1])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [M, N2])

    nodes = [
        helper.make_node('MatMul', ['X', 'W1'], ['mm1']),
        helper.make_node('Add', ['mm1', 'b1'], ['linear1']),
        helper.make_node('Sigmoid', ['linear1'], ['sig']),
        helper.make_node('Mul', ['linear1', 'sig'], ['gated']),
        helper.make_node('MatMul', ['gated', 'W2'], ['mm2']),
        helper.make_node('Add', ['mm2', 'b2'], ['Y']),
    ]
    inits = [
        numpy_helper.from_array(W1, name='W1'),
        numpy_helper.from_array(b1, name='b1'),
        numpy_helper.from_array(W2, name='W2'),
        numpy_helper.from_array(b2, name='b2'),
    ]
    graph = helper.make_graph(nodes, 'mlp_test', [X], [Y], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    return model, W1, b1, W2, b2


def _save_model(model, path):
    """Save ONNX model to file."""
    onnx.save(model, path)
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture
def dev():
    d = Device()
    yield d
    d.close()


class TestMatMul:
    """Single MatMul through the graph compiler."""

    def test_small(self, dev, tmp_path):
        M, K, N = 4, 64, 32
        model, W = _make_matmul_model(M, K, N)
        path = _save_model(model, str(tmp_path / "matmul.onnx"))

        X = np.random.randn(M, K).astype(np.float32) * 0.1
        graph = CompiledGraph(dev, path)
        result = graph.run(X=X)
        graph.free()

        # CPU reference at FP16 precision
        X16 = X.astype(np.float16).astype(np.float32)
        W16 = W.astype(np.float16).astype(np.float32)
        ref = X16 @ W16

        Y = result['Y']
        max_err = np.max(np.abs(Y - ref))
        print(f"  matmul {M}x{K}x{N}: max_err={max_err:.6f}")
        assert max_err < 0.05, f"max_err={max_err}"

    def test_large_m(self, dev, tmp_path):
        """M=300 needs two M-tiles at K=768, the last one partial."""
        M, K, N = 300, 768, 64
        model, W = _make_matmul_model(M, K, N)
        path = _save_model(model, str(tmp_path / "matmul_large.onnx"))

        X = np.random.randn(M, K).astype(np.float32) * 0.1
        graph = CompiledGraph(dev, path)
        result = graph.run(X=X)
        graph.free()

        X16 = X.astype(np.float16).astype(np.float32)
        W16 = W.astype(np.float16).astype(np.float32)
        ref = X16 @ W16

        Y = result['Y']
        max_err = np.max(np.abs(Y - ref))
        print(f"  matmul {M}x{K}x{N}: max_err={max_err:.6f}")
        assert max_err < 0.05, f"max_err={max_err}"


class TestMatMulAdd:
    """MatMul + bias Add chain."""

    def test_small(self, dev, tmp_path):
        M, K, N = 4, 64, 32
        model, W, bias = _make_matmul_add_model(M, K, N)
        path = _save_model(model, str(tmp_path / "linear.onnx"))

        X = np.random.randn(M, K).astype(np.float32) * 0.1
        graph = CompiledGraph(dev, path)
        result = graph.run(X=X)
        graph.free()

        X16 = X.astype(np.float16).astype(np.float32)
        W16 = W.astype(np.float16).astype(np.float32)
        b16 = bias.astype(np.float16).astype(np.float32)
        ref = (X16 @ W16).astype(np.float16).astype(np.float32)
        ref = (ref + b16).astype(np.float16).astype(np.float32)

        Y = result['Y']
        max_err = np.max(np.abs(Y - ref))
        print(f"  matmul+add {M}x{K}x{N}: max_err={max_err:.6f}")
        assert max_err < 0.1, f"max_err={max_err}"


class TestMLPChain:
    """Multi-op chain: Linear → Sigmoid (CPU) → Mul → Linear."""

    def test_small(self, dev, tmp_path):
        M, K, N1, N2 = 4, 64, 128, 32
        model, W1, b1, W2, b2 = _make_linear_sigmoid_linear_model(M, K, N1, N2)
        path = _save_model(model, str(tmp_path / "mlp.onnx"))

        X = np.random.randn(M, K).astype(np.float32) * 0.1
        graph = CompiledGraph(dev, path)
        result = graph.run(X=X)
        graph.free()

        # CPU reference at FP16 precision
        X16 = X.astype(np.float16).astype(np.float32)
        W1_16 = W1.astype(np.float16).astype(np.float32)
        b1_16 = b1.astype(np.float16).astype(np.float32)
        W2_16 = W2.astype(np.float16).astype(np.float32)
        b2_16 = b2.astype(np.float16).astype(np.float32)

        mm1 = (X16 @ W1_16).astype(np.float16).astype(np.float32)
        linear1 = (mm1 + b1_16).astype(np.float16).astype(np.float32)
        sig = 1.0 / (1.0 + np.exp(-linear1))
        gated = (linear1 * sig).astype(np.float16).astype(np.float32)
        mm2 = (gated.astype(np.float16).astype(np.float32) @ W2_16
               ).astype(np.float16).astype(np.float32)
        ref = (mm2 + b2_16).astype(np.float16).astype(np.float32)

        Y = result['Y']
        max_err = np.max(np.abs(Y - ref))
        print(f"  MLP chain {M}x{K}→{N1}→{N2}: max_err={max_err:.6f}")
        assert max_err < 0.5, f"max_err={max_err}"


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

def run_all():
    ok = True
    dev = Device()

    with tempfile.TemporaryDirectory() as tmp:
        # MatMul small
        M, K, N = 4, 64, 32
        model, W = _make_matmul_model(M, K, N)
        path = _save_model(model, os.path.join(tmp, "matmul.onnx"))
        X = np.random.randn(M, K).astype(np.float32) * 0.1
        graph = CompiledGraph(dev, path)
        result = graph.run(X=X)
        graph.free()
        X16 = X.astype(np.float16).astype(np.float32)
        W16 = W.astype(np.float16).astype(np.float32)
        ref = X16 @ W16
        err = np.max(np.abs(result['Y'] - ref))
        passed = err < 0.05
        ok &= passed
        print(f"  matmul {M}x{K}x{N}: max_err={err:.6f} {'PASS' if passed else 'FAIL'}")

        # MatMul large (two M-tiles, the last one partial)
        M, K, N = 300, 768, 64
        model, W = _make_matmul_model(M, K, N)
        path = _save_model(model, os.path.join(tmp, "matmul_large.onnx"))
        X = np.random.randn(M, K).astype(np.float32) * 0.1
        graph = CompiledGraph(dev, path)
        result = graph.run(X=X)
        graph.free()
        X16 = X.astype(np.float16).astype(np.float32)
        W16 = W.astype(np.float16).astype(np.float32)
        ref = X16 @ W16
        err = np.max(np.abs(result['Y'] - ref))
        passed = err < 0.05
        ok &= passed
        print(f"  matmul {M}x{K}x{N}: max_err={err:.6f} {'PASS' if passed else 'FAIL'}")

        # MatMul + Add
        M, K, N = 4, 64, 32
        model, W, bias = _make_matmul_add_model(M, K, N)
        path = _save_model(model, os.path.join(tmp, "linear.onnx"))
        X = np.random.randn(M, K).astype(np.float32) * 0.1
        graph = CompiledGraph(dev, path)
        result = graph.run(X=X)
        graph.free()
        X16 = X.astype(np.float16).astype(np.float32)
        W16 = W.astype(np.float16).astype(np.float32)
        b16 = bias.astype(np.float16).astype(np.float32)
        ref = (X16 @ W16).astype(np.float16).astype(np.float32)
        ref = (ref + b16).astype(np.float16).astype(np.float32)
        err = np.max(np.abs(result['Y'] - ref))
        passed = err < 0.1
        ok &= passed
        print(f"  matmul+add {M}x{K}x{N}: max_err={err:.6f} {'PASS' if passed else 'FAIL'}")

        # MLP chain
        M, K, N1, N2 = 4, 64, 128, 32
        model, W1, b1, W2, b2 = _make_linear_sigmoid_linear_model(M, K, N1, N2)
        path = _save_model(model, os.path.join(tmp, "mlp.onnx"))
        X = np.random.randn(M, K).astype(np.float32) * 0.1
        graph = CompiledGraph(dev, path)
        result = graph.run(X=X)
        graph.free()
        X16 = X.astype(np.float16).astype(np.float32)
        W1_16 = W1.astype(np.float16).astype(np.float32)
        b1_16 = b1.astype(np.float16).astype(np.float32)
        W2_16 = W2.astype(np.float16).astype(np.float32)
        b2_16 = b2.astype(np.float16).astype(np.float32)
        mm1 = (X16 @ W1_16).astype(np.float16).astype(np.float32)
        linear1 = (mm1 + b1_16).astype(np.float16).astype(np.float32)
        sig = 1.0 / (1.0 + np.exp(-linear1))
        gated = (linear1 * sig).astype(np.float16).astype(np.float32)
        mm2 = (gated.astype(np.float16).astype(np.float32) @ W2_16
               ).astype(np.float16).astype(np.float32)
        ref = (mm2 + b2_16).astype(np.float16).astype(np.float32)
        err = np.max(np.abs(result['Y'] - ref))
        passed = err < 0.5
        ok &= passed
        print(f"  MLP chain {M}x{K}->{N1}->{N2}: max_err={err:.6f} {'PASS' if passed else 'FAIL'}")

    dev.close()
    print()
    print("test_graph: ALL PASSED" if ok else "test_graph: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
