# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a small ONNX graph (a ViT-style MLP block) with CompiledGraph."""
import os
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
from _common import err, bench

from rknpu import Device
from rknpu.graph import CompiledGraph

rng = np.random.default_rng(0)
S, D, F = 64, 256, 1024
W1 = (rng.standard_normal((D, F)) / np.sqrt(D)).astype(np.float32)
b1 = (rng.standard_normal(F) * 0.1).astype(np.float32)
W2 = (rng.standard_normal((F, D)) / np.sqrt(F)).astype(np.float32)
b2 = (rng.standard_normal(D) * 0.1).astype(np.float32)

nodes = [
    helper.make_node("MatMul", ["x", "W1"], ["h"]),
    helper.make_node("Add", ["h", "b1"], ["hb"]),
    helper.make_node("Mul", ["hb", "k"], ["hk"]),
    helper.make_node("Sigmoid", ["hk"], ["s"]),
    helper.make_node("Mul", ["hb", "s"], ["g"]),
    helper.make_node("MatMul", ["g", "W2"], ["o"]),
    helper.make_node("Add", ["o", "b2"], ["y"]),
]
inits = [numpy_helper.from_array(a, n) for a, n in
         [(W1, "W1"), (b1, "b1"), (W2, "W2"), (b2, "b2"), (np.array(1.702, np.float32), "k")]]
graph = helper.make_graph(nodes, "mlp",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, S, D])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, S, D])],
                          inits)
path = os.path.join(tempfile.mkdtemp(), "mlp.onnx")
onnx.save(helper.make_model(graph), path)

x = rng.standard_normal((1, S, D)).astype(np.float32)
hb = x @ W1 + b1
ref = (hb / (1 + np.exp(-1.702 * hb))) @ W2 + b2

with Device() as dev:
    g = CompiledGraph(dev, path)
    out = g.run(x=x)["y"]
    err(f"mlp {S}x{D}->{F}->{D}", out, ref)
    print(f"{'':<28} npu {bench(lambda: g.run(x=x), 10):7.2f} ms   "
          f"numpy {bench(lambda: (lambda h: (h / (1 + np.exp(-1.702 * h))) @ W2 + b2)(x @ W1 + b1), 10):7.2f} ms")
    g.free()
