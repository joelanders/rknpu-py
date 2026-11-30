# rknpu-py

Python library for the RK3588 NPU. It builds register command buffers itself
and submits them to the kernel driver through ioctls, without Rockchip's
closed-source runtime libraries.

It started as a port of the C++ library [rknpu](https://github.com/joelanders/rknpu)
and grew more ops.

Tested on a Radxa ROCK 5B+ with the vendor kernel (6.1, rknpu driver 0.9.7).
Needs `numpy`; `onnx` for `rknpu.graph`; `clang` for the JIT used by
`llama2.py`.

## llama2.c

`llama2.py` is Karpathy's llama2.c ported to Python. The matmuls run on the
NPU. The other ops (RMSNorm, RoPE, attention, SiLU) are small C kernels
compiled with clang at startup, and the whole forward pass is replayed from a
precomputed plan. `--legacy` runs them in NumPy instead. Model files are the
ones from llama2.c.

```
$ python llama2.py stories110M.bin -z tokenizer.bin -i "once upon a time" -s 42
model: dim=768, layers=12, heads=12, vocab=32000
jit: execution plan compiled
once upon a time, there was a girl called Lily. She was three years old and very curious.
One day, Lily was walking through the woods when she came to a large stream. She looked into the water, wondering what was down there. She was a bit frightened, but she decided to take a closer look.
Suddenly, Lily heard a noise. She looked around and saw a big fish with big eyes. She smiled and said, "Hello fishy! Do you want to be my friend?"
The fish nodded and smiled. Lily was very happy. She watched as the fish swam around the stream. Then the fish asked her a question. "What do you want to do?"
Lily thought for a moment. Then she smiled and said, "Let's play!"
The fish smiled and they began to play. Lily and the fish had lots of fun playing together in the stream. After a while, Lily had to go home. She said goodbye to her new friend and waved as she walked away.
Lily was no longer frightened, she was very happy!
achieved tok/s: 23.23
forward: 42.3 ms/tok
```

```
$ python llama2.py stories15M.bin -z tokenizer.bin -i "once upon a time" -s 42
model: dim=288, layers=6, heads=6, vocab=32000
jit: execution plan compiled
once upon a time, there was a man and his wife. The man was three years old and the wife was three. Every day, the man would feed the children in the park, but the mother and her husband were not happy. The father was wise and made his wife laugh. He decided to show her something special.
...
achieved tok/s: 101.89
forward: 9.2 ms/tok
```

## Examples

Each script checks the NPU result against NumPy. Errors are against an FP32
reference, so they include FP16 rounding.

### Matmul

```python
from rknpu import Device, MatmulContext, prepare_weights_fp16

with Device() as dev:
    wbuf = prepare_weights_fp16(dev, W, K, N)   # pack weights once
    ctx = MatmulContext(dev, K, N)              # preallocate buffers and regcmds
    C = ctx.run(A, M, wbuf)                     # A: [M, K] float32 -> C: [M, N]
```

```
$ python examples/matmul.py
matmul 1x768x768             shape=(1, 768)         max_abs_err=0.0009  nmse=7.9e-08
                             npu    0.92 ms   numpy    0.27 ms
matmul 64x768x3072           shape=(64, 3072)       max_abs_err=0.0013  nmse=8.7e-08
                             npu    5.26 ms   numpy    7.29 ms
matmul 256x2048x2048         shape=(256, 2048)      max_abs_err=0.0014  nmse=8.6e-08
                             npu   14.17 ms   numpy   45.13 ms
```

NumPy here is OpenBLAS on all 8 CPU cores. The NPU times include converting
to FP16 and scattering into the NPU's tiled layout on the CPU.

### Activations

Sigmoid, tanh and exp use the NPU's lookup-table unit. SiLU and GELU are a
LUT pass followed by an elementwise multiply.

```
$ python examples/activations.py
sigmoid  (LUT)               shape=(128, 512)       max_abs_err=0.0004  nmse=3.1e-08
silu     (LUT + EW mul)      shape=(128, 512)       max_abs_err=0.0050  nmse=1.2e-07
gelu     (LUT + EW mul)      shape=(128, 512)       max_abs_err=0.0134  nmse=2.5e-06
exp      (LUT, x <= 0)       shape=(128, 512)       max_abs_err=0.0006  nmse=1.0e-07
softmax  (exp on NPU)        shape=(128, 512)       max_abs_err=0.0001  nmse=1.4e-06
```

### Conv2d and pooling

```
$ python examples/conv_pool.py
conv2d 3x3 s1 p1 +relu       shape=(16, 16, 32)     max_abs_err=0.0012  nmse=8.7e-08
maxpool 2x2 s2               shape=(8, 8, 32)       max_abs_err=0.0010  nmse=4.0e-08
```

`conv2d_f32` does not tile, so the feature map has to fit in the convolution
buffer. It has been tested up to 30x30x64.

### Attention

Q·Kᵀ and attn·V are NPU matmuls, exp is the NPU LUT, and the max, sum and
causal mask are on the CPU.

```
$ python examples/sdpa.py
sdpa causal 8 heads          shape=(8, 128, 64)     max_abs_err=0.0352  nmse=1.3e-05
```

### ONNX graph

`rknpu.graph.CompiledGraph` runs a small ONNX graph: MatMul, Add, Mul and
Sigmoid on the NPU; LayerNormalization, Softmax, Reshape, Transpose, Split
and Concat on the CPU. Buffers are freed when their last consumer has run.

```
$ python examples/onnx_mlp.py
mlp 64x256->1024->256        shape=(1, 64, 256)     max_abs_err=0.0023  nmse=3.9e-07
                             npu    4.80 ms   numpy    2.00 ms
```

## What runs where

| NPU | CPU |
|---|---|
| matmul in fp16, int8, bf16, int16; fused ReLU | int8 requantization |
| elementwise add, sub, mul, and broadcast versions; scalar mul | ReLU, leaky ReLU, ELU |
| sigmoid, tanh, exp (LUT); SiLU, GELU | RMSNorm, LayerNorm |
| conv2d (small feature maps); avg/max/min pooling | softmax max and sum |
| | division |

## Tests

The tests need the NPU.

```
$ python run_tests.py
...
matmul_fp16: 76 passed, 0 failed, 0 skipped
elementwise: 256 passed, 0 failed
conv2d: 74 passed, 0 failed, 0 skipped
pool: 47 passed, 0 failed, 1 skipped
activations: 504 passed, 0 failed
...
ALL TESTS PASSED
```

`tests/test_norms.py`, `test_sdpa.py`, `test_graph.py` and
`test_batch_submit.py` are run directly with `python tests/<name>.py` and
pass. `tests/test_liveness.py` runs under pytest and doesn't need the NPU.

`tests/test_conv2d_mode6.py` fails all 33 cases: mode 6 is the conv layout
Rockchip's runtime uses, and it was never made to work. One max-pool shape
(8x8x32, 2x2, stride 2) times out on the NPU and is skipped.

## License

GPL-3.0-or-later. Contains code ported from
[rk3588-npu](https://github.com/mtx512/rk3588-npu) by Jasbir Matharu.
`llama2.py` is adapted from [llama2.c](https://github.com/karpathy/llama2.c)
(MIT). See NOTICE.
