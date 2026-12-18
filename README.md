# mini-llm-runtime

A small C++17 decoder-only inference runtime built to make runtime concepts
reviewable on CPU, ARM64 and CUDA. It is an engineering prototype, not a
replacement for llama.cpp, vLLM or a vendor NPU runtime.

## Implemented

- MINI01 binary checkpoint with explicit dimensions, length validation and
  contiguous weight arena.
- RMSNorm, RoPE, numerically stable Softmax, causal multi-head attention and
  gated MLP.
- Paged KV cache: fixed-size pages, admission reservation, page reuse and
  teardown leak checks.
- Continuous batching scheduler: new requests enter at tick boundaries while
  shorter requests finish; `--trace` exports logits for reference comparison.
- CPU projection backend and ARM64 NEON dot product.
- CUDA projection backend using cuBLAS. Tensor parallel mode is implemented
  behind NCCL when more than one visible GPU is available.
- TTFT, TPOT, throughput, RSS, scratch, weight and KV memory reporting.
- CPU sanitizer build, delayed-arrival scheduler test and PyTorch numerical
  reference checks.
- `tools/qwen.py` validates our RMSNorm and Q4_K dequantized key projection
  against a real local `Qwen3.8-27B-UD-Q4_K_M.gguf`. It does not claim to run
  the entire Qwen3.8 architecture: the model uses `qwen35` SSM/attention
  blocks and multiple GGUF quantization formats.

## Build

Python tools require PyTorch and NumPy. `tools/qwen.py` additionally requires the `gguf` package. No checkpoints are distributed.

```bash
python3 tools/model.py demo.bin --steps 2000
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure

# WSL2 + RTX 3090, CUDA 12.8
NCCL_ROOT=$HOME/.local/lib/python3.10/site-packages/nvidia/nccl \
  bash tools/build.sh cuda
```

## Run

```bash
./build-cpu/mini demo.bin --batch 3 --page 4 --pages 24 < tools/prompts.txt
./build-cuda/mini demo.bin --cuda --batch 3 --page 4 --pages 24 < tools/prompts.txt
./build-cpu/mini demo.bin --trace logits.bin < tools/prompts.txt
```

`--tp 2` on CPU simulates partitioned dot products. `--cuda --tp 2` requires two visible CUDA devices and a build with NCCL. The current
machine exposes one RTX 3090, so the runtime rejects that request explicitly.

## Verification

```bash
python3 tools/check.py build-cpu/mini demo.bin
python3 tools/bench.py build-cpu/mini demo.bin
python3 tools/qwen.py build-cpu/qwen_k /path/to/compatible.gguf
```

## Verified results

The checkpoint was trained locally on the RTX 3090 using a synthetic byte-level
copy/reverse/uppercase task. All CPU, CUDA and RK3588 runs selected the same
37 greedy tokens as the PyTorch reference.

| Backend | TTFT median | TPOT median | Output throughput |
| --- | ---: | ---: | ---: |
| WSL2 x86 CPU | 8.55 ms | 0.371 ms | 2558 tok/s |
| RTX 3090 projection backend | 79.26 ms | 1.18 ms | 334 tok/s |
| RK3588 ARM NEON | 21.42 ms | 0.469 ms | 1310 tok/s |

The CUDA result is slower because only projection GEMMs are offloaded and every
layer copies activations between host and device. This is an intentional
profiling result: a useful GPU backend must keep the full layer graph and KV
cache on device.

Qwen Q4_K replay:

```text
blk.3.attn_norm.weight [5120] F32
blk.3.attn_k.weight    [5120, 1024] Q4_K
blk.3.attn_k_norm.weight [256] F32
case 0 max_abs 3.39e-06
case 1 max_abs 5.16e-06
case 2 max_abs 3.17e-06
```

The installed local Ollama `qwen3.8:27b` model also generated a streaming
answer through `tools/ollama_stream.py`; one short prompt measured
`41.81 tok/s` server-side decode after a `7.51 s` load.

## Known boundaries

- MINI01 uses a byte vocabulary and synthetic weights; it is not a Qwen
  checkpoint loader.
- CUDA currently offloads linear projections only. Attention, activation,
  normalization and KV cache remain on CPU.
- TP code requires at least two visible devices to validate NCCL collectives.
- No sampling, tokenizer, speculative decoding, distributed scheduler,
  quantized MINI01 weights, async device graph or production fault recovery.
