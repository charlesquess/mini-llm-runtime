# A paged C++17 decoder

The useful test here is whether a request still produces the same logits
when another sequence finishes, its KV pages get recycled, and a different
request takes its place. `tools/check.py` compares incremental decoding
with a PyTorch forward pass over each complete prefix.

## Run the six requests

Linux, CMake 3.18+, Python with PyTorch and NumPy. The checkpoint is trained
locally on byte-level copy, reverse and uppercase tasks. It has three layers,
four heads, width 128 and a 128-token context. Training can also run on CPU.

```sh
python3 tools/model.py demo.bin --steps 2000
bash tools/build.sh
ctest --test-dir build-cpu --output-on-failure
python3 tools/check.py build-cpu/mini demo.bin
build-cpu/mini demo.bin --batch 3 --page 4 --pages 24 < tools/prompts.txt
```

On the tested checkpoint the six outputs were `qwen`, `pihckcor`, `LINUX`,
`llama`, `cba` and `TENSOR`. The 37 generated tokens include EOS. Training
may vary by device. The reference test checks both the expected answers and
all 256 logits at each generation step.

### Admission and storage

`Scheduler::submit` can run between ticks; see [the delayed arrival test](tests/arrival.cpp).
The CLI queues stdin at EOF. Each tick advances one byte per active sequence,
including during prompt ingestion. The scheduler reserves enough pages for
the worst case before admitting a request. A large request at the front can
therefore block smaller ones even when some physical pages are free.

One FP32 KV page at `--page 4` costs `4 × 3 × 2 × 128 × 4 = 12,288` bytes.
In the command above, the pool allocates 288 KiB up front. The run used
12 of 24 pages at peak, admitted three replacements and returned all pages.
`free_pages` tracks reuse inside the pool, not memory returned to Linux.

### Why the RTX 3090 took longer

```sh
ARCH=86 bash tools/build.sh cuda
python3 tools/check.py build-cuda/mini demo.bin --cuda
python3 tools/bench.py build-cpu/mini demo.bin --warmup
python3 tools/bench.py build-cuda/mini demo.bin --cuda
python3 tools/bench.py build-cuda/mini demo.bin --cuda --warmup
```

WSL2, CUDA 12.8. `bench.py` uses 64 pages of four tokens, batch limit 3.
Each row is the median of seven processes. TTFT and TPOT use the median
request in each run. TTFT includes queue time; throughput includes prompt
processing in the denominator but counts only generated tokens.

| Backend | TTFT ms | TPOT ms | Output tokens/s | Total ms |
|---|---:|---:|---:|---:|
| x86 CPU, warm | 8.81 | 0.378 | 2,578 | 14.35 |
| CUDA projections, first pass | 79.35 | 1.142 | 345 | 107.34 |
| CUDA projections, warm | 27.99 | 1.220 | 701 | 52.81 |

The first pass excludes loading the file and creating cuBLAS handles, but
includes lazy weight uploads. `--warmup` replays the same workload before
timing. TTFT dropped considerably; subsequent tokens didn't get faster.

`gpu.cu` keeps weights on device. Activations still make a round trip for
each of four projections per layer plus the output head. That's 13 host
synchronizations per tick on one GPU, or 598 across 46 ticks. Attention,
RoPE, RMSNorm, SwiGLU and KV pages stay on CPU. The timing alone cannot
separate transfer cost from launch overhead.

On AArch64, `src/ops.hpp` uses NEON dot products. An RK3588 trace matched
the same 37 choices (maximum absolute logit difference 1.61e-5, rounded up).
CPU `--tp 2` splits dot products locally. Setting `NCCL_ROOT` at CUDA build
time enables `--cuda --tp 2`; the NCCL path compiled but hasn't run on two GPUs.

## Separate Qwen weight check

With Python `gguf` installed, run
`python3 tools/qwen.py build-cpu/qwen_k /path/to/compatible.gguf`.
This reads `blk.3` from a qwen35 GGUF with a 5120 → 1024 Q4_K key
projection and 256-wide key normalization. Three synthetic inputs gave a
maximum absolute difference of 5.16e-6 against dequantized PyTorch FP64.
This checks one projection and two normalizations. Full Qwen generation
in `tools/ollama_stream.py` uses a separate Ollama server.
