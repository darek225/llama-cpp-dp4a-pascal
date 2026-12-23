# DP4A for Pascal (sm_61): forward-port of the v3 patch series to current llama.cpp

A 3-patch series that speeds up llama.cpp on NVIDIA Pascal cards (GTX 10-series, Tesla P40, and other sm_61 parts) by using DP4A integer dot-product instructions in two places:

1. **A native DP4A GQA flash-attention kernel** (`fattn-dp4a-sm61.cuh`), with sparse-mask compaction.
2. **DP4A MMQ matmul kernels** with lop3 unpackers and register prefetch.

Measured on a GTX 1070 Ti, fast model (Ornith-1.5-9B Q4_K_M), generation at depth, this ported build against stock llama.cpp at the same base:

| KV cache | Depth | Stock llama.cpp | With DP4A port | Gain |
|---|---|---|---|---|
| q8_0 | 16,384 | 28.83 tok/s | 30.71 tok/s | +6.5% |
| q4_0 | 16,384 | 24.62 tok/s | 32.09 tok/s | +30.3% |
| q8_0 | 8,192 | 30.32 tok/s | 32.58 tok/s | +7.5% |

And on the model that motivated the port, Qwen4-35B-A3B: decode at 64k context depth goes from 17.32 to 24.22 tok/s (+39.8%), with the planted-fact needle retrieved correctly on both builds and output quality tied at 5.0/6.

The headline effect: the DP4A flash-attention kernel largely erases the speed penalty that quantized KV cache normally pays at depth. With q4_0 KV at 16k depth, the patched build runs about as fast as q8_0.

Full measurements, methods, and hardware details: [BENCHMARKS.md](BENCHMARKS.md).

## Credit and attribution

**The original v3 patch series is the work of Kenneth Perry (GitHub: s1mply-parad0x1cal).** He designed and wrote the DP4A kernels, the lop3 unpackers, and the MMQ work. The patches in this repo keep his authorship and commit messages.

Our contribution is narrower: the original series was written against an older llama.cpp base (ee46715) that no longer loads current models (it predates Qwen4 tokenizer support, among other drift), so the patches did not apply to current llama.cpp. We forward-ported the three patches onto llama.cpp `8fc9d4a`, adapting the hunks that upstream code motion and refactors had moved, and then ran the verification: full backend-ops suite, determinism checks, and A/B benchmarks. The porting log (every adapted hunk and why) is available on request and summarized in the release notes.

llama.cpp is MIT-licensed (ggml-org). These patches are offered under the same terms.

## Who this is for

Anyone still running llama.cpp on a Pascal card. Pascal has no tensor cores, and upstream attention and matmul kernels are increasingly tuned for newer architectures. DP4A is the one integer dot-product instruction Pascal does have, and this series uses it where it pays: attention at depth and quantized matmul.

## Install

You need llama.cpp at the exact base these patches target:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 8fc9d4a59cb34042b2dcd8ed89fc00b50dad55a3
git am /path/to/patches/0001-*.patch /path/to/patches/0002-*.patch /path/to/patches/0003-*.patch
```

The series applies cleanly with `git am` (verified: applying it to a pristine checkout reproduces the ported tree byte for byte).

## Build

Build with the flags the benchmarks in this repo were produced with (CUDA 12.8, one card, sm_61):

```bash
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA=ON -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_NATIVE=ON \
  -DGGML_CPU_REPACK=ON -DLLAMA_CURL=ON
cmake --build build-cuda -j --target llama-server llama-bench llama-cli test-backend-ops
```

Note `GGML_CUDA_FORCE_MMQ=OFF`. That is the stock production setting and the setting used for every number in this repo.

## Honest disclosures

- **Output text differs slightly from stock.** The DP4A kernels change floating-point accumulation order, so at temperature 0 the patched build produces different (coherent, inspected) text than stock: same meaning, near-tie different wording on some tokens. Output hashes therefore differ from stock. This is a numerics change, not corruption: the full backend-ops suite passes 24,944/24,944, and within the patched build, repeated temperature-0 runs are bit-identical to each other (determinism holds).
- **The DP4A flash-attention path is selective.** It engages for head dimensions 128 and 256 with quantized KV cache (q8_0, q4_0, q4_1) on sm_61. Other configurations fall back to the stock kernels, unchanged.
- **Tested hardware is one card**: an EVGA GTX 1070 Ti (sm_61, 8 GB), driver 580.196.07. The kernels are gated on the sm_61 compute capability, so other Pascal parts should behave the same, but we have only measured this one.
- **What is verified**: backend-ops full suite (PASS, zero failures), temperature-0 determinism within the build, fast-model benchmarks at depth on both the original base and the forward-ported build, Qwen4 loading and benching on the ported build.
- **What is not verified**: multi-GPU, non-61 Pascal variants (sm_60), Windows builds, and long-session stability beyond the benchmark program. The port is new; treat it accordingly.

## Status

Release candidate. The patch series and notes are published here first; an upstream PR offer to ggml-org/llama.cpp follows.
