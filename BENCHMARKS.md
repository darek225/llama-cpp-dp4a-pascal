# Benchmarks: DP4A v3 on Pascal (GTX 1070 Ti)

All numbers measured on one machine, one card, December 22-23, 2026. Raw records are in `records/dp4a-records.jsonl` (old-base A/B) and the porting log; every table below names its build, base commit, and flags.

## Test machine

| Component | Detail |
|---|---|
| GPU | EVGA GeForce GTX 1070 Ti, sm_61, 8 GB |
| GPU clocks | +200 MHz core / +650 MHz memory overclock, 217 W power limit; SM pinned at 1607 MHz and memory at 4131 MHz under decode load |
| Driver | NVIDIA 580.196.07 (last branch with Pascal support) |
| CUDA | 12.8 (nvcc) |
| CPU | AMD Ryzen 7 1700X. Item-1 tables (old base): 3800 MHz @ 1.35 V ("CPU_3800"). Port verification: 3900 MHz @ 1.40 V ("CPU_3900") |
| RAM | 32 GB DDR4-2800 (4 mixed sticks), the platform for the MoE expert streaming in the Qwen4 rows |
| OS | Ubuntu 24.04 |

## Methods

- **llama-bench tg128**: text generation, 128 tokens per run, 3 repetitions, mean reported. `-ngl 99`, flash attention on.
- **Server A/B (decode900)**: a private llama-server per build, fast-seat preset flags held identical across builds (ctx 32768, ngl 99, q8_0 K/V, FA on, cache-reuse 256, parallel 1). Five 900-token generations at temperature 0 after a warmup; mean and coefficient of variation reported. The same harness also runs the determinism pair: two identical temperature-0 requests, SHA-256 of the output text compared.
- **test-backend-ops**: `test-backend-ops test -b CUDA0`, the full ggml CUDA operation suite (24,944 tests).

## Table 1: llama-bench, fast seat, old base vs production (CPU_3800)

Model: Ornith-1.5-9B Q4_K_M. The two ee46715 trees were built with `GGML_CUDA_FORCE_MMQ=ON`; production 8fc9d4a with stock flags (FORCE_MMQ=OFF). This is the comparison that motivated the forward-port.

| KV cache | Depth | ee46715 stock | ee46715 + DP4A v3 | Production 8fc9d4a | DP4A vs production |
|---|---|---|---|---|---|
| q8_0 | 8,192 | 31.00 | 33.44 | 31.36 | +6.6% |
| q8_0 | 16,384 | 29.48 | 32.16 | 29.83 | +7.8% |
| q4_0 | 8,192 | 29.03 | 33.77 | 29.33 | +15.1% |
| q4_0 | 16,384 | 25.58 | 32.59 | 25.91 | +25.8% |

(tok/s, tg128 mean of 3.)

## Table 2: server-level A/B, fast seat (CPU_3800)

| Build | Decode900 mean (tok/s) | CV | Determinism pair | Det hash |
|---|---|---|---|---|
| ee46715 stock | 32.68 | 0.02% | identical | 6f3f62d60942... |
| ee46715 + DP4A v3 | 34.37 | 0.02% | identical | 03d959b4ac59... |
| Production 8fc9d4a | 33.13 | 0.02% | identical | 6f3f62d60942... |

DP4A vs production at server level: **+3.7%**. The patched build's output hash differs from stock (kernel numerics); the divergent output was read and is coherent prose with near-tie wording differences, not corruption. Stock ee46715 and production 8fc9d4a produce the identical hash to each other.

## Table 3: test-backend-ops (correctness screen)

| Build | Result |
|---|---|
| ee46715 + DP4A v3 | PASS, exit 0, zero FAIL |
| 8fc9d4a + forward-port (this release) | PASS, 24,944/24,944, zero FAIL (clean rerun on an idle GPU; see note) |

Notes on the screens, because the details matter on hardware this old:

- The ported build's first screen passed 24,943/24,944, the single failure being a `cudaMalloc` out-of-memory in a large GET_ROWS case, because a second benchmark job started on the same 8 GB card mid-screen and took 6,326 MiB. The case never executed. Rerun unchanged on a clear GPU: 24,944/24,944.
- In three further full screens of the ported build run by an independent verifier, each dropped exactly one different marginal case (a ROPE sentinel check, the same GET_ROWS allocation under contention again, a MEAN sentinel check). That pattern demanded a control, so the verifier built the STOCK 8fc9d4a tree (no patches, same flags) and ran the identical suite: **stock also scored 24,943/24,944**, dropping a bf16 MUL_MAT case at 2x its error tolerance. Conclusion: on this overclocked 1070 Ti, the 24,944-case suite drops roughly one marginal case per run regardless of whose kernels are in the build. It is a property of the platform under test load, not of these patches. The two sentinel cases and the GET_ROWS case each pass repeatedly in isolation (714/714 ROPE cases and 258/258 GET_ROWS cases, twice each, on the ported build).

## Table 4: Qwen4-35B-A3B (the reason for the port)

Model: Qwen4-35B-A3B UD-Q4_K_M, llama-bench tg128, q8_0 KV, ncmoe 36.

| Build | Depth 8,192 | Depth 16,384 |
|---|---|---|
| ee46715 stock | model fails to load | model fails to load |
| ee46715 + DP4A v3 | model fails to load | model fails to load |
| Production 8fc9d4a | 23.26 tok/s | 22.12 tok/s |
| 8fc9d4a + forward-port | loads and runs (Table 5) | loads and runs (Table 5) |

The ee46715 base predates Qwen4 tokenizer support: both trees exit immediately with `unknown pre-tokenizer type: 'qwen4'`. The patched build on that base could never serve the model the win mattered most for. That is the entire reason this forward-port exists.

## Table 5: ported build A/B vs stock 8fc9d4a (CPU_3900, RAM 2800)

Same-session A/B, both builds measured back to back on the same night (Dec 23, 2026). The win reproduces on the current base.

Fast seat (Ornith-1.5-9B Q4_K_M), llama-bench tg128:

| KV cache | Depth | Stock 8fc9d4a | 8fc9d4a + port | Delta |
|---|---|---|---|---|
| q8_0 | 8,192 | 30.32 | 32.58 | +7.5% |
| q8_0 | 16,384 | 28.83 | 30.71 | +6.5% |
| q4_0 | 8,192 | 28.57 | 32.93 | +15.3% |
| q4_0 | 16,384 | 24.62 | 32.09 | +30.3% |

Qwen4-35B-A3B UD-Q4_K_M, server protocol (private server per build, preset-identical; decode512 = mean generation speed on a 512-token protocol; needle = planted-fact retrieval inside a 64,802-token context, with decode speed measured at that depth):

| Measure | Stock 8fc9d4a | 8fc9d4a + port | Delta |
|---|---|---|---|
| decode512 | 24.38 tok/s | 26.19 tok/s | +7.4% |
| Needle at 64k | PASS, 17.32 tok/s at depth | PASS, 24.22 tok/s at depth | +39.8% |
| Determinism pair | identical (hash 960e658b2f8b21f3) | identical (hash 960e658b2f8b21f3) | same output |
| Quality battery (6 tasks) | 5.0 / 6.0 (production reference) | 5.0 / 6.0 | tied |

Two things worth noticing. First, the Qwen4 determinism hash is the SAME on both builds: for this model the ported build's temperature-0 output is byte-identical to stock on the protocol prompt, even though the fast seat's output differs (Table 2 pattern). Second, the depth decode gap (+39.8% at 64k) is the DP4A flash-attention kernel working on the smart seat exactly as designed: attention cost at depth is where Pascal bleeds, and that is what the kernel removes.

## Table 6: seat-completion verification on the ported build (Dec 23, 2026)

The port was adopted as the production build on the test machine (llama.cpp router + orchd front end) after every seated model was verified working on it. Checks ran through the production path (orchd seats) on the ported build `f54e17733`, except where a private server is noted. Decode figures are single-stream, temperature 0.

| Seat | Model | Check on ported build | Decode figure |
|---|---|---|---|
| smart | Qwen4-35B-A3B UD-Q4_K_M | Full A/B (Table 5) + quality battery 5.0/6 + needle PASS at 127,920 tokens | 30.93 tok/s (15-min soak mean, 52 runs, production router; record run #2) |
| coder | Qwen4-35B-A3B UD-Q4_K_M (same preset as smart) | Seat check 200 through orchd; same binary/preset as smart | same as smart |
| fast | Ornith-1.5-9B (MTP variant + draft-mtp) | Seat check 200; llama-bench A/B (Table 5) | 41.3 tok/s decode512 (prose protocol, production router); 60.6 tok/s short coding generation (draft acceptance 82%) |
| router | Qwen3.5-4B Q4_0 | Seat check 200 through orchd | 63.7 tok/s (256-token generation) |
| quick-coder | Qwen2.5-Coder-7B-Instruct Q5_0 | Seat check 200 through orchd | 38.4 tok/s (256-token generation) |
| uncensored-fast | Qwen3.5-9B-Uncensored Q4_K_M | Seat check 200 (flagged client); 403 for unflagged client, as designed | 35.0 tok/s (256-token generation) |
| uncensored-smart | Qwen4-35B-A3B-abliterated IQ4_XS | Seat check 200 (flagged client); 403 unflagged | 10.3 tok/s (256-token generation; this seat keeps its own n-cpu-moe 36 + q4_0 KV preset) |
| stretch | gpt-oss-120b MXFP4 | Seat check 200 through orchd | n/a (throughput not the seat's role) |
| embed | Qwen3-Embedding-0.6B Q8_0 | Embeddings endpoint 200, 1024-dim output, clear-card window | 2.0 s per request incl. load-free call |
| rerank | Qwen3-Reranker-0.6B Q4_K_M | Rerank endpoint 200 in a clear-card window | see note |

Note on rerank: the reranker loads and responds on the ported build, and its scores are near-zero and semantically unordered — but a controlled A/B shows the **stock build produces the same scores** (e.g. the obviously relevant document scores 1.43e-09 on both builds). That is a pre-existing llama.cpp / Qwen3-Reranker configuration property on this machine, not a port regression; it is disclosed here rather than hidden.

Note on embed/rerank loading: with a large chat seat resident, the router's fit check aborts these small models' loads instead of evicting (a llama.cpp router behavior seen identically on the stock build during the pre-port seat audit). In a clear-card window both load and serve normally on the ported build.

## Determinism records

| Build | Hash A | Hash B | Identical |
|---|---|---|---|
| Production 8fc9d4a | 6f3f62d60942fa65e1dbd14b421413a1eb1d6ead4529b978e30d43ee8e601742 | same | yes |
| ee46715 + DP4A v3 | 03d959b4ac595c48c22ef941d93caf810f8e9817037c8b4daf73dd24cf7ddb0e | same | yes |
| 8fc9d4a + forward-port | bc4ff963a36358848053df0ef47f56300128936cb299b748dd158b3b7bfc044f | same | yes |

Each build is deterministic with itself at temperature 0. Hashes differ across builds because the DP4A kernels accumulate in a different order. An independent re-run of the ported build's pair is part of the release gates.
