# How vLLM serves many requests on one GPU

Why would a GPU with enough cache for 700 requests leave 64 of 320 users waiting?

The [interactive presentation](./index.html) follows a request from model loading through its final generated token. It shows how two decisions shape inference performance. **PagedAttention** determines how attention reads a sequence’s history from GPU memory. **Continuous batching** determines which requests get to run together at each step.

The presentation uses two connected examples. An 80 GiB GPU illustrates capacity planning for Llama 3 8B. A smaller simulation follows eight color-coded requests so individual tokens, memory allocations, and scheduling decisions remain visible.

![Live engine at step 5. Request E starts prefill after D finishes, while A, B, and C continue decoding.](previews-v3/engine.png)

## Where GPU memory goes

The model weights are shared by all requests. Each sequence also needs its own attention history, which grows as the model processes more tokens. The memory bar at the top of the presentation separates those costs.

With `--gpu-memory-utilization 0.90`, the example budgets 72 GiB of an 80 GiB GPU for the vLLM instance.

| Memory region | Size | What it holds |
| --- | ---: | --- |
| Model weights | 15 GiB | Approximately 8 billion parameters stored in FP16 |
| Runtime memory | 5 GiB | Estimated space for activations, execution graphs, and temporary buffers |
| KV cache pool | 52 GiB | Reusable blocks that hold the attention history of active sequences |
| Headroom | 8 GiB | Memory outside the instance’s budget |

The **52 GiB** cache estimate comes from subtracting 15 GiB and 5 GiB from the 72 GiB budget. The weights stay resident between requests. When a request finishes in the simulation, its blocks become available to other requests while the pool remains allocated.

![The 80 GiB GPU budget splits into 15 GiB of weights, 5 GiB of runtime costs, 52 GiB of KV cache, and 8 GiB of headroom.](previews-v3/load.png)

## How many tokens fit in the KV cache?

Attention uses a query to determine which earlier positions matter. The **keys** help determine how much attention each position receives, and the **values** supply the information combined into the result. Caching keys and values lets the model reuse earlier computations as it generates new tokens.

Llama 3 8B uses grouped-query attention. Its 32 query heads share 8 key/value heads. Each head has 128 values, and each FP16 value occupies 2 bytes. Across 32 layers, one cached token requires

```text
2 (key and value) × 32 layers × 8 KV heads × 128 values × 2 bytes
= 131,072 bytes
= 128 KiB per token
```

With 16 token positions per page, the memory budget translates into a fixed number of pages.

| Calculation | Result |
| --- | ---: |
| 16 positions × 128 KiB | 2 MiB per page |
| 52 GiB × 1,024 MiB/GiB ÷ 2 MiB | 26,624 pages |
| 26,624 pages × 16 positions | 425,984 token positions |

![KV cache calculation from 128 KiB per token to 2 MiB per page and 425,984 token positions.](previews-v3/math.png)

The number of sequences that fit depends on their lengths. Each sequence occupies whole pages, including any unused positions in its last page.

## Why 64 users can be waiting

The calculator assumes one sequence per user. Each sequence has 512 prompt positions and 88 cached decode positions. Those 600 positions require 38 pages because 37 pages hold only 592 positions. The allocation is 76 MiB, with eight positions unused.

| Cached positions per sequence | Pages per sequence | Sequences that fit in memory | Can run out of 320 | Waiting |
| ---: | ---: | ---: | ---: | ---: |
| 600 | 38 | 700 | 256 | 64 |
| 2,048 | 128 | 208 | 208 | 112 |
| 4,096 | 256 | 104 | 104 | 216 |

At 600 positions, **the scheduler’s 256-sequence limit** leaves 64 users waiting. At 2,048 positions, memory becomes the tighter constraint. Raising the sequence limit alone would leave the 208-sequence ceiling unchanged.

![At 600 positions per sequence, memory fits 700 sequences but the scheduler admits only 256 of 320 users.](previews-v3/limits.png)

These estimates assume a decode-only step with one token per active sequence and a budget of 2,048 tokens. Prompt processing shares that budget when prefill and decode run together.

## How a request grows during prefill and decode

Request A begins with a 30-token prompt. **Prefill** processes the prompt, writes 30 KV positions, and produces the first output token. **Decode** then processes one previously generated token per step to predict the next one.

| Stage | Cached positions | Pages held | What changes |
| --- | ---: | ---: | --- |
| Prefill | 30 | 2 | The second page has two open positions. |
| Decode steps 1 and 2 | 31, then 32 | 2 | Decode fills the remaining positions in the second page. |
| Decode step 3 | 33 | 3 | The engine allocates another page. |
| Decode step 4 | 34 | 3 | The model produces its fifth and final output token. |
| Completion | 0 | 0 | All three pages return to the free pool. |

![Request A fills two pages, then its third decode step places position 33 in physical page P9.](previews-v3/prefill.png)

Prompt and decode data can share a page. The solid and striped cells show when each position entered the cache. The final sampled token needs no further decode step, which explains why five output tokens add only four cached positions.

## How PagedAttention reduces wasted memory

A sequence’s token positions have a logical order. Its physical pages can be scattered across GPU memory. A block table records the mapping so the attention kernel can find the right data.

| Logical block for A | Token positions | Physical page |
| --- | --- | --- |
| L0 | 1–16 | P7 |
| L1 | 17–32 | P12 |
| L2 | 33–48 | P9 |

When position 33 arrives, the engine adds P9 to the table. The first 32 positions stay where they are.

The allocation comparison holds scheduling constant. Requests A–D have prompts of 30, 47, 14, and 31 tokens, totaling 122 positions. The fixed baseline reserves space for 64 positions per request.

| Allocation policy | Pages held | Unused positions inside allocations | Pages still free out of 16 |
| --- | ---: | ---: | ---: |
| Fixed reservation | 16 | 134 | 0 |
| On-demand paging | 8 | 6 | 8 |

![The same four prompts occupy 16 pages with fixed reservations and eight pages with on-demand paging.](previews-v3/paging.png)

Paging leaves **eight pages, or 16 MiB**, available for other work in this example. The smaller 16-page view makes the allocation decisions visible within the larger GPU memory pool.

## How continuous batching keeps slots busy

The scheduling comparison uses the same paged allocator on both sides. Eight requests arrive together, and four slots are available. The difference appears when request D finishes at the end of step 4.

| Iteration | Static batching | Continuous batching |
| --- | --- | --- |
| 4 | D finishes. | D finishes. |
| 5 | D’s slot sits idle while A, B, and C decode. | E starts prefill in D’s slot while A, B, and C decode. |
| 6 | A’s slot also sits idle. | F takes A’s slot. |
| 12 | E, F, G, and H start together after B finishes. | E and F have already finished. G and H continue. |

![Side-by-side timelines show E starting at step 5 with continuous batching and step 12 with static batching.](previews-v3/batching.png)

Both runs perform eight prefills and 42 decode operations. Static batching takes **19 iterations** with 65.8% slot utilization. Continuous batching takes **15 iterations** with 83.3% slot utilization.

The live engine view shows how the token budget can also delay admission. With a budget of 32 tokens, A’s prompt consumes 30 positions in the first iteration. Only two positions of B’s prompt fit. The remaining prompt work carries over to later iterations, even though two sequence slots are still open. This is **chunked prefill**.

## How the vLLM settings interact

| Setting | Effect in the presentation |
| --- | --- |
| `--gpu-memory-utilization` | Sets the fraction of GPU memory budgeted for the engine during automatic sizing. |
| `--kv-cache-memory-bytes` | Sets KV capacity directly per GPU, overriding automatic cache sizing. The calculator converts GiB to bytes. |
| `--kv-cache-dtype` | Changes the storage cost per cached value. The example models FP16 at two bytes and FP8 at one byte. |
| `--block-size` | Sets the number of token positions per page and affects rounding at the end of each sequence. |
| `--max-model-len` | Bounds the combined prompt and output length. Paged allocation grows with the sequence. |
| `--max-num-seqs` | Limits the number of sequences processed in an iteration. |
| `--max-num-batched-tokens` | Limits the total token work shared across prefill and decode in an iteration. |

The calculator recomputes page size, pool capacity, memory per sequence, and estimated running and waiting counts as these inputs change. It also shows the corresponding example vLLM launch command.

![The calculator combines GPU memory, cache precision, engine flags, and demand to estimate running and waiting requests.](previews-v3/calculator.png)

## What the simulation measures

Slot utilization describes how often the illustrated scheduler has work in each slot. GPU hardware utilization, latency, and throughput require measurements on a running system. A long prefill and a single-token decode can take very different amounts of time.

The simulation assumes one GPU, full attention, and independent sequences. It excludes prefix sharing, preemption, speculative decoding, and extra cache metadata. Actual KV capacity depends on the model, runtime memory measurements, and backend. The live view illustrates engine behavior using simulated requests and does not connect to a running vLLM server.

## Further reading

- [vLLM engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/)
- [vLLM scheduling and chunked prefill](https://docs.vllm.ai/en/stable/configuration/optimization/)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [The Llama 3 Herd of Models, Table 3](https://arxiv.org/html/2407.21783v3)
