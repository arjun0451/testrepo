# vLLM PagedAttention and continuous batching

An interactive presentation that follows a request from model startup through prefill, decoding, and KV cache release. Use the side-by-side views to see how PagedAttention changes memory allocation and how continuous batching changes when queued requests start.

The presentation runs entirely in the browser. It needs no build step, Python packages, model downloads, API keys, or GPU. All examples use simulated data.

## Run locally

Download both files and open [index.html](./index.html) in a browser. If you downloaded a ZIP, extract it first. The presentation works offline. The reference links require an internet connection.

## Deploy to GitHub Pages

### 1. Upload the two files

1. Create a GitHub repository, for example `vllm-pagedattention`. Choose **Public** if you use GitHub Free. Leave the option to generate a README unchecked.
2. In the empty repository, click **uploading an existing file**. In an existing repository, choose **Add file** and then **Upload files**.
3. Drag **index.html** and **README.md** into the upload area. Upload the extracted files directly so they appear at the repository root.
4. Commit the files to `main`. If your default branch has another name, use that branch throughout these instructions.

The repository should contain these two files at the top level.

```text
vllm-pagedattention/
├── index.html
└── README.md
```

GitHub displays the README on the repository page. GitHub Pages serves the presentation from `index.html`.

### 2. Enable Pages

1. Open the repository's **Settings** and select **Pages** in the sidebar.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Choose **main** for the branch and **/(root)** for the folder. Click **Save**.
4. Check **Actions** for the Pages deployment. Once it succeeds, return to **Settings** and **Pages**, then click **Visit site**.

For a project repository, the default address is `https://OWNER.github.io/REPOSITORY/`. Replace `OWNER` with the account or organization name and `REPOSITORY` with the exact repository name. Share the **Visit site** URL with attendees. GitHub says publishing can take up to 10 minutes.

### 3. Verify the deployment

- Open the published URL. The first chapter should show an 80 GiB GPU and a 52 GiB KV cache pool.
- Open **Live engine** and keep the default settings. At step 4, request D finishes. At step 5, E starts prefill while A, B, and C continue decoding.
- Open **Calculator**. The default example should show **256 could run**, **64 would wait**, and **700 fit in KV**.

To update the site, replace `index.html` on the publishing branch and commit the change. Update `README.md` when the walkthrough changes. GitHub Pages redeploys automatically.

If you see a 404 or the README instead of the presentation, verify the lowercase filename `index.html`, the selected branch, and the root folder. Check **Actions** for deployment errors. See GitHub's guides to [creating a Pages site](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site) and [configuring a publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

## Present the demo

| Chapter | What to show |
| --- | --- |
| Model load | Step through the GPU budget, shared weights, runtime costs, and KV cache allocation. |
| KV math | Follow the calculation from 128 KiB per token to 26,624 pages. |
| Limits | Switch between 600, 2,048, and 4,096 cached positions. Identify when memory becomes the limiting factor. |
| Prefill | Follow request A as position 33 opens a third page. Advance to release all three pages. |
| Paging | Compare 16 reserved pages with 8 pages allocated on demand for the same four prompts. |
| Batching | Compare static and continuous admission using the same paged allocator. The example takes 19 and 15 iterations respectively, including prefill. |
| Live engine | Select a request letter to track it. Reduce the token budget to 32 to see chunked prefill. |
| Calculator | Change memory, cache precision, block size, scheduler limits, and user demand. Copy the generated example launch command. |

Use the chapter tabs or left and right arrow keys to navigate. Press **Space** to play or pause, **,** and **.** to step backward and forward, **R** to restart a chapter, and **F** for full screen. **Guide & flags** explains the workload and assumptions.

## Understand the numbers

The example uses a single GPU and Llama 3 8B with FP16 KV storage. It assumes 15 GiB for model weights and 5 GiB for activations and other runtime costs.

| Calculation | Example result |
| --- | --- |
| Engine budget | 80 GiB × 0.90 = 72 GiB, leaving 8 GiB of headroom |
| KV pool | 72 − 15 − 5 = 52 GiB |
| KV per token | 2 × 32 layers × 8 KV heads × 128 values × 2 bytes = 128 KiB |
| Page size | 16 tokens × 128 KiB = 2 MiB |
| Pool capacity | 53,248 MiB ÷ 2 MiB = 26,624 pages or 425,984 token positions |
| Per sequence at 600 positions | Round 600 ÷ 16 up to 38 pages, or 76 MiB |
| Whole sequences that fit | Round 26,624 ÷ 38 down to 700 |

The calculator assumes one equal-length sequence per user and one token per active sequence in a decode-only iteration. With 320 users, a 256-sequence limit and a 2,048-token budget, up to 256 sequences can run in that iteration. The remaining 64 wait. The live animation uses a smaller workload of eight requests and up to four slots so each request stays visible.

`--gpu-memory-utilization` sets the memory budget. An explicit `--kv-cache-memory-bytes` overrides automatic KV sizing. `--max-model-len` limits prompt plus output length. `--max-num-seqs` and `--max-num-batched-tokens` limit work per iteration.

These examples estimate capacity and illustrate scheduling. Real cache size, throughput, latency, and GPU utilization depend on the model, hardware, runtime, and workload. Check the target vLLM version and backend before using the generated flags.

## Technical references

- [vLLM engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/)
- [vLLM optimization and chunked prefill](https://docs.vllm.ai/en/stable/configuration/optimization/)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [The Llama 3 Herd of Models, Table 3](https://arxiv.org/html/2407.21783v3)
