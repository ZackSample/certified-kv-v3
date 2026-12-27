# Breaking Out of the Box: V3 Certified Sub-Linear Attention vs. V2 on Production Silicon

**Query-Whitened SVD, INT8 Sketches, and Horvitz-Thompson Importance Sampling Across NoPE, pRoPE, and Speculative Decoding on NVIDIA GB10 (SM 12.1)**

**Author:** Zack Sample ([`@ZackSample`](https://x.com/ZackSample) · [samsoft.gg](https://samsoft.gg))  
**Algorithmic Lineage:** Original *Flat Inference (v1)* by Parzival ([`@whyarethis`](https://x.com/whyarethis) · [project89.org](https://project89.org)); **v3** Dyadic Tree-KV (*V2* in our report series) & **v6** Query-Whitened SVD + HT-SNIS (*V3* in our report series) by Stephane Fourdrinier ([`@SFourdrinier`](https://x.com/SFourdrinier) · [heartstudio.ai](https://heartstudio.ai))  
**Technical Paper:** [**`Breaking_Out_of_the_Box_KV_V3.pdf`**](Breaking_Out_of_the_Box_KV_V3.pdf) · [**`Breaking_Out_of_the_Box_KV_V3.md`**](Breaking_Out_of_the_Box_KV_V3.md)  
**Frozen V2 Baseline:** [github.com/ZackSample/certified-treekv-v2](https://github.com/ZackSample/certified-treekv-v2)

---

![Breaking Out of the Box — V3 Certified Sub-Linear Attention vs. V2 on NVIDIA GB10 (SM 12.1)](figures/v3_kv_hero_benchmarks.png)

## Overview

Building on **Parzival's (`@whyarethis`, [project89.org](https://project89.org))** original *Flat Inference (v1)* (Dec 25), our Paper #01 ([*Thinking Inside the Box*](https://github.com/ZackSample/certified-treekv-v2), referred to as **V2** in our report series) implemented **Stephane Fourdrinier's (`@SFourdrinier`) v3** Certified Dyadic Tree-KV revision on NVIDIA DGX Spark (GB10, SM 12.1). This repository (**V3** in our report series) implements Stephane's fundamentally new **v6** Certified Sub-Linear Attention formulation from scratch — replacing axis-aligned bounding boxes and deterministic cluster means with **query-whitened low-rank SVD (`r = d/8`) + INT8 key sketches**, **2-level $\sqrt{n}$ Gaussian MGF block proxies** under an $O(\sqrt{n})$ byte cap, **defensive Horvitz-Thompson self-normalized importance sampling (HT-SNIS)**, **deterministic Taylor ($\mathcal{B}_0$) & INT8 ($\mathcal{B}_8$) certificates**, and a **Robbins-Monro online conformal auditor** — and benchmarks **Stock Dense vs. V2 vs. V3** head-to-head inside TensorFold across two DGX Spark nodes.

## Headline Measured Results (Dual NVIDIA DGX Spark GB10, SM 12.1)

| Model & Mode | Context (Real Tokens) | Stock Dense | V2 Tree-KV | **V3 Whitened-SVD + HT-SNIS** | V3 Win | Accuracy & Fidelity |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Inkling-2-Mini** (`NoPE, D=128`, No-Drafts) | `16k → 200k` (`12.9k → 159.9k`) | `26.08 → 16.90 tok/s` | `25.63 → 24.77 tok/s` | **`26.81 → 25.05 tok/s`** | **`1.48×`** @ 160k (beats V2 at every point!) | **PASS** (bit-exact 32k SHA `99d30a93299e`) |
| **Inkling-2-Mini** (`NoPE, D=128`, `512k`) | **`409,267` / `409,284`** | `10.60 tok/s` (`464.4s` TTFT) | `24.41–24.42 tok/s` (`483.8s` TTFT, `1M` Ring `32.3 GiB`) | **`24.24–24.40 tok/s`** (`466.7s` TTFT, **`-17s`** vs V2) | **`2.29×–2.30×`** (`0.47%` ctx scanned, `+0.49%` TTFT) | **PASS / PASS (3/3)** |
| **Inkling-2-Mini + DFlash2** | `102.4k` (NIAH-1 / Multi-3) | `31.46` / `31.77 tok/s` | `35.43` / `50.94 tok/s` | **`48.27`** / **`42.40–44.55 tok/s`** | **`1.53×`** vs Stock, **`+36%`** vs V2 on NIAH-1! | **PASS / PASS (3/3)** — **bit-exact** across 33 rollback rounds |
| **Qwen3.8-27B-NVFP4** (`pRoPE=0.25, D=256`, No-MTP) | **`249,321` / `249,344`** | `6.56` / `6.55 tok/s` | `10.63` / `10.60 tok/s` | **`10.43` / `10.40 tok/s`** | **`1.59×`** (`0.49%` ctx scanned) | **PASS / PASS (3/3)** — **bit-exact** Multi-3 (`2fbba718be6b`) |
| **Qwen3.8-27B-NVFP4 + Built-in MTP** (`--drafter`) | **`249,321` / `249,344`** | `13.79` / `14.31 tok/s` | `18.43` / `23.31` (**FAIL `345→340`**) | **`18.72` / `22.42 tok/s`** | **`1.36×–1.57×`** vs Stock+MTP (**`2.85×–3.42×`** vs Stock) | **12/12 PASS (18/18 w/ ablations)** — **fixes V2's 249k slip bit-exact!** |
| **SM 12.1 Kernel Scaling (`1M` Tokens)** | `1,048,576` tokens | `152.5 ms` (Ink) / `742 ms` (`r=1`) / `5,669 ms` (`r=20`) | `3.01 ms` (Ink) | **`5.20 ms`** (Ink) / **`20.09 ms`** (`r=1`) / **`83.89 ms`** (`r=20`) | **`29.3×` / `36.9×` / `67.6×`** | **`17/17` pytest · `0` certificate violations** |

![V3 Sub-Linear Kernel Scaling (to 1M Tokens) & Real pRoPE=0.25 Spectral Energy — GB10 SM 12.1](figures/v3_kv_kernel_and_spectral.png)

---

## Five Key V3 Production Discoveries

Detailed in Section 4 of [`Breaking_Out_of_the_Box_KV_V3.pdf`](Breaking_Out_of_the_Box_KV_V3.pdf) / [`Breaking_Out_of_the_Box_KV_V3.md`](Breaking_Out_of_the_Box_KV_V3.md):

1. **Fused 256-Bin Histogram Zero-Sort `R2`:** Eliminating global radix/bitonic sorting cuts Inkling-2 8-visit latency at `16k` to **`1.120 ms` (`1.60×` faster than V2)** and makes V3 faster than *both* Stock Dense and V2 from `16k` through `200k`.
2. **Zero-Bitonic Warp-Top-6 + ALL-20-Row MTP Union Fixes V2's `249k` Slip Bit-Exact:** Scoring all 20 speculative MTP rows via `__dp4a` warp-Top-6 shuffles and taking a shared-memory hash-deduplicated union gives every draft branch its own exact cold tokens in one coalesced BF16 sweep (`62.8×` vs. dense at `249k`), beating V2+MTP on `249k` NIAH-1 (`18.72 vs. 18.43 tok/s`) and restoring **bit-exact** `249k` Multi-3 (`2fbba718be6b`).
3. **Real `Qwen3.8` `pRoPE=0.25` Spectral Energy:** Even unmodified V3 (`prope=0`) captures **`90.7%` mean / `81.1%` min** whitened energy at `r=32` (`92.6k`) and passes `100%`; $\Pi$-damping fast rotary pairs (`m < 8`, `prope=1`) boosts worst-head energy by **`+5.1%–5.5%`** (`93.0% / 86.2%` at `92.6k`; `92.1% / 84.8%` at `249.3k`).
4. **Unbiased HT-SNIS Costs Only `0.2%`:** Folding $1/(S\pi_j)$ into the FlashAttention logit as an additive $-\log_2(S\pi_j)$ shift yields **`10.76` vs. `10.79 tok/s`** at `92.6k` on Qwen3.8-27B — `0.2%` end-to-end cost for unbiased tail estimation.
5. **Honest Systems Trade-Off:** V3 leads on retrieval fidelity (`100%` bit-exact) and short/mid-context + speculative performance; V2's `Q3` Compact-1M Ring (`32.3 GiB` total VRAM @ 1M) remains the VRAM champion when compressing the primary KV cache itself.

---

## Quick Start

### 1. Run the V3 Mathematical Reference & Theorem Test Suite (`17/17` passing)
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

### 2. Apply the Unified Opt-In TensorFold V3 Patch (Both Models)
All V3 paths are guarded behind runtime flags (`TF_INKLING2_KVV3=1`, `TF_QWEN35_KVV3=1`), leaving stock dense execution bit-for-bit untouched when disabled:
```bash
cd /path/to/tensorfold
git apply /path/to/certified-kv-v3/patches/tensorfold_v3_kv_all_models.patch
zig build -Doptimize=ReleaseFast -Dcuda-arch=sm_121
```

### 3. One-Command Launchers
```bash
# Inkling-2-Mini + V3 Whitened-SVD + HT-SNIS (with or without DFlash2)
./scripts/serve_inkling2_kvv3.sh

# Qwen3.8-27B-NVFP4 + V3 Whitened-SVD + ALL-20-Row MTP Union (or NO_DRAFTS=1)
./scripts/serve_qwen38_kvv3.sh
```

---

## Repository Structure

```text
├── Breaking_Out_of_the_Box_KV_V3.pdf        # Print-ready technical paper (KaTeX math + vector SVG + charts)
├── Breaking_Out_of_the_Box_KV_V3.md         # Full technical paper Markdown
├── figures/
│   ├── v3_kv_hero_benchmarks.png            # 2-panel Stock vs. V2 vs. V3 end-to-end GB10 hero chart
│   └── v3_kv_kernel_and_spectral.png        # 1M CUDA kernel scaling + Qwen3.8 pRoPE=0.25 spectral energy
├── patches/
│   └── tensorfold_v3_kv_all_models.patch    # Unified opt-in TensorFold V3 patch (Inkling-2 + Qwen3.8)
├── src/kvv3/                                # Python/NumPy V3 reference (sketch, block_proxy, estimator, certificates, auditor)
├── tests/                                   # 17/17 pytest suite verifying every equation on @SFourdrinier's V3 sheet
├── cuda/                                    # SM 12.1 CUDA kernels & standalone microbenchmarks
├── bench/                                   # Live NIAH harness + certificate/auditor & pRoPE verification scripts
├── scripts/                                 # One-command model launchers (Inkling-2 & Qwen3.8-27B)
└── results/                                 # Raw unmodified GB10 JSON logs backing every table & figure
```

## Attribution & Citation

- **Original Flat Inference (v1, Dec 25):** Parzival (`@whyarethis`, [project89.org](https://project89.org))
- **v3 Dyadic Tree-KV (*V2* in our series) & v6 Query-Whitened SVD + HT-SNIS (*V3* in our series), Complexity Bounds & Certificates:** Stephane Fourdrinier (`@SFourdrinier`, [heartstudio.ai](https://heartstudio.ai))
- **TensorFold SM 12.1 CUDA/Zig Implementation, Kernel Optimizations & Stock vs. V2 vs. V3 Study:** Zack Sample (`@ZackSample`, [samsoft.gg](https://samsoft.gg))
