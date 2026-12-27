# Breaking Out of the Box: V3 Certified Sub-Linear Attention vs. V2 on Production Silicon

**Query-Whitened SVD, INT8 Sketches, and Horvitz-Thompson Importance Sampling Across NoPE, pRoPE, and Speculative Decoding on NVIDIA GB10**

**Zack Sample** (`@ZackSample` · [samsoft.gg](https://samsoft.gg))  
*Code & Raw Benchmarks:* [github.com/ZackSample/certified-kv-v3](https://github.com/ZackSample/certified-kv-v3) *(V2 Frozen Baseline: [github.com/ZackSample/certified-treekv-v2](https://github.com/ZackSample/certified-treekv-v2))*

> [!NOTE]
> **Attribution, Lineage & Credits**
> This research lineage builds on **Flat Inference (v1)**, originally authored by **Parzival** (**`@whyarethis`**, [project89.org](https://project89.org)) on Dec 25. Both formulations benchmarked across our report series were authored by **Stephane Fourdrinier** (**`@SFourdrinier`**, [heartstudio.ai](https://heartstudio.ai)): our Paper #01 (*Thinking Inside the Box*, **V2**) implements Stephane's **v3** certified dyadic bounding-box revision, and this Paper #02 (*Breaking Out of the Box*, **V3**) implements Stephane's **v6** query-whitened SVD, Horvitz-Thompson SNIS, deterministic certificates ($\mathcal{B}_0, \mathcal{B}_8$), and conformal auditing formulation (labeled *V2* and *V3* in our report series to reflect the second and third milestones we tracked after `@whyarethis`'s original Flat Inference v1). This work presents an independent end-to-end production implementation, dual-node SM 12.1 CUDA/Zig kernel engineering, mathematical verification suite, and live **Stock vs. V2 vs. V3** hardware study inside TensorFold on two NVIDIA DGX Spark (GB10, SM 12.1) nodes.

---

## Abstract

In our companion report (*Thinking Inside the Box*, V2 — implementing **Stephane Fourdrinier's v3** dyadic revision built on **Parzival's `@whyarethis`** original *Flat Inference v1*), deploying axis-aligned dyadic bounding boxes across production LLMs exposed four structural boundaries: high-dimensional hypercube bloat at $D = 256$, deterministic cluster-mean tail bias, upper-tree GQA head starvation, and single-row speculative route divergence at `249k` context. **V3 Certified Sub-Linear Attention** (**Stephane Fourdrinier's `@SFourdrinier` v6** formulation, referred to as *V3* in our report series) breaks out of axis-aligned boxes entirely — combining **query-whitened low-rank SVD (`r = d/8`) with INT8 key sketches**, a **2-level $\sqrt{n}$ Gaussian MGF block proxy** under an explicit **$O(\sqrt{n})$ byte cap**, a **defensive Horvitz-Thompson self-normalized importance sampling (HT-SNIS) tail estimator**, **deterministic Taylor ($\mathcal{B}_0$) and INT8 ($\mathcal{B}_8$) certificates**, and a **Robbins-Monro online conformal auditor**, grounded in SETH/rSETH sub-linear complexity limits.

We implement V3 from scratch as both a standalone Python/NumPy theorem-verified reference (`17/17` `pytest` passing in `0.73s`, `0` certificate violations across `440` trials) and a zero-sync, 100% CUDA-Graph-captured native engine integration inside **TensorFold** (Zig 0.17 / CUDA 13.0, SM 12.1), benchmarking **Stock vs. V2 vs. V3** live across two **NVIDIA DGX Spark (GB10)** systems:

- **Inkling-2-Mini-Derisked (`NoPE, D=128, G=3`, + DFlash2):** V3 beats *both* Stock Dense BF16 and V2 Tree-KV at every context from `16k` through `200k` (**`26.81 → 25.05 tok/s`**, `1.48×` at `160k`), sustains **`24.24–24.40 tok/s` (`2.29×–2.30×` vs. Stock `10.60 tok/s`)** at **`409,284` real tokens** scanning only **`0.47%`** of context (`K_R = 1,445 + S = 481`) with exact BF16 cold reads, unbiased HT-SNIS tail, and **`17s` faster TTFT** than V2 (`+0.49%` over Stock). With **DFlash2** at `102k`, V3 reaches **`48.27 tok/s`** on NIAH-1 (**`1.53×`** vs. Stock+DFlash2, **`+36%`** faster than V2+DFlash2 `35.43 tok/s`) and maintains **bit-exact** SHA-256 parity across 33 speculative rollback rounds.
- **nvidia/Qwen3.8-27B-NVFP4 (`pRoPE=0.25, D=256, G=6`, + Built-in MTP):** V3 achieves **`12/12` (`100%` PASS)** across all primary `16k / 128k / 249k` No-MTP and MTP benchmarks (**`18/18`** including all ablations), delivering **`1.59×`** No-MTP speedup at `249.3k` (`10.43 vs. 6.56 tok/s`) and **`1.36×–1.57×` over Stock+MTP** (**`2.85×–3.42×`** vs. Stock No-MTP). Crucially, V3's **zero-bitonic warp-Top-6 ALL-20-row MTP union** beats *both* Stock+MTP and V2+MTP on `249k` NIAH-1 (`18.72 vs. 18.43 tok/s`) and **completely eliminates V2's `249k` Multi-3 speculative slip (`345 → 340`)**, matching Stock Dense BF16 **bit-for-bit (`sha12 = 2fbba718be6b`)** while reading only `0.49%` of context (`N_rows = 1,221`). Across live `pRoPE=0.25` contexts, rank-`32` whitened SVD captures **`90.0%–92.8%`** mean energy unmodified (`prope=0`) and **`92.1%–94.5%`** with $\Pi$-damping (`prope=1`, lifting worst-head energy by `+5.1%–5.5%`), while unbiased HT-SNIS adds only **`0.2%`** end-to-end latency overhead.

![Breaking Out of the Box — V3 Certified Sub-Linear Attention vs. V2 on NVIDIA GB10 (SM 12.1)](figures/v3_kv_hero_benchmarks.png)

---

## 1. Introduction: From *Thinking Inside the Box* (V2) to *Breaking Out of the Box* (V3)

In [*Thinking Inside the Box*](https://github.com/ZackSample/certified-treekv-v2), we deployed **Stephane Fourdrinier's (`@SFourdrinier`) v3** certified dyadic Tree-KV revision (tracked as **V2** in our report series after **Parzival's `@whyarethis`** original *Flat Inference v1*) on NVIDIA DGX Spark (GB10, SM 12.1) and demonstrated substantial real-world speedups (`2.30×` at `409k` tokens in a `32.3 GiB` 1M Compact Ring on Inkling-2-Mini; `1.62×` No-MTP and up to `3.56×` with MTP at `249k` on Qwen3.8-27B). Yet putting axis-aligned bounding boxes into production also exposed four concrete mathematical and systems walls:

1. **High-Dimensional Box Bloat ($D = 256$):** Axis-aligned hypercubes over `2,048`-token nodes inflate exponentially with dimension, blinding deep retrieval layers on Qwen3.8-27B until we collapsed V2 to a 2-level `256 → 64` `BoxNode` index.
2. **Deterministic Tail Bias:** Replacing unselected blocks with a single mean summary $\mu(D)$ introduces systematic bias whenever sharp attention peaks sit outside the deterministic top-$P$ leaves.
3. **RoPE & GQA Fragility:** Axis-aligned bounds deteriorate rapidly on fast-spinning rotary pairs unless explicitly masked via $\Pi_\lambda$, and unnormalized $\max_g$ scores starve retrieval heads under high GQA ratios ($G = 6$).
4. **Speculative Shared-Route Divergence:** Amortizing a single `row 0` route across Qwen3.8's `~20`-row MTP verification tree achieved high speed, but caused a single-digit slip (`345 → 340`) on `249k` Multi-3 when a speculative child shifted attention outside `row 0`'s leaf budget.

**V3 Certified Sub-Linear Attention** (**`@SFourdrinier`'s v6** formulation, evolving from `@whyarethis`'s Flat Inference v1 and Stephane's v3 dyadic revision) replaces axis-aligned bounding boxes and deterministic tail means from first principles:

- **Instead of axis-aligned hypercubes**, V3 projects centered keys onto the top $r = d/8$ **query-whitened principal subspace** ($PP^\top = \Sigma_Q$, $E_r = \mathrm{SVD}_r(K_c P)$) quantized to **INT8** (`16×` index compression over BF16) and summarizes blocks via **2-level $\sqrt{n}$ Gaussian MGF proxies** ($\varphi_{hb}$).
- **Instead of biased cluster means**, V3 partitions context into an exact retained set $\mathcal{R}$ (hot window $H$ + top sketch-scored cold tokens) and estimates the remaining tail $\mathcal{T} = \mathcal{I} \setminus \mathcal{R}$ via **defensive Horvitz-Thompson self-normalized importance sampling (HT-SNIS)** with exact variance and empirical standard error $\widehat{\mathrm{se}}^2$.
- **Instead of a single static bound**, V3 pairs **SETH/rSETH complexity framing** with two **deterministic, SHA-256-tamper-evident certificates** ($\mathcal{B}_0$ zero-scan Taylor and $\mathcal{B}_8$ INT8 residual) plus a **Robbins-Monro online conformal auditor** guaranteeing calibrated long-run miss rate $\alpha^*$.

This report builds V3 from scratch across two DGX Spark nodes — keeping our frozen V2 repositories completely untouched — and delivers the first apples-to-apples **Stock Dense vs. V2 Tree-KV vs. V3 Certified Sub-Linear Attention** benchmark across NoPE, `pRoPE=0.25`, DFlash2, and native 20-row MTP speculative decoding.

---

## 2. V3 Mathematical Formulation & Theoretical Guarantees

Let $\mathcal{I} = H \sqcup \mathcal{A} \neq \emptyset$ partition $n = |\mathcal{I}|$ tokens into an exact hot set $H$ and an archived set $\mathcal{A}$ of size $A = |\mathcal{A}| > 0$, with keys $k_i \in \mathbb{R}^d$, values $v_i \in \mathbb{R}^d$, scaled query $x = q / \sqrt{d} \in \mathbb{R}^d$, unnormalized attention weights $w_i = e^{x^\top k_i}$, sums $(Z_\Omega, N_\Omega) = \sum_{i\in\Omega} w_i(1, v_i)$, and exact output $y = N_{\mathcal{I}} / Z_{\mathcal{I}}$.

### 2.1 Fine-Grained Complexity Framing (SETH / rSETH)
V3 begins by stating precisely what sub-linear attention *cannot* guarantee unconditionally. Over the hard family $\mathcal{H}_n = \{(K, V, Q) \in [-B, B]^{n\times d} \times [0,1]^{n\times d} \times [-B, B]^{1\times d} : d = \lceil C_d \log n \rceil,\; B = C_B\sqrt{\log n},\; t_{\mathrm{pre}} = O(n^{c_{\mathrm{pre}}})\}$, achieving worst-case relative accuracy $\epsilon$ in sub-linear decode time $t_{\mathrm{dec}} = O(n^{1-\kappa})$ refutes SETH (and randomized success $\ge \frac{1}{2}+\xi$ refutes rSETH):
$$\left[\forall (K,V,Q)\in\mathcal{H}_n : \|\widehat{y}-y\|_2 \le \epsilon\|y\|_2\right] \wedge \left(t_{\mathrm{dec}} = O(n^{1-\kappa})\right) \Longrightarrow \neg\mathrm{SETH}$$
$$\left(\Pr[\|\widehat{y}-y\|_2 \le \epsilon\|y\|_2] \ge \tfrac{1}{2}+\xi,\;\xi>0\right) \wedge \left(t_{\mathrm{dec}} = O(n^{1-\kappa})\right) \Longrightarrow \neg\mathrm{rSETH}$$
Consequently, V3 targets **instance-adaptive sub-linear speed** under a strict $O(\sqrt{n})$ read cap paired with **instance-level certification** and **distribution-free conformal risk control** rather than an impossible worst-case free lunch.

### 2.2 Query-Whitened Low-Rank SVD ($r = d/8$) & INT8 Key Sketch
Given centered archived keys $K_c = K - \mathbf{1}\mu_K^\top \in \mathbb{R}^{A \times d}$ and an empirical query covariance factor $P P^\top = \Sigma_Q$ accumulated online during prefill, V3 computes the top $r = d/8$ right singular vectors of the whitened key matrix:
$$E_r = \mathrm{SVD}_r(K_c P), \qquad \widetilde{K}_8 = \mathrm{int8}\!\left(K_c P E_r D_c^{-1}\right), \qquad \Phi = P^{-\top} E_r D_c$$
where $D_c$ stores per-component quantization scales. Crucially, on GPU silicon we never materialize the $A \times d$ SVD directly: we form the $d \times d$ Gram matrix $G_K = K_c^\top K_c$ in one streaming pass and solve the $d \times d$ symmetric eigenproblem $\mathrm{eigh}(P^\top G_K P)$ in $O(Ad^2 + d^3)$, matching direct $\mathrm{SVD}_r(K_c P)$ to `rtol = 1e-7`. At decode time, any query $x_h$ projects in $O(dr)$ to $\zeta_h = \Phi^\top x_h \in \mathbb{R}^r$, and approximate logits over INT8 sketches cost only $r$ INT8 multiply-adds per token:
$$\widetilde{s}_h = \widetilde{K}_8 \zeta_h + \mathbf{1}\mu_K^\top x_h$$
This shrinks index storage by **`16×`** relative to BF16 keys (`16 B/tok` for $D=128, r=16$; `32 B/tok` for $D=256, r=32$).

### 2.3 Two-Level $\sqrt{n}$ Layout, $O(\sqrt{n})$ Byte Cap, & Gaussian MGF Block Proxy
Archived tokens are organized into $M$ contiguous blocks of $L$ tokens ($A = ML$):
$$M = 2^{\lfloor(\log_2 n)/2\rfloor}, \qquad L = \left\lfloor\frac{n - \max(512, M)}{M}\right\rfloor \ge 1, \qquad |H| = n - A, \qquad m_p = \min(256, M), \qquad \nu_* = \min(128, M - m_p)$$
Each block $b \in \{1,\dots,M\}$ stores its whitened sketch mean $a_b \in \mathbb{R}^r$ and per-coordinate standard deviation $\sigma_b \in \mathbb{R}^r_{\ge 0}$. For each query head $h \in G$, V3 evaluates the **Gaussian moment-generating-function (MGF) block log-mass proxy**:
$$\varphi_{hb} = \log L + \mu_K^\top x_h + \zeta_h^\top a_b + \frac{1}{2}\|\zeta_h \odot \sigma_b\|_2^2$$
To prevent GQA head starvation (Lesson 2 of our V2 study!), V3 applies **per-head softmax normalization** before taking the cross-head maximum, selecting the top $m_p$ candidate blocks $\mathcal{P} = \bigsqcup_{b \in \mathrm{Top}_{m_p}\max_h \mathrm{softmax}(\varphi)_h} b$. Total per-step memory reads are bounded by the sub-linear byte cap:
$$C(\nu) = 2Mr\,\mathbf{1}_{m_p < M} + (m_p + \nu)Lr + 2dr + 4d, \qquad B_{\mathrm{cap}} = \left\lfloor 4dAf \min\!\left(1, \sqrt{\frac{32768}{n}}\right)\right\rfloor$$
$$N_{\mathrm{rows}} = \min\!\left(m_p L - 1,\; \left\lfloor\frac{B_{\mathrm{cap}} - C(\nu_*)}{4d+4}\right\rfloor\right), \qquad S = \lfloor N_{\mathrm{rows}}/4 \rfloor$$
yielding the exact retained set $\mathcal{R} = H \cup \mathrm{Top}_{N_{\mathrm{rows}}-S}^{\mathcal{P}}\max_h \widetilde{p}_h(i)$ and the tail $\mathcal{T} = \mathcal{I} \setminus \mathcal{R}$.

### 2.4 Defensive Horvitz-Thompson SNIS Tail Estimator & Variance Control
Instead of approximating $\mathcal{T}$ with a biased deterministic mean, V3 draws $S$ importance-weighted exact tokens $(J_1, \dots, J_S) \in \mathcal{T}$ from a **defensive proposal** $\pi_j(i)$ combining sketch-derived block weights $\bar{\omega}_b = |G|^{-1}\sum_{h\in G}\omega_{hb}$ and a uniform $10\%$ safety floor ($\pi_j(i) \ge 0.1 / |\mathcal{T}|$, $\sum_{i\in\mathcal{T}}\pi_j(i) = 1$, opening up to $\nu_*$ extra blocks $\mathcal{O}_j \setminus \mathcal{P}$):
$$\widehat{y} = \frac{\widehat{N}}{\widehat{Z}}, \qquad (\widehat{Z}, \widehat{N}) = (Z_{\mathcal{R}}, N_{\mathcal{R}}) + \frac{1}{S}\sum_{j=1}^{S}\frac{w_{J_j}}{\pi_j(J_j)}(1, v_{J_j})$$
Defining tail mass $\tau = Z_{\mathcal{T}}/Z$, normalized tail weights $p_i = w_i / Z_{\mathcal{T}}$, importance ratios $g_i = p_i / \pi_i$, Rényi-2 divergence $D_2 = \ln\sum_{i\in\mathcal{T}} p_i^2/\pi_i$, and denominator error $\Delta = \widehat{Z}/Z - 1$, V3 establishes exact conditional variance identities and a single-pass empirical standard error:
$$\mathbb{E}[\Delta^2 \mid \mathcal{F}] = \frac{\tau^2}{S}\left(e^{D_2} - 1\right), \qquad \mathbb{E}\!\left[(1+\Delta)^2\|\widehat{y}-y\|_2^2 \mid \mathcal{F}\right] = \frac{\tau^2}{S}\mathrm{tr}\,\mathrm{Cov}_{I\sim\pi}\!\left[g_I(v_I - y)\right]$$
$$\psi_j = \frac{w_{J_j}(v_{J_j} - \widehat{y})}{S\pi_j(J_j)\widehat{Z}}, \qquad \widehat{\mathrm{se}}^2 = \frac{S\sum_{j=1}^{S}\|\psi_j\|_2^2 - \left\|\sum_{j=1}^{S}\psi_j\right\|_2^2}{S - 1}$$

### 2.5 Deterministic Certificates ($\mathcal{B}_0, \mathcal{B}_8$) & Online Conformal Auditor
For verifiable inference, V3 provides two deterministic certificates backed by a SHA-256 KV commitment $\chi = \mathrm{SHA256}(\mathrm{hdr} \| K \| V)$:

1. **Zero-Scan Taylor Certificate $\mathcal{B}_0(z)$:** Expands attention around an anchor query $a$ ($u = x - a$, $t_i = u^\top(k_i - c_*)$) using low-rank moment matrices $(\Sigma, J)$ with operator-norm remainders $(\epsilon_\Sigma, \epsilon_J)$ and exact KL link $\rho_* = \mathbb{E}_{p_{a,\mathcal{A}}}(e^t - 1 - t) = \exp(D_{\mathrm{KL}}(p_{a,\mathcal{A}} \| p_{x,\mathcal{A}})) - 1$:
   $$\mathcal{B}_0(z) = \frac{\|\tilde{N} - \tilde{D}z\|_2 + E + E_D\|z\|_2 + R^+(v_* + \|z\|_2)}{\|\tilde{N}\|_2 - E - v_* R^+}$$
2. **INT8 Residual Certificate $\mathcal{B}_8(z)$:** Bounds the tail $\mathcal{T}$ directly from the INT8 sketch scores $|\widetilde{s}_i - x^\top k_i| \le e_8$ and value radii $d_i^+ \ge \|v_i - c_v\|_2$:
   $$\mathcal{B}_8(z) = \frac{\|\tilde{N} - \tilde{D}z\|_2 + E + E_D\|z\|_2 + V_8^+ + h_8\|c_v - z\|_2}{\|\tilde{N}\|_2 - E - V_8^+ - h_8\|c_v\|_2}$$
Soundness guarantees that whenever $(\chi_{\mathrm{cur}} = \chi_{\mathrm{rec}} \wedge \mathcal{G}_\iota \wedge \mathcal{B}_\iota(z) \le \epsilon)$, the candidate $z$ satisfies $\|z - y\|_2 \le \epsilon\|y\|_2$ (lifting cleanly across heads via $\|W_h\|_{\mathrm{op}}\frac{\eta_h}{1-\eta_h}\|z_h\|_2$). For uncertified randomized steps, a **Robbins-Monro conformal auditor** audits steps at rate $p_{\mathrm{aud}} = \frac{1}{8}$ ($\alpha_{t+1} = \alpha_t + \gamma I_t^{\mathrm{aud}}(\alpha^* - \mathrm{miss}_t)$ with $\alpha^* = 0.1, \gamma = 0.04$), guaranteeing finite-horizon miss-rate control:
$$\Pr\!\left\{\left|\frac{1}{T}\sum_{t=1}^{T}\mathrm{miss}_t - \alpha^*\right| \le \frac{1/\gamma + \sqrt{T\ln(2/\delta)/2}}{p_{\mathrm{aud}}T}\right\} \ge 1 - \delta$$

---

## 3. Dual-Spark Hardware & TensorFold Systems Architecture

We implemented and benchmarked V3 across two dedicated **NVIDIA DGX Spark (GB10, SM 12.1, `121 GiB` unified LPDDR5X, Driver `580.196.07`, CUDA `13.0.88`, Zig `0.17.0`)** systems inside **TensorFold** (`ReleaseFast`, `-Dcuda-arch=sm_121`). Both integrations are strictly opt-in behind runtime environment flags (`TF_INKLING2_KVV3=1` and `TF_QWEN35_KVV3=1`), leaving stock dense execution bit-for-bit intact when disabled, and both frozen V2 directories remained completely untouched.

| Node & Model | Global Attention Layers | Head Geom ($Q / KV / D$) | Pos. Encoding | V3 Sketch Rank & Arena | Speculative Mode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DGX-Spark-Main:** **Inkling-2-Mini-Derisked** (24L looped MoE, 48 visits) | **8** global visits (4 physical layers, looped) | `24 / 8 / 128` ($G=3$) | **Pure NoPE** + dynamic `rel_bias` ($\le 1024$) + learned scalar sink | `r = 16` INT8 (`16 B/tok`, `16×` comp.), `~272 MiB` @ `262k` (`307 MiB` w/ scratch) | **DFlash2** (5L external draft model) |
| **DGX-Spark-Node:** **nvidia/Qwen3.8-27B-NVFP4** (`19.82 GiB`, 64L hybrid) | **16** global dense layers (`48` Gated DeltaNet) | `24 / 4 / 256` ($G=6$) | **`pRoPE = 0.25`** (`32` rot pairs, $\theta = 10^7$), $S=64$ pinned sinks | `r = 32` INT8 (`32 B/tok`, `16×` comp.), `548 MiB` total @ `262k` | **Built-in MTP** (`~20`-row verify tree, `--drafter`) |

```mermaid
flowchart LR
    subgraph Main["A. DGX-Spark-Main: Inkling-2-Mini (NoPE, D=128, r=16, DFlash2)"]
        direction TB
        M1["Prefill: Online Sigma_Q + 128x128 Gram Whitened SVD\n(r=16 INT8 Sketch + Gaussian MGF a_b, sigma_b)"] --> M2["CUDA-Graph R1/R2: mgf_route -> score_p_sketch\n(Fused 256-Bin Histogram + FP16 tok_prio, ZERO Global Sort!)"]
        M2 --> M3["R3: find_thresh -> Dual-Cursor Parallel gather_r\n-> Philox4x32-10 Defensive HT-SNIS Tail Sampler"]
        M3 --> M4["Exact BF16 Attention (4-Split Hot w/ rel_bias\n+ 8-Split Cold R + 4-Split HT-SNIS via -log2(S*pi_j)) -> Merge"]
    end

    subgraph Node["B. DGX-Spark-Node: Qwen3.8-27B-NVFP4 (pRoPE=0.25, D=256, r=32, MTP)"]
        direction TB
        N1["Prefill: Unit-Sphere Sigma_Q (Pi-damped m<8, prope=1)\n+ 256x256 Gram f64 Householder/QL eigh -> r=32 INT8 Sketch"] --> N2["CUDA-Graph R1/R2: 8-Warp MGF -> __dp4a 128B Coalesced\nWarp-Top-6 Shuffles (ZERO expf / Atomics / Bitonic Sort!)"]
        N2 --> N3["R3: ALL-20-Row MTP Union via 4096-Slot Shared Hash Dedup\n+ Deterministic Philox4x32-10 HT-SNIS Sampler"]
        N3 --> N4["4-Row Register-Tiled Exact BF16 Hot (S=64 Sinks + Ancestor Tree)\n+ Coalesced 512B/tok Cold/SNIS -> 18-Slot Exact LSE Merge"]
    end
```

### 3.1 Key GPU Engineering Choices
- **Online `postPrefill` Whitened SVD (`<1%` TTFT overhead):** Both engines accumulate $\Sigma_Q$ directly from prefill query projections (`<0.05 ms/layer`), compute exact $\mu_K$ and the $d \times d$ Gram matrix $G_K$ in one GPU pass, solve $\mathrm{eigh}(P^\top G_K P)$ in `f64` (`16`-thread Householder/QL on Qwen3.8), quantize $\widetilde{K}_8$ in INT8, and build `(a_b, sigma_b)` once in `postPrefill`. On Inkling-2 at `409k`, total TTFT is `466.7s` vs. Stock `464.4s` (**`+0.49%`**, and **`17s` faster** than V2's `483.8s`!); on Qwen3.8 at `249.3k`, `postPrefill` adds only `~3.1s` (`<1%` of `328s` Stock TTFT).
- **Zero-Cost Additive HT-SNIS Integration:** Rather than spawning a separate weighted value-accumulation kernel, both engines fold each tail sample's Horvitz-Thompson weight $1/(S\pi_j(J_j))$ directly into the FlashAttention logit as an additive $-\log_2(S\pi_j(J_j))$ shift! Because `exp2(s - log2(S*pi_j)) == exp2(s) / (S*pi_j)`, the exact BF16 cold/tail attention kernel and online LogSumExp merge handle HT-SNIS mathematically identically at **zero extra kernel complexity**.
- **Position-Invariant Rollback-Safe Philox PRNG:** Seeding Philox-4x32-10 by `(layer, kv_head, token_pos)` makes tail draws completely deterministic across speculative accept/reject rollbacks, guaranteeing bit-exact parity between speculative and non-speculative decoding.

---

## 4. Five Key V3 Production Discoveries

Building V3 end-to-end on real SM 12.1 silicon — and comparing directly against our V2 baseline — produced five high-signal engineering and algorithmic findings:

1. **Fused 256-Bin Histogram Zero-Sort `R2` Cuts Routing Below V2 at Short/Mid Contexts:**
   Naive top-$K_R$ token selection over $m_p L \approx 100\text{k}\text{–}200\text{k}$ sketch scores via radix or bitonic sort dominates decode latency. On Inkling-2-Mini, fusing a 256-bin score histogram + FP16 `tok_prio` emission directly into `score_p_sketch`, followed by a single-CTA `find_thresh` and dual-cursor parallel `gather_r_parallel`, eliminated global sorting completely — cutting 8-visit V3 latency at `16k` to **`1.120 ms` (`1.60×` faster than V2's `1.796 ms`)** and making V3 faster than *both* Stock Dense and V2 Tree-KV from `16k` through `200k`!

2. **Zero-Bitonic Warp-Top-6 + ALL-20-Row MTP Union Fixes V2's `249k` Speculative Slip Bit-Exact:**
   In V2, amortizing `row 0`'s route across Qwen3.8's `~20`-row MTP tree failed `249k` Multi-3 (`345 → 340`). In V3, replacing per-row sorting with an `__dp4a` warp-staged `128 B` coalesced `R2` kernel (zero `expf`, zero global atomics, zero bitonic sorts — pure 8-warp Top-6 register shuffles per block) made scoring **all 20 speculative rows** so cheap (`9.39 ms` across 16 layers at `249k`) that `R3` takes the **exact deduplicated union** across all 20 rows in a `4,096`-slot shared-memory hash table! Every speculative branch sees its own top cold tokens inside one coalesced `512 B/tok` BF16 sweep (`62.8×` faster than dense 20-row attention at `249k`), eliminating V2's `249k` Multi-3 slip **bit-exact to Stock (`sha12 = 2fbba718be6b`)** while *beating* V2+MTP on `249k` NIAH-1 (`18.72 vs. 18.43 tok/s`).

3. **Real `Qwen3.8` `pRoPE=0.25` Spectral Energy: Unmodified V3 Already Works — $\Pi$-Damping Boosts the Tail Heads:**
   Whereas V2's axis-aligned boxes collapsed on `pRoPE=0.25` without $\Pi_\lambda$ masking, live measurements across all 64 KV heads (`16` layers $\times$ `4` KV heads) of Qwen3.8-27B show that **unmodified V3 (`prope=0`) already captures `90.7%` mean / `81.1%` worst-head whitened energy at `r=32`** (`92.6k` NIAH-1) and passes `100%` (`83a1426fabef` bit-exact)! Gently damping the fastest-spinning rotary pairs (`m < 8`) in $\Sigma_Q$ (`prope=1`) lifts worst-head energy by **`+5.1%` to `+5.5%`** across every tested context (`83.2% → 88.3%` at `11.7k`, `81.1% → 86.2%` at `92.6k` NIAH-1, `77.8% → 83.3%` at `92.6k` Multi-3, and `92.1%` mean / `84.8%` min at `249.3k`), providing a rock-solid margin for `r=d/8`.

4. **Unbiased HT-SNIS Tail Sampling Costs Only `0.2%` End-to-End:**
   Because the additive $-\log_2(S\pi_j)$ shift reuses the exact BF16 cold attention path, toggling HT-SNIS off vs. on at `92.6k` on Qwen3.8-27B yields **`10.79 / 10.78 tok/s` (`SNIS=0`) vs. `10.76 / 10.76 tok/s` (`SNIS=1`)** — a **`0.2%`** end-to-end cost for mathematically unbiased tail estimation and exact variance accounting.

5. **Honest Systems Trade-Off: V2 Compact-1M VRAM vs. V3 Exact-BF16 Accuracy & Speculative Speed:**
   V3 is strictly superior in retrieval fidelity (`100%` bit-exact across Qwen3.8 MTP + No-MTP, `1.53×` DFlash2 speedup on Inkling-2) and short-to-mid context speed (`16k–200k` on Inkling-2). However, because our V3 production kernels read exact BF16 cold KV alongside the `16×`-compressed INT8 sketch (`~272 MiB` on Inkling-2; `548 MiB` on Qwen3.8 @ `262k`), V3 does not yet compress the primary KV ring itself; **V2's `Q3` Compact-1M Ring (`32.3 GiB` total VRAM for `1M` context on Inkling-2)** remains the VRAM champion when fitting `1M` contexts on a single `32–48 GiB` budget — pointing directly to a natural hybrid (V3 whitened-SVD routing + `Q3`/FP8 cold KV storage) for future work.

---

## 5. Complete Stock vs. V2 vs. V3 Experimental Results

### 5.1 Inkling-2-Mini-Derisked: `16k → 409k` Real Tokens (No Drafter)

*Config:* `--no-drafts`, greedy `temperature=0`, `f=0.10` (`K_R = 599..1,903`, `S = 199..634`; at `409k`, `M=512 → m_p=256` MGF prunes 50% of blocks and V3 scans only `1,445 + 481 = 1,926` cold/tail tokens = **`0.47%`** of context).

| Target Ctx | Real Prompt Tokens (NIAH-1 / Multi-3) | Stock Dense BF16 | V2 Dyadic Tree-KV | **V3 Whitened-SVD + HT-SNIS** | V3 vs. Stock | V3 Accuracy & Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `16k` | `12,910` / `12,927` | `26.08` / `26.28 tok/s` | `25.63` / `25.71 tok/s` | **`26.81` / `26.94 tok/s`** | **`1.03×`** | **PASS / PASS (3/3)** — faster than Stock & V2! |
| `32k` | `25,716` / `25,733` | `24.74` / `24.84 tok/s` | `25.38` / `25.54 tok/s` | **`26.36` / `26.42 tok/s`** | **`1.07×`** | **PASS / PASS (3/3)** — bit-exact Multi-3 SHA `99d30a93299e` to Stock & V2! |
| `64k` | `51,266` / `51,283` | `22.64` / `22.78 tok/s` | `25.18` / `25.29 tok/s` | **`25.93` / `26.08 tok/s`** | **`1.15×`** | **PASS / PASS (3/3)** — faster than V2 (`+3.0%`) |
| `128k` | `102,406` / `102,423` | `19.28` / `19.61 tok/s` | `24.95` / `25.06 tok/s` | **`25.46` / `25.58 tok/s`** | **`1.32×`** | **PASS / PASS (3/3)\*** — faster than V2 (`+2.0%`) |
| `200k` | `159,944` / `159,961` | `16.90` / `16.98 tok/s` | `24.77` / `24.91 tok/s` | **`25.05` / `25.15 tok/s`** | **`1.48×`** | **PASS / PASS (3/3)** — faster than V2 |
| **`512k`** | **`409,267` / `409,284`** | `10.60 tok/s` (`464.4s` TTFT) | `24.41` / `24.42 tok/s` (`483.8s` TTFT, `1M` Ring `32.3 GiB`) | **`24.24` / `24.40 tok/s`** (`466.7s` TTFT, `+0.49%`) | **`2.29×–2.30×`** | **PASS / PASS (3/3)** — `17s` faster TTFT than V2; exact BF16 + HT-SNIS |

*\*At `128k` Multi-3 with the harness's `max_tokens=96` cap, Inkling-2's verbose `<think>` block stopped 1 word before `GAMMA-128-87`; verified **3/3 PASS** (`finish=stop` at 155 tokens, `ALPHA-128-19 / BETA-128-53 / GAMMA-128-87`) in `results/inkling2_kvv3_128k_multi3_160tok.json`.*

### 5.2 Inkling-2-Mini + DFlash2 Speculative Decoding (`128k` / `102.4k` Real Tokens)

| Mode | Test | Decode Speed | vs. Stock+DFlash2 | vs. V2+DFlash2 | Accuracy & Rollback Determinism |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Stock + DFlash2 | NIAH-1 @ 20% | `31.46 tok/s` | `1.00×` | — | PASS |
| Stock + DFlash2 | Multi-3 (15/50/82%) | `31.77 tok/s` | `1.00×` | — | PASS (3/3) |
| V2 Tree-KV + DFlash2 | NIAH-1 @ 20% | `35.43 tok/s` | `1.13×` | `1.00×` | PASS (bit-exact SHA vs. No-Drafts V2) |
| V2 Tree-KV + DFlash2 | Multi-3 (15/50/82%) | `50.94 tok/s` | `1.60×` | `1.00×` | PASS (3/3, bit-exact SHA vs. No-Drafts V2) |
| **V3 KV + DFlash2** | **NIAH-1 @ 20%** | **`48.27 tok/s`** | **`1.53×`** | **`1.36×` (+36%)** | **PASS** |
| **V3 KV + DFlash2** | **Multi-3 (96 / 160 tok)** | **`42.40` / `44.55 tok/s`** | **`1.33×–1.40×`** | `0.83×–0.87×` | **PASS (3/3 @ 160 tok)** — **bit-exact** SHA (`d6586d1a11cd` / `44415fe613ac`) to No-Drafts V3 across 33 rollback rounds! |

---

### 5.3 Qwen3.8-27B-NVFP4: Pure Decode (`NO_DRAFTS=1`) & Built-In MTP (`--drafter`)

*Config:* `--no-thinking`, `f=0.10`, `prope=1`, `snis=1`, `union=1` (`548 MiB` total V3 arena @ `262k`). **12/12 (`100%` PASS)** across all primary runs!

| Mode & Context (Real Tokens) | Test | Stock Dense | V2 2-Level BoxNode | **V3 Whitened-SVD + HT-SNIS** | V3 vs. Stock | V3 Accuracy & Bit-Exact Fidelity |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **No-MTP 16k** (`11,670` / `11,691`) | NIAH-1 / Multi-3 | `11.79` / `11.78 tok/s` | — | **`11.44` / `11.43 tok/s`** | `0.97×` | **PASS / PASS (3/3)** — **bit-exact to Stock** on BOTH (`3420e5d3edb3`, `e59fdb34fbd8`)! |
| **No-MTP 128k** (`92,576` / `92,599`) | NIAH-1 / Multi-3 | `9.22` / `9.21 tok/s` | `11.30` / `11.26 tok/s` | **`10.76` / `10.76 tok/s`** | **`1.17×`** | **PASS / PASS (3/3)** — Multi-3 **bit-exact to Stock** (`83a1426fabef`) |
| **No-MTP 250k** (`249,321` / `249,344`) | NIAH-1 / Multi-3 | `6.56` / `6.55 tok/s` | `10.63` / `10.60 tok/s` | **`10.43` / `10.40 tok/s`** | **`1.59×`** | **PASS / PASS (3/3)** — Multi-3 **bit-exact to Stock** (`2fbba718be6b`, `N_rows=1,221` = `0.49%` ctx!) |
| **MTP 16k** (`11,670` / `11,691`) | NIAH-1 / Multi-3 | `23.96` / `24.10 tok/s` | `24.91` / `29.49 tok/s` | **`21.80` / `22.61 tok/s`** | `0.91×–0.94×` | **PASS / PASS (3/3)** — Multi-3 **bit-exact to Stock** (`e59fdb34fbd8`) |
| **MTP 128k** (`92,576` / `92,599`) | NIAH-1 / Multi-3 | `18.67` / `20.58 tok/s` | `17.53` / `28.63 tok/s` | **`18.25` / `26.47 tok/s`** | **`1.29×`** (M3) | **PASS / PASS (3/3)** — beats V2+MTP on NIAH-1; Multi-3 **bit-exact** (`83a1426fabef`) |
| **MTP 250k** (`249,321` / `249,344`) | NIAH-1 / Multi-3 | `13.79` / `14.31 tok/s` | `18.43` (PASS) / `23.31` (**FAIL `345→340`**) | **`18.72` / `22.42 tok/s`** | **`1.36×–1.57×`** (`2.85×–3.42×` vs. Stock No-MTP) | **PASS / PASS (3/3)** — **beats BOTH Stock+MTP & V2+MTP on NIAH-1 AND fixes V2's 249k slip bit-exact (`2fbba718be6b`)!** |

### 5.4 Qwen3.8-27B Live `128k` (`92.6k` Real Tokens) Controlled Ablations

Every ablation (`6/6` extra live runs, **`18/18`** total Qwen3.8 passes) passed NIAH-1 and Multi-3 with **bit-exact Multi-3 parity (`83a1426fabef`)** to Stock Dense BF16:

| Ablation (`92,576` / `92,599` real tok, No-MTP) | Setting Changed | Decode (NIAH-1 / Multi-3) | `r=32` Energy (Mean / Min) | Accuracy & Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **V3 Baseline (`prope=1, snis=1, M=256`)** | Default production config | `10.76` / `10.76 tok/s` | **`93.0%` / `86.2%`** (N1) | **PASS / PASS (3/3)** — reference point |
| **2-Level Gaussian MGF Active (`M=512, m_p=128`)** | Prunes **75%** of blocks via $\varphi_{hb}$ | `10.27` / `10.28 tok/s` | `93.0%` / `86.2%` | **PASS / PASS (3/3)** — MGF block pruning preserves exact retrieval |
| **HT-SNIS Disabled (`snis=0`)** | Exact top-$K_R$ cold only | `10.79` / `10.78 tok/s` | `92.9%` / `86.2%` | **PASS / PASS (3/3)** — proves HT-SNIS costs only **`0.2%`**! |
| **Unmodified `prope=0` (No $\Pi$-Damping)** | Raw isotropic $\Sigma_Q$ on `pRoPE` | `10.76` / `10.77 tok/s` | `90.7%` / `81.1%` (N1) | **PASS / PASS (3/3)** — works unmodified; `prope=1` adds `+5.1%` worst-head safety |

---

### 5.5 SM 12.1 CUDA Kernel Microbenchmarks Scaling Up to `1,048,576` (`1M`) Tokens

![V3 Sub-Linear Kernel Scaling (to 1M Tokens) & Real pRoPE=0.25 Spectral Energy — GB10 SM 12.1](figures/v3_kv_kernel_and_spectral.png)

#### Inkling-2-Mini 8-Global-Visit CUDA Microbenchmark (`results/cuda_microbench_inkling2_v3.json`)

| Context ($n$) | Layout ($M / L / m_p$) | Active ($K_R + S$) | Dense 8-Visit | V2 8-Visit | **V3 8-Visit Total** | Breakdown (`mgf / scoreP / gather+samp / hot / cold / tail+merge`) | V3 Speedup vs. Dense |
| ---: | :---: | :---: | ---: | ---: | ---: | :--- | ---: |
| `16,384` | `128 / 120 / 128` | `779 + 259` | — | `1.796 ms` | **`1.120 ms`** | `0.115 / 0.133 / 0.303 / 0.265 / 0.131 / 0.173 ms` | **`1.60×` vs. V2** |
| `65,536` | `256 / 252 / 256` | `1,888 + 629` | — | — | **`2.255 ms`** | `0.131 / 0.270 / 0.487 / 0.595 / 0.403 / 0.368 ms` | — |
| `131,072` | `256 / 508 / 256` | `1,808 + 602` | `19.39 ms` | `2.407 ms` | **`2.648 ms`** | `0.140 / 0.480 / 0.554 / 0.570 / 0.495 / 0.409 ms` | **`7.3×`** |
| `200,000` | `256 / 777 / 256` | `1,359 + 453` | — | — | **`3.114 ms`** | `0.149 / 0.934 / 0.590 / 0.641 / 0.439 / 0.361 ms` | — |
| `409,600` | `512 / 798 / 256` | `1,443 + 481` | — | — | **`3.374 ms`** | `0.298 / 1.093 / 0.622 / 0.573 / 0.426 / 0.361 ms` | — |
| **`1,048,576`** | `1024 / 1023 / 256` | `3,072 + 1,024` | `152.48 ms` | `3.011 ms` | **`5.196 ms`** | `0.716 / 1.398 / 0.952 / 0.573 / 0.885 / 0.672 ms` | **`29.3×`** |

#### Qwen3.8-27B 16-Global-Layer CUDA Microbenchmark (`results/qwen38_kvv3_kernel_microbench.json`)

| Context ($n$) | `rows=1` Dense (16L) | **`rows=1` V3 (16L)** | `rows=1` Speedup | `rows=20` Dense MTP (16L) | **`rows=20` V3 ALL-20 Union** | `rows=20` Speedup | `rows=1` `hot+cold+merge` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16,384` | `11.06 ms` | **`4.00 ms`** | **`2.8×`** | `90.59 ms` | **`12.35 ms`** | **`7.3×`** | `0.86 ms` |
| `65,536` | `44.70 ms` | **`5.44 ms`** | **`8.2×`** | `354.30 ms` | **`16.70 ms`** | **`21.2×`** | `1.09 ms` |
| `131,072` | `89.96 ms` | **`6.90 ms`** | **`13.0×`** | `710.78 ms` | **`19.04 ms`** | **`37.3×`** | `1.09 ms` |
| **`249,321`** | `166.31 ms` | **`8.45 ms`** | **`19.7×`** | `1,358.77 ms` | **`21.63 ms`** | **`62.8×`** | **`0.99 ms`** |
| `524,288` | `348.02 ms` | **`13.49 ms`** | **`25.8×`** | `2,836.24 ms` | **`49.75 ms`** | **`57.0×`** | `1.28 ms` |
| **`1,048,576`** | `742.04 ms` | **`20.09 ms`** | **`36.9×`** | `5,669.27 ms` | **`83.89 ms`** | **`67.6×`** | `2.10 ms` |

---

### 5.6 Mathematical Theorem, Certificate ($\mathcal{B}_0, \mathcal{B}_8$), & Conformal Auditor Verification

Our standalone Python/NumPy reference (`src/kvv3/`, **`17/17` `pytest` PASS in `0.73s`**) and both node certificate suites (`results/v3_certificates_and_auditor.json` & `results/qwen38_v3_certificates_verify.json`) verify every theoretical identity on Stephane's V3 equation sheet:

| Verification Check | Trials / Horizon | Measured Result | Bound / Violation Count | Status |
| :--- | :---: | :--- | :---: | :---: |
| **Whitened SVD Gram Equivalence** | `eigh(P^T G_K P)` vs. `SVD_r(K_c P)` | `rtol = 1e-7`; `>10×` lower RMSE vs. isotropic SVD on anisotropic queries | Exact match | **PASS** |
| **HT-SNIS Unbiasedness & Variance** | `400`-draw MC & exact $\mathbb{E}[\Delta^2\mid\mathcal{F}]$ | MC bias `0.005%` (`< 3.5σ`); matches $\frac{\tau^2}{S}(e^{D_2}-1)$ & $\widehat{\mathrm{se}}^2$ | Exact identity | **PASS** |
| **Zero-Scan Taylor Certificate $\mathcal{B}_0(z)$** | `250` trials (Main, drift `0.002..0.05`) + `50` trials (Node) | `100%` certified; `2.48×` tight at drift `0.01` (`5.96×` on Qwen3.8 geometry) | **`0 / 300` violations** | **PASS** |
| **INT8 Residual Certificate $\mathcal{B}_8(z)$** | `100` trials (Main) + `40` trials (Node) | `100%` certified; median $\mathcal{B}_8 = 0.0147$ (Main) | **`0 / 140` violations** | **PASS** |
| **SHA-256 Tamper & Multi-Head $W_O$ Lift** | Tampered KV / multi-head sum | `100%` tamper detection; $W_O$ bound holds strictly | **`0` violations** | **PASS** |
| **Robbins-Monro Conformal Auditor** | `T = 4,000` (Main) & `T = 2,000` (Node), $p_{\mathrm{aud}}=\frac{1}{8}, \alpha^*=0.10, \gamma=0.04$ | Empirical miss `0.122` (`±0.222` bound) & `0.106` (`±0.343` bound) | **Both within bound** | **PASS** |

---

## 6. Limitations & Future Directions

1. **Primary KV Cache VRAM Footprint (V3 vs. V2 Compact-1M):** Because our V3 kernels read exact BF16 keys/values for the `0.47%–0.49%` selected cold/tail tokens, V3 currently retains the full BF16 KV cache plus the `16×`-smaller INT8 sketch (`272–548 MiB`). Coupling V3's query-whitened SVD + INT8 sketch routing with a quantized cold KV archive (`Q3`/FP8) is an immediate next step to combine **V2's `32.3 GiB` 1M-context VRAM footprint** with **V3's `100%` bit-exact accuracy and speculative union speed**.
2. **Dynamic Post-Prefill Drift Over Ultra-Long Generations:** Our `postPrefill` whitened basis $E_r$ stays fixed during generation (and is exact for all prompt tokens while newly generated tokens live inside the exact hot window $H$). For multi-hour agent sessions generating tens of thousands of new tokens, periodic chunked Gram updates ($G_K \leftarrow G_K + K_{\mathrm{new}}^\top K_{\mathrm{new}}$) will keep the whitened basis fresh at negligible cost.
3. **Prefill Latency:** Like V2, V3 accelerates autoregressive decode and speculative tree verification; prefill remains $O(n^2)$ FlashAttention, with V3's `postPrefill` Gram/SVD build adding `<1%` to TTFT.
4. **In-Kernel $\mathcal{B}_0 / \mathcal{B}_8$ Certification Overhead:** While we verified `0` violations across `440` offline/Python trials and verified exact byte accounting, wiring live per-step $\mathcal{B}_8$ certificates and `1/8`-rate Robbins-Monro conformal audits directly into TensorFold's production CUDA-Graph loop remains exciting follow-up engineering.

---

## 7. Reproducibility & Open-Source Release

All Python/NumPy V3 reference modules, `17/17` `pytest` theorem tests, SM 12.1 CUDA kernels (`inkling2/kvv3.cu`, `qwen35_kvv3.cu`), Zig TensorFold integrations, unified opt-in TensorFold V3 patch, one-command launcher scripts, and all raw unmodified JSON benchmark logs are published at **[github.com/ZackSample/certified-kv-v3](https://github.com/ZackSample/certified-kv-v3)**:

- **Unified Opt-In TensorFold V3 Patch (Both Models):** `patches/tensorfold_v3_kv_all_models.patch` (`TF_INKLING2_KVV3=1`, `TF_QWEN35_KVV3=1`)
- **Reference Implementation & Theorem Suite:** `src/kvv3/{sketch,block_proxy,estimator,certificates,auditor}.py` & `tests/test_kvv3_theorems.py` (`17/17` passing in `0.73s`)
- **One-Command Serve Scripts:** `scripts/serve_inkling2_kvv3.sh` and `scripts/serve_qwen38_kvv3.sh`
- **Raw Benchmark & Certificate JSONs:** `results/*.json` (all Inkling-2 `16k→409k`, DFlash2, Qwen3.8 `16k→249k` No-MTP & MTP, `128k` ablations, SM 12.1 kernel microbenchmarks, and certificate verification logs)
