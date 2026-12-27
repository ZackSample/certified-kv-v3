// Standalone SM 12.1 CUDA Microbenchmark for Qwen3.8-27B V3 ("Breaking Out of the Box") Kernels
// Measures exact 16-layer latency (ms) of:
//   - Dense BF16 Attention vs. V3 (mgf + score_sketch + select_sample + hot + cold_snis + merge)
//   - Both 1-row (No-MTP) and 20-row (MTP Verify) across 16k -> 1M tokens!
//   - GPU Index Build overhead (key_mean + key_gram + find_dc + finalize_dc_phi + quantize_mgf).

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "qwen35_kvv3.cu"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// Reference dense BF16 attention (same 16-split warp structure + 4-row MTP tile as V3 cold kernel)
__global__ void __launch_bounds__(32)
bench_dense_bf16_multi(tf_q35::Geo geo,
                       const __nv_bfloat16* __restrict__ q_bf16,
                       const tf_q35::Seg* __restrict__ segs,
                       const int* __restrict__ P_dev,
                       int layer,
                       float* __restrict__ part_o,
                       float2* __restrict__ part_ml,
                       int n_splits) {
    using namespace q35_v3;
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x;
    const int num_heads = geo.qh;
    const int num_kv_heads = geo.kvh;
    const int kvh = qh / (num_heads / num_kv_heads);
    const int live_rows = P_dev[2];
    const Seg sg = segs[0];
    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);

    for (int m0 = 0; m0 < live_rows; m0 += 4) {
        const int nr = min(4, live_rows - m0);
        float qv[4][8], m[4], l[4], o[4][8];
        for (int ri = 0; ri < 4; ++ri) {
            m[ri] = -INFINITY; l[ri] = 0.0f;
            if (ri < nr) {
                const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
                const __nv_bfloat16* qrow = q_bf16 + rh * kDim + lane * 8;
                for (int i = 0; i < 8; ++i) { qv[ri][i] = bf_to_f(qrow[i]); o[ri][i] = 0.0f; }
            }
        }
        for (int pos = sp; pos < sg.len; pos += n_splits) {
            const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 0, kvh, pos) + lane * 8);
            const uint4 vw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 1, kvh, pos) + lane * 8);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
            float kf[8], vf[8];
            for (int i = 0; i < 8; ++i) { kf[i] = bf_to_f(kb[i]); vf[i] = bf_to_f(vb[i]); }
            for (int ri = 0; ri < nr; ++ri) {
                float dot = 0.0f;
                for (int i = 0; i < 8; ++i) dot = fmaf(qv[ri][i], kf[i], dot);
                const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e;
                const float mn = fmaxf(m[ri], sc);
                const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                const float p = exp2f(sc - mn);
                m[ri] = mn; l[ri] = l[ri] * a + p;
                for (int i = 0; i < 8; ++i) o[ri][i] = fmaf(p, vf[i], o[ri][i] * a);
            }
        }
        for (int ri = 0; ri < nr; ++ri) {
            const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
            const size_t slot = rh * n_splits + sp;
            if (lane == 0) part_ml[slot] = make_float2(m[ri], l[ri]);
            for (int i = 0; i < 8; ++i) part_o[slot * kDim + lane * 8 + i] = o[ri][i];
        }
    }
}

static float time_ms(int iters, auto fn) {
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    fn(); // warmup
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return ms / iters;
}

int main() {
    using namespace q35_v3;
    const int kLayers = 16;
    const int kQH = 24;
    const int kKvH = 4;
    const int kMaxCtx = 1048576 + 64;
    const int kMaxRowsTest = 20;

    // Allocate 1-layer physical KV + V3 sketch (multiply single-layer measured latency by 16x;
    // at 1M tokens 1 layer BF16 KV = 4 GB, easily fits on GB10 while flushing L2 completely!)
    __nv_bfloat16* d_kv = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_out = nullptr;
    int8_t* d_k8 = nullptr;
    float *d_mgf_a, *d_mgf_sig, *d_mu_k, *d_phi, *d_w_proj, *d_dc, *d_sq, *d_gk;
    uint32_t* d_qc;
    float *d_zeta, *d_md, *d_lse, *d_pi_cat, *d_tscores, *d_sel_lw, *d_part_o;
    int *d_cblk, *d_ncblk, *d_ttoks, *d_sel_tok, *d_nsel, *d_P;
    float2 *d_tml, *d_part_ml;
    tf_q35::Seg* d_segs;
    tf_q35::Ancestor* d_anc;
    KvV3Desc* d_descs;

    const size_t kv_elems = 2ULL * kKvH * kMaxCtx * kDim;
    CUDA_CHECK(cudaMalloc(&d_kv, kv_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_kv, 0x3c, kv_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_q, kMaxRowsTest * kQH * kDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_q, 0x3c, kMaxRowsTest * kQH * kDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, kMaxRowsTest * kQH * kDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k8, static_cast<size_t>(kKvH) * kMaxCtx * kRank));
    CUDA_CHECK(cudaMemset(d_k8, 7, static_cast<size_t>(kKvH) * kMaxCtx * kRank));
    CUDA_CHECK(cudaMalloc(&d_mgf_a, kKvH * kMaxM * kRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mgf_sig, kKvH * kMaxM * kRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mu_k, kKvH * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_phi, kKvH * kDim * kRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_proj, kKvH * kDim * kRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dc, kKvH * kRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sq, kKvH * kDim * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gk, kKvH * kDim * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qc, kKvH * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_mgf_a, 0, kKvH * kMaxM * kRank * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_mgf_sig, 0, kKvH * kMaxM * kRank * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_mu_k, 0, kKvH * kDim * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_phi, 0, kKvH * kDim * kRank * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_w_proj, 0, kKvH * kDim * kRank * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_dc, 0, kKvH * kRank * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_zeta, kKvH * kMaxUnionR * kMaxG * kRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_md, kKvH * kMaxUnionR * kMaxG * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lse, kKvH * kMaxUnionR * kMaxG * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cblk, kKvH * kMaxMp * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ncblk, kKvH * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pi_cat, kKvH * kMaxM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tscores, kKvH * kMaxG * kScoreTiles * kTileTopK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ttoks, kKvH * kMaxG * kScoreTiles * kTileTopK * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tml, kKvH * kMaxG * kScoreTiles * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_sel_tok, kKvH * kMaxNrows * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sel_lw, kKvH * kMaxNrows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nsel, kKvH * sizeof(int)));
    const int kTotalSlots = kHotSplits + kColdSplits;
    CUDA_CHECK(cudaMalloc(&d_part_o, kMaxRowsTest * kQH * 32 * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part_ml, kMaxRowsTest * kQH * 32 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_P, 8 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_segs, sizeof(tf_q35::Seg)));
    CUDA_CHECK(cudaMalloc(&d_anc, kMaxRowsTest * sizeof(tf_q35::Ancestor)));
    CUDA_CHECK(cudaMalloc(&d_descs, sizeof(KvV3Desc)));

    std::vector<tf_q35::Ancestor> h_anc(kMaxRowsTest);
    for (int r = 0; r < kMaxRowsTest; ++r) h_anc[r] = {1ULL << r, 0u, 0u};
    CUDA_CHECK(cudaMemcpy(d_anc, h_anc.data(), kMaxRowsTest * sizeof(tf_q35::Ancestor), cudaMemcpyHostToDevice));

    tf_q35::Geo geo = {5120, 16, 48, kQH, kKvH, 48};
    const int ctxs[] = {16384, 65536, 131072, 249321, 524288, 1048576};
    const int rows_list[] = {1, 20};

    printf("{\n  \"gpu\": \"NVIDIA GB10 SM 12.1\",\n  \"model_geom\": \"Qwen3.8-27B (16L, Hq=24, Hkv=4, D=256, r=32)\",\n  \"benchmarks\": [\n");
    bool first = true;
    for (int rows : rows_list) {
        int h_P[8] = {0, 0, rows, 0, 1, 0, 0, 0};
        CUDA_CHECK(cudaMemcpy(d_P, h_P, sizeof(h_P), cudaMemcpyHostToDevice));
        for (int n : ctxs) {
            int log2n = 0;
            while ((1 << (log2n + 1)) <= n) log2n++;
            int M = min(1 << (log2n / 2), kMaxM);
            int hot_min = 64 + max(512, M);
            int L = (n - hot_min) / M;
            int A = M * L;
            int mp = min(256, M);
            // Exact V3 B_cap with f=0.10, clamped 512..2048
            double b_cap = floor(4.0 * 256.0 * A * 0.10 * fmin(1.0, sqrt(32768.0 / (double)n)));
            double c_idx = (mp < M ? 2.0 * M * 32.0 : 0.0) + (double)mp * L * 32.0 + 2.0 * 256.0 * 32.0 + 4.0 * 256.0;
            int nrows = (int)fmin(2048.0, fmax(512.0, b_cap > c_idx ? floor((b_cap - c_idx) / 1028.0) : 512.0));

            tf_q35::Seg sg = {};
            sg.kv = reinterpret_cast<unsigned long long>(d_kv);
            sg.cap = kMaxCtx;
            sg.len = n;
            sg.rows = rows;
            CUDA_CHECK(cudaMemcpy(d_segs, &sg, sizeof(sg), cudaMemcpyHostToDevice));

            KvV3Desc desc = {};
            desc.k8_sketch = reinterpret_cast<uint64_t>(d_k8);
            desc.mgf_a = reinterpret_cast<uint64_t>(d_mgf_a);
            desc.mgf_sig = reinterpret_cast<uint64_t>(d_mgf_sig);
            desc.mu_k = reinterpret_cast<uint64_t>(d_mu_k);
            desc.phi = reinterpret_cast<uint64_t>(d_phi);
            desc.w_proj = reinterpret_cast<uint64_t>(d_w_proj);
            desc.dc = reinterpret_cast<uint64_t>(d_dc);
            desc.sigma_q = reinterpret_cast<uint64_t>(d_sq);
            desc.q_count = reinterpret_cast<uint64_t>(d_qc);
            desc.M = M; desc.L = L; desc.A = A;
            desc.arch_start = 64; desc.max_arch = kMaxCtx;
            desc.indexed_n = n; desc.nrows_eff = nrows;
            CUDA_CHECK(cudaMemcpy(d_descs, &desc, sizeof(desc), cudaMemcpyHostToDevice));

            const int iters = (n >= 524288) ? 5 : 15;
            float ms_dense = time_ms(iters, [&]() {
                bench_dense_bf16_multi<<<dim3(kQH, 16, 1), 32>>>(geo, d_q, d_segs, d_P, 0, d_part_o, d_part_ml, 16);
                tf_q35_v3_merge<<<dim3(rows * kQH, 1, 1), 256>>>(geo, d_P, d_part_o, d_part_ml, d_out, 16);
            }) * kLayers;

            float ms_r1 = time_ms(iters, [&]() {
                tf_q35_v3_mgf_blocks<<<dim3(1, kKvH, 1), 256>>>(geo, d_q, d_P, 0, d_descs, 256, 1,
                    d_zeta, d_md, d_lse, d_cblk, d_ncblk, d_pi_cat);
            }) * kLayers;
            float ms_r2 = time_ms(iters, [&]() {
                tf_q35_v3_score_sketch<<<dim3(kScoreTiles, kKvH, 1), 256>>>(geo, d_P, 0, d_descs, 1,
                    d_zeta, d_md, d_lse, d_cblk, d_ncblk, d_tscores, d_ttoks, d_tml);
            }) * kLayers;
            float ms_r3 = time_ms(iters, [&]() {
                tf_q35_v3_select_and_sample<<<dim3(1, kKvH, 1), 256>>>(geo, d_segs, 0, d_descs, nrows, 1,
                    d_pi_cat, d_tscores, d_ttoks, d_tml, d_sel_tok, d_sel_lw, d_nsel);
            }) * kLayers;
            float ms_hot = time_ms(iters, [&]() {
                tf_q35_v3_attn_hot_multi<<<dim3(kQH, kHotSplits, 1), 128>>>(geo, d_q, d_segs, d_anc, d_P, 0,
                    d_descs, d_part_o, d_part_ml, kTotalSlots);
            }) * kLayers;
            float ms_cold = time_ms(iters, [&]() {
                tf_q35_v3_attn_cold_snis_multi<<<dim3(kQH, kColdSplits, 1), 32>>>(geo, d_q, d_segs, d_P, 0,
                    d_sel_tok, d_sel_lw, d_nsel, d_part_o, d_part_ml, kTotalSlots);
            }) * kLayers;
            float ms_merge = time_ms(iters, [&]() {
                tf_q35_v3_merge<<<dim3(rows * kQH, 1, 1), 256>>>(geo, d_P, d_part_o, d_part_ml, d_out, kTotalSlots);
            }) * kLayers;
            float ms_v3 = ms_r1 + ms_r2 + ms_r3 + ms_hot + ms_cold + ms_merge;

            float ms_build = 0.0f;
            if (rows == 1 && n <= 262144) {
                ms_build = time_ms(3, [&]() {
                    tf_q35_v3_key_mean<<<dim3(kKvH, 1, 1), 256>>>(sg, 0, kKvH, 64, A, d_mu_k);
                    tf_q35_v3_key_gram<<<dim3(kKvH, 32, 1), 256>>>(sg, 0, kKvH, 64, A, d_mu_k, d_gk);
                    tf_q35_v3_find_dc<<<dim3(32, kKvH, 1), 256>>>(sg, 0, kKvH, 64, A, d_mu_k, d_w_proj, d_dc);
                    tf_q35_v3_finalize_dc_phi<<<dim3(kKvH, 1, 1), 256>>>(d_dc, d_phi);
                    tf_q35_v3_quantize_mgf<<<dim3(M, kKvH, 1), 256>>>(sg, 0, kKvH, 64, L, kMaxCtx, d_mu_k, d_w_proj, d_dc, d_k8, d_mgf_a, d_mgf_sig);
                }) * kLayers;
            }

            if (!first) printf(",\n");
            first = false;
            printf("    {\"rows\": %d, \"ctx\": %d, \"M\": %d, \"L\": %d, \"mp\": %d, \"nrows\": %d, "
                   "\"dense_16L_ms\": %.3f, \"v3_16L_ms\": %.3f, \"speedup\": %.2f, "
                   "\"r1_mgf_ms\": %.3f, \"r2_sketch_ms\": %.3f, \"r3_sel_snis_ms\": %.3f, "
                   "\"hot_ms\": %.3f, \"cold_snis_ms\": %.3f, \"merge_ms\": %.3f, \"gpu_build_16L_ms\": %.2f}",
                   rows, n, M, L, mp, nrows, ms_dense, ms_v3, ms_dense / ms_v3,
                   ms_r1, ms_r2, ms_r3, ms_hot, ms_cold, ms_merge, ms_build);
            fprintf(stderr, "rows=%2d ctx=%7d (M=%4d L=%4d mp=%3d N=%4d) | dense=%7.2fms  V3=%6.2fms (%5.1fx) | [r1=%.2f r2=%.2f r3=%.2f hot=%.2f cold=%.2f mrg=%.2f] build=%.1fms\n",
                    rows, n, M, L, mp, nrows, ms_dense, ms_v3, ms_dense / ms_v3,
                    ms_r1, ms_r2, ms_r3, ms_hot, ms_cold, ms_merge, ms_build);
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
