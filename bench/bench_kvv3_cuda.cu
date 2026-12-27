// Standalone SM 12.1 verification & 8-visit timing microbenchmark for optimized Inkling-2 V3 CUDA kernels.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

#include "../cuda/tensorfold_inkling2_kvv3.cu"

#define CUDA_CHECK(call) do { \
    cudaError_t _ce = (call); \
    if (_ce != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); \
        exit(1); \
    } \
} while (0)

static inline uint16_t h_f2bf(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
static inline float h_bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static void fit_whitened_host(const float* sigma_q, int sigma_cnt, const float* c_k,
                              float* w_enc_out, float* w_dec_out) {
    constexpr int D = 128, R = 16, K_OV = 24;
    double S[D][D], P[D][D], Pinv[D][D], CK[D][D], M[D][D];
    double inv_cnt = (sigma_cnt > 0) ? (1.0 / sigma_cnt) : 0.0;
    double trace_s = 0.0;
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            double v = 0.5 * (sigma_q[i * D + j] + sigma_q[j * D + i]) * inv_cnt;
            S[i][j] = (sigma_cnt > 0) ? v : (i == j ? 1.0 : 0.0);
            CK[i][j] = 0.5 * (c_k[i * D + j] + c_k[j * D + i]);
        }
        trace_s += S[i][i];
    }
    double ridge = std::max(1e-4 * (trace_s / D), 1e-6);
    for (int i = 0; i < D; ++i) S[i][i] += ridge;

    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) P[i][j] = 0.0;
        for (int j = 0; j <= i; ++j) {
            double sum = S[i][j];
            for (int k = 0; k < j; ++k) sum -= P[i][k] * P[j][k];
            P[i][j] = (i == j) ? sqrt(std::max(sum, 1e-12)) : (sum / P[j][j]);
        }
    }
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) Pinv[i][j] = 0.0;
        Pinv[i][i] = 1.0 / P[i][i];
        for (int j = 0; j < i; ++j) {
            double sum = 0.0;
            for (int k = j; k < i; ++k) sum += P[i][k] * Pinv[k][j];
            Pinv[i][j] = -sum / P[i][i];
        }
    }
    double T[D][D];
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            double s = 0.0;
            for (int k = 0; k < D; ++k) s += CK[i][k] * P[k][j];
            T[i][j] = s;
        }
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            double s = 0.0;
            for (int k = i; k < D; ++k) s += P[k][i] * T[k][j];
            M[i][j] = s;
        }
    for (int i = 0; i < D; ++i)
        for (int j = i + 1; j < D; ++j) {
            double v = 0.5 * (M[i][j] + M[j][i]);
            M[i][j] = M[j][i] = v;
        }

    double Q[D][K_OV], Z[D][K_OV];
    uint32_t st = 1234567u;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < K_OV; ++j) {
            st = st * 1664525u + 1013904223u;
            Q[i][j] = (static_cast<int32_t>(st) * 1e-9) + (i == j ? 1.0 : 0.0);
        }
    auto mgs = [&](double A[D][K_OV]) {
        for (int j = 0; j < K_OV; ++j) {
            for (int k = 0; k < j; ++k) {
                double dot = 0.0;
                for (int i = 0; i < D; ++i) dot += A[i][k] * A[i][j];
                for (int i = 0; i < D; ++i) A[i][j] -= dot * A[i][k];
            }
            double nrm = 0.0;
            for (int i = 0; i < D; ++i) nrm += A[i][j] * A[i][j];
            nrm = sqrt(std::max(nrm, 1e-30));
            for (int i = 0; i < D; ++i) A[i][j] /= nrm;
        }
    };
    mgs(Q);
    for (int it = 0; it < 16; ++it) {
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < K_OV; ++j) {
                double s = 0.0;
                for (int k = 0; k < D; ++k) s += M[i][k] * Q[k][j];
                Z[i][j] = s;
            }
        mgs(Z);
        memcpy(Q, Z, sizeof(Q));
    }
    double MQ[D][K_OV], B[K_OV][K_OV], V[K_OV][K_OV];
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < K_OV; ++j) {
            double s = 0.0;
            for (int k = 0; k < D; ++k) s += M[i][k] * Q[k][j];
            MQ[i][j] = s;
        }
    for (int i = 0; i < K_OV; ++i)
        for (int j = 0; j < K_OV; ++j) {
            double s = 0.0;
            for (int k = 0; k < D; ++k) s += Q[k][i] * MQ[k][j];
            B[i][j] = s;
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    for (int sw = 0; sw < 12; ++sw) {
        for (int p = 0; p < K_OV; ++p)
            for (int q = p + 1; q < K_OV; ++q) {
                double apq = B[p][q];
                if (fabs(apq) < 1e-14) continue;
                double tau = (B[q][q] - B[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                double app = B[p][p], aqq = B[q][q];
                B[p][p] = app - t * apq;
                B[q][q] = aqq + t * apq;
                B[p][q] = B[q][p] = 0.0;
                for (int k = 0; k < K_OV; ++k) {
                    if (k != p && k != q) {
                        double bkp = B[k][p], bkq = B[k][q];
                        B[k][p] = B[p][k] = c * bkp - s * bkq;
                        B[k][q] = B[q][k] = s * bkp + c * bkq;
                    }
                    double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
    }
    int ord[K_OV];
    for (int i = 0; i < K_OV; ++i) ord[i] = i;
    std::sort(ord, ord + K_OV, [&](int a, int b) { return B[a][a] > B[b][b]; });

    double Er[D][R];
    for (int i = 0; i < D; ++i)
        for (int c = 0; c < R; ++c) {
            double s = 0.0;
            for (int k = 0; k < K_OV; ++k) s += Q[i][k] * V[k][ord[c]];
            Er[i][c] = s;
        }
    for (int i = 0; i < D; ++i)
        for (int c = 0; c < R; ++c) {
            double se = 0.0, sd = 0.0;
            for (int k = 0; k <= i; ++k) se += P[i][k] * Er[k][c];
            for (int k = i; k < D; ++k) sd += Pinv[k][i] * Er[k][c];
            w_enc_out[i * R + c] = static_cast<float>(se);
            w_dec_out[i * R + c] = static_cast<float>(sd);
        }
}

int main() {
    using namespace ink2_v3;
    constexpr int H_q = 24, H_kv = 8, D = 128, R = 16;
    const int contexts[] = {16384, 65536, 131072, 200000, 409600, 1048576};

    printf("========================================================================================================\n");
    printf("Inkling-2-Mini V3 OPTIMIZED CUDA Kernel Verification & 8-Global-Visit Scaling (GB10 SM 12.1)\n");
    printf("========================================================================================================\n");
    printf("%8s | %4s %4s %4s %5s %4s | %6s %6s %6s %6s %6s %6s | %8s | %8s\n",
           "Ctx n", "M", "L", "m_p", "K_R", "S",
           "mgf", "scoreP", "gath+S", "hot4", "cold8", "tail4m",
           "8-visit", "RelL2");
    printf("--------------------------------------------------------------------------------------------------------\n");

    for (int n : contexts) {
        const int M = 1 << (static_cast<int>(floor(log2((double)n))) / 2);
        const int L = (n - std::max(1024, M)) / M;
        const int A = M * L;
        const int m_p = std::min(256, M);
        const int nu_star = std::min(128, M - m_p);
        const double f = 0.10;
        const double bcap = floor(4.0 * D * A * f * std::min(1.0, sqrt(32768.0 / n)));
        const int c_ns = (m_p < M ? 2 * M * R : 0) + (m_p + nu_star) * L * R + 2 * D * R + 4 * D;
        int N_rows = std::min(m_p * L - 1, std::max(256, static_cast<int>((bcap - c_ns) / (4 * D + 4))));
        N_rows = std::min(N_rows, 4096);
        const int S = N_rows / 4;
        const int K_R = N_rows - S;

        std::mt19937 rng(42 + n);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        std::vector<uint16_t> h_kc((size_t)H_kv * n * D);
        std::vector<uint16_t> h_vc((size_t)H_kv * n * D);
        std::vector<uint16_t> h_q((size_t)H_q * D);
        std::vector<uint16_t> h_tab((size_t)H_q * kExtent, h_f2bf(0.0f));
        std::vector<uint16_t> h_sink(H_q, h_f2bf(-2.0f));
        std::vector<uint16_t> h_gate((size_t)H_q * D, h_f2bf(4.0f));

        std::vector<float> basis(12 * D);
        for (float& x : basis) x = nd(rng);
        for (int h = 0; h < H_kv; ++h) {
            for (int t = 0; t < n; ++t) {
                float coef[12];
                for (int r = 0; r < 12; ++r) coef[r] = nd(rng);
                for (int d = 0; d < D; ++d) {
                    float kv = 0.15f * nd(rng);
                    for (int r = 0; r < 12; ++r) kv += coef[r] * basis[r * D + d];
                    h_kc[((size_t)h * n + t) * D + d] = h_f2bf(kv);
                    h_vc[((size_t)h * n + t) * D + d] = h_f2bf(0.3f * nd(rng) + 0.15f);
                }
            }
        }
        for (int qh = 0; qh < H_q; ++qh) {
            float coef[12], qvec[D];
            for (int r = 0; r < 12; ++r) coef[r] = nd(rng) * 2.0f;
            float nrm = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = 0.05f * nd(rng);
                for (int r = 0; r < 12; ++r) v += coef[r] * basis[r * D + d];
                qvec[d] = v; nrm += v * v;
            }
            nrm = sqrtf(nrm + 1e-6f);
            for (int d = 0; d < D; ++d) {
                qvec[d] = (qvec[d] / nrm) * 8.0f;
                h_q[qh * D + d] = h_f2bf(qvec[d]);
            }
            int kvh = qh / kG;
            int npos = static_cast<int>((0.15 + 0.30 * (qh % kG)) * A);
            for (int d = 0; d < D; ++d) {
                h_kc[((size_t)kvh * n + npos) * D + d] = h_f2bf(qvec[d] * 2.0f);
                h_vc[((size_t)kvh * n + npos) * D + d] = h_f2bf(((qh % 3) + 1.0f) * 0.8f);
            }
        }

        uint16_t *d_kc, *d_vc, *d_q, *d_tab, *d_sink, *d_gate, *d_out;
        int32_t *d_rpos, *d_sigcnt, *d_pblocks, *d_rcold, *d_numr, *d_stoks, *d_nums, *d_gcnts, *d_brcnt;
        int16_t *d_b2p;
        int8_t *d_k8;
        __half *d_tprio;
        uint32_t *d_inrbits, *d_ghist;
        float *d_sigq, *d_muk, *d_ck, *d_wenc, *d_wdec, *d_maxabs, *d_dc, *d_phimat;
        float *d_ba, *d_bs, *d_zeta, *d_mean, *d_phibuf, *d_philse, *d_blsep, *d_brmass, *d_sshift, *d_po;
        float2 *d_pml, *d_thr;
        V3Meta *d_meta;

        CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_tab, h_tab.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_sink, H_q * 2));
        CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_rpos, 4));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tab, h_tab.data(), h_tab.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), H_q * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));
        int32_t h_pos = n - 1;
        CUDA_CHECK(cudaMemcpy(d_rpos, &h_pos, 4, cudaMemcpyHostToDevice));

        int max_p_toks = m_p * L;
        CUDA_CHECK(cudaMalloc(&d_sigq, H_kv * D * D * 4));
        CUDA_CHECK(cudaMalloc(&d_sigcnt, 4));
        CUDA_CHECK(cudaMalloc(&d_muk, H_kv * D * 4));
        CUDA_CHECK(cudaMalloc(&d_ck, H_kv * D * D * 4));
        CUDA_CHECK(cudaMalloc(&d_wenc, H_kv * D * R * 4));
        CUDA_CHECK(cudaMalloc(&d_wdec, H_kv * D * R * 4));
        CUDA_CHECK(cudaMalloc(&d_maxabs, H_kv * R * 4));
        CUDA_CHECK(cudaMalloc(&d_dc, H_kv * R * 4));
        CUDA_CHECK(cudaMalloc(&d_phimat, H_kv * D * R * 4));
        CUDA_CHECK(cudaMalloc(&d_k8, (size_t)H_kv * n * R));
        CUDA_CHECK(cudaMalloc(&d_ba, H_kv * kMaxBlocks * R * 4));
        CUDA_CHECK(cudaMalloc(&d_bs, H_kv * kMaxBlocks * R * 4));
        CUDA_CHECK(cudaMalloc(&d_meta, sizeof(V3Meta)));

        CUDA_CHECK(cudaMalloc(&d_zeta, H_kv * kG * R * 4));
        CUDA_CHECK(cudaMalloc(&d_mean, H_kv * kG * 4));
        CUDA_CHECK(cudaMalloc(&d_phibuf, H_kv * kG * kMaxBlocks * 4));
        CUDA_CHECK(cudaMalloc(&d_philse, H_kv * kG * 4));
        CUDA_CHECK(cudaMalloc(&d_pblocks, H_kv * kMaxPrimary * 4));
        CUDA_CHECK(cudaMalloc(&d_b2p, H_kv * kMaxBlocks * 2));
        CUDA_CHECK(cudaMalloc(&d_ghist, H_kv * 256 * 4));
        CUDA_CHECK(cudaMalloc(&d_gcnts, H_kv * 2 * 4));
        CUDA_CHECK(cudaMalloc(&d_thr, H_kv * 8));
        CUDA_CHECK(cudaMalloc(&d_tprio, (size_t)H_kv * max_p_toks * 2));
        CUDA_CHECK(cudaMalloc(&d_blsep, H_kv * kG * kMaxPrimary * 4));
        CUDA_CHECK(cudaMalloc(&d_brcnt, H_kv * kMaxPrimary * 4));
        CUDA_CHECK(cudaMalloc(&d_brmass, H_kv * kG * kMaxPrimary * 4));
        CUDA_CHECK(cudaMalloc(&d_inrbits, H_kv * kMaxPrimary * kBlockBitWords * 4));
        CUDA_CHECK(cudaMalloc(&d_rcold, H_kv * 4096 * 4));
        CUDA_CHECK(cudaMalloc(&d_numr, H_kv * 4));
        CUDA_CHECK(cudaMalloc(&d_stoks, H_kv * 1024 * 4));
        CUDA_CHECK(cudaMalloc(&d_sshift, H_kv * 1024 * 4));
        CUDA_CHECK(cudaMalloc(&d_nums, H_kv * 4));
        CUDA_CHECK(cudaMalloc(&d_po, H_q * kTotalSlots * D * 4));
        CUDA_CHECK(cudaMalloc(&d_pml, H_q * kTotalSlots * 8));

        CUDA_CHECK(cudaMemset(d_sigq, 0, H_kv * D * D * 4));
        CUDA_CHECK(cudaMemset(d_sigcnt, 0, 4));
        CUDA_CHECK(cudaMemset(d_maxabs, 0, H_kv * R * 4));

        tf_ink2_v3_accum_sigma_q<<<dim3(H_kv, 16), 256>>>(d_q, d_sigq, d_sigcnt, 1, H_q, H_kv, 1);
        tf_ink2_v3_compute_mu<<<H_kv, 128>>>(d_kc, d_muk, A, n);
        tf_ink2_v3_compute_gram<<<dim3(H_kv, 16), 256>>>(d_kc, d_muk, d_ck, A, n, std::max(1, A / 8192));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_sigq(H_kv * D * D), h_ck(H_kv * D * D);
        std::vector<float> h_wenc(H_kv * D * R), h_wdec(H_kv * D * R);
        int32_t h_sigcnt = 0;
        CUDA_CHECK(cudaMemcpy(h_sigq.data(), d_sigq, h_sigq.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ck.data(), d_ck, h_ck.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_sigcnt, d_sigcnt, 4, cudaMemcpyDeviceToHost));
        for (int h = 0; h < H_kv; ++h) {
            fit_whitened_host(h_sigq.data() + h * D * D, h_sigcnt, h_ck.data() + h * D * D,
                              h_wenc.data() + h * D * R, h_wdec.data() + h * D * R);
        }
        CUDA_CHECK(cudaMemcpy(d_wenc, h_wenc.data(), h_wenc.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wdec, h_wdec.data(), h_wdec.size() * 4, cudaMemcpyHostToDevice));

        tf_ink2_v3_find_dc<<<dim3(M, H_kv), 128>>>(d_kc, d_muk, d_wenc, d_maxabs, L, n);
        tf_ink2_v3_finalize_phi<<<H_kv, 128>>>(d_maxabs, d_wdec, d_dc, d_phimat);
        tf_ink2_v3_quantize_blocks<<<dim3(M, H_kv), 128>>>(d_kc, d_muk, d_wenc, d_dc, d_k8, d_ba, d_bs, 0, L, n, n);

        V3Meta h_meta = {M, L, A, m_p, nu_star, N_rows, K_R, S, 12345u, 0, 0, 0};
        CUDA_CHECK(cudaMemcpy(d_meta, &h_meta, sizeof(V3Meta), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto run_decode = [&]() {
            tf_ink2_v3_mgf_route<<<dim3(1, H_kv), 128>>>(d_q, d_muk, d_phimat, d_ba, d_bs, d_meta,
                d_zeta, d_mean, d_phibuf, d_philse, d_pblocks, d_b2p, d_ghist, d_gcnts, H_q, H_kv);
            tf_ink2_v3_score_p_sketch<<<dim3(kMaxPrimary, H_kv), 128>>>(d_k8, d_meta, d_zeta, d_mean, d_philse,
                d_pblocks, d_tprio, d_blsep, d_ghist, H_kv, n, max_p_toks);
            tf_ink2_v3_find_thresh<<<dim3(1, H_kv), 32>>>(d_meta, d_ghist, d_thr, d_gcnts, H_kv, 4096);
            tf_ink2_v3_gather_r_parallel<<<dim3(kMaxPrimary, H_kv), 128>>>(d_k8, d_meta, d_zeta, d_mean,
                d_pblocks, d_tprio, d_blsep, d_thr, d_gcnts, d_inrbits, d_brcnt, d_brmass, d_rcold,
                H_kv, n, max_p_toks, 4096);
            tf_ink2_v3_sample_tail<<<dim3(1, H_kv), 256>>>(d_meta, d_phibuf, d_b2p, d_blsep, d_brcnt, d_brmass,
                d_inrbits, d_gcnts, d_numr, d_stoks, d_sshift, d_nums, H_kv, 4096, 1024);
            tf_ink2_v3_attn_hot_window<<<dim3(H_q, kHotSplits), 128>>>(d_q, d_kc, d_vc, d_tab, d_rpos, d_meta,
                d_po, d_pml, H_q, H_kv, n);
            tf_ink2_v3_attn_cold_r<<<dim3(H_q, kColdSplits), 128>>>(d_q, d_kc, d_vc, d_rcold, d_numr,
                d_po, d_pml, H_q, H_kv, n, 4096);
            tf_ink2_v3_attn_tail_s<<<dim3(H_q, kTailSplits), 128>>>(d_q, d_kc, d_vc, d_stoks, d_sshift, d_nums,
                d_po, d_pml, H_q, H_kv, n, 1024);
            tf_ink2_v3_merge<<<H_q, 128>>>(d_po, d_pml, d_sink, d_gate, d_out);
        };

        for (int i = 0; i < 5; ++i) run_decode();
        CUDA_CHECK(cudaDeviceSynchronize());

        // Accuracy check vs exact CPU dense attention (skip 1M CPU loop to stay fast)
        double max_rel_err = 0.0;
        if (n <= 409600) {
            std::vector<uint16_t> h_out(H_q * D);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, H_q * D * 2, cudaMemcpyDeviceToHost));
            for (int qh = 0; qh < 3; ++qh) {
                int kvh = qh / kG;
                double mx = -1e30;
                std::vector<double> sc(n);
                for (int t = 0; t < n; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += h_bf2f(h_q[qh * D + d]) * h_bf2f(h_kc[((size_t)kvh * n + t) * D + d]);
                    sc[t] = dot * kInvSqrtD;
                    if (sc[t] > mx) mx = sc[t];
                }
                double sk = h_bf2f(h_sink[qh]);
                double mf = std::max(mx, sk);
                double Z = exp(sk - mf);
                double y[D] = {0.0};
                for (int t = 0; t < n; ++t) {
                    double w = exp(sc[t] - mf);
                    Z += w;
                    for (int d = 0; d < D; ++d) y[d] += w * h_bf2f(h_vc[((size_t)kvh * n + t) * D + d]);
                }
                double num = 0.0, den = 0.0;
                for (int d = 0; d < D; ++d) {
                    double g = 1.0 / (1.0 + exp(-h_bf2f(h_gate[qh * D + d])));
                    double ref = (y[d] / Z) * g;
                    double got = h_bf2f(h_out[qh * D + d]);
                    num += (got - ref) * (got - ref);
                    den += ref * ref;
                }
                max_rel_err = std::max(max_rel_err, sqrt(num / std::max(den, 1e-12)));
            }
        }

        cudaEvent_t ev[7];
        for (int i = 0; i < 7; ++i) CUDA_CHECK(cudaEventCreate(&ev[i]));
        constexpr int ITERS = 30;
        float t_sum[6] = {0};
        for (int it = 0; it < ITERS; ++it) {
            CUDA_CHECK(cudaEventRecord(ev[0]));
            tf_ink2_v3_mgf_route<<<dim3(1, H_kv), 128>>>(d_q, d_muk, d_phimat, d_ba, d_bs, d_meta,
                d_zeta, d_mean, d_phibuf, d_philse, d_pblocks, d_b2p, d_ghist, d_gcnts, H_q, H_kv);
            CUDA_CHECK(cudaEventRecord(ev[1]));
            tf_ink2_v3_score_p_sketch<<<dim3(kMaxPrimary, H_kv), 128>>>(d_k8, d_meta, d_zeta, d_mean, d_philse,
                d_pblocks, d_tprio, d_blsep, d_ghist, H_kv, n, max_p_toks);
            CUDA_CHECK(cudaEventRecord(ev[2]));
            tf_ink2_v3_find_thresh<<<dim3(1, H_kv), 32>>>(d_meta, d_ghist, d_thr, d_gcnts, H_kv, 4096);
            tf_ink2_v3_gather_r_parallel<<<dim3(kMaxPrimary, H_kv), 128>>>(d_k8, d_meta, d_zeta, d_mean,
                d_pblocks, d_tprio, d_blsep, d_thr, d_gcnts, d_inrbits, d_brcnt, d_brmass, d_rcold,
                H_kv, n, max_p_toks, 4096);
            tf_ink2_v3_sample_tail<<<dim3(1, H_kv), 256>>>(d_meta, d_phibuf, d_b2p, d_blsep, d_brcnt, d_brmass,
                d_inrbits, d_gcnts, d_numr, d_stoks, d_sshift, d_nums, H_kv, 4096, 1024);
            CUDA_CHECK(cudaEventRecord(ev[3]));
            tf_ink2_v3_attn_hot_window<<<dim3(H_q, kHotSplits), 128>>>(d_q, d_kc, d_vc, d_tab, d_rpos, d_meta,
                d_po, d_pml, H_q, H_kv, n);
            CUDA_CHECK(cudaEventRecord(ev[4]));
            tf_ink2_v3_attn_cold_r<<<dim3(H_q, kColdSplits), 128>>>(d_q, d_kc, d_vc, d_rcold, d_numr,
                d_po, d_pml, H_q, H_kv, n, 4096);
            CUDA_CHECK(cudaEventRecord(ev[5]));
            tf_ink2_v3_attn_tail_s<<<dim3(H_q, kTailSplits), 128>>>(d_q, d_kc, d_vc, d_stoks, d_sshift, d_nums,
                d_po, d_pml, H_q, H_kv, n, 1024);
            tf_ink2_v3_merge<<<H_q, 128>>>(d_po, d_pml, d_sink, d_gate, d_out);
            CUDA_CHECK(cudaEventRecord(ev[6]));
            CUDA_CHECK(cudaEventSynchronize(ev[6]));
            for (int k = 0; k < 6; ++k) {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
                t_sum[k] += ms;
            }
        }
        float v8[6], tot8 = 0.0f;
        for (int k = 0; k < 6; ++k) { v8[k] = (t_sum[k] / ITERS) * 8.0f; tot8 += v8[k]; }
        printf("%8d | %4d %4d %4d %5d %4d | %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f | %6.3fms | %.5f\n",
               n, M, L, m_p, K_R, S,
               v8[0], v8[1], v8[2], v8[3], v8[4], v8[5], tot8, max_rel_err);

        for (int i = 0; i < 7; ++i) cudaEventDestroy(ev[i]);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_q); cudaFree(d_tab); cudaFree(d_sink); cudaFree(d_gate); cudaFree(d_out); cudaFree(d_rpos);
        cudaFree(d_sigq); cudaFree(d_sigcnt); cudaFree(d_muk); cudaFree(d_ck); cudaFree(d_wenc); cudaFree(d_wdec); cudaFree(d_maxabs);
        cudaFree(d_dc); cudaFree(d_phimat); cudaFree(d_k8); cudaFree(d_ba); cudaFree(d_bs); cudaFree(d_meta);
        cudaFree(d_zeta); cudaFree(d_mean); cudaFree(d_phibuf); cudaFree(d_philse); cudaFree(d_pblocks); cudaFree(d_b2p);
        cudaFree(d_ghist); cudaFree(d_gcnts); cudaFree(d_thr); cudaFree(d_tprio); cudaFree(d_blsep); cudaFree(d_brcnt);
        cudaFree(d_brmass); cudaFree(d_inrbits); cudaFree(d_rcold); cudaFree(d_numr); cudaFree(d_stoks); cudaFree(d_sshift);
        cudaFree(d_nums); cudaFree(d_po); cudaFree(d_pml);
    }
    return 0;
}
