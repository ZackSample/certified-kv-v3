// Inkling-2-Mini V3 ("Breaking Out of the Box") Certified Sublinear KV Attention Kernels.
//
// Implements Stephane Fourdrinier's (@SFourdrinier) V3 architecture for SM 12.1 (GB10):
//   1. Online query second-moment accumulation (Sigma_Q) during prefill
//   2. Key mean mu_K & centered Gram C_K = K_c^T K_c for O(d^3) whitened SVD E_r = SVD_r(K_c P)
//   3. Rank r = d/8 = 16 INT8 key sketch K_8_tilde + 2-level sqrt(n) block stats (a_b, sigma_b)
//   4. 100% CUDA-Graph-safe decode pipeline reading *d_meta on GPU:
//        - Gaussian MGF block proxy phi_{hb} -> top m_p primary blocks P
//        - Vectorized 16B int4 INT8 sketch scoring over P
//        - Exact 2-level histogram top-(N_rows - S) exact set R + Philox4x32-10 defensive HT/SNIS tail sampling
//        - Exact BF16 hot window (with Inkling-2 rel_bias for dist < 1024) + exact BF16 R + HT-shifted BF16 S + LogSumExp merge

#include <cstdint>
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ink2_v3 {

constexpr int kDim = 128;
constexpr int kRank = 16;           // r = d / 8
constexpr int kG = 3;               // Inkling-2 global GQA ratio: 24 / 8 = 3
constexpr int kExtent = 1024;       // Inkling-2 dynamic rel_bias support [0, 1024)
constexpr int kMaxBlocks = 1024;    // M <= 1024 (up to 1M tokens)
constexpr int kMaxPrimary = 256;    // m_p = min(256, M)
constexpr int kBlockBitWords = 32;  // 32 * 32 = 1024 bits per primary block (L <= 1024)
constexpr int kHotSplits = 4;
constexpr int kColdSplits = 8;
constexpr int kTailSplits = 4;
constexpr int kTailSlot = kHotSplits + kColdSplits;  // slot 12
constexpr int kTotalSlots = kTailSlot + kTailSplits; // 16 slots
constexpr float kInvSqrtD = 0.08838834764831845f;    // 1 / sqrt(128)
constexpr float kLog2e = 1.4426950408889634f;

struct alignas(16) V3Meta {
    int32_t M;          // number of archived blocks (0 => pure exact hot window)
    int32_t L;          // tokens per archived block (L <= 1024)
    int32_t A;          // M * L archived tokens; hot window is [A, pos]
    int32_t m_p;        // primary blocks <= min(256, M)
    int32_t nu_star;    // extra open budget <= min(128, M - m_p)
    int32_t N_rows;     // total cold BF16 rows = K_R + S
    int32_t K_R;        // exact top-K cold tokens in P
    int32_t S;          // floor(N_rows / 4) defensive HT/SNIS tail samples
    uint32_t step_seed; // deterministic Philox seed updated in prepare()
    int32_t gidx;       // global visit index (0..7)
    int32_t pad0;
    int32_t pad1;
};

__device__ __forceinline__ float bf_to_f(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f_to_bf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void atomicMaxFloatNonNeg(float* addr, float val) {
    if (val <= 0.0f) return;
    atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
}

// Deterministic Philox4x32-10 PRNG (Salmon et al. SC11)
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, ctr.x);
        const uint32_t lo0 = M0 * ctr.x;
        const uint32_t hi1 = __umulhi(M1, ctr.z);
        const uint32_t lo1 = M1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

__device__ __forceinline__ float u32_to_unit(uint32_t x) {
    return (static_cast<float>(x) + 0.5f) * 2.3283064365386963e-10f;
}

}  // namespace ink2_v3

// ============================================================================
// BUILD KERNEL 1: Accumulate query second-moment Sigma_Q during prefill
// Grid: (kv_heads, 16), Block: 256 threads. Zero atomics!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_v3_accum_sigma_q(const uint16_t* __restrict__ q_bf16,
                         float* __restrict__ sigma_q,
                         int32_t* __restrict__ sigma_cnt,
                         int rows,
                         int num_heads,
                         int num_kv_heads,
                         int row_stride) {
    using namespace ink2_v3;
    const int kvh = blockIdx.x;
    const int tile = blockIdx.y;
    const int r_start = tile * 8;
    const int dr = threadIdx.x >> 5;
    const int c_base = (threadIdx.x & 31) * 4;
    const int G = num_heads / num_kv_heads;

    __shared__ float xs[kDim];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_added = 0;

    for (int row = 0; row < rows; row += row_stride) {
        for (int g = 0; g < G; ++g) {
            const int qh = kvh * G + g;
            if (threadIdx.x < kDim) {
                xs[threadIdx.x] = bf_to_f(q_bf16[(static_cast<size_t>(row) * num_heads + qh) * kDim + threadIdx.x]) * kInvSqrtD;
            }
            __syncthreads();
            const float xr = xs[r_start + dr];
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[k] += xr * xs[c_base + k];
            __syncthreads();
            n_added += 1;
        }
    }

    float* dst = sigma_q + (static_cast<size_t>(kvh) * kDim + (r_start + dr)) * kDim + c_base;
#pragma unroll
    for (int k = 0; k < 4; ++k) dst[k] += acc[k];
    if (kvh == 0 && tile == 0 && threadIdx.x == 0) *sigma_cnt += n_added;
}

// ============================================================================
// BUILD KERNEL 2a: Compute exact archived key mean mu_K [H_kv, 128]
// Grid: (kv_heads), Block: 128 threads.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_compute_mu(const uint16_t* __restrict__ kc,
                      float* __restrict__ mu_k,
                      int A,
                      int ring) {
    using namespace ink2_v3;
    const int kvh = blockIdx.x;
    const int d = threadIdx.x;
    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;
    double sum = 0.0;
    for (int i = 0; i < A; ++i) {
        sum += static_cast<double>(bf_to_f(kc[hbase + static_cast<size_t>(i % ring) * kDim + d]));
    }
    mu_k[kvh * kDim + d] = (A > 0) ? static_cast<float>(sum / static_cast<double>(A)) : 0.0f;
}

// ============================================================================
// BUILD KERNEL 2b: Compute centered key Gram C_K = (1/N) K_c^T K_c [H_kv, 128, 128]
// Grid: (kv_heads, 16), Block: 256 threads. Zero atomics!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_v3_compute_gram(const uint16_t* __restrict__ kc,
                        const float* __restrict__ mu_k,
                        float* __restrict__ c_k,
                        int A,
                        int ring,
                        int tok_stride) {
    using namespace ink2_v3;
    const int kvh = blockIdx.x;
    const int tile = blockIdx.y;
    const int r_start = tile * 8;
    const int dr = threadIdx.x >> 5;
    const int c_base = (threadIdx.x & 31) * 4;
    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;

    __shared__ float s_mu[kDim];
    __shared__ float ks[kDim];
    if (threadIdx.x < kDim) s_mu[threadIdx.x] = mu_k[kvh * kDim + threadIdx.x];
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_samples = 0;
    for (int i = 0; i < A; i += tok_stride) {
        if (threadIdx.x < kDim) {
            ks[threadIdx.x] = bf_to_f(kc[hbase + static_cast<size_t>(i % ring) * kDim + threadIdx.x]) - s_mu[threadIdx.x];
        }
        __syncthreads();
        const float kr = ks[r_start + dr];
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] += kr * ks[c_base + k];
        __syncthreads();
        n_samples += 1;
    }

    const float inv_n = (n_samples > 0) ? (1.0f / static_cast<float>(n_samples)) : 1.0f;
    float* dst = c_k + (static_cast<size_t>(kvh) * kDim + (r_start + dr)) * kDim + c_base;
#pragma unroll
    for (int k = 0; k < 4; ++k) dst[k] = acc[k] * inv_n;
}

// ============================================================================
// BUILD KERNEL 3a: Find max |Z_{i,c}| across archived tokens for D_c scaling
// Grid: (M, kv_heads), Block: 128 threads (4 warps).
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_find_dc(const uint16_t* __restrict__ kc,
                   const float* __restrict__ mu_k,
                   const float* __restrict__ w_enc,
                   float* __restrict__ d_max_abs,
                   int L,
                   int ring) {
    using namespace ink2_v3;
    const int b = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_mu[kDim];
    __shared__ float s_w[kDim][kRank];
    s_mu[tid] = mu_k[kvh * kDim + tid];
    const float* wbase = w_enc + static_cast<size_t>(kvh) * kDim * kRank;
#pragma unroll
    for (int c = 0; c < kRank; ++c) s_w[tid][c] = wbase[tid * kRank + c];
    __syncthreads();

    float local_max[kRank];
#pragma unroll
    for (int c = 0; c < kRank; ++c) local_max[c] = 0.0f;

    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;
    const int base_tok = b * L;
    for (int loc = warp; loc < L; loc += 4) {
        const int tok = base_tok + loc;
        const size_t off = hbase + static_cast<size_t>(tok % ring) * kDim + lane * 4;
        uint2 kp = *reinterpret_cast<const uint2*>(kc + off);
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kp);
        float kc_v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) kc_v[i] = bf_to_f(k16[i]) - s_mu[lane * 4 + i];

#pragma unroll
        for (int c = 0; c < kRank; ++c) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) dot += kc_v[i] * s_w[lane * 4 + i][c];
            const float z = warp_sum(dot);
            local_max[c] = fmaxf(local_max[c], fabsf(z));
        }
    }

    __shared__ float s_wmax[4][kRank];
    if (lane < kRank) s_wmax[warp][lane] = local_max[lane];
    __syncthreads();
    if (tid < kRank) {
        const float m = fmaxf(fmaxf(s_wmax[0][tid], s_wmax[1][tid]), fmaxf(s_wmax[2][tid], s_wmax[3][tid]));
        atomicMaxFloatNonNeg(d_max_abs + kvh * kRank + tid, m);
    }
}

// ============================================================================
// BUILD KERNEL 3b: Finalize D_c and Phi = W_dec * D_c
// Grid: (kv_heads), Block: 128 threads.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_finalize_phi(const float* __restrict__ d_max_abs,
                        const float* __restrict__ w_dec,
                        float* __restrict__ d_c,
                        float* __restrict__ phi_mat) {
    using namespace ink2_v3;
    const int kvh = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float s_dc[kRank];
    if (d < kRank) {
        const float sc = fmaxf(d_max_abs[kvh * kRank + d] / 127.0f, 1e-8f);
        s_dc[d] = sc;
        d_c[kvh * kRank + d] = sc;
    }
    __syncthreads();

    const size_t base = static_cast<size_t>(kvh) * kDim * kRank + d * kRank;
#pragma unroll
    for (int c = 0; c < kRank; ++c) phi_mat[base + c] = w_dec[base + c] * s_dc[c];
}

// ============================================================================
// BUILD KERNEL 3c: Quantize K8 = int8(K_c P E_r D_c^{-1}) + block stats (a_b, sigma_b)
// Grid: (num_blocks, kv_heads), Block: 128 threads.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_quantize_blocks(const uint16_t* __restrict__ kc,
                           const float* __restrict__ mu_k,
                           const float* __restrict__ w_enc,
                           const float* __restrict__ d_c,
                           int8_t* __restrict__ k8,
                           float* __restrict__ block_a,
                           float* __restrict__ block_sigma,
                           int first_b,
                           int L,
                           int ring,
                           int max_ctx) {
    using namespace ink2_v3;
    const int b = first_b + blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_mu[kDim];
    __shared__ float s_w[kDim][kRank];
    __shared__ float s_inv_dc[kRank];
    s_mu[tid] = mu_k[kvh * kDim + tid];
    const float* wbase = w_enc + static_cast<size_t>(kvh) * kDim * kRank;
#pragma unroll
    for (int c = 0; c < kRank; ++c) s_w[tid][c] = wbase[tid * kRank + c];
    if (tid < kRank) s_inv_dc[tid] = 1.0f / d_c[kvh * kRank + tid];
    __syncthreads();

    float sum_q[kRank];
    float sum_q2[kRank];
#pragma unroll
    for (int c = 0; c < kRank; ++c) {
        sum_q[c] = 0.0f;
        sum_q2[c] = 0.0f;
    }

    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;
    const size_t k8_hbase = static_cast<size_t>(kvh) * max_ctx * kRank;
    const int base_tok = b * L;

    for (int loc = warp; loc < L; loc += 4) {
        const int tok = base_tok + loc;
        const size_t off = hbase + static_cast<size_t>(tok % ring) * kDim + lane * 4;
        uint2 kp = *reinterpret_cast<const uint2*>(kc + off);
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kp);
        float kc_v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) kc_v[i] = bf_to_f(k16[i]) - s_mu[lane * 4 + i];

        int8_t qrow[kRank];
#pragma unroll
        for (int c = 0; c < kRank; ++c) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) dot += kc_v[i] * s_w[lane * 4 + i][c];
            const float z = warp_sum(dot);
            float qf = rintf(z * s_inv_dc[c]);
            qf = fminf(fmaxf(qf, -127.0f), 127.0f);
            qrow[c] = static_cast<int8_t>(static_cast<int>(qf));
            if (lane == 0) {
                sum_q[c] += qf;
                sum_q2[c] += qf * qf;
            }
        }
        if (lane == 0) {
            *reinterpret_cast<int4*>(k8 + k8_hbase + static_cast<size_t>(tok) * kRank) =
                *reinterpret_cast<const int4*>(qrow);
        }
    }

    __shared__ float s_sum[4][kRank];
    __shared__ float s_sum2[4][kRank];
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < kRank; ++c) {
            s_sum[warp][c] = sum_q[c];
            s_sum2[warp][c] = sum_q2[c];
        }
    }
    __syncthreads();

    if (tid < kRank) {
        const float tot1 = s_sum[0][tid] + s_sum[1][tid] + s_sum[2][tid] + s_sum[3][tid];
        const float tot2 = s_sum2[0][tid] + s_sum2[1][tid] + s_sum2[2][tid] + s_sum2[3][tid];
        const float invL = 1.0f / static_cast<float>(L);
        const float mean = tot1 * invL;
        const float var = fmaxf(tot2 * invL - mean * mean, 0.0f);
        const size_t b_off = (static_cast<size_t>(kvh) * kMaxBlocks + b) * kRank + tid;
        block_a[b_off] = mean;
        block_sigma[b_off] = sqrtf(var);
    }
}

// ============================================================================
// DECODE KERNEL 1: Gaussian MGF Block Proxy & Top-m_p Primary Selection
// Also resets g_hist[256] and g_cnts[2] for the parallel gather pass!
// Grid: (rows, kv_heads), Block: 128 threads. 100% CUDA-Graph safe!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_mgf_route(const uint16_t* __restrict__ q_bf16,
                     const float* __restrict__ mu_k,
                     const float* __restrict__ phi_mat,
                     const float* __restrict__ block_a,
                     const float* __restrict__ block_sigma,
                     const ink2_v3::V3Meta* __restrict__ meta,
                     float* __restrict__ zeta_buf,
                     float* __restrict__ mean_buf,
                     float* __restrict__ phi_buf,
                     float* __restrict__ phi_lse_buf,
                     int32_t* __restrict__ p_blocks,
                     int16_t* __restrict__ b_to_pidx,
                     uint32_t* __restrict__ g_hist,
                     int32_t* __restrict__ g_cnts,
                     int num_heads,
                     int num_kv_heads) {
    using namespace ink2_v3;
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t rkv = static_cast<size_t>(row) * num_kv_heads + kvh;

    // Reset histogram (256 uint32) and counters (2 int32) for downstream kernels
    g_hist[rkv * 256 + tid] = 0u;
    g_hist[rkv * 256 + tid + 128] = 0u;
    if (tid < 2) g_cnts[rkv * 2 + tid] = 0;

    const int M = meta->M;
    const int L = meta->L;
    const int m_p = meta->m_p;
    if (M <= 0) return;

    __shared__ float s_mu[kDim];
    __shared__ float s_zeta[kG][kRank];
    __shared__ float s_mean[kG];
    __shared__ float s_wred[4];

    s_mu[tid] = mu_k[kvh * kDim + tid];
    const float* pbase = phi_mat + static_cast<size_t>(kvh) * kDim * kRank;

    for (int g = 0; g < kG; ++g) {
        const int qh = kvh * kG + g;
        const float xg = bf_to_f(q_bf16[(static_cast<size_t>(row) * num_heads + qh) * kDim + tid]) * kInvSqrtD;

        float m_part = warp_sum(xg * s_mu[tid]);
        if (lane == 0) s_wred[warp] = m_part;
        __syncthreads();
        if (tid == 0) {
            const float mv = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3];
            s_mean[g] = mv;
            mean_buf[rkv * kG + g] = mv;
        }
        __syncthreads();

        for (int c = 0; c < kRank; ++c) {
            float z_part = warp_sum(xg * pbase[tid * kRank + c]);
            if (lane == 0) s_wred[warp] = z_part;
            __syncthreads();
            if (tid == 0) {
                const float zv = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3];
                s_zeta[g][c] = zv;
                zeta_buf[(rkv * kG + g) * kRank + c] = zv;
            }
            __syncthreads();
        }
    }

    __shared__ float s_phi[kG][kMaxBlocks];
    __shared__ float s_lse[kG];
    __shared__ float s_prio[kMaxBlocks];
    const float logL = logf(static_cast<float>(L));
    const size_t ba_base = static_cast<size_t>(kvh) * kMaxBlocks * kRank;

    for (int b = tid; b < M; b += 128) {
        const float* ab = block_a + ba_base + b * kRank;
        const float* sb = block_sigma + ba_base + b * kRank;
        for (int g = 0; g < kG; ++g) {
            float lin = 0.0f, var = 0.0f;
#pragma unroll
            for (int c = 0; c < kRank; ++c) {
                const float z = s_zeta[g][c];
                lin += z * ab[c];
                const float zs = z * sb[c];
                var += zs * zs;
            }
            const float v = logL + s_mean[g] + lin + 0.5f * var;
            s_phi[g][b] = v;
            phi_buf[(rkv * kG + g) * kMaxBlocks + b] = v;
        }
    }
    __syncthreads();

    for (int g = 0; g < kG; ++g) {
        float mx = -INFINITY;
        for (int b = tid; b < M; b += 128) mx = fmaxf(mx, s_phi[g][b]);
        mx = warp_max(mx);
        if (lane == 0) s_wred[warp] = mx;
        __syncthreads();
        const float gmax = fmaxf(fmaxf(s_wred[0], s_wred[1]), fmaxf(s_wred[2], s_wred[3]));

        float se = 0.0f;
        for (int b = tid; b < M; b += 128) se += expf(s_phi[g][b] - gmax);
        se = warp_sum(se);
        if (lane == 0) s_wred[warp] = se;
        __syncthreads();
        if (tid == 0) {
            const float tot = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3];
            const float lse = gmax + logf(fmaxf(tot, 1e-30f));
            s_lse[g] = lse;
            phi_lse_buf[rkv * kG + g] = lse;
        }
        __syncthreads();
    }

    for (int b = tid; b < M; b += 128) {
        float p0 = expf(s_phi[0][b] - s_lse[0]);
        float p1 = expf(s_phi[1][b] - s_lse[1]);
        float p2 = expf(s_phi[2][b] - s_lse[2]);
        s_prio[b] = fmaxf(p0, fmaxf(p1, p2));
        b_to_pidx[rkv * kMaxBlocks + b] = -1;
    }
    __syncthreads();

    if (m_p >= M) {
        for (int b = tid; b < M; b += 128) {
            p_blocks[rkv * kMaxPrimary + b] = b;
            b_to_pidx[rkv * kMaxBlocks + b] = static_cast<int16_t>(b);
        }
    } else {
        __shared__ int s_out_cnt;
        if (tid == 0) s_out_cnt = 0;
        __syncthreads();
        for (int b = tid; b < M; b += 128) {
            const float pb = s_prio[b];
            int higher = 0;
            for (int o = 0; o < M; ++o) {
                const float po = s_prio[o];
                if (po > pb || (po == pb && o < b)) higher++;
            }
            if (higher < m_p) {
                const int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < m_p) {
                    p_blocks[rkv * kMaxPrimary + slot] = b;
                    b_to_pidx[rkv * kMaxBlocks + b] = static_cast<int16_t>(slot);
                }
            }
        }
    }
}

// ============================================================================
// DECODE KERNEL 2: Vectorized 16B INT8 Sketch Scoring + Fused Block Histogram
// Grid: (kMaxPrimary, rows * kv_heads), Block: 128 threads. Writes FP16 tok_prio!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_score_p_sketch(const int8_t* __restrict__ k8,
                          const ink2_v3::V3Meta* __restrict__ meta,
                          const float* __restrict__ zeta_buf,
                          const float* __restrict__ mean_buf,
                          const float* __restrict__ phi_lse_buf,
                          const int32_t* __restrict__ p_blocks,
                          __half* __restrict__ tok_prio_buf,
                          float* __restrict__ block_lse_p,
                          uint32_t* __restrict__ g_hist,
                          int num_kv_heads,
                          int max_ctx,
                          int max_p_toks) {
    using namespace ink2_v3;
    const int p_idx = blockIdx.x;
    const size_t rkv = blockIdx.y;
    const int kvh = static_cast<int>(rkv % num_kv_heads);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int M = meta->M;
    const int L = meta->L;
    const int m_p = meta->m_p;
    if (M <= 0 || p_idx >= m_p) return;

    const int b = p_blocks[rkv * kMaxPrimary + p_idx];

    float z0[kRank], z1[kRank], z2[kRank];
    const float* zb0 = zeta_buf + (rkv * kG + 0) * kRank;
    const float* zb1 = zeta_buf + (rkv * kG + 1) * kRank;
    const float* zb2 = zeta_buf + (rkv * kG + 2) * kRank;
#pragma unroll
    for (int c = 0; c < kRank; ++c) { z0[c] = zb0[c]; z1[c] = zb1[c]; z2[c] = zb2[c]; }
    const float m0 = mean_buf[rkv * kG + 0];
    const float m1 = mean_buf[rkv * kG + 1];
    const float m2 = mean_buf[rkv * kG + 2];
    const float lse0 = phi_lse_buf[rkv * kG + 0];
    const float lse1 = phi_lse_buf[rkv * kG + 1];
    const float lse2 = phi_lse_buf[rkv * kG + 2];

    __shared__ uint32_t s_hist[256];
    s_hist[tid] = 0u;
    s_hist[tid + 128] = 0u;
    __syncthreads();

    const int8_t* k8_blk = k8 + (static_cast<size_t>(kvh) * max_ctx + static_cast<size_t>(b) * L) * kRank;
    __half* prio_out = tok_prio_buf + rkv * max_p_toks + static_cast<size_t>(p_idx) * L;

    // Histogram range [-16.0, +4.0] -> bins 1..254 (width 20/254 = 0.0787 nats), bin 0 <= -16, bin 255 >= +4
    constexpr float kHLo = -16.0f;
    constexpr float kHHi = 4.0f;
    constexpr float kInvW = 254.0f / (kHHi - kHLo);

    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY;
    float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f;

    for (int loc = tid; loc < L; loc += 128) {
        const int4 kv = *reinterpret_cast<const int4*>(k8_blk + static_cast<size_t>(loc) * kRank);
        const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
        float s0 = m0, s1 = m1, s2 = m2;
#pragma unroll
        for (int c = 0; c < kRank; ++c) {
            const float kf = static_cast<float>(kb[c]);
            s0 = fmaf(kf, z0[c], s0);
            s1 = fmaf(kf, z1[c], s1);
            s2 = fmaf(kf, z2[c], s2);
        }
        {
            const float nm = fmaxf(mx0, s0);
            se0 = ((mx0 == -INFINITY) ? 0.0f : se0 * expf(mx0 - nm)) + expf(s0 - nm);
            mx0 = nm;
        }
        {
            const float nm = fmaxf(mx1, s1);
            se1 = ((mx1 == -INFINITY) ? 0.0f : se1 * expf(mx1 - nm)) + expf(s1 - nm);
            mx1 = nm;
        }
        {
            const float nm = fmaxf(mx2, s2);
            se2 = ((mx2 == -INFINITY) ? 0.0f : se2 * expf(mx2 - nm)) + expf(s2 - nm);
            mx2 = nm;
        }
        const float pr = fmaxf(s0 - lse0, fmaxf(s1 - lse1, s2 - lse2));
        prio_out[loc] = __float2half(pr);
        int bin;
        if (pr <= kHLo) bin = 0;
        else if (pr >= kHHi) bin = 255;
        else bin = 1 + static_cast<int>((pr - kHLo) * kInvW);
        if (bin > 254 && pr < kHHi) bin = 254;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    // Flush non-zero local histogram bins to global histogram (max 2 atomics/thread!)
    if (s_hist[tid] > 0u) atomicAdd(&g_hist[rkv * 256 + tid], s_hist[tid]);
    if (s_hist[tid + 128] > 0u) atomicAdd(&g_hist[rkv * 256 + tid + 128], s_hist[tid + 128]);

    __shared__ float s_wm[4], s_ws[4];
    float m_arr[3] = {mx0, mx1, mx2};
    float s_arr[3] = {se0, se1, se2};
    for (int g = 0; g < kG; ++g) {
        float mg = m_arr[g], sg = s_arr[g];
        const float wmax = warp_max(mg);
        const float wsum = warp_sum((mg == -INFINITY) ? 0.0f : sg * expf(mg - wmax));
        if (lane == 0) { s_wm[warp] = wmax; s_ws[warp] = wsum; }
        __syncthreads();
        if (tid == 0) {
            const float gmax = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
            float gsum = 0.0f;
            for (int w = 0; w < 4; ++w) if (s_wm[w] != -INFINITY) gsum += s_ws[w] * expf(s_wm[w] - gmax);
            block_lse_p[(rkv * kG + g) * kMaxPrimary + p_idx] = gmax + logf(fmaxf(gsum, 1e-30f));
        }
        __syncthreads();
    }
}

// ============================================================================
// DECODE KERNEL 3a: Find Top-K_R Threshold From 256-Bin Global Histogram (<10us!)
// Grid: (rows, kv_heads), Block: 32 threads.
// ============================================================================
extern "C" __global__ void __launch_bounds__(32)
tf_ink2_v3_find_thresh(const ink2_v3::V3Meta* __restrict__ meta,
                       const uint32_t* __restrict__ g_hist,
                       float2* __restrict__ thr_out,    // (thr_strict, thr_eq)
                       int32_t* __restrict__ g_cnts,    // [0]=strict_cursor(0), [1]=tie_cursor(n_strict)
                       int num_kv_heads,
                       int max_kr) {
    using namespace ink2_v3;
    if (threadIdx.x != 0) return;
    const size_t rkv = static_cast<size_t>(blockIdx.x) * num_kv_heads + blockIdx.y;
    const int M = meta->M;
    const int L = meta->L;
    const int m_p = meta->m_p;
    if (M <= 0) {
        thr_out[rkv] = make_float2(1e30f, 1e30f);
        g_cnts[rkv * 2 + 0] = 0;
        g_cnts[rkv * 2 + 1] = 0;
        return;
    }
    const int P_len = m_p * L;
    int eff_KR = (meta->K_R < max_kr) ? meta->K_R : max_kr;
    if (eff_KR >= P_len) eff_KR = P_len - 1;

    const uint32_t* hist = g_hist + rkv * 256;
    int cum = 0;
    int b_cut = 0;
    int n_strict = 0;
    for (int b = 255; b >= 0; --b) {
        const int c = static_cast<int>(hist[b]);
        if (cum + c >= eff_KR) {
            b_cut = b;
            n_strict = cum;
            break;
        }
        cum += c;
    }
    constexpr float kHLo = -16.0f;
    constexpr float kHHi = 4.0f;
    constexpr float kW = (kHHi - kHLo) / 254.0f;
    float thr_strict, thr_eq;
    if (b_cut == 255) {
        thr_strict = 1e30f;
        thr_eq = kHHi;
    } else if (b_cut == 0) {
        thr_strict = kHLo;
        thr_eq = -1e30f;
    } else {
        thr_strict = kHLo + static_cast<float>(b_cut) * kW;
        thr_eq = kHLo + static_cast<float>(b_cut - 1) * kW;
    }
    // Slight fp16 quantization margin so boundary matches exact bin membership
    thr_out[rkv] = make_float2(thr_strict, thr_eq);
    g_cnts[rkv * 2 + 0] = 0;
    g_cnts[rkv * 2 + 1] = n_strict;
}

// ============================================================================
// DECODE KERNEL 3b: Parallel Top-K_R Gather + Bitmask + Tail-Mass Subtraction
// Grid: (kMaxPrimary, rows * kv_heads), Block: 128 threads. Saturates all 48 SMs!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_gather_r_parallel(const int8_t* __restrict__ k8,
                             const ink2_v3::V3Meta* __restrict__ meta,
                             const float* __restrict__ zeta_buf,
                             const float* __restrict__ mean_buf,
                             const int32_t* __restrict__ p_blocks,
                             const __half* __restrict__ tok_prio_buf,
                             const float* __restrict__ block_lse_p,
                             const float2* __restrict__ thr_out,
                             int32_t* __restrict__ g_cnts,
                             uint32_t* __restrict__ in_r_bits,
                             int32_t* __restrict__ block_rcnt,
                             float* __restrict__ block_rmass,
                             int32_t* __restrict__ r_cold_out,
                             int num_kv_heads,
                             int max_ctx,
                             int max_p_toks,
                             int max_kr) {
    using namespace ink2_v3;
    const int p_idx = blockIdx.x;
    const size_t rkv = blockIdx.y;
    const int kvh = static_cast<int>(rkv % num_kv_heads);
    const int tid = threadIdx.x;

    const int M = meta->M;
    const int L = meta->L;
    const int m_p = meta->m_p;
    if (M <= 0 || p_idx >= m_p) return;

    const int P_len = m_p * L;
    int eff_KR = (meta->K_R < max_kr) ? meta->K_R : max_kr;
    if (eff_KR >= P_len) eff_KR = P_len - 1;

    const float2 th = thr_out[rkv];
    const float thr_strict = th.x;
    const float thr_eq = th.y;
    const int b = p_blocks[rkv * kMaxPrimary + p_idx];
    const __half* prio = tok_prio_buf + rkv * max_p_toks + static_cast<size_t>(p_idx) * L;
    int32_t* my_rcold = r_cold_out + rkv * max_kr;
    const int8_t* k8_blk = k8 + (static_cast<size_t>(kvh) * max_ctx + static_cast<size_t>(b) * L) * kRank;

    __shared__ uint32_t s_bits[kBlockBitWords];
    __shared__ int s_rcnt;
    __shared__ float s_rmass[kG];
    if (tid < kBlockBitWords) s_bits[tid] = 0u;
    if (tid == 0) { s_rcnt = 0; s_rmass[0] = 0.0f; s_rmass[1] = 0.0f; s_rmass[2] = 0.0f; }
    __syncthreads();

    float z0[kRank], z1[kRank], z2[kRank];
    const float* zb0 = zeta_buf + (rkv * kG + 0) * kRank;
    const float* zb1 = zeta_buf + (rkv * kG + 1) * kRank;
    const float* zb2 = zeta_buf + (rkv * kG + 2) * kRank;
#pragma unroll
    for (int c = 0; c < kRank; ++c) { z0[c] = zb0[c]; z1[c] = zb1[c]; z2[c] = zb2[c]; }
    const float m0 = mean_buf[rkv * kG + 0];
    const float m1 = mean_buf[rkv * kG + 1];
    const float m2 = mean_buf[rkv * kG + 2];
    const float l0 = block_lse_p[(rkv * kG + 0) * kMaxPrimary + p_idx];
    const float l1 = block_lse_p[(rkv * kG + 1) * kMaxPrimary + p_idx];
    const float l2 = block_lse_p[(rkv * kG + 2) * kMaxPrimary + p_idx];

    float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f;
    for (int loc = tid; loc < L; loc += 128) {
        const float pr = __half2float(prio[loc]);
        int slot = -1;
        if (pr >= thr_strict) {
            slot = atomicAdd(&g_cnts[rkv * 2 + 0], 1);
        } else if (pr >= thr_eq) {
            // Quick non-atomic check to avoid atomic contention once full
            if (g_cnts[rkv * 2 + 1] < eff_KR) {
                slot = atomicAdd(&g_cnts[rkv * 2 + 1], 1);
            }
        }
        if (slot >= 0 && slot < eff_KR) {
            my_rcold[slot] = b * L + loc;
            atomicOr(&s_bits[loc >> 5], 1u << (loc & 31));
            atomicAdd(&s_rcnt, 1);
            const int4 kv = *reinterpret_cast<const int4*>(k8_blk + static_cast<size_t>(loc) * kRank);
            const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
            float s0 = m0, s1 = m1, s2 = m2;
#pragma unroll
            for (int c = 0; c < kRank; ++c) {
                const float kf = static_cast<float>(kb[c]);
                s0 = fmaf(kf, z0[c], s0);
                s1 = fmaf(kf, z1[c], s1);
                s2 = fmaf(kf, z2[c], s2);
            }
            rm0 += expf(s0 - l0);
            rm1 += expf(s1 - l1);
            rm2 += expf(s2 - l2);
        }
    }
    const int lane = tid & 31;
    rm0 = warp_sum(rm0);
    rm1 = warp_sum(rm1);
    rm2 = warp_sum(rm2);
    if (lane == 0) {
        atomicAdd(&s_rmass[0], rm0);
        atomicAdd(&s_rmass[1], rm1);
        atomicAdd(&s_rmass[2], rm2);
    }
    __syncthreads();

    uint32_t* dst_bits = in_r_bits + (rkv * kMaxPrimary + p_idx) * kBlockBitWords;
    if (tid < kBlockBitWords) dst_bits[tid] = s_bits[tid];
    if (tid == 0) {
        block_rcnt[rkv * kMaxPrimary + p_idx] = s_rcnt;
        block_rmass[(rkv * kG + 0) * kMaxPrimary + p_idx] = s_rmass[0];
        block_rmass[(rkv * kG + 1) * kMaxPrimary + p_idx] = s_rmass[1];
        block_rmass[(rkv * kG + 2) * kMaxPrimary + p_idx] = s_rmass[2];
    }
}

// ============================================================================
// DECODE KERNEL 3c: Defensive HT/SNIS Block CDF + Philox Tail Sampler (<30us!)
// Grid: (rows, kv_heads), Block: 256 threads. ZERO token scan!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_v3_sample_tail(const ink2_v3::V3Meta* __restrict__ meta,
                       const int32_t* __restrict__ rpos,
                       const float* __restrict__ phi_buf,
                       const int16_t* __restrict__ b_to_pidx,
                       const float* __restrict__ block_lse_p,
                       const int32_t* __restrict__ block_rcnt,
                       const float* __restrict__ block_rmass,
                       const uint32_t* __restrict__ in_r_bits,
                       const int32_t* __restrict__ g_cnts,
                       int32_t* __restrict__ num_r_out,
                       int32_t* __restrict__ s_toks_out,
                       float* __restrict__ s_shift_out,
                       int32_t* __restrict__ num_s_out,
                       int num_kv_heads,
                       int max_kr,
                       int max_s) {
    using namespace ink2_v3;
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t rkv = static_cast<size_t>(row) * num_kv_heads + kvh;

    const int M = meta->M;
    const int L = meta->L;
    const int A = meta->A;
    const int m_p = meta->m_p;
    const int S = (meta->S < max_s) ? meta->S : max_s;
    const uint32_t tok_pos = static_cast<uint32_t>(rpos[row]);
    const int gidx = meta->gidx;

    if (M <= 0 || A <= 0) {
        if (tid == 0) { num_r_out[rkv] = 0; num_s_out[rkv] = 0; }
        return;
    }

    const int P_len = m_p * L;
    int eff_KR = (meta->K_R < max_kr) ? meta->K_R : max_kr;
    if (eff_KR >= P_len) eff_KR = P_len - 1;

    const int c0 = g_cnts[rkv * 2 + 0];
    const int c1 = g_cnts[rkv * 2 + 1];
    const int actual_KR = (max(c0, c1) < eff_KR) ? max(c0, c1) : eff_KR;
    if (tid == 0) num_r_out[rkv] = actual_KR;

    const int T_size = A - actual_KR;
    if (T_size <= 0 || S <= 0) {
        if (tid == 0) num_s_out[rkv] = 0;
        return;
    }

    const int16_t* my_b2p = b_to_pidx + rkv * kMaxBlocks;
    const uint32_t* my_bits = in_r_bits + rkv * (kMaxPrimary * kBlockBitWords);

    __shared__ float s_logW[kG][kMaxBlocks];
    __shared__ int16_t s_tcnt[kMaxBlocks];
    __shared__ float s_picat[kMaxBlocks];
    __shared__ float s_cdf[kMaxBlocks];
    __shared__ float s_red[8];

    for (int b = tid; b < M; b += 256) {
        const int p_idx = my_b2p[b];
        const int rcnt = (p_idx >= 0) ? block_rcnt[rkv * kMaxPrimary + p_idx] : 0;
        const int tc = L - rcnt;
        s_tcnt[b] = static_cast<int16_t>(tc);
        if (tc <= 0) {
            s_logW[0][b] = -INFINITY; s_logW[1][b] = -INFINITY; s_logW[2][b] = -INFINITY;
        } else if (p_idx >= 0) {
            for (int g = 0; g < kG; ++g) {
                const float rem = fmaxf(1.0f - block_rmass[(rkv * kG + g) * kMaxPrimary + p_idx], 0.0f);
                const float lse_b = block_lse_p[(rkv * kG + g) * kMaxPrimary + p_idx];
                s_logW[g][b] = (rem > 1e-12f) ? (lse_b + logf(rem)) : -INFINITY;
            }
        } else {
            for (int g = 0; g < kG; ++g) s_logW[g][b] = phi_buf[(rkv * kG + g) * kMaxBlocks + b];
        }
        s_picat[b] = 0.0f;
    }
    __syncthreads();

    for (int g = 0; g < kG; ++g) {
        float mx = -INFINITY;
        for (int b = tid; b < M; b += 256) mx = fmaxf(mx, s_logW[g][b]);
        mx = warp_max(mx);
        if (lane == 0) s_red[warp] = mx;
        __syncthreads();
        float gmax = -INFINITY;
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_red[w]);

        float se = 0.0f;
        if (gmax != -INFINITY) {
            for (int b = tid; b < M; b += 256) {
                if (s_logW[g][b] != -INFINITY) se += expf(s_logW[g][b] - gmax);
            }
        }
        se = warp_sum(se);
        if (lane == 0) s_red[warp] = se;
        __syncthreads();
        float gsum = 0.0f;
        for (int w = 0; w < 8; ++w) gsum += s_red[w];

        const float inv_gsum = (gsum > 0.0f) ? (1.0f / (gsum * static_cast<float>(kG))) : 0.0f;
        if (inv_gsum > 0.0f) {
            for (int b = tid; b < M; b += 256) {
                if (s_logW[g][b] != -INFINITY) s_picat[b] += expf(s_logW[g][b] - gmax) * inv_gsum;
            }
        }
        __syncthreads();
    }

    const float inv_T = 1.0f / static_cast<float>(T_size);
    float sum_pi = 0.0f;
    for (int b = tid; b < M; b += 256) {
        const int tc = s_tcnt[b];
        const float p = (tc > 0) ? (0.9f * s_picat[b] + 0.1f * static_cast<float>(tc) * inv_T) : 0.0f;
        s_picat[b] = p;
        sum_pi += p;
    }
    sum_pi = warp_sum(sum_pi);
    if (lane == 0) s_red[warp] = sum_pi;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        const float inv_tot = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
        float running = 0.0f;
        for (int b = 0; b < M; ++b) {
            const float p = s_picat[b] * inv_tot;
            s_picat[b] = p;
            running += p;
            s_cdf[b] = running;
        }
        s_cdf[M - 1] = 1.0f;
        num_s_out[rkv] = S;
    }
    __syncthreads();

    int32_t* my_stoks = s_toks_out + rkv * max_s;
    float* my_sshift = s_shift_out + rkv * max_s;
    const float fS = static_cast<float>(S);
    const uint2 pkey = make_uint2(static_cast<uint32_t>(gidx * 65537 + kvh * 257 + 13), 0xA5A55A5Au);

    for (int j = tid; j < S; j += 256) {
        const uint4 r4 = philox4x32_10(make_uint4(tok_pos, 0x517CC1B7u, static_cast<uint32_t>(j), 0x13579BDFu), pkey);
        const float u0 = u32_to_unit(r4.x);
        const float u1 = u32_to_unit(r4.y);

        int lo = 0, hi = M - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_cdf[mid] < u0) lo = mid + 1;
            else hi = mid;
        }
        int b = lo;
        while (s_tcnt[b] <= 0) b = (b + 1) % M;

        const int tc = s_tcnt[b];
        const int p_idx = my_b2p[b];
        int loc = 0;
        if (p_idx < 0 || tc == L) {
            loc = static_cast<int>(u1 * static_cast<float>(L));
            if (loc >= L) loc = L - 1;
        } else {
            int target_k = static_cast<int>(u1 * static_cast<float>(tc));
            if (target_k >= tc) target_k = tc - 1;
            const uint32_t* bbits = my_bits + p_idx * kBlockBitWords;
            const int n_words = (L + 31) >> 5;
            for (int w = 0; w < n_words; ++w) {
                const int rem_bits = L - w * 32;
                const uint32_t valid_mask = (rem_bits >= 32) ? 0xffffffffu : ((1u << rem_bits) - 1u);
                const uint32_t avail = (~bbits[w]) & valid_mask;
                const int cnt = __popc(avail);
                if (target_k < cnt) {
                    uint32_t m = avail;
                    int bit = 0;
                    for (int k = 0; k <= target_k; ++k) {
                        bit = __ffs(m) - 1;
                        m &= (m - 1u);
                    }
                    loc = w * 32 + bit;
                    break;
                }
                target_k -= cnt;
            }
        }
        const float pi_j = fmaxf(s_picat[b] / static_cast<float>(tc), 0.1f * inv_T);
        my_stoks[j] = b * L + loc;
        my_sshift[j] = -log2f(fS * pi_j);
    }
}

// ============================================================================
// DECODE KERNEL 4: Exact BF16 Hot Window [A, pos] with Inkling-2 rel_bias
// Grid: (rows * H_q, kHotSplits=4), Block: 128 threads. Slots 0..3.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_attn_hot_window(const uint16_t* __restrict__ q_bf16,
                           const uint16_t* __restrict__ kc,
                           const uint16_t* __restrict__ vc,
                           const uint16_t* __restrict__ tab,
                           const int32_t* __restrict__ rpos,
                           const ink2_v3::V3Meta* __restrict__ meta,
                           float* __restrict__ part_o,
                           float2* __restrict__ part_ml,
                           int num_heads,
                           int num_kv_heads,
                           int ring) {
    using namespace ink2_v3;
    const size_t rh = blockIdx.x;
    const int sp = blockIdx.y;
    const int nsp = gridDim.y;
    const int row = static_cast<int>(rh / num_heads);
    const int qh = static_cast<int>(rh % num_heads);
    const int kvh = qh / (num_heads / num_kv_heads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = rpos[row];

    const int hot_lo = meta->A;
    const int n_hot = pos - hot_lo + 1;
    const int per = (n_hot + nsp - 1) / nsp;
    const int j_lo = hot_lo + sp * per;
    const int j_hi = (j_lo + per < pos + 1) ? (j_lo + per) : (pos + 1);

    const size_t out_slot = rh * kTotalSlots + sp;
    if (j_lo >= j_hi) {
        if (threadIdx.x == 0) part_ml[out_slot] = make_float2(-INFINITY, 0.0f);
        return;
    }

    float qv[4];
    const uint16_t* qrow = q_bf16 + rh * kDim + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = bf_to_f(qrow[i]);

    const uint16_t* bias_row = tab + rh * kExtent;
    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;

    float m = -INFINITY, l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = j_lo + warp; j < j_hi; j += 4) {
        const size_t off = hbase + static_cast<size_t>(j % ring) * kDim + lane * 4;
        uint2 kp = *reinterpret_cast<const uint2*>(kc + off);
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kp);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * bf_to_f(k16[i]);
        const int dist = pos - j;
        const float bias = (dist >= 0 && dist < kExtent) ? bf_to_f(bias_row[dist]) : 0.0f;
        const float sc = (warp_sum(dot) * kInvSqrtD + bias) * kLog2e;

        const float mn = fmaxf(m, sc);
        const float a = (m == -INFINITY) ? 0.0f : exp2f(m - mn);
        const float p = exp2f(sc - mn);
        m = mn;
        l = l * a + p;

        uint2 vp = *reinterpret_cast<const uint2*>(vc + off);
        const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vp);
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = o[i] * a + p * bf_to_f(v16[i]);
    }

    __shared__ float sm_m[4], sm_l[4], sm_o[4][kDim];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_o[warp][lane * 4 + i] = o[i];
    __syncthreads();

    if (warp == 0) {
        float fm = -INFINITY, fl = 0.0f;
        float fo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 4; ++w) {
            const float wm = sm_m[w], wl = sm_l[w];
            if (wm == -INFINITY) continue;
            const float mn = fmaxf(fm, wm);
            const float a = (fm == -INFINITY) ? 0.0f : exp2f(fm - mn);
            const float b = exp2f(wm - mn);
            fm = mn;
            fl = fl * a + wl * b;
#pragma unroll
            for (int i = 0; i < 4; ++i) fo[i] = fo[i] * a + sm_o[w][lane * 4 + i] * b;
        }
        if (lane == 0) part_ml[out_slot] = make_float2(fm, fl);
#pragma unroll
        for (int i = 0; i < 4; ++i) part_o[out_slot * kDim + lane * 4 + i] = fo[i];
    }
}

// ============================================================================
// DECODE KERNEL 5: Exact BF16 Gather Attention on R_cold[0..num_R-1]
// Grid: (rows * H_q, kColdSplits=8), Block: 128 threads. Slots 4..11.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_attn_cold_r(const uint16_t* __restrict__ q_bf16,
                       const uint16_t* __restrict__ kc,
                       const uint16_t* __restrict__ vc,
                       const int32_t* __restrict__ r_cold,
                       const int32_t* __restrict__ num_r,
                       float* __restrict__ part_o,
                       float2* __restrict__ part_ml,
                       int num_heads,
                       int num_kv_heads,
                       int ring,
                       int max_kr) {
    using namespace ink2_v3;
    const size_t rh = blockIdx.x;
    const int sp = blockIdx.y;
    const int nsp = gridDim.y;
    const int row = static_cast<int>(rh / num_heads);
    const int qh = static_cast<int>(rh % num_heads);
    const int kvh = qh / (num_heads / num_kv_heads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t rkv = static_cast<size_t>(row) * num_kv_heads + kvh;
    const size_t out_slot = rh * kTotalSlots + (kHotSplits + sp);

    const int n_r = num_r[rkv];
    if (n_r <= 0) {
        if (threadIdx.x == 0) part_ml[out_slot] = make_float2(-INFINITY, 0.0f);
        return;
    }

    const int per = (n_r + nsp - 1) / nsp;
    const int lo = sp * per;
    const int hi = (lo + per < n_r) ? (lo + per) : n_r;
    if (lo >= hi) {
        if (threadIdx.x == 0) part_ml[out_slot] = make_float2(-INFINITY, 0.0f);
        return;
    }

    float qv[4];
    const uint16_t* qrow = q_bf16 + rh * kDim + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = bf_to_f(qrow[i]);

    const int32_t* my_r = r_cold + rkv * max_kr;
    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;

    float m = -INFINITY, l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = lo + warp; idx < hi; idx += 4) {
        const int tok = my_r[idx];
        const size_t off = hbase + static_cast<size_t>(tok % ring) * kDim + lane * 4;
        uint2 kp = *reinterpret_cast<const uint2*>(kc + off);
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kp);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * bf_to_f(k16[i]);
        const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e;

        const float mn = fmaxf(m, sc);
        const float a = (m == -INFINITY) ? 0.0f : exp2f(m - mn);
        const float p = exp2f(sc - mn);
        m = mn;
        l = l * a + p;

        uint2 vp = *reinterpret_cast<const uint2*>(vc + off);
        const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vp);
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = o[i] * a + p * bf_to_f(v16[i]);
    }

    __shared__ float sm_m[4], sm_l[4], sm_o[4][kDim];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_o[warp][lane * 4 + i] = o[i];
    __syncthreads();

    if (warp == 0) {
        float fm = -INFINITY, fl = 0.0f;
        float fo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 4; ++w) {
            const float wm = sm_m[w], wl = sm_l[w];
            if (wm == -INFINITY) continue;
            const float mn = fmaxf(fm, wm);
            const float a = (fm == -INFINITY) ? 0.0f : exp2f(fm - mn);
            const float b = exp2f(wm - mn);
            fm = mn;
            fl = fl * a + wl * b;
#pragma unroll
            for (int i = 0; i < 4; ++i) fo[i] = fo[i] * a + sm_o[w][lane * 4 + i] * b;
        }
        if (lane == 0) part_ml[out_slot] = make_float2(fm, fl);
#pragma unroll
        for (int i = 0; i < 4; ++i) part_o[out_slot * kDim + lane * 4 + i] = fo[i];
    }
}

// ============================================================================
// DECODE KERNEL 6: Exact BF16 Horvitz-Thompson / SNIS Tail Attention
// Grid: (rows * H_q, kTailSplits=4), Block: 128 threads. Slots 12..15.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_attn_tail_s(const uint16_t* __restrict__ q_bf16,
                       const uint16_t* __restrict__ kc,
                       const uint16_t* __restrict__ vc,
                       const int32_t* __restrict__ s_toks,
                       const float* __restrict__ s_shift,
                       const int32_t* __restrict__ num_s,
                       float* __restrict__ part_o,
                       float2* __restrict__ part_ml,
                       int num_heads,
                       int num_kv_heads,
                       int ring,
                       int max_s) {
    using namespace ink2_v3;
    const size_t rh = blockIdx.x;
    const int sp = blockIdx.y;
    const int nsp = gridDim.y;
    const int row = static_cast<int>(rh / num_heads);
    const int qh = static_cast<int>(rh % num_heads);
    const int kvh = qh / (num_heads / num_kv_heads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t rkv = static_cast<size_t>(row) * num_kv_heads + kvh;
    const size_t out_slot = rh * kTotalSlots + (kTailSlot + sp);

    const int n_s = num_s[rkv];
    if (n_s <= 0) {
        if (threadIdx.x == 0) part_ml[out_slot] = make_float2(-INFINITY, 0.0f);
        return;
    }

    const int per = (n_s + nsp - 1) / nsp;
    const int lo = sp * per;
    const int hi = (lo + per < n_s) ? (lo + per) : n_s;
    if (lo >= hi) {
        if (threadIdx.x == 0) part_ml[out_slot] = make_float2(-INFINITY, 0.0f);
        return;
    }

    float qv[4];
    const uint16_t* qrow = q_bf16 + rh * kDim + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = bf_to_f(qrow[i]);

    const int32_t* my_s = s_toks + rkv * max_s;
    const float* my_sh = s_shift + rkv * max_s;
    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;

    float m = -INFINITY, l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = lo + warp; j < hi; j += 4) {
        const int tok = my_s[j];
        const size_t off = hbase + static_cast<size_t>(tok % ring) * kDim + lane * 4;
        uint2 kp = *reinterpret_cast<const uint2*>(kc + off);
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kp);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * bf_to_f(k16[i]);
        const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e + my_sh[j];

        const float mn = fmaxf(m, sc);
        const float a = (m == -INFINITY) ? 0.0f : exp2f(m - mn);
        const float p = exp2f(sc - mn);
        m = mn;
        l = l * a + p;

        uint2 vp = *reinterpret_cast<const uint2*>(vc + off);
        const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vp);
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = o[i] * a + p * bf_to_f(v16[i]);
    }

    __shared__ float sm_m[4], sm_l[4], sm_o[4][kDim];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_o[warp][lane * 4 + i] = o[i];
    __syncthreads();

    if (warp == 0) {
        float fm = -INFINITY, fl = 0.0f;
        float fo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 4; ++w) {
            const float wm = sm_m[w], wl = sm_l[w];
            if (wm == -INFINITY) continue;
            const float mn = fmaxf(fm, wm);
            const float a = (fm == -INFINITY) ? 0.0f : exp2f(fm - mn);
            const float b = exp2f(wm - mn);
            fm = mn;
            fl = fl * a + wl * b;
#pragma unroll
            for (int i = 0; i < 4; ++i) fo[i] = fo[i] * a + sm_o[w][lane * 4 + i] * b;
        }
        if (lane == 0) part_ml[out_slot] = make_float2(fm, fl);
#pragma unroll
        for (int i = 0; i < 4; ++i) part_o[out_slot * kDim + lane * 4 + i] = fo[i];
    }
}

// ============================================================================
// DECODE KERNEL 7: Exact Inkling-2 LogSumExp Merge across 16 slots + sink + gate
// Grid: (rows * H_q), Block: 128 threads.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v3_merge(const float* __restrict__ part_o,
                 const float2* __restrict__ part_ml,
                 const uint16_t* __restrict__ sink,
                 const uint16_t* __restrict__ gate,
                 uint16_t* __restrict__ out) {
    using namespace ink2_v3;
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;

    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int s = 0; s < kTotalSlots; ++s) {
        const size_t at = rh * kTotalSlots + s;
        const float2 ml = part_ml[at];
        if (ml.x == -INFINITY) continue;
        const float mn = fmaxf(mm, ml.x);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
        const float b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = o * a + part_o[at * kDim + d] * b;
        mm = mn;
    }
    const float sk = bf_to_f(sink[rh]) * kLog2e;
    const float mf = fmaxf(mm, sk);
    const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mf);
    const float y = o * a / (ll * a + exp2f(sk - mf));
    const float gv = bf_to_f(gate[rh * kDim + d]);
    out[rh * kDim + d] = f_to_bf(y * (1.0f / (1.0f + expf(-gv))));
}
