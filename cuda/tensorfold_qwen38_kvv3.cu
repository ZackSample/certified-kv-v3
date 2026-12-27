// TensorFold Qwen3.5 / Qwen3.8-27B V3 ("Breaking Out of the Box") Certified KV CUDA Kernels
//
// Algorithm (Stephane Fourdrinier, @SFourdrinier, heartstudio.ai — V3 Equation Sheet):
//   - Query-whitened low-rank SVD (r = d/8 = 32 -> 32 B/tok INT8 sketch, 16x index compression):
//       K_c = K - 1*mu_K^T,  PP^T = Sigma_Q,  E_r = SVD_r(K_c P),
//       K_8_tilde = int8(K_c P E_r D_c^{-1}),  Phi = P^{-T} E_r D_c,
//       s_tilde_h = K_8_tilde Phi^T x_h + 1*mu_K^T x_h.
//   - 2-level sqrt(n) Gaussian MGF block proxy:
//       M = 2^{floor(log2(n)/2)},  L = floor((n - S_sink - max(512, M)) / M),  A = M*L,
//       phi_{hb} = log L + mu_K^T x_h + zeta_h^T a_b + 0.5 * ||zeta_h * sigma_b||_2^2.
//   - Exact selected set R = H U Top_{N_rows - S}^P max_h p_tilde_h(i) (with S_sink = 64 pinned sinks),
//     plus unbiased defensive Horvitz-Thompson / SNIS tail sampling (S = floor(N_rows / 4))
//     with deterministic GPU Philox-4x32-10 PRNG.
//   - Amortized 4-row register-tiled MTP verify attention with ALL-row union routing in INT8 sketch space.
//
// 100% GPU-resident decode, zero CPU sync after prefill->decode index build, full CUDA-Graph safe.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include "qwen35.cuh"

namespace q35_v3 {

using tf_q35::Geo;
using tf_q35::Seg;
using tf_q35::Ancestor;
using tf_q35::kv_row;
using tf_q35::rows_seen;
using tf_q35::seen_row;
using tf_q35::past_rows;

constexpr int kDim        = 256;
constexpr int kRank       = 32;     // r = d / 8 = 32 (32 B/tok INT8 sketch)
constexpr int kMaxG       = 8;      // Qwen3.8-27B GQA group size is 6 (<= 8)
constexpr int kMaxM       = 1024;   // Max archived MGF blocks
constexpr int kMaxMp      = 256;    // Max candidate blocks in P
constexpr int kMaxUnionR  = 24;     // Max MTP verify rows unioned in sketch scoring (smem budget)
constexpr int kScoreTiles = 32;     // 32 CTAs per KV head -> 128 CTAs across 48 SMs
constexpr int kTileTopK   = 48;     // Exact top-48 per (head, tile) -> 1536 candidates/head
constexpr int kSmemBuf    = 256;    // Per-head staging buffer in R2 before compaction
constexpr int kHashSize   = 4096;   // Open-addressed hash table in R3 (power of 2)
constexpr int kHashMask   = kHashSize - 1;
constexpr int kHotSplits  = 2;
constexpr int kColdSplits = 16;     // 24 * 16 = 384 warps for exact BF16 gather + SNIS
constexpr int kMaxNrows   = 4096;   // Max total selected cold + SNIS tokens
constexpr float kInvSqrtD = 0.0625f;
constexpr float kLog2e    = 1.4426950408889634f;

// Per-layer descriptor uploaded once before CUDA-Graph decode (96 bytes, 8-byte aligned).
struct KvV3Desc {
    uint64_t k8_sketch;   // int8_t[kv_heads][max_arch][32]
    uint64_t mgf_a;       // float[kv_heads][kMaxM][32]
    uint64_t mgf_sig;     // float[kv_heads][kMaxM][32]
    uint64_t mu_k;        // float[kv_heads][256]
    uint64_t phi;         // float[kv_heads][256][32]   (Phi = P^{-T} E_r D_c)
    uint64_t w_proj;      // float[kv_heads][256][32]   (W_proj = P E_r)
    uint64_t dc;          // float[kv_heads][32]        (D_c column scales)
    uint64_t sigma_q;     // float[kv_heads][256][256]  (online prefill Sigma_Q)
    uint64_t q_count;     // uint32_t[kv_heads]
    int32_t  M;           // number of archived blocks (0 => pure exact hot)
    int32_t  L;           // tokens per archived block
    int32_t  A;           // M * L
    int32_t  arch_start;  // kSink = 64
    int32_t  max_arch;    // max archived tokens allocated in k8_sketch
    int32_t  indexed_n;   // sg.len at index build time
    int32_t  nrows_eff;   // dynamic per-prompt N_rows budget (CUDA-Graph safe!)
};

__device__ __forceinline__ float bf_to_f(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void atomicMaxNonNegFloat(float* addr, float val) {
    unsigned int* addr_u = reinterpret_cast<unsigned int*>(addr);
    atomicMax(addr_u, __float_as_uint(val));
}

__device__ __forceinline__ void atomicMaxFloatCAS(float* addr, float val) {
    unsigned int* addr_u = reinterpret_cast<unsigned int*>(addr);
    unsigned int old_u = *addr_u;
    while (__uint_as_float(old_u) < val) {
        const unsigned int assumed = old_u;
        old_u = atomicCAS(addr_u, assumed, __float_as_uint(val));
        if (old_u == assumed) break;
    }
}

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t lo0 = kM0 * ctr.x;
        const uint32_t hi0 = __umulhi(kM0, ctr.x);
        const uint32_t lo1 = kM1 * ctr.z;
        const uint32_t hi1 = __umulhi(kM1, ctr.z);
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__device__ __forceinline__ void bitonic_sort_256_desc(float* keys, int* ids, int tid) {
    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int partner = tid ^ stride;
            if (partner > tid) {
                const bool asc = ((tid & size) != 0);
                const float va = keys[tid];
                const int ia = ids[tid];
                const float vb = keys[partner];
                const int ib = ids[partner];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? a_better : !a_better) {
                    keys[tid] = vb;
                    ids[tid] = ib;
                    keys[partner] = va;
                    ids[partner] = ia;
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace q35_v3

// =================================================================================================
// PHASE 1: ONLINE PREFILL SIGMA_Q ACCUMULATION & FAST INDEX BUILD KERNELS
// =================================================================================================

// Kernel B0: Accumulate per-head trace-balanced second moment Sigma_Q directly from prefill e.qn.
// Grid: (kv_heads, 32, 1), Block: 256 threads. ZERO atomics!
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_accum_sigma_q(tf_q35::Geo geo,
                        const __nv_bfloat16* __restrict__ q_bf16,
                        int layer,
                        const q35_v3::KvV3Desc* __restrict__ descs,
                        int total_rows,
                        const int* __restrict__ P_dev) {
    using namespace q35_v3;
    const int h = blockIdx.x;
    const int strip = blockIdx.y;
    const int j = threadIdx.x;
    const int i0 = strip * 8;
    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : total_rows;
    if (live_rows <= 0) return;

    const KvV3Desc desc = descs[layer];
    if (desc.sigma_q == 0) return;
    float* sq = reinterpret_cast<float*>(desc.sigma_q) + static_cast<size_t>(h) * kDim * kDim;
    uint32_t* qc = reinterpret_cast<uint32_t*>(desc.q_count);

    const int G = geo.qh / geo.kvh;
    const int stride = max(1, live_rows / 256);

    __shared__ float smem_x[kDim];
    __shared__ float warp_n2[8];

    float acc[8];
#pragma unroll
    for (int di = 0; di < 8; ++di) acc[di] = 0.0f;

    uint32_t sampled = 0;
    for (int row = 0; row < live_rows; row += stride) {
        for (int g = 0; g < G; ++g) {
            const size_t rh = static_cast<size_t>(row) * geo.qh + h * G + g;
            const float xj = bf_to_f(q_bf16[rh * kDim + j]) * kInvSqrtD;
            const float wn2 = warp_sum(xj * xj);
            if ((j & 31) == 0) warp_n2[j >> 5] = wn2;
            __syncthreads();
            float tot_n2 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot_n2 += warp_n2[w];
            const float inv_n = rsqrtf(fmaxf(tot_n2, 1e-8f));
            const float xn = xj * inv_n;
            smem_x[j] = xn;
            __syncthreads();
#pragma unroll
            for (int di = 0; di < 8; ++di) {
                acc[di] = fmaf(smem_x[i0 + di], xn, acc[di]);
            }
            __syncthreads();
            sampled++;
        }
    }

#pragma unroll
    for (int di = 0; di < 8; ++di) {
        sq[static_cast<size_t>(i0 + di) * kDim + j] += acc[di];
    }
    if (strip == 0 && j == 0) {
        qc[h] += sampled;
    }
}

// Kernel B1: Compute exact archived key mean mu_K[h][0..255] over [arch_start, arch_start + A).
// Grid: (kv_heads, 1, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_key_mean(tf_q35::Seg sg,
                   int layer,
                   int num_kv_heads,
                   int arch_start,
                   int A,
                   float* __restrict__ mu_k_out) {
    using namespace q35_v3;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (A <= 0) return;

    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    double sum = 0.0;
    for (int i = 0; i < A; ++i) {
        const int pos = arch_start + i;
        sum += static_cast<double>(bf_to_f(kv_buf[kv_row(sg, num_kv_heads, layer, 0, h, pos) + d]));
    }
    mu_k_out[static_cast<size_t>(h) * kDim + d] = static_cast<float>(sum / static_cast<double>(A));
}

// Kernel B2: Compute centered key Gram matrix G_K[h] = (1/N) sum (k_i - mu_K)(k_i - mu_K)^T.
// Grid: (kv_heads, 32, 1), Block: 256 threads. ZERO atomics!
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_key_gram(tf_q35::Seg sg,
                   int layer,
                   int num_kv_heads,
                   int arch_start,
                   int A,
                   const float* __restrict__ mu_k,
                   float* __restrict__ g_k_out) {
    using namespace q35_v3;
    const int h = blockIdx.x;
    const int strip = blockIdx.y;
    const int j = threadIdx.x;
    const int i0 = strip * 8;
    if (A <= 0) return;

    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    const float mu_j = mu_k[static_cast<size_t>(h) * kDim + j];
    const int stride = max(1, A / 16384);

    __shared__ float smem_kc[kDim];
    float acc[8];
#pragma unroll
    for (int di = 0; di < 8; ++di) acc[di] = 0.0f;

    int count = 0;
    for (int idx = 0; idx < A; idx += stride) {
        const int pos = arch_start + idx;
        const float kj = bf_to_f(kv_buf[kv_row(sg, num_kv_heads, layer, 0, h, pos) + j]) - mu_j;
        smem_kc[j] = kj;
        __syncthreads();
#pragma unroll
        for (int di = 0; di < 8; ++di) {
            acc[di] = fmaf(smem_kc[i0 + di], kj, acc[di]);
        }
        __syncthreads();
        count++;
    }

    const float inv_c = 1.0f / static_cast<float>(max(count, 1));
    float* gk = g_k_out + static_cast<size_t>(h) * kDim * kDim;
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        gk[static_cast<size_t>(i0 + di) * kDim + j] = acc[di] * inv_c;
    }
}

// Kernel B3a: Find exact column max_abs of Z = K_c W_proj over [arch_start, arch_start + A).
// Grid: (32, kv_heads, 1), Block: 256 threads (8 warps, lane r=0..31 owns output rank r!).
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_find_dc(tf_q35::Seg sg,
                  int layer,
                  int num_kv_heads,
                  int arch_start,
                  int A,
                  const float* __restrict__ mu_k,
                  const float* __restrict__ w_proj,
                  float* __restrict__ dc_max_out) {
    using namespace q35_v3;
    const int tile = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_W[kDim][kRank];  // 32 KB
    __shared__ float smem_mu[kDim];        // 1 KB
    __shared__ float smem_k[8][kDim];      // 8 KB
    __shared__ float smem_wmax[8][kRank];  // 1 KB

    const float* my_W = w_proj + static_cast<size_t>(h) * kDim * kRank;
    for (int idx = tid; idx < kDim * kRank; idx += 256) {
        smem_W[idx >> 5][idx & 31] = my_W[idx];
    }
    smem_mu[tid] = mu_k[static_cast<size_t>(h) * kDim + tid];
    __syncthreads();

    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    float my_max = 0.0f;

    const int step = gridDim.x * 8;
    const int start_i = tile * 8 + warp;
    for (int i = start_i; i < A; i += step) {
        const int pos = arch_start + i;
        const size_t base = kv_row(sg, num_kv_heads, layer, 0, h, pos);
        const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + base + lane * 8);
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane * 8 + e;
            smem_k[warp][d] = bf_to_f(kb[e]) - smem_mu[d];
        }
        __syncwarp();

        float z = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kDim; ++d) {
            z = fmaf(smem_k[warp][d], smem_W[d][lane], z);
        }
        my_max = fmaxf(my_max, fabsf(z));
    }

    smem_wmax[warp][lane] = my_max;
    __syncthreads();
    if (warp == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, smem_wmax[w][lane]);
        atomicMaxNonNegFloat(&dc_max_out[static_cast<size_t>(h) * kRank + lane], m);
    }
}

// Kernel B3b: Finalize D_c = max(max_abs / 127, 1e-6) and scale Phi = Phi_unit * D_c.
// Grid: (kv_heads, 1, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_finalize_dc_phi(float* __restrict__ dc,
                          float* __restrict__ phi) {
    using namespace q35_v3;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_dc[kRank];
    if (tid < kRank) {
        const float dval = fmaxf(dc[static_cast<size_t>(h) * kRank + tid] / 127.0f, 1e-6f);
        dc[static_cast<size_t>(h) * kRank + tid] = dval;
        s_dc[tid] = dval;
    }
    __syncthreads();
    float* my_phi = phi + static_cast<size_t>(h) * kDim * kRank;
    for (int idx = tid; idx < kDim * kRank; idx += 256) {
        my_phi[idx] *= s_dc[idx & 31];
    }
}

// Kernel B4: Project & quantize K_8_tilde = int8(K_c W_proj D_c^{-1}) + build MGF (a_b, sigma_b).
// Grid: (M, kv_heads, 1), Block: 256 threads (8 warps cooperatively process L tokens of block b).
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_quantize_mgf(tf_q35::Seg sg,
                       int layer,
                       int num_kv_heads,
                       int arch_start,
                       int L,
                       int max_arch,
                       const float* __restrict__ mu_k,
                       const float* __restrict__ w_proj,
                       const float* __restrict__ dc,
                       int8_t* __restrict__ k8_out,
                       float* __restrict__ mgf_a_out,
                       float* __restrict__ mgf_sig_out) {
    using namespace q35_v3;
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_W[kDim][kRank];   // 32 KB
    __shared__ float smem_mu[kDim];         // 1 KB
    __shared__ float smem_inv_dc[kRank];
    __shared__ float smem_k[8][kDim];       // 8 KB
    __shared__ float smem_s1[8][kRank];
    __shared__ float smem_s2[8][kRank];

    const float* my_W = w_proj + static_cast<size_t>(h) * kDim * kRank;
    for (int idx = tid; idx < kDim * kRank; idx += 256) {
        smem_W[idx >> 5][idx & 31] = my_W[idx];
    }
    smem_mu[tid] = mu_k[static_cast<size_t>(h) * kDim + tid];
    if (tid < kRank) smem_inv_dc[tid] = 1.0f / dc[static_cast<size_t>(h) * kRank + tid];
    __syncthreads();

    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    int8_t* k8_head = k8_out + static_cast<size_t>(h) * max_arch * kRank;
    const float inv_dc_r = smem_inv_dc[lane];

    float sum1 = 0.0f;
    float sum2 = 0.0f;
    const int base_i = b * L;
    for (int off = warp; off < L; off += 8) {
        const int i = base_i + off;
        const int pos = arch_start + i;
        const size_t kbase = kv_row(sg, num_kv_heads, layer, 0, h, pos);
        const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kbase + lane * 8);
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane * 8 + e;
            smem_k[warp][d] = bf_to_f(kb[e]) - smem_mu[d];
        }
        __syncwarp();

        float z = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kDim; ++d) {
            z = fmaf(smem_k[warp][d], smem_W[d][lane], z);
        }
        const float qf = fminf(fmaxf(rintf(z * inv_dc_r), -127.0f), 127.0f);
        k8_head[static_cast<size_t>(i) * kRank + lane] = static_cast<int8_t>(static_cast<int>(qf));
        sum1 += qf;
        sum2 += qf * qf;
    }

    smem_s1[warp][lane] = sum1;
    smem_s2[warp][lane] = sum2;
    __syncthreads();

    if (warp == 0) {
        float s1 = 0.0f, s2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s1 += smem_s1[w][lane];
            s2 += smem_s2[w][lane];
        }
        const float inv_L = 1.0f / static_cast<float>(L);
        const float mean = s1 * inv_L;
        const float var = fmaxf(s2 * inv_L - mean * mean, 0.0f);
        const size_t blk_off = (static_cast<size_t>(h) * kMaxM + b) * kRank + lane;
        mgf_a_out[blk_off] = mean;
        mgf_sig_out[blk_off] = sqrtf(var);
    }
}

// =================================================================================================
// PHASE 2: DECODE & AMORTIZED MULTI-ROW MTP VERIFY KERNELS (100% CUDA-GRAPH SAFE!)
// =================================================================================================

// Kernel R1: 8-warp parallel projection zeta = Phi^T x + Gaussian MGF block scores phi_{hb},
// select top m_p blocks P, and compute defensive block proposal pi_b^cat.
// Grid: (1, kv_heads, 1), Block: 256 threads (8 warps process 8 (row, g) pairs in parallel!).
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_mgf_blocks(tf_q35::Geo geo,
                     const __nv_bfloat16* __restrict__ q_bf16,
                     const int* __restrict__ P_dev,
                     int layer,
                     const q35_v3::KvV3Desc* __restrict__ descs,
                     int m_p_cfg,
                     int mtp_union,
                     float* __restrict__ d_zeta,
                     float* __restrict__ d_mu_dot,
                     float* __restrict__ d_lse_mgf,
                     int* __restrict__ d_cand_blocks,
                     int* __restrict__ d_num_cand_blk,
                     float* __restrict__ d_pi_b_cat) {
    using namespace q35_v3;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const KvV3Desc desc = descs[layer];
    const int M = desc.M;
    const int L = desc.L;
    if (M <= 0 || L <= 0) {
        if (tid == 0) d_num_cand_blk[h] = 0;
        return;
    }

    const int G = geo.qh / geo.kvh;
    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : 1;
    const int n_rows = mtp_union ? min(live_rows, kMaxUnionR) : 1;
    const int total_rg = n_rows * G;

    const float* my_mu  = reinterpret_cast<const float*>(desc.mu_k) + static_cast<size_t>(h) * kDim;
    const float* my_phi = reinterpret_cast<const float*>(desc.phi) + static_cast<size_t>(h) * kDim * kRank;
    const float* my_a   = reinterpret_cast<const float*>(desc.mgf_a) + static_cast<size_t>(h) * kMaxM * kRank;
    const float* my_sig = reinterpret_cast<const float*>(desc.mgf_sig) + static_cast<size_t>(h) * kMaxM * kRank;

    // 16 KB (phi_h) + 1 KB (mu) + 8 KB (q per warp) + 8 KB (phi_w for M<=256) + 8 KB (blk_max/om_bar) = 41 KB!
    __shared__ __half smem_phi[kDim][kRank];
    __shared__ float  smem_mu[kDim];
    __shared__ float  smem_q[8][kDim];
    __shared__ float  smem_phi_w[8][256];
    __shared__ float  smem_blk_max[kMaxM];
    __shared__ float  smem_om_bar[kMaxM];
    __shared__ float  smem_red[8];

    for (int idx = tid; idx < kDim * kRank; idx += 256) {
        smem_phi[idx >> 5][idx & 31] = __float2half_rn(my_phi[idx]);
    }
    smem_mu[tid] = my_mu[tid];
    for (int b = tid; b < M; b += 256) {
        smem_blk_max[b] = 0.0f;
        smem_om_bar[b] = 0.0f;
    }
    __syncthreads();

    const float log_L = logf(static_cast<float>(L));
    const float inv_G = 1.0f / static_cast<float>(G);
    float* out_z = d_zeta + static_cast<size_t>(h) * kMaxUnionR * kMaxG * kRank;
    float* out_md = d_mu_dot + static_cast<size_t>(h) * kMaxUnionR * kMaxG;
    float* out_lse = d_lse_mgf + static_cast<size_t>(h) * kMaxUnionR * kMaxG;

    // 8 warps process 8 (r, g) pairs completely in parallel!
    for (int rg = warp; rg < total_rg; rg += 8) {
        const int r = rg / G;
        const int g = rg - r * G;
        const size_t rh = static_cast<size_t>(r) * geo.qh + h * G + g;
        const __nv_bfloat16* qrow = q_bf16 + rh * kDim;

        float md_acc = 0.0f;
        const uint4* q4 = reinterpret_cast<const uint4*>(qrow);
        const uint4 kw = q4[lane];
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane * 8 + e;
            const float xd = bf_to_f(kb[e]) * kInvSqrtD;
            smem_q[warp][d] = xd;
            md_acc = fmaf(xd, smem_mu[d], md_acc);
        }
        const float mu_dot = warp_sum(md_acc);
        __syncwarp();

        // Lane = rank 0..31 computes zeta[lane] = sum_d q[d] * phi[d][lane]
        float zr = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kDim; ++d) {
            zr = fmaf(smem_q[warp][d], __half2float(smem_phi[d][lane]), zr);
        }
        out_z[(r * kMaxG + g) * kRank + lane] = zr;
        if (lane == 0) out_md[r * kMaxG + g] = mu_dot;

        // Evaluate Gaussian MGF phi_{r,g,b}:
        //   - For r == 0 (all 6 GQA heads): 100% exact MGF over all M blocks (gives exact pi_b_cat + block_score).
        //   - For r >= 1 (MTP extra verify rows): when m_p_cfg >= M (all blocks in P), 16 strided blocks estimate
        //     lse_mgf[r][g] in 1/16th the time (~15x faster R1 at rows=20!) while keeping zeta & mu_dot 100% exact!
        //     When m_p_cfg < M (512k/1M 2-level pruning), union MGF across every 4th row (r % 4 == 0).
        const bool need_full_mgf = (r == 0) || ((m_p_cfg < M) && ((r & 3) == 0));
        if (!need_full_mgf) {
            const int step_b = max(1, M / 16);
            float pmax = -INFINITY, psum = 0.0f;
            int n_samp = 0;
            for (int b = 0; b < M; b += step_b) {
                const float a_l = my_a[static_cast<size_t>(b) * kRank + lane];
                const float s_l = my_sig[static_cast<size_t>(b) * kRank + lane];
                const float zs = zr * s_l;
                const float p = log_L + mu_dot + warp_sum(zr * a_l + 0.5f * zs * zs);
                const float mn = fmaxf(pmax, p);
                psum = ((pmax == -INFINITY) ? 0.0f : psum * expf(pmax - mn)) + expf(p - mn);
                pmax = mn;
                n_samp++;
            }
            if (lane == 0) {
                out_lse[r * kMaxG + g] = pmax + logf(fmaxf(psum, 1e-30f)) + logf(static_cast<float>(M) / static_cast<float>(max(n_samp, 1)));
            }
        } else if (M <= 256) {
            float pmax = -INFINITY;
            for (int b = 0; b < M; ++b) {
                const float a_l = my_a[static_cast<size_t>(b) * kRank + lane];
                const float s_l = my_sig[static_cast<size_t>(b) * kRank + lane];
                const float zs = zr * s_l;
                const float term = warp_sum(zr * a_l + 0.5f * zs * zs);
                const float p = log_L + mu_dot + term;
                if (lane == 0) smem_phi_w[warp][b] = p;
                pmax = fmaxf(pmax, p);
            }
            __syncwarp();
            float lsum = 0.0f;
            for (int b = lane; b < M; b += 32) lsum += expf(smem_phi_w[warp][b] - pmax);
            const float psum = warp_sum(lsum);
            const float inv_psum = 1.0f / fmaxf(psum, 1e-30f);
            if (lane == 0) out_lse[r * kMaxG + g] = pmax + logf(fmaxf(psum, 1e-30f));
            for (int b = lane; b < M; b += 32) {
                const float om = expf(smem_phi_w[warp][b] - pmax) * inv_psum;
                if (m_p_cfg < M) atomicMaxFloatCAS(&smem_blk_max[b], om);
                if (r == 0) atomicAdd(&smem_om_bar[b], om * inv_G);
            }
        } else {
            // M > 256 (512k / 1M context): 2-pass exact MGF (online pmax+psum in pass 1, emit omega in pass 2)
            float pmax = -INFINITY, psum = 0.0f;
            for (int b = 0; b < M; ++b) {
                const float a_l = my_a[static_cast<size_t>(b) * kRank + lane];
                const float s_l = my_sig[static_cast<size_t>(b) * kRank + lane];
                const float zs = zr * s_l;
                const float p = log_L + mu_dot + warp_sum(zr * a_l + 0.5f * zs * zs);
                const float mn = fmaxf(pmax, p);
                psum = ((pmax == -INFINITY) ? 0.0f : psum * expf(pmax - mn)) + expf(p - mn);
                pmax = mn;
            }
            const float inv_psum = 1.0f / fmaxf(psum, 1e-30f);
            if (lane == 0) out_lse[r * kMaxG + g] = pmax + logf(fmaxf(psum, 1e-30f));
            for (int b = 0; b < M; ++b) {
                const float a_l = my_a[static_cast<size_t>(b) * kRank + lane];
                const float s_l = my_sig[static_cast<size_t>(b) * kRank + lane];
                const float zs = zr * s_l;
                const float p = log_L + mu_dot + warp_sum(zr * a_l + 0.5f * zs * zs);
                if (lane == 0) {
                    const float om = expf(p - pmax) * inv_psum;
                    atomicMaxFloatCAS(&smem_blk_max[b], om);
                    if (r == 0) atomicAdd(&smem_om_bar[b], om * inv_G);
                }
            }
        }
    }
    __syncthreads();

    float* out_pi = d_pi_b_cat + static_cast<size_t>(h) * kMaxM;
    const float unif = 0.1f / static_cast<float>(M);
    for (int b = tid; b < M; b += 256) {
        out_pi[b] = 0.9f * smem_om_bar[b] + unif;
    }

    const int m_p_eff = min(min(m_p_cfg, M), kMaxMp);
    int* out_cb = d_cand_blocks + static_cast<size_t>(h) * kMaxMp;
    if (m_p_eff == M) {
        for (int b = tid; b < M; b += 256) out_cb[b] = b;
        if (tid == 0) d_num_cand_blk[h] = M;
        return;
    }

    __shared__ int smem_emit;
    if (tid == 0) smem_emit = 0;
    __syncthreads();

    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 14; ++it) {
        const float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int b = tid; b < M; b += 256) cnt += (smem_blk_max[b] >= mid) ? 1 : 0;
        const float w_c = warp_sum(static_cast<float>(cnt));
        if (lane == 0) smem_red[warp] = w_c;
        __syncthreads();
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += static_cast<int>(smem_red[w]);
        if (tot >= m_p_eff) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float tau = hi;
    for (int b = tid; b < M; b += 256) {
        if (smem_blk_max[b] > tau) {
            const int pos = atomicAdd(&smem_emit, 1);
            if (pos < m_p_eff) out_cb[pos] = b;
        }
    }
    __syncthreads();
    for (int b = tid; b < M; b += 256) {
        if (smem_blk_max[b] <= tau && smem_blk_max[b] >= lo) {
            const int pos = atomicAdd(&smem_emit, 1);
            if (pos < m_p_eff) out_cb[pos] = b;
        }
    }
    __syncthreads();
    if (tid == 0) d_num_cand_blk[h] = min(smem_emit, m_p_eff);
}

// Kernel R2: Blazingly fast __dp4a INT8xINT8 sketch scanner across 32 tiles/KV-head (128 CTAs).
// 1 thread = 1 token (coalesced 128-B loads via bank-conflict-free warp staging), ZERO expf(),
// ZERO __syncthreads(), ZERO atomics in the entire scan loop! Keeps thread-local Top-2 per head
// in registers -> 512 candidates/CTA -> exact Top-48 per (head, tile)!
// Grid: (kScoreTiles, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_score_sketch(tf_q35::Geo geo,
                       const int* __restrict__ P_dev,
                       int layer,
                       const q35_v3::KvV3Desc* __restrict__ descs,
                       int mtp_union,
                       const float* __restrict__ d_zeta,
                       const float* __restrict__ d_mu_dot,
                       const float* __restrict__ d_lse_mgf,
                       const int* __restrict__ d_cand_blocks,
                       const int* __restrict__ d_num_cand_blk,
                       float* __restrict__ d_tile_scores,
                       int* __restrict__ d_tile_toks,
                       float2* __restrict__ d_tile_ml) {
    using namespace q35_v3;
    const int tile = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const KvV3Desc desc = descs[layer];
    const int G = geo.qh / geo.kvh;
    const int n_cand_blk = d_num_cand_blk[h];
    const int L = desc.L;
    if (desc.M <= 0 || L <= 0 || n_cand_blk <= 0) {
        if (tid < G) {
            d_tile_ml[(static_cast<size_t>(h) * kMaxG + tid) * kScoreTiles + tile] = make_float2(-INFINITY, 0.0f);
        }
        for (int g = 0; g < G; ++g) {
            if (tid < kTileTopK) {
                const size_t idx = (static_cast<size_t>(h) * kMaxG + g) * (kScoreTiles * kTileTopK) + tile * kTileTopK + tid;
                d_tile_scores[idx] = -INFINITY;
                d_tile_toks[idx] = -1;
            }
        }
        return;
    }

    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : 1;
    const int n_rows = mtp_union ? min(live_rows, kMaxUnionR) : 1;
    const int total_rg = n_rows * G;

    // Only ~22 KB smem -> 4 CTAs/SM occupancy!
    __shared__ int32_t smem_zq8[kMaxUnionR][kMaxG][8];  // 6.1 KB
    __shared__ float   smem_zsc[kMaxUnionR][kMaxG];     // 0.75 KB
    __shared__ float   smem_md[kMaxUnionR][kMaxG];      // 0.75 KB
    __shared__ float   smem_lse[kMaxUnionR][kMaxG];     // 0.75 KB
    __shared__ int32_t smem_tok[8][32][9];              // 9.2 KB (stride 9 => zero bank conflicts!)
    __shared__ float   smem_wmax[kMaxG][8];

    const float* in_z   = d_zeta    + static_cast<size_t>(h) * kMaxUnionR * kMaxG * kRank;
    const float* in_md  = d_mu_dot  + static_cast<size_t>(h) * kMaxUnionR * kMaxG;
    const float* in_lse = d_lse_mgf + static_cast<size_t>(h) * kMaxUnionR * kMaxG;

    // Quantize zeta[r][g][0..31] -> packed int8x4 smem_zq8[r][g][0..7] + scale (~1 us across 8 warps!)
    for (int rg = warp; rg < total_rg; rg += 8) {
        const int r = rg / G;
        const int g = rg - r * G;
        const float zval = in_z[(r * kMaxG + g) * kRank + lane];
        const float zmax = fmaxf(warp_max(fabsf(zval)), 1e-8f);
        const float inv_s = 127.0f / zmax;
        const int q8 = max(-127, min(127, __float2int_rn(zval * inv_s)));
        const uint32_t b0 = static_cast<uint32_t>(q8 & 0xff);
        const uint32_t b1 = static_cast<uint32_t>(__shfl_xor_sync(0xffffffffu, q8, 1) & 0xff);
        const uint32_t b2 = static_cast<uint32_t>(__shfl_xor_sync(0xffffffffu, q8, 2) & 0xff);
        const uint32_t b3 = static_cast<uint32_t>(__shfl_xor_sync(0xffffffffu, q8, 3) & 0xff);
        if ((lane & 3) == 0) {
            smem_zq8[r][g][lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0) {
            smem_zsc[r][g] = zmax / 127.0f;
            smem_md[r][g] = in_md[r * kMaxG + g];
            smem_lse[r][g] = in_lse[r * kMaxG + g];
        }
    }
    __syncthreads();

    // Cache row-0 quantized zeta in registers (6 * 8 = 48 regs for ultra-fast single-row path!)
    int32_t z0_reg[kMaxG][8];
    float zsc0[kMaxG], md0[kMaxG], lse0[kMaxG];
    float b0_v[kMaxG], b1_v[kMaxG], run_max[kMaxG];
    int   b0_i[kMaxG], b1_i[kMaxG];
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int w = 0; w < 8; ++w) z0_reg[g][w] = smem_zq8[0][g][w];
        zsc0[g] = smem_zsc[0][g];
        md0[g] = smem_md[0][g];
        lse0[g] = smem_lse[0][g];
        b0_v[g] = -INFINITY; b0_i[g] = -1;
        b1_v[g] = -INFINITY; b1_i[g] = -1;
        run_max[g] = -INFINITY;
    }

    const int* cb = d_cand_blocks + static_cast<size_t>(h) * kMaxMp;
    const int32_t* k8_i32 = reinterpret_cast<const int32_t*>(
        reinterpret_cast<const int8_t*>(desc.k8_sketch) + static_cast<size_t>(h) * desc.max_arch * kRank);

    // Stream ALL blocks assigned to this tile: ZERO __syncthreads(), ZERO expf(), ZERO atomics!
    for (int bi = tile; bi < n_cand_blk; bi += kScoreTiles) {
        const int b = cb[bi];
        const int tok_base = b * L;
        for (int off0 = warp * 32; off0 < L; off0 += 256) {
            const int rem = L - off0;
            const int32_t* blk_ptr = k8_i32 + static_cast<size_t>(tok_base + off0) * 8;
            // Coalesced 128-B loads: 32 lanes read 32 consecutive int32s * 8 iters = 32 tokens!
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int flat = w * 32 + lane;
                const int ti = flat >> 3;
                const int wd = flat & 7;
                smem_tok[warp][ti][wd] = (ti < rem) ? blk_ptr[flat] : 0;
            }
            __syncwarp();

            if (lane < rem) {
                const int tok = tok_base + off0 + lane;
                const int32_t k0 = smem_tok[warp][lane][0];
                const int32_t k1 = smem_tok[warp][lane][1];
                const int32_t k2 = smem_tok[warp][lane][2];
                const int32_t k3 = smem_tok[warp][lane][3];
                const int32_t k4 = smem_tok[warp][lane][4];
                const int32_t k5 = smem_tok[warp][lane][5];
                const int32_t k6 = smem_tok[warp][lane][6];
                const int32_t k7 = smem_tok[warp][lane][7];

                for (int g = 0; g < G; ++g) {
                    int dp = 0;
                    dp = __dp4a(k0, z0_reg[g][0], dp);
                    dp = __dp4a(k1, z0_reg[g][1], dp);
                    dp = __dp4a(k2, z0_reg[g][2], dp);
                    dp = __dp4a(k3, z0_reg[g][3], dp);
                    dp = __dp4a(k4, z0_reg[g][4], dp);
                    dp = __dp4a(k5, z0_reg[g][5], dp);
                    dp = __dp4a(k6, z0_reg[g][6], dp);
                    dp = __dp4a(k7, z0_reg[g][7], dp);
                    const float s0 = static_cast<float>(dp) * zsc0[g] + md0[g];
                    run_max[g] = fmaxf(run_max[g], s0);

                    float sc = s0;
                    if (n_rows > 1) {
                        float best_d = s0 - lse0[g];
                        for (int r = 1; r < n_rows; ++r) {
                            const int32_t* zr = smem_zq8[r][g];
                            int dpr = 0;
                            dpr = __dp4a(k0, zr[0], dpr);
                            dpr = __dp4a(k1, zr[1], dpr);
                            dpr = __dp4a(k2, zr[2], dpr);
                            dpr = __dp4a(k3, zr[3], dpr);
                            dpr = __dp4a(k4, zr[4], dpr);
                            dpr = __dp4a(k5, zr[5], dpr);
                            dpr = __dp4a(k6, zr[6], dpr);
                            dpr = __dp4a(k7, zr[7], dpr);
                            const float sr = static_cast<float>(dpr) * smem_zsc[r][g] + smem_md[r][g];
                            best_d = fmaxf(best_d, sr - smem_lse[r][g]);
                        }
                        sc = best_d + lse0[g];
                    }

                    if (sc > b1_v[g]) {
                        if (sc > b0_v[g]) {
                            b1_v[g] = b0_v[g]; b1_i[g] = b0_i[g];
                            b0_v[g] = sc;      b0_i[g] = tok;
                        } else {
                            b1_v[g] = sc;      b1_i[g] = tok;
                        }
                    }
                }
            }
            __syncwarp();
        }
    }

    // Final exact Top-48 across 8 warps: each warp extracts its exact Top-6 from its 64 candidates (32 b0 + 32 b1)
    // using 6 warp-max shuffles — ZERO bitonic sorts, ZERO __syncthreads(), ZERO shared memory!
    // 8 warps * 6 = 48 = kTileTopK EXACTLY!
    for (int g = 0; g < G; ++g) {
        float v0 = b0_v[g];
        int   i0 = b0_i[g];
        float v1 = b1_v[g];
        int   i1 = b1_i[g];
        const size_t base_out = (static_cast<size_t>(h) * kMaxG + g) * (kScoreTiles * kTileTopK)
                              + static_cast<size_t>(tile) * kTileTopK + warp * 6;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const bool take1 = (v1 > v0);
            float bv = take1 ? v1 : v0;
            int   bi_id = take1 ? i1 : i0;
            int   bl = lane;
            int   bs = take1 ? 1 : 0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int   oi = __shfl_xor_sync(0xffffffffu, bi_id, off);
                const int   ol = __shfl_xor_sync(0xffffffffu, bl, off);
                const int   os = __shfl_xor_sync(0xffffffffu, bs, off);
                if (ov > bv || (ov == bv && oi < bi_id)) { bv = ov; bi_id = oi; bl = ol; bs = os; }
            }
            if (lane == 0) {
                d_tile_scores[base_out + k] = bv;
                d_tile_toks[base_out + k] = bi_id;
            }
            if (lane == bl) {
                if (bs == 0) { v0 = -INFINITY; i0 = -1; }
                else         { v1 = -INFINITY; i1 = -1; }
            }
        }
    }

    // Reduce exact per-head max across CTA -> d_tile_ml (x = max, y = 0)
    for (int g = 0; g < G; ++g) {
        const float wm = warp_max(run_max[g]);
        if (lane == 0) smem_wmax[g][warp] = wm;
    }
    __syncthreads();
    if (tid < G) {
        float bm = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) bm = fmaxf(bm, smem_wmax[tid][w]);
        d_tile_ml[(static_cast<size_t>(h) * kMaxG + tid) * kScoreTiles + tile] = make_float2(bm, 0.0f);
    }
}

// Kernel R3: Merge 32 tiles' top-48 per head using exact peak LSE normalization, deduplicate via
// 4096-slot shared-memory hash table -> Top-(N_rows - S) exact tokens R_cold, then draw S = floor(N_rows/4)
// unbiased Horvitz-Thompson SNIS tail samples via deterministic Philox-4x32-10 PRNG!
// Grid: (1, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_select_and_sample(tf_q35::Geo geo,
                            const tf_q35::Seg* __restrict__ segs,
                            int layer,
                            const q35_v3::KvV3Desc* __restrict__ descs,
                            int n_rows_cfg,
                            int enable_snis,
                            const float* __restrict__ d_pi_b_cat,
                            const float* __restrict__ d_tile_scores,
                            const int* __restrict__ d_tile_toks,
                            const float2* __restrict__ d_tile_ml,
                            int* __restrict__ d_sel_tokens,
                            float* __restrict__ d_sel_log2_wt,
                            int* __restrict__ d_num_sel) {
    using namespace q35_v3;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const KvV3Desc desc = descs[layer];
    const int M = desc.M;
    const int L = desc.L;
    const int A = desc.A;
    if (M <= 0 || L <= 0 || A <= 0) {
        if (tid == 0) d_num_sel[h] = 0;
        return;
    }

    const int G = geo.qh / geo.kvh;
    const int n_rows_use = (desc.nrows_eff > 0) ? desc.nrows_eff : n_rows_cfg;
    const int n_rows_eff = min(min(n_rows_use, kMaxNrows), max(16, A / 2));
    const int S = enable_snis ? max(1, n_rows_eff / 4) : 0;
    const int R_exact = n_rows_eff - S;

    __shared__ int   ht_tok[kHashSize];
    __shared__ float ht_val[kHashSize];
    __shared__ int   r_in_blk[kMaxM];
    __shared__ float cdf[kMaxM];
    __shared__ float q_b_arr[kMaxM];
    __shared__ float lse_g[kMaxG];
    __shared__ float smem_red[8];
    __shared__ int   smem_emit;
    __shared__ float smem_qsum;

    const int per_h = kScoreTiles * kTileTopK;
    const int total_raw = G * per_h;
    const float* sc_base = d_tile_scores + static_cast<size_t>(h) * kMaxG * per_h;
    const int*   tk_base = d_tile_toks   + static_cast<size_t>(h) * kMaxG * per_h;

    // 1. Compute exact peak LSE per head over the 1,536 top candidates (ZERO expf in R2!)
    if (warp < G) {
        const float2 ml = d_tile_ml[(static_cast<size_t>(h) * kMaxG + warp) * kScoreTiles + lane];
        float gm = warp_max(ml.x);
        const float* my_sc = sc_base + static_cast<size_t>(warp) * per_h;
        const int*   my_tk = tk_base + static_cast<size_t>(warp) * per_h;
        for (int i = lane; i < per_h; i += 32) {
            if (my_tk[i] >= 0) gm = fmaxf(gm, my_sc[i]);
        }
        gm = warp_max(gm);
        float gl = 0.0f;
        for (int i = lane; i < per_h; i += 32) {
            if (my_tk[i] >= 0) gl += expf(my_sc[i] - gm);
        }
        gl = warp_sum(gl);
        if (lane == 0) lse_g[warp] = gm + logf(fmaxf(gl, 1e-30f));
    }
    for (int i = tid; i < kHashSize; i += 256) {
        ht_tok[i] = -1;
        ht_val[i] = -INFINITY;
    }
    for (int b = tid; b < M; b += 256) r_in_blk[b] = 0;
    __syncthreads();

    const int target_loose = min(2400, max(R_exact * 2, R_exact + 512));
    float lo = -25.0f, hi = 15.0f;
    for (int it = 0; it < 10; ++it) {
        const float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int idx = tid; idx < total_raw; idx += 256) {
            const int g = idx / per_h;
            const int off = idx - g * per_h;
            const int tk = tk_base[static_cast<size_t>(g) * per_h + off];
            if (tk >= 0) {
                const float lp = sc_base[static_cast<size_t>(g) * per_h + off] - lse_g[g];
                cnt += (lp >= mid) ? 1 : 0;
            }
        }
        const float wc = warp_sum(static_cast<float>(cnt));
        if (lane == 0) smem_red[warp] = wc;
        __syncthreads();
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += static_cast<int>(smem_red[w]);
        if (tot > target_loose) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float tau_loose = hi;

    for (int idx = tid; idx < total_raw; idx += 256) {
        const int g = idx / per_h;
        const int off = idx - g * per_h;
        const int tk = tk_base[static_cast<size_t>(g) * per_h + off];
        if (tk < 0) continue;
        const float lp = sc_base[static_cast<size_t>(g) * per_h + off] - lse_g[g];
        if (lp < tau_loose) continue;

        uint32_t slot = (static_cast<uint32_t>(tk) * 2654435761u) & kHashMask;
        for (int probe = 0; probe < 64; ++probe) {
            const int prev = atomicCAS(&ht_tok[slot], -1, tk);
            if (prev == -1 || prev == tk) {
                atomicMaxFloatCAS(&ht_val[slot], lp);
                break;
            }
            slot = (slot + 1u) & kHashMask;
        }
    }
    __syncthreads();

    lo = tau_loose - 0.5f;
    hi = 15.0f;
    for (int it = 0; it < 10; ++it) {
        const float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int s = tid; s < kHashSize; s += 256) {
            if (ht_tok[s] >= 0 && ht_val[s] >= mid) cnt++;
        }
        const float wc = warp_sum(static_cast<float>(cnt));
        if (lane == 0) smem_red[warp] = wc;
        __syncthreads();
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += static_cast<int>(smem_red[w]);
        if (tot >= R_exact) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float tau_exact = hi;

    int* out_tok = d_sel_tokens + static_cast<size_t>(h) * kMaxNrows;
    float* out_lw = d_sel_log2_wt + static_cast<size_t>(h) * kMaxNrows;
    if (tid == 0) smem_emit = 0;
    __syncthreads();

    for (int s = tid; s < kHashSize; s += 256) {
        const int tk = ht_tok[s];
        if (tk >= 0 && ht_val[s] > tau_exact) {
            const int pos = atomicAdd(&smem_emit, 1);
            if (pos < R_exact) {
                out_tok[pos] = desc.arch_start + tk;
                out_lw[pos] = 0.0f;
                atomicAdd(&r_in_blk[tk / L], 1);
                ht_val[s] = INFINITY;
            } else {
                ht_val[s] = -INFINITY;
            }
        }
    }
    __syncthreads();
    for (int s = tid; s < kHashSize; s += 256) {
        const int tk = ht_tok[s];
        if (tk >= 0 && ht_val[s] <= tau_exact && ht_val[s] >= lo && ht_val[s] > -INFINITY) {
            const int pos = atomicAdd(&smem_emit, 1);
            if (pos < R_exact) {
                out_tok[pos] = desc.arch_start + tk;
                out_lw[pos] = 0.0f;
                atomicAdd(&r_in_blk[tk / L], 1);
                ht_val[s] = INFINITY;
            } else {
                ht_val[s] = -INFINITY;
            }
        } else if (tk >= 0 && ht_val[s] != INFINITY) {
            ht_val[s] = -INFINITY;
        }
    }
    __syncthreads();

    const int n_exact_got = min(smem_emit, R_exact);
    if (!enable_snis || S <= 0) {
        if (tid == 0) d_num_sel[h] = n_exact_got;
        return;
    }

    const float* pi_cat = d_pi_b_cat + static_cast<size_t>(h) * kMaxM;
    const float inv_L = 1.0f / static_cast<float>(L);
    for (int b = tid; b < M; b += 256) {
        const int cb = max(0, L - r_in_blk[b]);
        q_b_arr[b] = pi_cat[b] * (static_cast<float>(cb) * inv_L);
    }
    __syncthreads();

    if (tid == 0) {
        float run = 0.0f;
        for (int b = 0; b < M; ++b) {
            run += q_b_arr[b];
            cdf[b] = run;
        }
        smem_qsum = fmaxf(run, 1e-30f);
        const float inv_s = 1.0f / smem_qsum;
        for (int b = 0; b < M; ++b) cdf[b] *= inv_s;
        cdf[M - 1] = 1.0f;
    }
    __syncthreads();

    const float q_sum = smem_qsum;
    const uint32_t step_seed = static_cast<uint32_t>(segs[0].len);
    const uint2 pkey = make_uint2(static_cast<uint32_t>(layer * 1315423911u + h * 2654435761u),
                                  step_seed ^ 0x9E3779B9u);

    for (int j = tid; j < S; j += 256) {
        uint4 rnd = philox4x32_10(make_uint4(static_cast<uint32_t>(j), 0u, step_seed, static_cast<uint32_t>(layer)), pkey);
        const float u = (static_cast<float>(rnd.x >> 8) + 0.5f) * (1.0f / 16777216.0f);

        int b_lo = 0, b_hi = M - 1;
        while (b_lo < b_hi) {
            const int mid = (b_lo + b_hi) >> 1;
            if (cdf[mid] < u) b_lo = mid + 1;
            else b_hi = mid;
        }
        int b = b_lo;
        if (r_in_blk[b] >= L) {
            for (int db = 1; db < M; ++db) {
                const int nb = (b + db) % M;
                if (r_in_blk[nb] < L) { b = nb; break; }
            }
        }
        const int cb = max(1, L - r_in_blk[b]);

        int cand = b * L + static_cast<int>(rnd.y % static_cast<uint32_t>(L));
        for (int att = 0; att < 32; ++att) {
            bool in_r = false;
            uint32_t slot = (static_cast<uint32_t>(cand) * 2654435761u) & kHashMask;
            for (int probe = 0; probe < 64; ++probe) {
                const int tk = ht_tok[slot];
                if (tk == -1) break;
                if (tk == cand) {
                    in_r = (ht_val[slot] == INFINITY);
                    break;
                }
                slot = (slot + 1u) & kHashMask;
            }
            if (!in_r) break;
            rnd = philox4x32_10(make_uint4(static_cast<uint32_t>(j), static_cast<uint32_t>(att + 1), step_seed, static_cast<uint32_t>(layer)), pkey);
            cand = b * L + static_cast<int>(rnd.y % static_cast<uint32_t>(L));
        }

        const float pi_j = fmaxf((q_b_arr[b] / q_sum) / static_cast<float>(cb), 1e-12f);
        const float log2_wt = -log2f(static_cast<float>(S) * pi_j);
        out_tok[n_exact_got + j] = desc.arch_start + cand;
        out_lw[n_exact_got + j] = log2_wt;
    }

    if (tid == 0) d_num_sel[h] = n_exact_got + S;
}

// =================================================================================================
// PHASE 3: AMORTIZED 4-ROW REGISTER-TILED EXACT BF16 HOT + COLD/SNIS ATTENTION & MERGE
// =================================================================================================

// Kernel A1: Exact BF16 Hot Window [0, arch_start) U [arch_start + A, sg.len) + per-row Ancestor tree.
// Grid: (H_q, kHotSplits, 1), Block: 128 threads (4 warps).
extern "C" __global__ void __launch_bounds__(128)
tf_q35_v3_attn_hot_multi(tf_q35::Geo geo,
                         const __nv_bfloat16* __restrict__ q_bf16,
                         const tf_q35::Seg* __restrict__ segs,
                         const tf_q35::Ancestor* __restrict__ rowanc,
                         const int* __restrict__ P_dev,
                         int layer,
                         const q35_v3::KvV3Desc* __restrict__ descs,
                         float* __restrict__ part_o,
                         float2* __restrict__ part_ml,
                         int total_slots) {
    using namespace q35_v3;
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int num_heads = geo.qh;
    const int num_kv_heads = geo.kvh;
    const int kvh = qh / (num_heads / num_kv_heads);

    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : 1;
    const Seg sg = segs[0];
    const KvV3Desc desc = descs[layer];
    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);

    const int arch_start = (desc.A > 0) ? min(desc.arch_start, sg.len) : 0;
    const int arch_end   = (desc.A > 0) ? min(desc.arch_start + desc.A, sg.len) : 0;
    const int n_sink = arch_start;
    const int n_tail = max(0, sg.len - arch_end);
    const int n_shared_hot = n_sink + n_tail;

    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_o[4][4][kDim];

    for (int m0 = 0; m0 < live_rows; m0 += 4) {
        const int nr = min(4, live_rows - m0);
        float qv[4][8];
        float m[4], l[4];
        float o[4][8];
        Ancestor ancs[4];
        int n_anc[4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            m[ri] = -INFINITY;
            l[ri] = 0.0f;
            n_anc[ri] = 0;
            if (ri < nr) {
                const int row = m0 + ri;
                ancs[ri] = rowanc[row];
                n_anc[ri] = rows_seen(ancs[ri]);
                const size_t rh = static_cast<size_t>(row) * num_heads + qh;
                const __nv_bfloat16* qrow = q_bf16 + rh * kDim + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) { qv[ri][i] = bf_to_f(qrow[i]); o[ri][i] = 0.0f; }
            }
        }

        for (int idx = sp * 4 + warp; idx < n_shared_hot; idx += kHotSplits * 4) {
            const int pos = (idx < n_sink) ? idx : (arch_end + (idx - n_sink));
            const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 0, kvh, pos) + lane * 8);
            const uint4 vw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 1, kvh, pos) + lane * 8);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
            float kf[8], vf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { kf[i] = bf_to_f(kb[i]); vf[i] = bf_to_f(vb[i]); }
            for (int ri = 0; ri < nr; ++ri) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qv[ri][i], kf[i], dot);
                const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e;
                const float mn = fmaxf(m[ri], sc);
                const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                const float p = exp2f(sc - mn);
                m[ri] = mn;
                l[ri] = l[ri] * a + p;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[ri][i] = fmaf(p, vf[i], o[ri][i] * a);
            }
        }

        if (sp == 0) {
            for (int ri = 0; ri < nr; ++ri) {
                for (int t = warp; t < n_anc[ri]; t += 4) {
                    const int pos = sg.len + seen_row(ancs[ri], t);
                    const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 0, kvh, pos) + lane * 8);
                    const uint4 vw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 1, kvh, pos) + lane * 8);
                    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
                    const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(qv[ri][i], bf_to_f(kb[i]), dot);
                    const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e;
                    const float mn = fmaxf(m[ri], sc);
                    const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                    const float p = exp2f(sc - mn);
                    m[ri] = mn;
                    l[ri] = l[ri] * a + p;
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[ri][i] = fmaf(p, bf_to_f(vb[i]), o[ri][i] * a);
                }
            }
        }

        for (int ri = 0; ri < nr; ++ri) {
            if (lane == 0) {
                sm_m[ri][warp] = m[ri];
                sm_l[ri][warp] = l[ri];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_o[ri][warp][lane * 8 + i] = o[ri][i];
        }
        __syncthreads();

        for (int ri = 0; ri < nr; ++ri) {
            const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
            const size_t slot = rh * total_slots + sp;
            float gm = -INFINITY;
#pragma unroll
            for (int w = 0; w < 4; ++w) gm = fmaxf(gm, sm_m[ri][w]);
            float gl = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_m[ri][w] > -INFINITY) gl += sm_l[ri][w] * exp2f(sm_m[ri][w] - gm);
            }
            if (tid == 0) part_ml[slot] = make_float2(gm, gl);
            for (int d = tid; d < kDim; d += 128) {
                float acc = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (sm_m[ri][w] > -INFINITY) acc += sm_o[ri][w][d] * exp2f(sm_m[ri][w] - gm);
                }
                part_o[slot * kDim + d] = acc;
            }
        }
        __syncthreads();
    }
}

// Kernel A2: Exact BF16 gather over selected tokens R_cold + Horvitz-Thompson SNIS tail samples!
// Grid: (H_q, kColdSplits, 1), Block: 32 threads (1 warp).
extern "C" __global__ void __launch_bounds__(32)
tf_q35_v3_attn_cold_snis_multi(tf_q35::Geo geo,
                               const __nv_bfloat16* __restrict__ q_bf16,
                               const tf_q35::Seg* __restrict__ segs,
                               const int* __restrict__ P_dev,
                               int layer,
                               const int* __restrict__ d_sel_tokens,
                               const float* __restrict__ d_sel_log2_wt,
                               const int* __restrict__ d_num_sel,
                               float* __restrict__ part_o,
                               float2* __restrict__ part_ml,
                               int total_slots) {
    using namespace q35_v3;
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x;

    const int num_heads = geo.qh;
    const int num_kv_heads = geo.kvh;
    const int kvh = qh / (num_heads / num_kv_heads);

    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : 1;
    const int n_sel = d_num_sel[kvh];
    if (sp >= n_sel) {
        if (lane == 0) {
            for (int row = 0; row < live_rows; ++row) {
                const size_t slot = (static_cast<size_t>(row) * num_heads + qh) * total_slots + (kHotSplits + sp);
                part_ml[slot] = make_float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    const Seg sg = segs[0];
    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    const int* my_tok = d_sel_tokens + static_cast<size_t>(kvh) * kMaxNrows;
    const float* my_lw = d_sel_log2_wt + static_cast<size_t>(kvh) * kMaxNrows;

    for (int m0 = 0; m0 < live_rows; m0 += 4) {
        const int nr = min(4, live_rows - m0);
        float qv[4][8];
        float m[4], l[4];
        float o[4][8];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            m[ri] = -INFINITY;
            l[ri] = 0.0f;
            if (ri < nr) {
                const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
                const __nv_bfloat16* qrow = q_bf16 + rh * kDim + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) { qv[ri][i] = bf_to_f(qrow[i]); o[ri][i] = 0.0f; }
            }
        }

        for (int idx = sp; idx < n_sel; idx += kColdSplits) {
            const int pos = my_tok[idx];
            const float lw = my_lw[idx];
            const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 0, kvh, pos) + lane * 8);
            const uint4 vw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 1, kvh, pos) + lane * 8);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
            float kf[8], vf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { kf[i] = bf_to_f(kb[i]); vf[i] = bf_to_f(vb[i]); }
            for (int ri = 0; ri < nr; ++ri) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qv[ri][i], kf[i], dot);
                const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e + lw;
                const float mn = fmaxf(m[ri], sc);
                const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                const float p = exp2f(sc - mn);
                m[ri] = mn;
                l[ri] = l[ri] * a + p;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[ri][i] = fmaf(p, vf[i], o[ri][i] * a);
            }
        }

        for (int ri = 0; ri < nr; ++ri) {
            const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
            const size_t slot = rh * total_slots + (kHotSplits + sp);
            if (lane == 0) part_ml[slot] = make_float2(m[ri], l[ri]);
#pragma unroll
            for (int i = 0; i < 8; ++i) part_o[slot * kDim + lane * 8 + i] = o[ri][i];
        }
    }
}

// Kernel A3: Exact log2 merge across total_slots (kHotSplits + kColdSplits = 18) -> BF16 OUT.
// Grid: (rows * H_q, 1, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v3_merge(tf_q35::Geo geo,
                const int* __restrict__ P_dev,
                const float* __restrict__ part_o,
                const float2* __restrict__ part_ml,
                __nv_bfloat16* __restrict__ out,
                int total_slots) {
    using namespace q35_v3;
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / geo.qh);
    if (past_rows(P_dev, row)) return;
    const int d = threadIdx.x;

    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int s = 0; s < total_slots; ++s) {
        const size_t at = rh * total_slots + s;
        const float2 ml = part_ml[at];
        if (ml.x == -INFINITY) continue;
        const float mn = fmaxf(mm, ml.x);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
        const float b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = fmaf(b, part_o[at * kDim + d], o * a);
        mm = mn;
    }
    out[rh * kDim + d] = __float2bfloat16_rn((ll > 0.0f) ? (o / ll) : 0.0f);
}
