#include "fattn.cuh"
#include "fattn-common.cuh"

#include <math_constants.h>
#include <cstdio>
#include <cstdlib>

static int qwen35_mixed_kv_ncols_prefill() {
    const char * env = std::getenv("QWEN35_MIXED_KV_NCOLS");
    if (!env || !*env) {
        return 2;
    }
    const int v = std::atoi(env);
    return v >= 8 ? 8 : (v >= 4 ? 4 : 2);
}

static bool qwen35_mixed_kv_trace_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("QWEN35_MIXED_KV_TRACE");
        return env && *env && std::atoi(env) != 0;
    }();
    return enabled;
}

static __device__ __forceinline__ float load_f16_mask(
        const char * mask, const int64_t j, const int64_t t,
        const size_t nb0, const size_t nb1) {
    if (mask == nullptr) {
        return 0.0f;
    }
    return __half2float(*(const half *) (mask + j*(int64_t) nb0 + t*(int64_t) nb1));
}

static __device__ __forceinline__ float load_f32_q(
        const char * q, const int64_t d, const size_t nb0) {
    return *(const float *) (q + d*(int64_t) nb0);
}

static __device__ __forceinline__ float load_f16_kv(
        const char * x, const int64_t d, const size_t nb0) {
    return __half2float(*(const half *) (x + d*(int64_t) nb0));
}

template<int D>
static __device__ __forceinline__ float vec_dot_f16local_f32q(
        const char * __restrict__ k_row,
        const char * __restrict__ q_base,
        const size_t q_nb0) {
    const half2 * k_h2 = (const half2 *) k_row;
    float score = 0.0f;
#pragma unroll
    for (int p = threadIdx.x; p < D/2; p += WARP_SIZE) {
        const float2 kv = __half22float2(k_h2[p]);
        const int d = 2*p;
        score += load_f32_q(q_base, d + 0, q_nb0)*kv.x;
        score += load_f32_q(q_base, d + 1, q_nb0)*kv.y;
    }
    return score;
}

template<int D, int NCOLS, bool use_logit_softcap>
__launch_bounds__(128, 1)
static __global__ void flash_attn_mixed_kv_q4mem_f16local_tiled_kernel(
        const char * __restrict__ q,
        const char * __restrict__ k_mem,
        const char * __restrict__ v_mem,
        const char * __restrict__ mask_mem,
        const char * __restrict__ k_local,
        const char * __restrict__ v_local,
        const char * __restrict__ mask_local,
        float * __restrict__ dst,
        float2 * __restrict__ dst_meta,
        int64_t n_q_heads,
        int64_t n_tokens,
        int64_t n_mem,
        int64_t n_mem_active,
        int64_t n_local,
        int64_t n_parallel,
        size_t q_nb0, size_t q_nb1, size_t q_nb2,
        size_t km_nb1, size_t km_nb2,
        size_t vm_nb1, size_t vm_nb2,
        size_t mlm_nb0, size_t mlm_nb1,
        size_t kl_nb0, size_t kl_nb1, size_t kl_nb2,
        size_t vl_nb0, size_t vl_nb1, size_t vl_nb2,
        size_t mll_nb0, size_t mll_nb1,
        bool mask_combined,
        float scale,
        float logit_softcap) {
#ifdef FLASH_ATTN_AVAILABLE
    constexpr int nthreads     = 128;
    constexpr int nthreads_KQ  = WARP_SIZE;
    constexpr int nthreads_V   = WARP_SIZE;
    constexpr int nwarps       = nthreads / WARP_SIZE;
    constexpr int v_rows       = 4;
    constexpr int v_cols_iter  = WARP_SIZE / nthreads_V;

    static_assert(D == 128 || D == 256, "unsupported head size");
    static_assert(D % (2*nthreads_V) == 0, "head size must fit float2 V lanes");

    const int t0   = blockIdx.x*NCOLS;
    const int qh   = blockIdx.y;
    const int pb   = blockIdx.z;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;

    if (t0 >= n_tokens || qh >= n_q_heads) {
        return;
    }

    const char * q_base[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        q_base[c] = q + qh*(int64_t) q_nb1 + (t0 + c)*(int64_t) q_nb2;
    }

    __shared__ int    q_i32_shared[NCOLS][D/sizeof(int)];
    __shared__ float2 q_ds_shared [NCOLS][D/QK8_1];
    __shared__ float  KQ[NCOLS][nthreads > D ? nthreads : D];
    __shared__ float  KQ_max_shared[NCOLS][WARP_SIZE];
    __shared__ float  KQ_sum_shared[NCOLS][WARP_SIZE];
    __shared__ float  KQ_sum_block[NCOLS];
    __shared__ float2 VKQ_shared[NCOLS][nwarps][D/2];

    const float scale_q = use_logit_softcap ? scale/logit_softcap : scale;
    constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
    if (warp == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (t0 + c < n_tokens) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<float2, nthreads_quantize>(
                            (const float *) (q_base[c] + i0*(int64_t) sizeof(int)*q_nb0),
                            scale_q,
                            q_i32_shared[c] + i0,
                            q_ds_shared [c] + i0/QI8_1);
                }
            } else {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += WARP_SIZE) {
                    const int i = i0 + lane;
                    if (i < int(D/sizeof(int))) {
                        q_i32_shared[c][i] = 0;
                    }
                }
                if (lane < D/QK8_1) {
                    q_ds_shared[c][lane] = make_float2(0.0f, 0.0f);
                }
            }
        }
    }
    __syncthreads();

    int    q_i32[NCOLS][D/(sizeof(int)*nthreads_KQ)];
    float2 q_ds [NCOLS][D/(sizeof(int)*nthreads_KQ)];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
        for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
            const int i = i0 + lane;
            q_i32[c][i0/nthreads_KQ] = q_i32_shared[c][i];
            q_ds [c][i0/nthreads_KQ] = q_ds_shared [c][i/QI8_1];
        }
    }

    float2 VKQ[NCOLS][(D/2)/nthreads_V];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
        for (int i = 0; i < int((D/2)/nthreads_V); ++i) {
            VKQ[c][i] = make_float2(0.0f, 0.0f);
        }
    }

    float KQ_max[NCOLS];
    float KQ_sum[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        KQ_max[c] = -CUDART_INF_F;
        KQ_sum[c] = 0.0f;
    }

    const int64_t n_mem_eff = n_mem_active < n_mem ? n_mem_active : n_mem;
    const int64_t t_end = ((int64_t) t0 + NCOLS) < n_tokens ? ((int64_t) t0 + NCOLS) : n_tokens;
    const int64_t q_end_pos = (int64_t) n_mem_active - n_tokens + t_end;
    const int64_t n_mem_scan = q_end_pos > 0 ? (q_end_pos < n_mem_eff ? q_end_pos : n_mem_eff) : 0;
    const int64_t n_total   = n_mem_scan + n_local;

    for (int64_t tile0 = (int64_t) pb*nthreads; tile0 < n_total; tile0 += n_parallel*nthreads) {
        float KQ_reg[NCOLS];
        float KQ_max_new[NCOLS];
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            KQ_reg[c] = -CUDART_INF_F;
            KQ_max_new[c] = KQ_max[c];
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
            const int i_KQ = warp*WARP_SIZE + i_KQ_0;
            const int64_t g = tile0 + i_KQ;

#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                float score = -CUDART_INF_F;
                const int t = t0 + c;
                if (t < n_tokens && g < n_total) {
                    if (g < n_mem_scan) {
                        const int64_t j = g;
                        const float mask = load_f16_mask(mask_mem, j, t, mlm_nb0, mlm_nb1);
                        if (isfinite(mask)) {
                            const char * k_row = k_mem + j*(int64_t) km_nb2;
                            score = vec_dot_fattn_vec_KQ_q4_0<D, nthreads_KQ>(k_row, nullptr, q_i32[c], q_ds[c]);
                            score = warp_reduce_sum(score);
                            if constexpr (use_logit_softcap) {
                                score = logit_softcap*tanhf(score);
                            }
                            score += mask;
                        }
                    } else {
                        const int64_t j = g - n_mem_scan;
                        const float mask = mask_combined ?
                            load_f16_mask(mask_mem, n_mem + j, t, mlm_nb0, mlm_nb1) :
                            load_f16_mask(mask_local, j, t, mll_nb0, mll_nb1);
                        if (isfinite(mask)) {
                            const char * k_row = k_local + j*(int64_t) kl_nb2;
                            score = vec_dot_f16local_f32q<D>(k_row, q_base[c], q_nb0);
                            score = warp_reduce_sum(score);
                            score *= scale;
                            if constexpr (use_logit_softcap) {
                                score = logit_softcap*tanhf(score/logit_softcap);
                            }
                            score += mask;
                        }
                    }
                }

                KQ_max_new[c] = fmaxf(KQ_max_new[c], score);
                if (lane == i_KQ_0) {
                    KQ_reg[c] = score;
                }
            }
        }

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            KQ_max_new[c] = warp_reduce_max(KQ_max_new[c]);
            const float KQ_max_scale =
                (isfinite(KQ_max[c]) && isfinite(KQ_max_new[c])) ? expf(KQ_max[c] - KQ_max_new[c]) :
                (isfinite(KQ_max_new[c]) ? 0.0f : 1.0f);
            KQ_max[c] = KQ_max_new[c];

            const float KQ_exp = isfinite(KQ_reg[c]) && isfinite(KQ_max[c]) ? expf(KQ_reg[c] - KQ_max[c]) : 0.0f;
            KQ_sum[c] = KQ_sum[c]*KQ_max_scale + KQ_exp;
            KQ[c][tid] = KQ_exp;

#pragma unroll
            for (int i = 0; i < int((D/2)/nthreads_V); ++i) {
                VKQ[c][i].x *= KQ_max_scale;
                VKQ[c][i].y *= KQ_max_scale;
            }
        }

#ifndef GGML_USE_HIP
        __syncwarp();
#endif

#pragma unroll
        for (int k0 = 0; k0 < WARP_SIZE; k0 += v_cols_iter) {
            const int k = warp*WARP_SIZE + k0 + lane / nthreads_V;
            const int64_t g = tile0 + k;

#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*v_rows/2) {
                const int d0 = 2*i_VKQ_0 + (lane % nthreads_V)*v_rows;
                float2 tmp0 = make_float2(0.0f, 0.0f);
                float2 tmp1 = make_float2(0.0f, 0.0f);

                if (g < n_total) {
                    if (g < n_mem_scan) {
                        const char * v_row = v_mem + g*(int64_t) vm_nb2;
                        float tmp[4];
                        dequantize_V_q4_0<float, 4>(v_row, tmp, d0);
                        tmp0 = make_float2(tmp[0], tmp[1]);
                        tmp1 = make_float2(tmp[2], tmp[3]);
                    } else {
                        const int64_t j = g - n_mem_scan;
                        const char * v_row = v_local + j*(int64_t) vl_nb2;
                        tmp0 = make_float2(
                                load_f16_kv(v_row, d0 + 0, vl_nb0),
                                load_f16_kv(v_row, d0 + 1, vl_nb0));
                        tmp1 = make_float2(
                                load_f16_kv(v_row, d0 + 2, vl_nb0),
                                load_f16_kv(v_row, d0 + 3, vl_nb0));
                    }
                }

                const int idx = i_VKQ_0/nthreads_V;
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    const float KQ_k = KQ[c][k];
                    VKQ[c][idx + 0].x += tmp0.x*KQ_k;
                    VKQ[c][idx + 0].y += tmp0.y*KQ_k;
                    VKQ[c][idx + 1].x += tmp1.x*KQ_k;
                    VKQ[c][idx + 1].y += tmp1.y*KQ_k;
                }
            }
        }
    }

    if (warp == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            KQ_max_shared[c][lane] = -CUDART_INF_F;
            KQ_sum_shared[c][lane] = 0.0f;
        }
    }
    __syncthreads();

    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            KQ_max_shared[c][warp] = KQ_max[c];
        }
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float block_KQ_max = KQ_max_shared[c][lane];
        block_KQ_max = warp_reduce_max(block_KQ_max);

        const float block_scale =
            (isfinite(KQ_max[c]) && isfinite(block_KQ_max)) ? expf(KQ_max[c] - block_KQ_max) :
            (isfinite(block_KQ_max) ? 0.0f : 1.0f);
        KQ_max[c] = block_KQ_max;

#pragma unroll
        for (int i = 0; i < int((D/2)/nthreads_V); ++i) {
            VKQ[c][i].x *= block_scale;
            VKQ[c][i].y *= block_scale;
        }

        KQ_sum[c] *= block_scale;
        KQ_sum[c] = warp_reduce_sum(KQ_sum[c]);
        if (lane == 0) {
            KQ_sum_shared[c][warp] = KQ_sum[c];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            float denom = KQ_sum_shared[c][lane];
            denom = warp_reduce_sum(denom);
            if (lane == 0) {
                KQ_sum_block[c] = denom;
            }
        }
    }
    __syncthreads();

    // Store the per-warp VKQ vectors into shared memory and reduce by output dimension.
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*v_rows/2) {
            const int dst_i = i_VKQ_0 + (lane % nthreads_V)*(v_rows/2);
            VKQ_shared[c][warp][dst_i + 0] = VKQ[c][i_VKQ_0/nthreads_V + 0];
            VKQ_shared[c][warp][dst_i + 1] = VKQ[c][i_VKQ_0/nthreads_V + 1];
        }
    }
    __syncthreads();

    if (tid < D) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (t0 + c < n_tokens) {
                float numer = 0.0f;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    const int d2 = tid / 2;
                    const bool hi = (tid & 1) != 0;
                    const float2 v = VKQ_shared[c][w][d2];
                    numer += hi ? v.y : v.x;
                }

                const float denom = KQ_sum_block[c];
                const float out = n_parallel == 1 ?
                    (denom > 0.0f && isfinite(numer) && isfinite(denom) ? numer/denom : 0.0f) :
                    (isfinite(numer) ? numer : 0.0f);
                const int64_t row = (int64_t) (t0 + c)*n_q_heads + qh;
                dst[(row*n_parallel + pb)*D + tid] = isfinite(out) ? out : 0.0f;
            }
        }
    }

    if (n_parallel != 1 && tid == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (t0 + c < n_tokens) {
                const int64_t row = (int64_t) (t0 + c)*n_q_heads + qh;
                const float denom = KQ_sum_block[c];
                dst_meta[row*n_parallel + pb] =
                    (isfinite(KQ_max[c]) && isfinite(denom) && denom > 0.0f) ?
                    make_float2(KQ_max[c], denom) : make_float2(-CUDART_INF_F, 0.0f);
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, k_mem, v_mem, mask_mem, k_local, v_local, mask_local, dst, dst_meta,
        n_q_heads, n_tokens, n_mem, n_mem_active, n_local, n_parallel,
        q_nb0, q_nb1, q_nb2, km_nb1, km_nb2, vm_nb1, vm_nb2, mlm_nb0, mlm_nb1,
        kl_nb0, kl_nb1, kl_nb2, vl_nb0, vl_nb1, vl_nb2, mll_nb0, mll_nb1,
        mask_combined, scale, logit_softcap);
    NO_DEVICE_CODE;
#endif
}

template<int D, int NCOLS, bool use_logit_softcap>
static void launch_mixed_kv_tiled(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        bool mask_combined,
        float scale,
        float logit_softcap,
        int64_t n_mem_active) {
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_mem      = dst->src[1];
    const ggml_tensor * v_mem      = dst->src[2];
    const ggml_tensor * mask_mem   = dst->src[3];
    const ggml_tensor * k_local    = dst->src[4];
    const ggml_tensor * v_local    = dst->src[5];
    const ggml_tensor * mask_local = dst->src[6];

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;

    constexpr int nthreads = 128;
    dim3 block(WARP_SIZE, nthreads/WARP_SIZE, 1);

    const int64_t n_mem_eff = n_mem_active < k_mem->ne[2] ? n_mem_active : k_mem->ne[2];
    const int64_t n_total   = n_mem_eff + k_local->ne[2];
    const int ntiles_KV = (int) ((n_total + nthreads - 1) / nthreads);

    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm,
            flash_attn_mixed_kv_q4mem_f16local_tiled_kernel<D, NCOLS, use_logit_softcap>,
            block.x*block.y*block.z,
            0));
    GGML_ASSERT(max_blocks_per_sm > 0);

    int parallel_blocks = ntiles_KV > 0 ? std::min(max_blocks_per_sm, ntiles_KV) : 1;
    const int q_tiles = (q->ne[2] + NCOLS - 1) / NCOLS;
    const int ntiles_dst = q_tiles*q->ne[1];
    const int blocks_per_wave = nsm * max_blocks_per_sm;
    int nwaves_best = 0;
    int efficiency_percent_best = 0;
    for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
        const int nblocks_total = ntiles_dst * parallel_blocks_test;
        const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
        const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);
        if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
            break;
        }
        if (efficiency_percent > efficiency_percent_best) {
            nwaves_best = nwaves;
            efficiency_percent_best = efficiency_percent;
            parallel_blocks = parallel_blocks_test;
        }
    }

    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);
    float  * dst_data  = (float *) dst->data;
    float2 * meta_data = nullptr;
    if (parallel_blocks > 1) {
        dst_tmp.alloc((size_t) parallel_blocks*ggml_nelements(dst));
        const size_t n_meta_rows = (size_t) q->ne[1]*(size_t) q->ne[2];
        dst_tmp_meta.alloc((size_t) parallel_blocks*n_meta_rows);
        dst_data  = dst_tmp.ptr;
        meta_data = dst_tmp_meta.ptr;
    }

    dim3 grid(q_tiles, q->ne[1], parallel_blocks);

    flash_attn_mixed_kv_q4mem_f16local_tiled_kernel<D, NCOLS, use_logit_softcap>
        <<<grid, block, 0, main_stream>>>(
                (const char *) q->data,
                (const char *) k_mem->data,
                (const char *) v_mem->data,
                mask_mem ? (const char *) mask_mem->data : nullptr,
                (const char *) k_local->data,
                (const char *) v_local->data,
                mask_local ? (const char *) mask_local->data : nullptr,
                dst_data,
                meta_data,
                q->ne[1], q->ne[2],
                k_mem->ne[2], n_mem_active, k_local->ne[2],
                parallel_blocks,
                q->nb[0], q->nb[1], q->nb[2],
                k_mem->nb[1], k_mem->nb[2],
                v_mem->nb[1], v_mem->nb[2],
                mask_mem ? mask_mem->nb[0] : 0, mask_mem ? mask_mem->nb[1] : 0,
                k_local->nb[0], k_local->nb[1], k_local->nb[2],
                v_local->nb[0], v_local->nb[1], v_local->nb[2],
                mask_local ? mask_local->nb[0] : 0, mask_local ? mask_local->nb[1] : 0,
                mask_combined,
                scale,
                logit_softcap);
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        const dim3 block_combine(D, 1, 1);
        const dim3 grid_combine(q->ne[2], q->ne[1], 1);
        const size_t shared_combine = parallel_blocks*sizeof(float2);
        flash_attn_combine_results<D>
            <<<grid_combine, block_combine, shared_combine, main_stream>>>(
                    dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ggml_cuda_flash_attn_mixed_kv_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);

    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_mem      = dst->src[1];
    const ggml_tensor * v_mem      = dst->src[2];
    const ggml_tensor * mask_mem   = dst->src[3];
    const ggml_tensor * k_local    = dst->src[4];
    const ggml_tensor * v_local    = dst->src[5];
    const ggml_tensor * mask_local = dst->src[6];

    float scale = 1.0f;
    float logit_softcap = 0.0f;
    int32_t n_mem_active_i32 = 0;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    memcpy(&n_mem_active_i32, (const int32_t *) dst->op_params + 3, sizeof(int32_t));

    GGML_ASSERT(q->ne[0] == 128 || q->ne[0] == 256);
    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k_mem->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(v_mem->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(k_local->type == GGML_TYPE_F16);
    GGML_ASSERT(v_local->type == GGML_TYPE_F16);

    const bool mask_combined = mask_mem && !mask_local && mask_mem->ne[0] == k_mem->ne[2] + k_local->ne[2];
    int64_t n_mem_active = n_mem_active_i32;
    if (n_mem_active < 0) {
        n_mem_active = 0;
    }
    if (n_mem_active > k_mem->ne[2]) {
        n_mem_active = k_mem->ne[2];
    }

    if (std::getenv("QWEN35_MIXED_KV_TRACE")) {
        static int trace_count = 0;
        if (trace_count++ < 64) {
            fprintf(stderr,
                    "QWEN35_MIXED_KV_TRACE_TILED q=[%lld,%lld,%lld] k_mem=[%lld,%lld,%lld] active=%lld k_local=[%lld,%lld,%lld] mask_mem=%s[%lld,%lld] mask_local=%s[%lld,%lld] combined=%d\n",
                    (long long) q->ne[0], (long long) q->ne[1], (long long) q->ne[2],
                    (long long) k_mem->ne[0], (long long) k_mem->ne[1], (long long) k_mem->ne[2],
                    (long long) n_mem_active,
                    (long long) k_local->ne[0], (long long) k_local->ne[1], (long long) k_local->ne[2],
                    mask_mem ? ggml_type_name(mask_mem->type) : "null",
                    mask_mem ? (long long) mask_mem->ne[0] : 0LL,
                    mask_mem ? (long long) mask_mem->ne[1] : 0LL,
                    mask_local ? ggml_type_name(mask_local->type) : "null",
                    mask_local ? (long long) mask_local->ne[0] : 0LL,
                    mask_local ? (long long) mask_local->ne[1] : 0LL,
                    mask_combined ? 1 : 0);
            fflush(stderr);
        }
    }

    if (q->ne[0] == 128) {
        if (logit_softcap == 0.0f) {
            if (q->ne[2] == 1) {
                launch_mixed_kv_tiled<128, 1, false>(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else if (qwen35_mixed_kv_ncols_prefill() >= 8) {
                launch_mixed_kv_tiled<128, 8, false>(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else if (qwen35_mixed_kv_ncols_prefill() >= 4) {
                launch_mixed_kv_tiled<128, 4, false>(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else {
                launch_mixed_kv_tiled<128, 2, false>(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            }
        } else {
            if (q->ne[2] == 1) {
                launch_mixed_kv_tiled<128, 1, true >(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else if (qwen35_mixed_kv_ncols_prefill() >= 8) {
                launch_mixed_kv_tiled<128, 8, true >(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else if (qwen35_mixed_kv_ncols_prefill() >= 4) {
                launch_mixed_kv_tiled<128, 4, true >(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else {
                launch_mixed_kv_tiled<128, 2, true >(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            }
        }
    } else {
        if (logit_softcap == 0.0f) {
            if (q->ne[2] == 1) {
                launch_mixed_kv_tiled<256, 1, false>(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else if (qwen35_mixed_kv_ncols_prefill() >= 8) {
                launch_mixed_kv_tiled<256, 8, false>(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else if (qwen35_mixed_kv_ncols_prefill() >= 4) {
                launch_mixed_kv_tiled<256, 4, false>(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else {
                launch_mixed_kv_tiled<256, 2, false>(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            }
        } else {
            if (q->ne[2] == 1) {
                launch_mixed_kv_tiled<256, 1, true >(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else if (qwen35_mixed_kv_ncols_prefill() >= 8) {
                launch_mixed_kv_tiled<256, 8, true >(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else if (qwen35_mixed_kv_ncols_prefill() >= 4) {
                launch_mixed_kv_tiled<256, 4, true >(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            } else {
                launch_mixed_kv_tiled<256, 2, true >(ctx, dst, mask_combined, scale, logit_softcap, n_mem_active);
            }
        }
    }
}

bool ggml_cuda_flash_attn_mixed_kv_ext_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_mem      = dst->src[1];
    const ggml_tensor * v_mem      = dst->src[2];
    const ggml_tensor * mask_mem   = dst->src[3];
    const ggml_tensor * k_local    = dst->src[4];
    const ggml_tensor * v_local    = dst->src[5];
    const ggml_tensor * mask_local = dst->src[6];

    if (!q || !k_mem || !v_mem || !k_local || !v_local) {
        return false;
    }
    if ((q->ne[0] != 128 && q->ne[0] != 256) ||
            k_mem->ne[0] != q->ne[0] || v_mem->ne[0] != q->ne[0] ||
            k_local->ne[0] != q->ne[0] || v_local->ne[0] != q->ne[0]) {
        return false;
    }
    if (q->type != GGML_TYPE_F32) {
        return false;
    }
    if (k_mem->type != GGML_TYPE_Q4_0 || v_mem->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (k_local->type != GGML_TYPE_F16 || v_local->type != GGML_TYPE_F16) {
        return false;
    }
    if ((mask_mem && mask_mem->type != GGML_TYPE_F16) || (mask_local && mask_local->type != GGML_TYPE_F16)) {
        return false;
    }
    if (mask_mem && !(mask_mem->ne[0] == k_mem->ne[2] || mask_mem->ne[0] == k_mem->ne[2] + k_local->ne[2])) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != q->ne[0]*q->ne[1] || dst->ne[1] != q->ne[2]) {
        return false;
    }

    return true;
}

struct mixed_kv_head_src {
    const char * k_mem;
    const char * v_mem;
    const char * mask;
    const char * k_local;
    const char * v_local;

    int64_t n_mem;
    int64_t n_local;
    int64_t mask_local_off;

    size_t km_nb2;
    size_t vm_nb2;
    size_t mask_nb0;
    size_t mask_nb1;
    size_t kl_nb0;
    size_t kl_nb2;
    size_t vl_nb0;
    size_t vl_nb2;
};

template<int D, int NCOLS, bool use_logit_softcap>
__launch_bounds__(128, 1)
static __global__ void flash_attn_grouped_mixed_kv_q4mem_f16local_kernel(
        const char * __restrict__ q,
        float * __restrict__ dst,
        float2 * __restrict__ dst_meta,
        mixed_kv_head_src h0,
        mixed_kv_head_src h1,
        mixed_kv_head_src h2,
        mixed_kv_head_src h3,
        int64_t n_q_heads,
        int64_t n_tokens,
        int64_t n_parallel_max,
        int64_t n_parallel0,
        int64_t n_parallel1,
        int64_t n_parallel2,
        int64_t n_parallel3,
        int32_t active_mask,
        int64_t n_mem_active0,
        int64_t n_mem_active1,
        int64_t n_mem_active2,
        int64_t n_mem_active3,
        size_t q_nb0, size_t q_nb1, size_t q_nb2,
        float scale,
        float logit_softcap) {
#ifdef FLASH_ATTN_AVAILABLE
    constexpr int nthreads    = 128;
    constexpr int nthreads_KQ = WARP_SIZE;
    constexpr int nthreads_V  = WARP_SIZE;
    constexpr int nwarps      = nthreads / WARP_SIZE;
    constexpr int v_rows      = 4;
    constexpr int v_cols_iter = WARP_SIZE / nthreads_V;
    constexpr vec_dot_KQ_t vec_dot_KQ_mem = get_vec_dot_KQ<GGML_TYPE_Q4_0, D, nthreads_KQ>();
    constexpr dequantize_V_t dequantize_V_mem = get_dequantize_V<GGML_TYPE_Q4_0, float, v_rows>();
    constexpr dequantize_V_t dequantize_V_local = get_dequantize_V<GGML_TYPE_F16, float, v_rows>();

    const int t0   = blockIdx.x*NCOLS;
    const int y    = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;

    const int n_rep = n_q_heads / 4;
    const int span0 = n_rep*n_parallel0;
    const int span1 = n_rep*n_parallel1;
    const int span2 = n_rep*n_parallel2;
    int kvh = 0;
    int local_y = y;
    int n_parallel = n_parallel0;
    if (local_y >= span0) {
        local_y -= span0;
        kvh = 1;
        n_parallel = n_parallel1;
        if (local_y >= span1) {
            local_y -= span1;
            kvh = 2;
            n_parallel = n_parallel2;
            if (local_y >= span2) {
                local_y -= span2;
                kvh = 3;
                n_parallel = n_parallel3;
            }
        }
    }

    if (t0 >= n_tokens || n_parallel <= 0) {
        return;
    }

    const int qrep = local_y / n_parallel;
    const int pb   = local_y - qrep*n_parallel;
    const int qh   = kvh*n_rep + qrep;
    if (qrep >= n_rep || qh >= n_q_heads) {
        return;
    }

    if (((active_mask >> kvh) & 1) == 0) {
        if (tid < D) {
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (t0 + c < n_tokens) {
                    const int64_t row = (int64_t) (t0 + c)*n_q_heads + qh;
                    dst[(n_parallel_max == 1 ? row : row*n_parallel_max + pb)*D + tid] = 0.0f;
                }
            }
        }
        if (n_parallel_max != 1 && tid == 0) {
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (t0 + c < n_tokens) {
                    const int64_t row = (int64_t) (t0 + c)*n_q_heads + qh;
                    dst_meta[row*n_parallel_max + pb] = make_float2(0.0f, 1.0f);
                }
            }
        }
        return;
    }

    const mixed_kv_head_src hs =
        kvh == 0 ? h0 :
        kvh == 1 ? h1 :
        kvh == 2 ? h2 : h3;
    const int64_t n_mem_active =
        kvh == 0 ? n_mem_active0 :
        kvh == 1 ? n_mem_active1 :
        kvh == 2 ? n_mem_active2 : n_mem_active3;

    const char * q_base[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        q_base[c] = q + qh*(int64_t) q_nb1 + (t0 + c)*(int64_t) q_nb2;
    }

    __shared__ int    q_i32_shared[NCOLS][D/sizeof(int)];
    __shared__ float2 q_ds_shared [NCOLS][D/QK8_1];
    __shared__ float  KQ[NCOLS][nthreads > D ? nthreads : D];
    __shared__ float  KQ_max_shared[NCOLS][WARP_SIZE];
    __shared__ float  KQ_sum_shared[NCOLS][WARP_SIZE];
    __shared__ float  KQ_sum_block[NCOLS];
    __shared__ float2 VKQ_shared[NCOLS][nwarps][D/2];

    const float scale_q = use_logit_softcap ? scale/logit_softcap : scale;
    constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
    if (warp == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (t0 + c < n_tokens) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<float2, nthreads_quantize>(
                            (const float *) (q_base[c] + i0*(int64_t) sizeof(int)*q_nb0),
                            scale_q,
                            q_i32_shared[c] + i0,
                            q_ds_shared [c] + i0/QI8_1);
                }
            }
        }
    }
    __syncthreads();

    int    q_i32[NCOLS][D/(sizeof(int)*nthreads_KQ)];
    float2 q_ds [NCOLS][D/(sizeof(int)*nthreads_KQ)];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
        for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
            const int i = i0 + lane;
            q_i32[c][i0/nthreads_KQ] = q_i32_shared[c][i];
            q_ds [c][i0/nthreads_KQ] = q_ds_shared [c][i/QI8_1];
        }
    }

    float2 VKQ[NCOLS][(D/2)/nthreads_V];
    float KQ_max[NCOLS];
    float KQ_sum[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        KQ_max[c] = -CUDART_INF_F;
        KQ_sum[c] = 0.0f;
#pragma unroll
        for (int i = 0; i < int((D/2)/nthreads_V); ++i) {
            VKQ[c][i] = make_float2(0.0f, 0.0f);
        }
    }

    const int64_t n_mem_eff = n_mem_active < hs.n_mem ? n_mem_active : hs.n_mem;
    const int64_t t_end = ((int64_t) t0 + NCOLS) < n_tokens ? ((int64_t) t0 + NCOLS) : n_tokens;
    const int64_t q_end_pos = n_mem_active - n_tokens + t_end;
    const int64_t n_mem_scan = q_end_pos > 0 ? (q_end_pos < n_mem_eff ? q_end_pos : n_mem_eff) : 0;
    const int64_t n_total = n_mem_scan + hs.n_local;

    for (int64_t tile0 = (int64_t) pb*nthreads; tile0 < n_total; tile0 += (int64_t) n_parallel*nthreads) {
        float KQ_reg[NCOLS];
        float KQ_max_new[NCOLS];
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            KQ_reg[c] = -CUDART_INF_F;
            KQ_max_new[c] = KQ_max[c];
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
            const int i_KQ = warp*WARP_SIZE + i_KQ_0;
            const int64_t g = tile0 + i_KQ;

#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                float score = -CUDART_INF_F;
                const int t = t0 + c;
                if (t < n_tokens && g < n_total) {
                    if (g < n_mem_scan) {
                        const float mask = load_f16_mask(hs.mask, g, t, hs.mask_nb0, hs.mask_nb1);
                        if (isfinite(mask)) {
                            const char * k_row = hs.k_mem + g*(int64_t) hs.km_nb2;
                            score = vec_dot_KQ_mem(k_row, nullptr, q_i32[c], q_ds[c]);
                            score = warp_reduce_sum(score);
                            if constexpr (use_logit_softcap) {
                                score = logit_softcap*tanhf(score);
                            }
                            score += mask;
                        }
                    } else {
                        const int64_t j = g - n_mem_scan;
                        const float mask = load_f16_mask(hs.mask, hs.mask_local_off + j, t, hs.mask_nb0, hs.mask_nb1);
                        if (isfinite(mask)) {
                            const char * k_row = hs.k_local + j*(int64_t) hs.kl_nb2;
                            score = vec_dot_f16local_f32q<D>(k_row, q_base[c], q_nb0);
                            score = warp_reduce_sum(score);
                            score *= scale;
                            if constexpr (use_logit_softcap) {
                                score = logit_softcap*tanhf(score/logit_softcap);
                            }
                            score += mask;
                        }
                    }
                }
                KQ_max_new[c] = fmaxf(KQ_max_new[c], score);
                if (lane == i_KQ_0) {
                    KQ_reg[c] = score;
                }
            }
        }

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            KQ_max_new[c] = warp_reduce_max(KQ_max_new[c]);
            const float KQ_max_scale =
                (isfinite(KQ_max[c]) && isfinite(KQ_max_new[c])) ? expf(KQ_max[c] - KQ_max_new[c]) :
                (isfinite(KQ_max_new[c]) ? 0.0f : 1.0f);
            KQ_max[c] = KQ_max_new[c];
            const float KQ_exp = isfinite(KQ_reg[c]) && isfinite(KQ_max[c]) ? expf(KQ_reg[c] - KQ_max[c]) : 0.0f;
            KQ_sum[c] = KQ_sum[c]*KQ_max_scale + KQ_exp;
            KQ[c][tid] = KQ_exp;
#pragma unroll
            for (int i = 0; i < int((D/2)/nthreads_V); ++i) {
                VKQ[c][i].x *= KQ_max_scale;
                VKQ[c][i].y *= KQ_max_scale;
            }
        }

#ifndef GGML_USE_HIP
        __syncwarp();
#endif

#pragma unroll
        for (int k0 = 0; k0 < WARP_SIZE; k0 += v_cols_iter) {
            const int k = warp*WARP_SIZE + k0 + lane / nthreads_V;
            const int64_t g = tile0 + k;
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*v_rows/2) {
                const int d0 = 2*i_VKQ_0 + (lane % nthreads_V)*v_rows;
                float2 tmp0 = make_float2(0.0f, 0.0f);
                float2 tmp1 = make_float2(0.0f, 0.0f);
                if (g < n_total) {
                    if (g < n_mem_scan) {
                        float tmp[4];
                        dequantize_V_mem(hs.v_mem + g*(int64_t) hs.vm_nb2, tmp, d0);
                        tmp0 = make_float2(tmp[0], tmp[1]);
                        tmp1 = make_float2(tmp[2], tmp[3]);
                    } else {
                        const int64_t j = g - n_mem_scan;
                        const char * v_row = hs.v_local + j*(int64_t) hs.vl_nb2;
                        float tmp[4];
                        dequantize_V_local(v_row, tmp, d0);
                        tmp0 = make_float2(tmp[0], tmp[1]);
                        tmp1 = make_float2(tmp[2], tmp[3]);
                    }
                }
                const int idx = i_VKQ_0/nthreads_V;
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    const float KQ_k = KQ[c][k];
                    VKQ[c][idx + 0].x += tmp0.x*KQ_k;
                    VKQ[c][idx + 0].y += tmp0.y*KQ_k;
                    VKQ[c][idx + 1].x += tmp1.x*KQ_k;
                    VKQ[c][idx + 1].y += tmp1.y*KQ_k;
                }
            }
        }
    }

    if (warp == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            KQ_max_shared[c][lane] = -CUDART_INF_F;
            KQ_sum_shared[c][lane] = 0.0f;
        }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            KQ_max_shared[c][warp] = KQ_max[c];
        }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float block_KQ_max = KQ_max_shared[c][lane];
        block_KQ_max = warp_reduce_max(block_KQ_max);
        const float block_scale =
            (isfinite(KQ_max[c]) && isfinite(block_KQ_max)) ? expf(KQ_max[c] - block_KQ_max) :
            (isfinite(block_KQ_max) ? 0.0f : 1.0f);
        KQ_max[c] = block_KQ_max;
#pragma unroll
        for (int i = 0; i < int((D/2)/nthreads_V); ++i) {
            VKQ[c][i].x *= block_scale;
            VKQ[c][i].y *= block_scale;
        }
        KQ_sum[c] *= block_scale;
        KQ_sum[c] = warp_reduce_sum(KQ_sum[c]);
        if (lane == 0) {
            KQ_sum_shared[c][warp] = KQ_sum[c];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            float denom = KQ_sum_shared[c][lane];
            denom = warp_reduce_sum(denom);
            if (lane == 0) {
                KQ_sum_block[c] = denom;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*v_rows/2) {
            const int dst_i = i_VKQ_0 + (lane % nthreads_V)*(v_rows/2);
            VKQ_shared[c][warp][dst_i + 0] = VKQ[c][i_VKQ_0/nthreads_V + 0];
            VKQ_shared[c][warp][dst_i + 1] = VKQ[c][i_VKQ_0/nthreads_V + 1];
        }
    }
    __syncthreads();
    if (tid < D) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (t0 + c < n_tokens) {
                float numer = 0.0f;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    const int d2 = tid / 2;
                    const bool hi = (tid & 1) != 0;
                    const float2 v = VKQ_shared[c][w][d2];
                    numer += hi ? v.y : v.x;
                }
                const float denom = KQ_sum_block[c];
                const bool direct_out = n_parallel_max == 1;
                const float out = direct_out ?
                    (denom > 0.0f && isfinite(numer) && isfinite(denom) ? numer/denom : 0.0f) :
                    (isfinite(numer) ? numer : 0.0f);
                const int64_t row = (int64_t) (t0 + c)*n_q_heads + qh;
                dst[(direct_out ? row : row*n_parallel_max + pb)*D + tid] = isfinite(out) ? out : 0.0f;
            }
        }
    }
    if (n_parallel_max != 1 && tid == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (t0 + c < n_tokens) {
                const int64_t row = (int64_t) (t0 + c)*n_q_heads + qh;
                const float denom = KQ_sum_block[c];
                dst_meta[row*n_parallel_max + pb] =
                    (isfinite(KQ_max[c]) && isfinite(denom) && denom > 0.0f) ?
                    make_float2(KQ_max[c], denom) : make_float2(-CUDART_INF_F, 0.0f);
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, dst, dst_meta, h0, h1, h2, h3, n_q_heads, n_tokens, n_parallel_max,
        n_parallel0, n_parallel1, n_parallel2, n_parallel3, active_mask,
        n_mem_active0, n_mem_active1, n_mem_active2, n_mem_active3, q_nb0, q_nb1, q_nb2,
        scale, logit_softcap);
    NO_DEVICE_CODE;
#endif
}

template<int D>
__launch_bounds__(D, 1)
static __global__ void flash_attn_grouped_combine_results(
        const float  * __restrict__ VKQ_parts,
        const float2 * __restrict__ VKQ_meta,
        float * __restrict__ dst,
        int64_t n_q_heads,
        int64_t n_rep,
        int64_t n_parallel_max,
        int64_t n_parallel0,
        int64_t n_parallel1,
        int64_t n_parallel2,
        int64_t n_parallel3) {
    const int col  = blockIdx.x;
    const int head = blockIdx.y;
    const int row  = col*n_q_heads + head;
    const int kvh  = head / n_rep;
    const int n_parallel =
        kvh == 0 ? n_parallel0 :
        kvh == 1 ? n_parallel1 :
        kvh == 2 ? n_parallel2 : n_parallel3;
    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    VKQ_parts += row*n_parallel_max*D;
    VKQ_meta  += row*n_parallel_max;
    dst       += row*D;

    extern __shared__ float2 meta[];
    for (int i = tid; i < 2*n_parallel; i += D) {
        ((float *) meta)[i] = ((const float *) VKQ_meta)[i];
    }
    __syncthreads();

    float kqmax = -CUDART_INF_F;
    for (int l = 0; l < n_parallel; ++l) {
        if (isfinite(meta[l].x) && isfinite(meta[l].y) && meta[l].y > 0.0f) {
            kqmax = max(kqmax, meta[l].x);
        }
    }

    float VKQ_numerator = 0.0f;
    float VKQ_denominator = 0.0f;
    if (isfinite(kqmax)) {
        for (int l = 0; l < n_parallel; ++l) {
            if (!isfinite(meta[l].x) || !isfinite(meta[l].y) || meta[l].y <= 0.0f) {
                continue;
            }
            const float KQ_max_scale = expf(meta[l].x - kqmax);
            VKQ_numerator   += KQ_max_scale*VKQ_parts[l*D + tid];
            VKQ_denominator += KQ_max_scale*meta[l].y;
        }
    }

    const float out = VKQ_denominator > 0.0f && isfinite(VKQ_numerator) && isfinite(VKQ_denominator) ?
        VKQ_numerator/VKQ_denominator : 0.0f;
    dst[tid] = isfinite(out) ? out : 0.0f;
}

static mixed_kv_head_src make_mixed_head_src(const ggml_tensor * k_mem, const ggml_tensor * v_mem, const ggml_tensor * mask, const ggml_tensor * k_local, const ggml_tensor * v_local) {
    mixed_kv_head_src hs = {};
    hs.k_mem   = (const char *) k_mem->data;
    hs.v_mem   = (const char *) v_mem->data;
    hs.mask    = (const char *) mask->data;
    hs.k_local = (const char *) k_local->data;
    hs.v_local = (const char *) v_local->data;
    hs.n_mem   = k_mem->ne[2];
    hs.n_local = k_local->ne[2];
    hs.mask_local_off = mask->ne[0] == k_mem->ne[2] + k_local->ne[2] ? k_mem->ne[2] : 0;
    hs.km_nb2 = k_mem->nb[2];
    hs.vm_nb2 = v_mem->nb[2];
    hs.mask_nb0 = mask->nb[0];
    hs.mask_nb1 = mask->nb[1];
    hs.kl_nb0 = k_local->nb[0];
    hs.kl_nb2 = k_local->nb[2];
    hs.vl_nb0 = v_local->nb[0];
    hs.vl_nb2 = v_local->nb[2];
    return hs;
}

static void validate_grouped_mixed_head_src(
        const ggml_tensor * q,
        const ggml_tensor * k_mem,
        const ggml_tensor * v_mem,
        const ggml_tensor * mask,
        const ggml_tensor * k_local,
        const ggml_tensor * v_local,
        int h,
        int32_t active,
        int32_t n_mem_active) {
    bool ok = true;
    ok = ok && q && k_mem && v_mem && mask && k_local && v_local;
    ok = ok && (k_mem->type == GGML_TYPE_Q4_0);
    ok = ok && (v_mem->type == GGML_TYPE_Q4_0);
    ok = ok && (k_local->type == GGML_TYPE_F16);
    ok = ok && (v_local->type == GGML_TYPE_F16);
    ok = ok && (mask->type == GGML_TYPE_F16);
    ok = ok && (k_mem->ne[0] == q->ne[0] && v_mem->ne[0] == q->ne[0]);
    ok = ok && (k_local->ne[0] == q->ne[0] && v_local->ne[0] == q->ne[0]);
    ok = ok && (k_mem->ne[1] == 1 && v_mem->ne[1] == 1);
    ok = ok && (k_local->ne[1] == 1 && v_local->ne[1] == 1);
    ok = ok && (mask->ne[1] == q->ne[2]);
    if (active) {
        ok = ok && (mask->ne[0] == k_mem->ne[2] + k_local->ne[2]);
        ok = ok && (n_mem_active >= 0 && n_mem_active <= k_mem->ne[2]);
    } else {
        ok = ok && (mask->ne[0] == k_local->ne[2] || mask->ne[0] == k_mem->ne[2] + k_local->ne[2]);
    }

    if (!ok) {
        fprintf(stderr,
                "QWEN35_GROUPED_MIXED_INVALID h=%d active=%d n_mem_active=%d "
                "q=[%lld,%lld,%lld] "
                "k_mem=%s[%lld,%lld,%lld] v_mem=%s[%lld,%lld,%lld] "
                "mask=%s[%lld,%lld,%lld,%lld] "
                "k_local=%s[%lld,%lld,%lld] v_local=%s[%lld,%lld,%lld]\n",
                h, active, n_mem_active,
                q ? (long long) q->ne[0] : -1LL, q ? (long long) q->ne[1] : -1LL, q ? (long long) q->ne[2] : -1LL,
                k_mem ? ggml_type_name(k_mem->type) : "null",
                k_mem ? (long long) k_mem->ne[0] : -1LL, k_mem ? (long long) k_mem->ne[1] : -1LL, k_mem ? (long long) k_mem->ne[2] : -1LL,
                v_mem ? ggml_type_name(v_mem->type) : "null",
                v_mem ? (long long) v_mem->ne[0] : -1LL, v_mem ? (long long) v_mem->ne[1] : -1LL, v_mem ? (long long) v_mem->ne[2] : -1LL,
                mask ? ggml_type_name(mask->type) : "null",
                mask ? (long long) mask->ne[0] : -1LL, mask ? (long long) mask->ne[1] : -1LL,
                mask ? (long long) mask->ne[2] : -1LL, mask ? (long long) mask->ne[3] : -1LL,
                k_local ? ggml_type_name(k_local->type) : "null",
                k_local ? (long long) k_local->ne[0] : -1LL, k_local ? (long long) k_local->ne[1] : -1LL, k_local ? (long long) k_local->ne[2] : -1LL,
                v_local ? ggml_type_name(v_local->type) : "null",
                v_local ? (long long) v_local->ne[0] : -1LL, v_local ? (long long) v_local->ne[1] : -1LL, v_local ? (long long) v_local->ne[2] : -1LL);
        fflush(stderr);
        GGML_ASSERT(ok);
    }
}

template<int D, int NCOLS, bool use_logit_softcap>
static void launch_grouped_mixed_kv_tiled(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float scale, float logit_softcap, const int32_t n_mem_active[4], int32_t active_mask) {
    const ggml_tensor * q = dst->src[0];

    mixed_kv_head_src hs[4];
    int64_t n_total[4] = {};
    for (int h = 0; h < 4; ++h) {
        const ggml_tensor * k_mem   = dst->src[1 + 5*h + 0];
        const ggml_tensor * v_mem   = dst->src[1 + 5*h + 1];
        const ggml_tensor * mask    = dst->src[1 + 5*h + 2];
        const ggml_tensor * k_local = dst->src[1 + 5*h + 3];
        const ggml_tensor * v_local = dst->src[1 + 5*h + 4];
        validate_grouped_mixed_head_src(q, k_mem, v_mem, mask, k_local, v_local,
                h, (active_mask >> h) & 1, n_mem_active[h]);
        hs[h] = make_mixed_head_src(k_mem, v_mem, mask, k_local, v_local);
        if (((active_mask >> h) & 1) != 0) {
            const int64_t n_mem_eff = n_mem_active[h] > 0 ? std::min<int64_t>(n_mem_active[h], k_mem->ne[2]) : 0;
            n_total[h] = n_mem_eff + k_local->ne[2];
        }
    }

    if (qwen35_mixed_kv_trace_enabled()) {
        static int trace_count = 0;
        if (trace_count++ < 128) {
            fprintf(stderr,
                    "QWEN35_GROUPED_MIXED_TRACE q=[%lld,%lld,%lld] active_mask=0x%x active=[%d,%d,%d,%d] "
                    "n_total=[%lld,%lld,%lld,%lld]\n",
                    (long long) q->ne[0], (long long) q->ne[1], (long long) q->ne[2],
                    active_mask,
                    n_mem_active[0], n_mem_active[1], n_mem_active[2], n_mem_active[3],
                    (long long) n_total[0], (long long) n_total[1],
                    (long long) n_total[2], (long long) n_total[3]);
            fflush(stderr);
        }
    }

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;

    constexpr int nthreads = 128;
    dim3 block(WARP_SIZE, nthreads/WARP_SIZE, 1);

    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm,
            flash_attn_grouped_mixed_kv_q4mem_f16local_kernel<D, NCOLS, use_logit_softcap>,
            block.x*block.y*block.z,
            0));
    GGML_ASSERT(max_blocks_per_sm > 0);

    const int q_tiles = (q->ne[2] + NCOLS - 1) / NCOLS;
    const int n_rep = q->ne[1] / 4;
    const int blocks_per_wave = nsm * max_blocks_per_sm;

    int parallel_blocks[4] = {};
    int parallel_blocks_max = 1;
    int total_y = 0;
    for (int h = 0; h < 4; ++h) {
        const int ntiles_KV = (int) ((n_total[h] + nthreads - 1) / nthreads);
        int pb = ntiles_KV > 0 ? std::min(max_blocks_per_sm, ntiles_KV) : 1;
        const int ntiles_dst = q_tiles*n_rep;
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = pb; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
            const int nblocks_total = ntiles_dst * parallel_blocks_test;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);
            if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                break;
            }
            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                pb = parallel_blocks_test;
            }
        }
        parallel_blocks[h] = pb;
        parallel_blocks_max = std::max(parallel_blocks_max, pb);
        total_y += n_rep*pb;
    }

    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);
    float * dst_data = (float *) dst->data;
    float2 * meta_data = nullptr;
    if (parallel_blocks_max > 1) {
        dst_tmp.alloc((size_t) parallel_blocks_max*ggml_nelements(dst));
        const size_t n_meta_rows = (size_t) q->ne[1]*(size_t) q->ne[2];
        dst_tmp_meta.alloc((size_t) parallel_blocks_max*n_meta_rows);
        dst_data = dst_tmp.ptr;
        meta_data = dst_tmp_meta.ptr;
    }

    if (qwen35_mixed_kv_trace_enabled()) {
        static int trace_count_parallel = 0;
        if (trace_count_parallel++ < 128) {
            fprintf(stderr,
                    "QWEN35_GROUPED_MIXED_PARALLEL q_tiles=%d n_rep=%d total_y=%d pb=[%d,%d,%d,%d] pb_max=%d meta_rows=%lld\n",
                    q_tiles, n_rep, total_y,
                    parallel_blocks[0], parallel_blocks[1], parallel_blocks[2], parallel_blocks[3],
                    parallel_blocks_max,
                    (long long) ((size_t) q->ne[1]*(size_t) q->ne[2]));
            fflush(stderr);
        }
    }

    dim3 grid(q_tiles, total_y, 1);
    flash_attn_grouped_mixed_kv_q4mem_f16local_kernel<D, NCOLS, use_logit_softcap>
        <<<grid, block, 0, main_stream>>>(
            (const char *) q->data, dst_data, meta_data,
            hs[0], hs[1], hs[2], hs[3],
            q->ne[1], q->ne[2], parallel_blocks_max,
            parallel_blocks[0], parallel_blocks[1], parallel_blocks[2], parallel_blocks[3],
            active_mask,
            n_mem_active[0], n_mem_active[1], n_mem_active[2], n_mem_active[3],
            q->nb[0], q->nb[1], q->nb[2],
            scale, logit_softcap);
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks_max > 1) {
        const dim3 block_combine(D, 1, 1);
        const dim3 grid_combine(q->ne[2], q->ne[1], 1);
        const size_t shared_combine = parallel_blocks_max*sizeof(float2);
        flash_attn_grouped_combine_results<D>
            <<<grid_combine, block_combine, shared_combine, main_stream>>>(
                    dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data,
                    q->ne[1], n_rep, parallel_blocks_max,
                    parallel_blocks[0], parallel_blocks[1], parallel_blocks[2], parallel_blocks[3]);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ggml_cuda_flash_attn_grouped_mixed_kv_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);

    const ggml_tensor * q = dst->src[0];

    float scale = 1.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    int32_t n_mem_active[4] = {};
    for (int h = 0; h < 4; ++h) {
        memcpy(&n_mem_active[h], (const int32_t *) dst->op_params + 3 + h, sizeof(int32_t));
    }
    int32_t active_mask = 0x0f;
    memcpy(&active_mask, (const int32_t *) dst->op_params + 7, sizeof(int32_t));

    GGML_ASSERT(q->ne[0] == 128 || q->ne[0] == 256);
    GGML_ASSERT(q->type == GGML_TYPE_F32);

    if (q->ne[0] == 128) {
        if (logit_softcap == 0.0f) {
            if (q->ne[2] == 1) launch_grouped_mixed_kv_tiled<128, 1, false>(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else if (qwen35_mixed_kv_ncols_prefill() >= 8)
                                  launch_grouped_mixed_kv_tiled<128, 8, false>(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else if (qwen35_mixed_kv_ncols_prefill() >= 4)
                                  launch_grouped_mixed_kv_tiled<128, 4, false>(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else               launch_grouped_mixed_kv_tiled<128, 2, false>(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
        } else {
            if (q->ne[2] == 1) launch_grouped_mixed_kv_tiled<128, 1, true >(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else if (qwen35_mixed_kv_ncols_prefill() >= 8)
                                  launch_grouped_mixed_kv_tiled<128, 8, true >(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else if (qwen35_mixed_kv_ncols_prefill() >= 4)
                                  launch_grouped_mixed_kv_tiled<128, 4, true >(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else               launch_grouped_mixed_kv_tiled<128, 2, true >(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
        }
    } else {
        if (logit_softcap == 0.0f) {
            if (q->ne[2] == 1) launch_grouped_mixed_kv_tiled<256, 1, false>(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else if (qwen35_mixed_kv_ncols_prefill() >= 8)
                                  launch_grouped_mixed_kv_tiled<256, 8, false>(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else if (qwen35_mixed_kv_ncols_prefill() >= 4)
                                  launch_grouped_mixed_kv_tiled<256, 4, false>(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else               launch_grouped_mixed_kv_tiled<256, 2, false>(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
        } else {
            if (q->ne[2] == 1) launch_grouped_mixed_kv_tiled<256, 1, true >(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else if (qwen35_mixed_kv_ncols_prefill() >= 8)
                                  launch_grouped_mixed_kv_tiled<256, 8, true >(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else if (qwen35_mixed_kv_ncols_prefill() >= 4)
                                  launch_grouped_mixed_kv_tiled<256, 4, true >(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
            else               launch_grouped_mixed_kv_tiled<256, 2, true >(ctx, dst, scale, logit_softcap, n_mem_active, active_mask);
        }
    }
}

bool ggml_cuda_flash_attn_grouped_mixed_kv_ext_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    const ggml_tensor * q = dst->src[0];
    if (!q || q->type != GGML_TYPE_F32 || (q->ne[0] != 128 && q->ne[0] != 256) || q->ne[1] % 4 != 0) {
        return false;
    }
    for (int h = 0; h < 4; ++h) {
        const ggml_tensor * k_mem   = dst->src[1 + 5*h + 0];
        const ggml_tensor * v_mem   = dst->src[1 + 5*h + 1];
        const ggml_tensor * mask    = dst->src[1 + 5*h + 2];
        const ggml_tensor * k_local = dst->src[1 + 5*h + 3];
        const ggml_tensor * v_local = dst->src[1 + 5*h + 4];
        if (!k_mem || !v_mem || !mask || !k_local || !v_local) {
            return false;
        }
        if (k_mem->ne[0] != q->ne[0] || v_mem->ne[0] != q->ne[0] ||
                k_local->ne[0] != q->ne[0] || v_local->ne[0] != q->ne[0]) {
            return false;
        }
        if (k_mem->type != GGML_TYPE_Q4_0 || v_mem->type != GGML_TYPE_Q4_0 ||
                k_local->type != GGML_TYPE_F16 || v_local->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16) {
            return false;
        }
        if (k_mem->ne[1] != 1 || v_mem->ne[1] != 1 || k_local->ne[1] != 1 || v_local->ne[1] != 1) {
            return false;
        }
        if (mask->ne[1] != q->ne[2]) {
            return false;
        }
        if (!(mask->ne[0] == k_local->ne[2] || mask->ne[0] == k_mem->ne[2] + k_local->ne[2])) {
            return false;
        }
    }
    return dst->type == GGML_TYPE_F32 && dst->ne[0] == q->ne[0]*q->ne[1] && dst->ne[1] == q->ne[2];
}
