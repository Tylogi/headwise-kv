#include "reduce_rows.cuh"
#include "sumrows.cuh"
#include "mmvq.cuh"
#include <cstdlib>
#include <cstring>

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream) {
    const int  id  = ggml_cuda_get_device();
    const int  nsm = ggml_cuda_info().devices[id].nsm;
    const dim3 block_nums(nrows, 1, 1);
    if ((nrows / nsm) < 2) {
        const dim3 block_dims(512, 1, 1);
        reduce_rows_f32</*norm=*/false><<<block_nums, block_dims, 0, stream>>>(x, dst, ncols);
    } else {
        const dim3 block_dims(ncols < 1024 ? 32 : 128, 1, 1);
        reduce_rows_f32</*norm=*/false><<<block_nums, block_dims, 0, stream>>>(x, dst, ncols);
    }
}

static __global__ void sum_rows_f32_strided_kernel(
        const float * x,
        float * dst,
        const int ncols,
        const int64_t ne1,
        const int64_t ne2,
        const int64_t ne3,
        const int64_t nb0,
        const int64_t nb1,
        const int64_t nb2,
        const int64_t nb3) {
    const int64_t row = blockIdx.x;
    const int64_t i1 = row % ne1;
    const int64_t i2 = (row / ne1) % ne2;
    const int64_t i3 = row / (ne1 * ne2);

    const char * base = (const char *) x + i1 * nb1 + i2 * nb2 + i3 * nb3;

    float sum = 0.0f;
    for (int col = threadIdx.x; col < ncols; col += blockDim.x) {
        sum += *(const float *) (base + col * nb0);
    }

    __shared__ float reduce[256];
    reduce[threadIdx.x] = sum;
    __syncthreads();

    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            reduce[threadIdx.x] += reduce[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        dst[row] = reduce[0];
    }
}

static __global__ void sum_rows_f32_strided_small_ncols_kernel(
        const float * x,
        float * dst,
        const int ncols,
        const int64_t nrows,
        const int64_t ne1,
        const int64_t ne2,
        const int64_t nb0,
        const int64_t nb1,
        const int64_t nb2,
        const int64_t nb3) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }

    const int64_t i1 = row % ne1;
    const int64_t i2 = (row / ne1) % ne2;
    const int64_t i3 = row / (ne1 * ne2);

    const char * base = (const char *) x + i1 * nb1 + i2 * nb2 + i3 * nb3;

    float sum = 0.0f;
    for (int col = 0; col < ncols; ++col) {
        sum += *(const float *) (base + col * nb0);
    }

    dst[row] = sum;
}

static __global__ void qwen35block_weighted_sum_f32_kernel(
        const float * experts,
        const float * weights,
        float * dst,
        const int64_t hidden,
        const int64_t n_expert,
        const int64_t n_tokens,
        const int64_t experts_nb0,
        const int64_t experts_nb1,
        const int64_t experts_nb2,
        const int64_t weights_nb1,
        const int64_t weights_nb2,
        const bool prefix_break) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = hidden * n_tokens;
    if (row >= total) {
        return;
    }

    const int64_t h = row % hidden;
    const int64_t t = row / hidden;

    float sum = 0.0f;
    const char * experts_t = (const char *) experts + t * experts_nb2 + h * experts_nb0;
    const char * weights_t = (const char *) weights + t * weights_nb2;

    for (int64_t e = 0; e < n_expert; ++e) {
        const float w = *(const float *) (weights_t + e * weights_nb1);
        if (w == 0.0f) {
            if (prefix_break) {
                break;
            }
            continue;
        }
        const float v = *(const float *) (experts_t + e * experts_nb1);
        sum += v * w;
    }

    dst[row] = sum;
}

static bool qwen35block_try_weighted_sum(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (std::getenv("QWEN35BLOCK_DISABLE_FUSED_WEIGHTED_SUM") != nullptr) {
        return false;
    }
    if (dst == nullptr ||
            (std::strstr(dst->name, "ffn_block_decode_energy_sum") == nullptr &&
             std::strstr(dst->name, "ffn_block_decode_threshold_sum") == nullptr)) {
        return false;
    }

    const ggml_tensor * permuted = dst->src[0];
    if (permuted == nullptr || permuted->op != GGML_OP_PERMUTE || permuted->src[0] == nullptr) {
        return false;
    }

    const ggml_tensor * weighted = permuted->src[0];
    if (weighted->op != GGML_OP_MUL || weighted->src[0] == nullptr || weighted->src[1] == nullptr) {
        return false;
    }

    const ggml_tensor * experts = weighted->src[0];
    const ggml_tensor * weights = weighted->src[1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (experts->ne[0] != dst->ne[1] || experts->ne[1] != weights->ne[1] || experts->ne[2] != dst->ne[2]) {
        return false;
    }
    if (weights->ne[0] != 1 || weights->ne[2] != experts->ne[2] || dst->ne[0] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t hidden   = experts->ne[0];
    const int64_t n_expert = experts->ne[1];
    const int64_t n_tokens = experts->ne[2];
    const int64_t total    = hidden * n_tokens;
    const bool prefix_break =
        std::getenv("QWEN35BLOCK_ENABLE_PREFIX_BREAK") != nullptr &&
        std::strstr(dst->name, "ffn_block_decode_energy_sum") != nullptr;

    const dim3 block_dims(256, 1, 1);
    const dim3 block_nums((total + block_dims.x - 1) / block_dims.x, 1, 1);
    qwen35block_weighted_sum_f32_kernel<<<block_nums, block_dims, 0, ctx.stream()>>>(
            (const float *) experts->data,
            (const float *) weights->data,
            (float *) dst->data,
            hidden,
            n_expert,
            n_tokens,
            experts->nb[0],
            experts->nb[1],
            experts->nb[2],
            weights->nb[1],
            weights->nb[2],
            prefix_break);
    return true;
}

void ggml_cuda_op_sum_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    if (ggml_cuda_qwen35block_try_weighted_down(ctx, dst)) {
        return;
    }

    if (qwen35block_try_weighted_sum(ctx, dst)) {
        return;
    }

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    if (!ggml_is_contiguous(src0)) {
        GGML_ASSERT(dst->nb[0] == (int64_t) sizeof(float));
        GGML_ASSERT(ggml_is_contiguous(dst));
        if (ncols <= 64) {
            const dim3 block_dims(256, 1, 1);
            const dim3 block_nums((nrows + block_dims.x - 1) / block_dims.x, 1, 1);
            sum_rows_f32_strided_small_ncols_kernel<<<block_nums, block_dims, 0, stream>>>(
                    src0_d, dst_d, (int) ncols, nrows,
                    src0->ne[1], src0->ne[2],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
            return;
        }

        const dim3 block_nums(nrows, 1, 1);
        const dim3 block_dims(256, 1, 1);
        sum_rows_f32_strided_kernel<<<block_nums, block_dims, 0, stream>>>(
                src0_d, dst_d, (int) ncols,
                src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
        return;
    }

    const dim3 block_nums(nrows, 1, 1);

    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    if ((nrows / nsm) < 2) {
        // Increase num threads to 512 for small nrows to better hide the latency
        const dim3 block_dims(512, 1, 1);
        reduce_rows_f32</*norm=*/false><<<block_nums, block_dims, 0, stream>>>(src0_d, dst_d, ncols);
    } else {
        // Enough active SMs to hide latency, use smaller blocks to allow better scheduling
        const dim3 block_dims(ncols < 1024 ? 32 : 128, 1, 1);
        reduce_rows_f32</*norm=*/false><<<block_nums, block_dims, 0, stream>>>(src0_d, dst_d, ncols);
    }
}
