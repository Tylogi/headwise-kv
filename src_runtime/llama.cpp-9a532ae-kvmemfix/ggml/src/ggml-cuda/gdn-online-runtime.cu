#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

static constexpr int PATCH_THREADS = 256;
static constexpr int METRIC_BLOCKS = 256;
static constexpr int METRIC_THREADS = 256;
static constexpr int ANCHOR_MASK_THREADS = 256;

GGML_BACKEND_API bool qwen35_gdn_cuda_is_device_ptr(const void * ptr) {
    cudaPointerAttributes attr {};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
#if CUDART_VERSION >= 10000
    return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
#else
    return attr.memoryType == cudaMemoryTypeDevice;
#endif
}

GGML_BACKEND_API int qwen35_gdn_cuda_alloc_float(float ** ptr, size_t n) {
    if (cudaMalloc((void **) ptr, n * sizeof(float)) != cudaSuccess) {
        return 1;
    }
    return cudaMemset(*ptr, 0, n * sizeof(float)) == cudaSuccess ? 0 : 2;
}

GGML_BACKEND_API int qwen35_gdn_cuda_alloc_double(double ** ptr, size_t n) {
    if (cudaMalloc((void **) ptr, n * sizeof(double)) != cudaSuccess) {
        return 1;
    }
    return cudaMemset(*ptr, 0, n * sizeof(double)) == cudaSuccess ? 0 : 2;
}

GGML_BACKEND_API void qwen35_gdn_cuda_free(void * ptr) {
    if (ptr) {
        cudaFree(ptr);
    }
}

static ggml_backend_cuda_context * qwen35_gdn_cuda_context(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    return (ggml_backend_cuda_context *) backend->context;
}

GGML_BACKEND_API int qwen35_gdn_cuda_event_record(ggml_backend_t backend, void ** event_ptr) {
    ggml_backend_cuda_context * ctx = qwen35_gdn_cuda_context(backend);
    if (!ctx || !event_ptr) {
        return 1;
    }
    if (*event_ptr == nullptr) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            return 2;
        }
        *event_ptr = ev;
    }
    return cudaEventRecord((cudaEvent_t) *event_ptr, ctx->stream()) == cudaSuccess ? 0 : 3;
}

GGML_BACKEND_API int qwen35_gdn_cuda_event_wait(ggml_backend_t backend, void * event_ptr) {
    ggml_backend_cuda_context * ctx = qwen35_gdn_cuda_context(backend);
    if (!ctx || !event_ptr) {
        return 1;
    }
    return cudaStreamWaitEvent(ctx->stream(), (cudaEvent_t) event_ptr, 0) == cudaSuccess ? 0 : 2;
}

GGML_BACKEND_API void qwen35_gdn_cuda_event_free(void * event_ptr) {
    if (event_ptr) {
        cudaEventDestroy((cudaEvent_t) event_ptr);
    }
}

__global__ void gdn_patch_kernel(float * y, const float * h, const float * w, int in_dim, int out_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= out_dim) {
        return;
    }

    float acc = 0.0f;
    for (int i = 0; i < in_dim; ++i) {
        acc += h[i] * w[(size_t) i * out_dim + j];
    }
    y[j] += acc;
}

__global__ void gdn_metric_kernel(const float * pred, const float * target, double * sums, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    double dot = 0.0;
    double pp = 0.0;
    double tt = 0.0;
    double mse = 0.0;

    for (int i = tid; i < n; i += stride) {
        const double p = pred[i];
        const double t = target[i];
        const double d = p - t;
        dot += p * t;
        pp += p * p;
        tt += t * t;
        mse += d * d;
    }

    __shared__ double sdot[METRIC_THREADS];
    __shared__ double spp[METRIC_THREADS];
    __shared__ double stt[METRIC_THREADS];
    __shared__ double smse[METRIC_THREADS];
    sdot[threadIdx.x] = dot;
    spp[threadIdx.x] = pp;
    stt[threadIdx.x] = tt;
    smse[threadIdx.x] = mse;
    __syncthreads();

    for (int stride2 = blockDim.x / 2; stride2 > 0; stride2 >>= 1) {
        if (threadIdx.x < stride2) {
            sdot[threadIdx.x] += sdot[threadIdx.x + stride2];
            spp[threadIdx.x] += spp[threadIdx.x + stride2];
            stt[threadIdx.x] += stt[threadIdx.x + stride2];
            smse[threadIdx.x] += smse[threadIdx.x + stride2];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int off = blockIdx.x * 4;
        sums[off + 0] = sdot[0];
        sums[off + 1] = spp[0];
        sums[off + 2] = stt[0];
        sums[off + 3] = smse[0];
    }
}

__global__ void gdn_adam_kernel(
        float * w, float * m, float * v,
        const float * h, const float * pred, const float * target,
        int in_dim, int out_dim, int step,
        float lr, float grad_clip) {
    const size_t n = (size_t) in_dim * out_dim;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    const int i = (int) (idx / out_dim);
    const int j = (int) (idx - (size_t) i * out_dim);
    float g = h[i] * ((2.0f / out_dim) * (pred[j] - target[j]));
    if (grad_clip > 0.0f) {
        g = fminf(grad_clip, fmaxf(-grad_clip, g));
    }

    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr float eps = 1e-8f;
    const float bc1 = 1.0f - powf(beta1, (float) step);
    const float bc2 = 1.0f - powf(beta2, (float) step);
    const float rate = lr * sqrtf(bc2) / bc1;

    const float mt = beta1 * m[idx] + (1.0f - beta1) * g;
    const float vt = beta2 * v[idx] + (1.0f - beta2) * g * g;
    m[idx] = mt;
    v[idx] = vt;
    w[idx] -= rate * mt / (sqrtf(vt) + eps);
}

GGML_BACKEND_API int qwen35_gdn_cuda_patch_metric_adam(
        ggml_backend_t backend,
        float * y, const float * target, const float * h,
        float * w, float * m, float * v, double * metric_sums,
        int in_dim, int out_dim, int step, float lr, float grad_clip,
        int compute_metric, double * cos_out, double * rel_mse_out) {
    if (!qwen35_gdn_cuda_context(backend)) {
        return 7;
    }
    if (!y || !target || !h || !w || !m || !v || !metric_sums || in_dim <= 0 || out_dim <= 0) {
        return 1;
    }
    ggml_backend_cuda_context * ctx = qwen35_gdn_cuda_context(backend);
    cudaStream_t stream = ctx->stream();

    const int patch_blocks = (out_dim + PATCH_THREADS - 1) / PATCH_THREADS;
    gdn_patch_kernel<<<patch_blocks, PATCH_THREADS, 0, stream>>>(y, h, w, in_dim, out_dim);
    if (cudaGetLastError() != cudaSuccess) {
        return 2;
    }

    if (lr != 0.0f) {
        const size_t n = (size_t) in_dim * out_dim;
        const int threads = 256;
        const int blocks = (int) ((n + threads - 1) / threads);
        gdn_adam_kernel<<<blocks, threads, 0, stream>>>(w, m, v, h, y, target, in_dim, out_dim, step, lr, grad_clip);
        if (cudaGetLastError() != cudaSuccess) {
            return 4;
        }
    }

    if (!compute_metric) {
        return 0;
    }

    gdn_metric_kernel<<<METRIC_BLOCKS, METRIC_THREADS, 0, stream>>>(y, target, metric_sums, out_dim);
    if (cudaGetLastError() != cudaSuccess) {
        return 3;
    }

    double host[METRIC_BLOCKS * 4];
    if (cudaMemcpyAsync(host, metric_sums, sizeof(host), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return 5;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return 6;
    }

    double dot = 0.0;
    double pp = 0.0;
    double tt = 0.0;
    double mse = 0.0;
    for (int i = 0; i < METRIC_BLOCKS; ++i) {
        dot += host[i * 4 + 0];
        pp += host[i * 4 + 1];
        tt += host[i * 4 + 2];
        mse += host[i * 4 + 3];
    }
    *cos_out = dot / sqrt((pp + 1e-12) * (tt + 1e-12));
    *rel_mse_out = mse / (tt + 1e-12);
    return 0;
}

__device__ static bool anchor_mask_contains_group(const int * top_idx, int n_top, int g) {
    for (int i = 0; i < n_top; ++i) {
        if (top_idx[i] == g) {
            return true;
        }
    }
    return false;
}

__global__ void anchor_mask_patch_probs_kernel(
        float * p,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t s0, int64_t s1, int64_t s2, int64_t s3,
        int group_size, int top_groups, int other_swa) {
    const int q = (int) (blockIdx.x % ne1);
    const int b = (int) (blockIdx.x / ne1);
    const int n_groups = (int) ((ne0 + group_size - 1) / group_size);
    const int n_top = min(top_groups, n_groups);

    extern __shared__ unsigned char smem_raw[];
    float * group_sums = reinterpret_cast<float *>(smem_raw);
    int * top_idx = reinterpret_cast<int *>(group_sums + n_groups);
    float * top_val = reinterpret_cast<float *>(top_idx + n_top);
    float * reduce = top_val + n_top;

    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        group_sums[g] = 0.0f;
    }
    if (threadIdx.x < n_top) {
        top_idx[threadIdx.x] = -1;
        top_val[threadIdx.x] = -1.0f;
    }
    __syncthreads();

    const int64_t base0 = (int64_t) b * s3;
    for (int64_t k = threadIdx.x; k < ne0; k += blockDim.x) {
        const float v = p[base0 + k * s0 + (int64_t) q * s1];
        if (v > 0.0f) {
            atomicAdd(group_sums + (int) (k / group_size), v);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = 0; i < n_top; ++i) {
            float best_v = -1.0f;
            int best_g = -1;
            for (int g = 0; g < n_groups; ++g) {
                bool used = false;
                for (int j = 0; j < i; ++j) {
                    used = used || top_idx[j] == g;
                }
                const float v = group_sums[g];
                if (!used && v > best_v) {
                    best_v = v;
                    best_g = g;
                }
            }
            top_idx[i] = best_g;
            top_val[i] = best_v;
        }
    }
    __syncthreads();

    const int64_t q_abs = ne0 - ne1 + q;
    const int64_t swa_raw_lo = q_abs - other_swa + 1;
    const int64_t swa_lo = other_swa > 0 ? (swa_raw_lo > 0 ? swa_raw_lo : 0) : ne0;

    for (int h = 1; h < ne2; ++h) {
        float local_sum = 0.0f;
        for (int64_t k = threadIdx.x; k < ne0; k += blockDim.x) {
            const int g = (int) (k / group_size);
            const bool in_anchor = anchor_mask_contains_group(top_idx, n_top, g);
            const bool in_swa = other_swa > 0 && k >= swa_lo && k <= q_abs;
            if (in_anchor || in_swa) {
                local_sum += p[base0 + k * s0 + (int64_t) q * s1 + (int64_t) h * s2];
            }
        }

        reduce[threadIdx.x] = local_sum;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                reduce[threadIdx.x] += reduce[threadIdx.x + stride];
            }
            __syncthreads();
        }
        const float denom = reduce[0];
        if (denom <= 0.0f || !isfinite(denom)) {
            continue;
        }
        const float inv = 1.0f / denom;
        for (int64_t k = threadIdx.x; k < ne0; k += blockDim.x) {
            const int g = (int) (k / group_size);
            const bool in_anchor = anchor_mask_contains_group(top_idx, n_top, g);
            const bool in_swa = other_swa > 0 && k >= swa_lo && k <= q_abs;
            float & v = p[base0 + k * s0 + (int64_t) q * s1 + (int64_t) h * s2];
            v = (in_anchor || in_swa) ? v * inv : 0.0f;
        }
        __syncthreads();
    }
}

extern "C" GGML_BACKEND_API int qwen35_anchor_mask_cuda_patch_probs(
        ggml_backend_t backend,
        float * p,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t nb0, int64_t nb1, int64_t nb2, int64_t nb3,
        int group_size, int top_groups, int other_swa) {
    ggml_backend_cuda_context * ctx = qwen35_gdn_cuda_context(backend);
    if (!ctx) {
        return 7;
    }
    if (!p || ne0 <= 0 || ne1 <= 0 || ne2 <= 1 || ne3 <= 0 || group_size <= 0 || top_groups <= 0) {
        return 1;
    }
    if (nb0 % (int64_t) sizeof(float) || nb1 % (int64_t) sizeof(float) ||
            nb2 % (int64_t) sizeof(float) || nb3 % (int64_t) sizeof(float)) {
        return 8;
    }

    top_groups = min(top_groups, 128);
    const int n_groups = (int) ((ne0 + group_size - 1) / group_size);
    const int n_top = min(top_groups, n_groups);
    const size_t smem =
        (size_t) n_groups * sizeof(float) +
        (size_t) n_top * sizeof(int) +
        (size_t) n_top * sizeof(float) +
        (size_t) ANCHOR_MASK_THREADS * sizeof(float);
    const dim3 grid((unsigned int) (ne1 * ne3));
    cudaStream_t stream = ctx->stream();
    anchor_mask_patch_probs_kernel<<<grid, ANCHOR_MASK_THREADS, smem, stream>>>(
            p, ne0, ne1, ne2, ne3,
            nb0 / (int64_t) sizeof(float),
            nb1 / (int64_t) sizeof(float),
            nb2 / (int64_t) sizeof(float),
            nb3 / (int64_t) sizeof(float),
            group_size, top_groups, other_swa);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
