#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// split tensor buffer that splits matrices by rows across multiple devices
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(int main_device, const float * tensor_split);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API bool qwen35_gdn_cuda_is_device_ptr(const void * ptr);
GGML_BACKEND_API int  qwen35_gdn_cuda_alloc_float(float ** ptr, size_t n);
GGML_BACKEND_API int  qwen35_gdn_cuda_alloc_double(double ** ptr, size_t n);
GGML_BACKEND_API void qwen35_gdn_cuda_free(void * ptr);
GGML_BACKEND_API int  qwen35_gdn_cuda_patch_metric_adam(
        ggml_backend_t backend,
        float * y, const float * target, const float * h,
        float * w, float * m, float * v, double * metric_sums,
        int in_dim, int out_dim, int step, float lr, float grad_clip,
        int compute_metric, double * cos_out, double * rel_mse_out);
GGML_BACKEND_API int  qwen35_gdn_cuda_event_record(ggml_backend_t backend, void ** event_ptr);
GGML_BACKEND_API int  qwen35_gdn_cuda_event_wait(ggml_backend_t backend, void * event_ptr);
GGML_BACKEND_API void qwen35_gdn_cuda_event_free(void * event_ptr);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
