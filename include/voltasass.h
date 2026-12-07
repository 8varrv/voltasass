#ifndef VOLTASASS_H
#define VOLTASASS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define VS_ABI_VERSION 1u
#define VS_AUTO_DEVICE (-1)
enum { VS_OK, VS_ERR_INVALID_ARG, VS_ERR_ABI_MISMATCH, VS_ERR_UNSUPPORTED,
       VS_ERR_NO_SM70_DEVICE, VS_ERR_CUDA, VS_ERR_WORKSPACE_TOO_SMALL, VS_ERR_INTERNAL };
enum { VS_FP16=0, VS_FP32=1 };
enum { VS_WEIGHT_BORROWED=0, VS_ROW_MAJOR=0, VS_QUANT_NONE=0 };
typedef struct vs_context vs_context;
typedef struct vs_plan vs_plan;
typedef struct vs_weight vs_weight;
typedef void *vs_stream;

/* Initialize ALL descriptors (including output descriptors) to zero, then set
 * abi_version and struct_size. Larger v1 descriptors are accepted. */
typedef struct {
    uint32_t abi_version, struct_size;
    int32_t device_ordinal; /* VS_AUTO_DEVICE scans for SM 7.0 */
    uint32_t precision_policy; /* 0 = FP32 accumulation */
    void *borrowed_context; /* NULL = retain the device's primary context */
    uint8_t registry_hash[32]; /* 0 = explicit-kernel mode */
} vs_context_desc;
typedef struct {
    uint32_t abi_version, struct_size, dtype, rank;
    uint64_t device_address, dims[4];
    int64_t strides_bytes[4];
} vs_tensor;
typedef struct {
    uint32_t abi_version, struct_size;
    uint64_t size_bytes;
    uint32_t alignment_bytes, reserved;
} vs_workspace;
typedef struct {
    uint32_t abi_version, struct_size;
    uint8_t source_hash[32];
    uint64_t logical_shape[2], physical_shape[2]; /* [N,K] */
    uint32_t dtype, quant_kind, layout_id, layout_version, ownership, reserved;
    uint64_t device_address, size_bytes; /* v1: borrowed contiguous FP16 */
} vs_weight_desc;
typedef struct {
    uint32_t abi_version, struct_size;
    uint64_t m,n,k;
    uint32_t a_dtype,c_dtype;
    int64_t a_stride_bytes,c_stride_bytes; /* contiguous row pitches */
    const vs_weight *weight;
    float alpha,beta;
    uint32_t epilogue,shared_bytes;
    /* PoC explicit kernel registry: complete, trusted native SM70 ELF, read
     * only during plan creation. NULL => no kernel, VS_ERR_UNSUPPORTED.
     * Entry "vs_gemm_v1" takes seven uint64_t: A,W,C,M,N,K,workspace.
     * Caller qualifies the kernel for these shapes, geometry and dtypes. */
    const uint8_t *cubin;
    uint64_t cubin_bytes;
    uint32_t grid[3],block[3];
    uint64_t workspace_bytes; /* nonempty workspace must be 256-byte aligned */
} vs_gemm_desc;
typedef struct {
    uint32_t abi_version, struct_size;
    vs_tensor a,c;
    uint64_t workspace_bytes, request_lengths_address, error_buffer_address;
} vs_bindings;
typedef struct {
    uint32_t abi_version, struct_size;
    int32_t ordinal,sm_major,sm_minor,multiprocessor_count,max_shared_per_sm;
    uint64_t total_mem_bytes;
    char name[256];
} vs_device_info;
/* Resource footprint of the explicit kernel selected at plan creation. */
typedef struct {
    uint32_t abi_version, struct_size;
    uint8_t sha256[32];
    uint32_t reg_count, static_shared_bytes, dynamic_shared_bytes, max_threads_per_block;
} vs_kernel_info;

/* All pointers are valid, aligned, distinct where written, and all handles
 * are live. Borrowed CUDA allocations and contexts remain caller-owned.
 * Keep handles, stream, input, output and workspace live until stream/event
 * completion. For captured calls, keep those resources live through the last
 * graph replay's completion. No destroy call performs an explicit synchronization. */
int32_t vs_context_create(const vs_context_desc *, vs_context **out);
int32_t vs_context_get_device_info(const vs_context *, vs_device_info *out);
/* Writes 1 if the driver's graph capture, instantiate and replay APIs resolved. */
int32_t vs_context_supports_graphs(const vs_context *, uint32_t *out);
int32_t vs_weight_create(vs_context *, const vs_weight_desc *, vs_weight **out);
int32_t vs_plan_create(vs_context *, const vs_gemm_desc *, vs_plan **out);
int32_t vs_plan_workspace(const vs_plan *, vs_workspace *out);
int32_t vs_plan_get_kernel_info(const vs_plan *, vs_kernel_info *out);
int32_t vs_execute_async(const vs_plan *, const vs_bindings *, uint64_t workspace_address, vs_stream);
int32_t vs_plan_destroy(vs_plan *);
int32_t vs_weight_destroy(vs_weight *);
int32_t vs_context_destroy(vs_context *);
#ifdef __cplusplus
}
#endif
#endif
