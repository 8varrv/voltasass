/* Native consumer check: compile as C17, link to the Rust cdylib and run. */
#include "../../../include/voltasass.h"
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#define CHECK_LAYOUT(T, bytes, field, off) \
    _Static_assert(sizeof(T) == bytes && _Alignof(T) == 8 && \
                   offsetof(T, field) == off, "ABI layout: " #T)
CHECK_LAYOUT(vs_context_desc, 56, borrowed_context, 16);
CHECK_LAYOUT(vs_device_info, 296, name, 40);
CHECK_LAYOUT(vs_tensor, 88, strides_bytes, 56);
CHECK_LAYOUT(vs_workspace, 24, size_bytes, 8);
CHECK_LAYOUT(vs_weight_desc, 112, device_address, 96);
CHECK_LAYOUT(vs_gemm_desc, 128, workspace_bytes, 120);
CHECK_LAYOUT(vs_bindings, 208, workspace_bytes, 184);
_Static_assert(sizeof(vs_kernel_info) == 56 && offsetof(vs_kernel_info, reg_count) == 40,
               "ABI layout: vs_kernel_info");

int main(void) {
    vs_context_desc desc = {VS_ABI_VERSION, sizeof(desc), VS_AUTO_DEVICE};
    vs_context *ctx = NULL;
    if (vs_context_create(&desc, &ctx) != VS_OK) return 1;
    vs_device_info info = {VS_ABI_VERSION, sizeof(info)};
    int ok = vs_context_get_device_info(ctx, &info) == VS_OK &&
             info.sm_major == 7 && info.sm_minor == 0 && strstr(info.name, "V100");
    uint32_t supports_graphs = 0;
    ok = ok && vs_context_supports_graphs(ctx, &supports_graphs) == VS_OK && supports_graphs == 1;
    if (ok) printf("C17 DLL query: %s, ordinal %d, %llu bytes, graphs supported\n", info.name,
                   info.ordinal, (unsigned long long)info.total_mem_bytes);
    return vs_context_destroy(ctx) == VS_OK && ok ? 0 : 1;
}
