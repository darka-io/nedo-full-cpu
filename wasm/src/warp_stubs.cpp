// The few Warp runtime symbols that bvh.cpp/mesh.cpp need, without the rest of warp.cpp (CUDA, contexts, APIC).
#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#include "warp.h"
#include "apic.h"
#include "apic_internal.h"

void* wp_alloc_host(size_t s, const char*) { return malloc(s); }
void wp_free_host(void* p) { free(p); }

// half precision bits, for the non-_Float16 path the wasm32 header patch selects (unused by NeDO kernels)
uint16_t wp_float_to_half_bits(float) { abort(); }
float wp_half_bits_to_float(uint16_t) { abort(); }

// API capture (CPU graph recording) is never active here
APICState* wp_apic_get_recording_state() { return nullptr; }
void apic_record_bvh_refit(APICState*, uint64_t) {}
void apic_record_bvh_rebuild(APICState*, uint64_t, int32_t) {}

namespace wp {
void set_error_string(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
}
// cuBQL is not built (only the SAH constructor is used, as Warp does for CPU meshes)
void cubql_bvh_create_host(vec3*, vec3*, int, int, BVH&) { set_error_string("cuBQL not available"); }
void cubql_bvh_rebuild_host(BVH&) { set_error_string("cuBQL not available"); }
}  // namespace wp
