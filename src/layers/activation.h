#ifndef SIL_LAYER_ACTIVATION_H
#define SIL_LAYER_ACTIVATION_H

#include <math.h>
#include <stdint.h>

/* Standard SwiGLU elementwise gate * up (for external open-weight GGUF compatibility) */
static inline void sil_layer_silu_mul_inplace(float* gate_io, const float* up, int32_t n) {
    for (int32_t i = 0; i < n; i++) {
        float g = gate_io[i];
        gate_io[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

#endif
