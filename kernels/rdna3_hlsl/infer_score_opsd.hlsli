/* Shale Desktop D3D12 SM 6.6: Teacher-forced logprob + normalized entropy scorer.
 * One 256-thread group per token avoids 128 KB logit readback and CPU expf() loops.
 * Output buffer u0 stores 2 floats (8 bytes) per slot: [logprob, h_norm].
 * Root constants: p0=V, p1=target_tok, p2=out_slot, p3=want_h.
 */

groupshared float g_sc_a[256];
groupshared float g_sc_b[256];

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void score_tok_lp_ent_rdna3(uint3 gtid : SV_GroupThreadID) {
    uint V = p0;
    uint target_tok = p1;
    uint out_slot = p2;
    uint want_h = p3;
    uint tid = gtid.x;

    float lm = -1e30f;
    for (uint i = tid; i < V; i += 256u) {
        float v = asfloat(t0.Load(i << 2));
        if (v > lm) lm = v;
    }
    g_sc_a[tid] = lm;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && g_sc_a[tid + s] > g_sc_a[tid]) g_sc_a[tid] = g_sc_a[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float max_v = g_sc_a[0];
    GroupMemoryBarrierWithGroupSync();

    float sum_e = 0.0f;
    float sum_de = 0.0f;
    for (uint i = tid; i < V; i += 256u) {
        float d = asfloat(t0.Load(i << 2)) - max_v;
        float e = exp(d);
        sum_e += e;
        if (want_h != 0u) sum_de += d * e;
    }
    g_sc_a[tid] = sum_e;
    g_sc_b[tid] = sum_de;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            g_sc_a[tid] += g_sc_a[tid + s];
            g_sc_b[tid] += g_sc_b[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        float tot_e = max(g_sc_a[0], 1e-30f);
        float log_z = log(tot_e);
        uint safe_t = (target_tok < V) ? target_tok : 0u;
        float lp = (asfloat(t0.Load(safe_t << 2)) - max_v) - log_z;
        float hn = 0.0f;
        if (want_h != 0u && V > 1u) {
            float h = log_z - (g_sc_b[0] / tot_e);
            hn = clamp(h / log((float)V), 0.0f, 1.0f);
        }
        u0.Store((out_slot * 2u) << 2, asuint(lp));
        u0.Store((out_slot * 2u + 1u) << 2, asuint(hn));
    }
}
