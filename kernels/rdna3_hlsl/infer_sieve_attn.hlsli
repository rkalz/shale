/* RDNA 3 sparse-KV gather Flash-Attention kernel for SIEVE (arXiv:2612.40324).
 * Reads sorted uint active_pos[kvh * active_stride + i] from t3 and computes
 * online Flash-softmax over FP32 (0), FP16 (1), or INT8 (2) KV caches.
 * Matches kernels/rdna3_infer.hlsl register/buffer conventions:
 *   p0 = n_heads, p1 = n_kv, p2 = hd, p3 = n_active, p4 = kv_type
 *   p5 = active_stride, p6 = asuint(1.0f / sqrt(hd)), p7 = scale_off_bytes
 *   t0 = q [n_heads, hd], t1 = k_cache, t2 = v_cache, t3 = active_pos [n_kv, active_stride]
 *   u0 = out [n_heads, hd] */

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gqa_attn_sieve_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint n_heads = p0, n_kv = p1, hd = p2, n_active = p3, kv_type = p4;
    uint active_stride = p5;
    float scale = asfloat(p6);
    uint scale_off_bytes = p7;
    uint h = gpid.x;
    if (h >= n_heads || n_active == 0u) return;
    uint tid = gtid.x;
    uint kv_mul = max(1u, n_heads / max(1u, n_kv));
    uint kvh = h / kv_mul;
    uint kv_dim = n_kv * hd;
    uint q_base = h * hd;
    uint a_base = kvh * active_stride;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint s = 0u; s < n_active; s++) {
        uint t = t3.Load((a_base + s) << 2);
        uint slot = t * kv_dim + kvh * hd;
        float ksc = 1.0f, vsc = 1.0f;
        if (kv_type == 2u) {
            uint soff = scale_off_bytes + ((t * n_kv + kvh) << 2);
            ksc = asfloat(t1.Load(soff));
            vsc = asfloat(t2.Load(soff));
        }
        float dot_v = 0.0f;
        for (uint i = tid; i < hd; i += 64u) {
            float qv = asfloat(t0.Load((q_base + i) << 2));
            float kv = 0.0f;
            if (kv_type == 0u) kv = asfloat(t1.Load((slot + i) << 2));
            else if (kv_type == 1u) kv = read_f16_buf(t1, slot + i);
            else {
                uint pk = t1.Load((slot + i) & ~3u);
                int sh = (int)((i & 3u) << 3);
                int q8 = (int)((int)(pk << (24 - sh)) >> 24);
                kv = (float)q8 * ksc;
            }
            dot_v += qv * kv;
        }
        float score = wg_sum(dot_v, tid, 64u) * scale;
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = l_i * alpha + beta;
        uint k_idx = 0u;
        for (uint i = tid; i < hd && k_idx < 4u; i += 64u, k_idx++) {
            float vv = 0.0f;
            if (kv_type == 0u) vv = asfloat(t2.Load((slot + i) << 2));
            else if (kv_type == 1u) vv = read_f16_buf(t2, slot + i);
            else {
                uint pv = t2.Load((slot + i) & ~3u);
                int sh = (int)((i & 3u) << 3);
                int q8 = (int)((int)(pv << (24 - sh)) >> 24);
                vv = (float)q8 * vsc;
            }
            o_acc[k_idx] = o_acc[k_idx] * alpha + beta * vv;
        }
        m_i = m_new;
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint k_idx = 0u;
    for (uint i = tid; i < hd && k_idx < 4u; i += 64u, k_idx++) {
        u0.Store((q_base + i) << 2, asuint(o_acc[k_idx] * inv_l));
    }
}
