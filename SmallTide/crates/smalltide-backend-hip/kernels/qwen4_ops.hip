// SmallTide RDNA 4 (gfx1201 / RX 9070 XT 16 GB) Qwen4-35B-A3B HIP Kernels.
// 1:1 Wave32 port of `crates/smalltide-backend-cuda/kernels/qwen4_ops.cuh`.

#pragma once

// =================================================================================================
// 1. Grouped Zero-Centered RMSNorm (`Qwen4MoeTextRMSNorm`: `norm(x) * (1.0 + weight)`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_rmsnorm_1plus_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t rows,
    uint32_t groups,
    uint32_t group_size,
    uint32_t weight_per_group,
    float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || g >= groups) return;

    size_t base = (static_cast<size_t>(r) * groups + g) * group_size;
    const float* xr = x + base;
    float* orow = out + base;
    const float* wr = weight + (weight_per_group ? static_cast<size_t>(g) * group_size : 0u);

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t n_warps = blockDim.x >> 5;

    float sq = 0.0f;
    if ((group_size & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        uint32_t n4 = group_size >> 2;
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (uint32_t i = tid; i < group_size; i += blockDim.x) {
            float v = xr[i];
            sq = fmaf(v, v, sq);
        }
    }

    __shared__ float s_warp[32];
    __shared__ float s_inv;
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    if ((group_size & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        float4* o4 = reinterpret_cast<float4*>(orow);
        uint32_t n4 = group_size >> 2;
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 w = w4[i];
            o4[i] = make_float4(
                v.x * inv * (1.0f + w.x),
                v.y * inv * (1.0f + w.y),
                v.z * inv * (1.0f + w.z),
                v.w * inv * (1.0f + w.w)
            );
        }
    } else {
        for (uint32_t i = tid; i < group_size; i += blockDim.x) {
            orow[i] = xr[i] * inv * (1.0f + wr[i]);
        }
    }
}

// =================================================================================================
// 2. 4-Stream Hyper-Connections (`Qwen4MoeTextGatedResidual`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_repeat_hc_f32(
    float* __restrict__ out,
    const float* __restrict__ emb,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;
    float4 v = reinterpret_cast<const float4*>(emb + static_cast<size_t>(r) * hidden)[d4];
    float4* dst = reinterpret_cast<float4*>(out + static_cast<size_t>(r) * hc_count * hidden);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        dst[static_cast<size_t>(s) * h4 + d4] = v;
    }
}

extern "C" __global__ void smalltide_qwen4_scale_silu_f32(
    float* __restrict__ x,
    float scale,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale;
    x[i] = v / (1.0f + expf(-v));
}

extern "C" __global__ void smalltide_qwen4_hc_mix_reduce_f32(
    float* __restrict__ out,
    const float* __restrict__ w_up,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;

    const float4* wu = reinterpret_cast<const float4*>(w_up + static_cast<size_t>(r) * hc_count * hidden);
    const float4* hn = reinterpret_cast<const float4*>(h_norm + static_cast<size_t>(r) * hc_count * hidden);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        size_t off = static_cast<size_t>(s) * h4 + d4;
        float4 u = wu[off];
        float4 h = hn[off];
        acc.x = fmaf(sigmoid_f32(u.x), h.x, acc.x);
        acc.y = fmaf(sigmoid_f32(u.y), h.y, acc.y);
        acc.z = fmaf(sigmoid_f32(u.z), h.z, acc.z);
        acc.w = fmaf(sigmoid_f32(u.w), h.w, acc.w);
    }
    float inv_c = 1.0f / static_cast<float>(hc_count);
    reinterpret_cast<float4*>(out + static_cast<size_t>(r) * hidden)[d4] =
        make_float4(acc.x * inv_c, acc.y * inv_c, acc.z * inv_c, acc.w * inv_c);
}

extern "C" __global__ void smalltide_qwen4_hc_inject_f32(
    float* __restrict__ hyper,
    const float* __restrict__ y,
    const float* __restrict__ inj_raw,
    float* __restrict__ h_norm_out,
    const float* __restrict__ norm_w,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden,
    float eps
) {
    uint32_t s = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || s >= hc_count) return;

    uint32_t tid = threadIdx.x;
    uint32_t h4 = hidden >> 2;
    float inv_c = 1.0f / static_cast<float>(hc_count);
    float w = 2.0f * sigmoid_f32(inj_raw[static_cast<size_t>(r) * 16u + s] * inv_c);
    bool has_sh = (shared_out != nullptr);
    float sh_g = has_sh ? sigmoid_f32(shared_gate[static_cast<size_t>(r) * 16u]) : 0.0f;

    const float4* yp = reinterpret_cast<const float4*>(y + static_cast<size_t>(r) * hidden);
    const float4* sp = has_sh ? reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(r) * hidden) : nullptr;
    float4* hp = reinterpret_cast<float4*>(hyper + (static_cast<size_t>(r) * hc_count + s) * hidden);

    if (h_norm_out == nullptr) {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = yp[i];
            if (has_sh) {
                float4 sv = sp[i];
                yv.x = fmaf(sh_g, sv.x, yv.x);
                yv.y = fmaf(sh_g, sv.y, yv.y);
                yv.z = fmaf(sh_g, sv.z, yv.z);
                yv.w = fmaf(sh_g, sv.w, yv.w);
            }
            float4 hv = hp[i];
            hp[i] = make_float4(
                fmaf(w, yv.x, hv.x),
                fmaf(w, yv.y, hv.y),
                fmaf(w, yv.z, hv.z),
                fmaf(w, yv.w, hv.w)
            );
        }
        return;
    }

    float sq = 0.0f;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h4 == 512u) {
        float4 y0 = yp[tid], h0 = hp[tid];
        float4 y1 = yp[tid + 256u], h1 = hp[tid + 256u];
        if (has_sh) {
            float4 s0 = sp[tid], s1 = sp[tid + 256u];
            y0.x = fmaf(sh_g, s0.x, y0.x); y0.y = fmaf(sh_g, s0.y, y0.y);
            y0.z = fmaf(sh_g, s0.z, y0.z); y0.w = fmaf(sh_g, s0.w, y0.w);
            y1.x = fmaf(sh_g, s1.x, y1.x); y1.y = fmaf(sh_g, s1.y, y1.y);
            y1.z = fmaf(sh_g, s1.z, y1.z); y1.w = fmaf(sh_g, s1.w, y1.w);
        }
        r0 = make_float4(fmaf(w, y0.x, h0.x), fmaf(w, y0.y, h0.y), fmaf(w, y0.z, h0.z), fmaf(w, y0.w, h0.w));
        hp[tid] = r0;
        r1 = make_float4(fmaf(w, y1.x, h1.x), fmaf(w, y1.y, h1.y), fmaf(w, y1.z, h1.z), fmaf(w, y1.w, h1.w));
        hp[tid + 256u] = r1;
        sq = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)));
        sq = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq))));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = yp[i], hv = hp[i];
            if (has_sh) {
                float4 sv = sp[i];
                yv.x = fmaf(sh_g, sv.x, yv.x);
                yv.y = fmaf(sh_g, sv.y, yv.y);
                yv.z = fmaf(sh_g, sv.z, yv.z);
                yv.w = fmaf(sh_g, sv.w, yv.w);
            }
            float4 nv = make_float4(fmaf(w, yv.x, hv.x), fmaf(w, yv.y, hv.y), fmaf(w, yv.z, hv.z), fmaf(w, yv.w, hv.w));
            hp[i] = nv;
            sq = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, sq))));
        }
    }

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    const float4* wp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(s) * hidden);
    float4* op = reinterpret_cast<float4*>(h_norm_out + (static_cast<size_t>(r) * hc_count + s) * hidden);
    if (h4 == 512u) {
        float4 w0 = wp[tid];
        op[tid] = make_float4(r0.x * inv * (1.0f + w0.x), r0.y * inv * (1.0f + w0.y), r0.z * inv * (1.0f + w0.z), r0.w * inv * (1.0f + w0.w));
        float4 w1 = wp[tid + 256u];
        op[tid + 256u] = make_float4(r1.x * inv * (1.0f + w1.x), r1.y * inv * (1.0f + w1.y), r1.z * inv * (1.0f + w1.z), r1.w * inv * (1.0f + w1.w));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 hv = hp[i], wv = wp[i];
            op[i] = make_float4(hv.x * inv * (1.0f + wv.x), hv.y * inv * (1.0f + wv.y), hv.z * inv * (1.0f + wv.z), hv.w * inv * (1.0f + wv.w));
        }
    }
}

// =================================================================================================
// 3. PLE Layer Gating & Dilated Depthwise Causal Conv1d (`k=4, dilation=3`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_ple_gate_f32(
    float* __restrict__ gv_out,
    const float* __restrict__ key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t s = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || s >= hc_count) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t n_warps = blockDim.x >> 5;
    uint32_t h4 = hidden >> 2;

    size_t hs_off = (static_cast<size_t>(r) * hc_count + s) * hidden;
    const float4* k4 = reinterpret_cast<const float4*>(key_normed + hs_off);
    const float4* q4 = reinterpret_cast<const float4*>(query_normed + hs_off);

    float acc = 0.0f;
    for (uint32_t i = tid; i < h4; i += blockDim.x) {
        float4 kv = k4[i];
        float4 qv = q4[i];
        acc = fmaf(kv.x, qv.x, fmaf(kv.y, qv.y, fmaf(kv.z, qv.z, fmaf(kv.w, qv.w, acc))));
    }

    __shared__ float s_warp[32];
    __shared__ float s_sig;
    acc = wave32_sum(acc);
    if (lane == 0u) s_warp[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) {
            float raw = tot * rsqrtf(static_cast<float>(hidden));
            float sgn = (raw > 0.0f) ? 1.0f : ((raw < 0.0f) ? -1.0f : 0.0f);
            float g = sqrtf(fmaxf(fabsf(raw), 1e-6f)) * sgn;
            s_sig = sigmoid_f32(g);
        }
    }
    __syncthreads();
    float sig = s_sig;

    const float4* v4 = reinterpret_cast<const float4*>(value + static_cast<size_t>(r) * hidden);
    float4* o4 = reinterpret_cast<float4*>(gv_out + hs_off);
    for (uint32_t i = tid; i < h4; i += blockDim.x) {
        float4 vv = v4[i];
        o4[i] = make_float4(vv.x * sig, vv.y * sig, vv.z * sig, vv.w * sig);
    }
}

extern "C" __global__ void smalltide_qwen4_ple_conv_add_f32(
    float* __restrict__ hyper,
    float* __restrict__ state,
    const float* __restrict__ gv,
    const float* __restrict__ gv_norm,
    const float* __restrict__ weight,
    float* __restrict__ hist,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;

    float s[9];
    #pragma unroll
    for (uint32_t i = 0u; i < 9u; ++i) {
        s[i] = state[static_cast<size_t>(i) * dim + c];
        if (hist != nullptr) hist[static_cast<size_t>(i) * dim + c] = s[i];
    }

    float4 w = reinterpret_cast<const float4*>(weight)[c];
    for (uint32_t r = 0u; r < rows; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xn = gv_norm[off];
        if (hist != nullptr) hist[static_cast<size_t>(9u + r) * dim + c] = xn;
        float y = fmaf(s[0], w.x, fmaf(s[3], w.y, fmaf(s[6], w.z, xn * w.w)));
        float sy = y / (1.0f + expf(-y));
        hyper[off] += gv[off] + sy;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) s[i] = s[i + 1u];
        s[8] = xn;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 9u; ++i) {
        state[static_cast<size_t>(i) * dim + c] = s[i];
    }
}

// =================================================================================================
// 4. Gated DeltaNet (GDN): Causal Conv1d+SiLU, Gate, Zero-Barrier Wave32 Recurrence, RMSNormGated
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_f32(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ hist,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;

    float s0 = state[0u * dim + c];
    float s1 = state[1u * dim + c];
    float s2 = state[2u * dim + c];
    if (hist != nullptr) {
        hist[0u * dim + c] = s0;
        hist[1u * dim + c] = s1;
        hist[2u * dim + c] = s2;
    }
    float4 w = reinterpret_cast<const float4*>(weight)[c];

    for (uint32_t r = 0u; r < rows; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xv = x[off];
        if (hist != nullptr) hist[static_cast<size_t>(3u + r) * dim + c] = xv;
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out[off] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    state[0u * dim + c] = s0;
    state[1u * dim + c] = s1;
    state[2u * dim + c] = s2;
}

extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_prefill_f32(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r0 = blockIdx.y * 64u;
    if (c >= dim || r0 >= rows) return;
    uint32_t r_end = min(rows, r0 + 64u);

    float s0, s1, s2;
    if (r0 == 0u) {
        s0 = state[0u * dim + c];
        s1 = state[1u * dim + c];
        s2 = state[2u * dim + c];
    } else {
        s0 = x[static_cast<size_t>(r0 - 3u) * dim + c];
        s1 = x[static_cast<size_t>(r0 - 2u) * dim + c];
        s2 = x[static_cast<size_t>(r0 - 1u) * dim + c];
    }
    float4 w = reinterpret_cast<const float4*>(weight)[c];

    for (uint32_t r = r0; r < r_end; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xv = x[off];
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out[off] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    if (r_end == rows) {
        state[0u * dim + c] = s0;
        state[1u * dim + c] = s1;
        state[2u * dim + c] = s2;
    }
}

extern "C" __global__ void smalltide_qwen4_gdn_gate_f32(
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * num_v_heads;
    if (idx >= total) return;
    uint32_t h = idx % num_v_heads;
    float a = a_raw[idx] + dt_bias[h];
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    g_out[idx] = -expf(a_log[h]) * sp;
    beta_out[idx] = sigmoid_f32(b_raw[idx]);
}

extern "C" __global__ void smalltide_qwen4_gdn_recurrent_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t hv = blockIdx.x;
    uint32_t v_blk = blockIdx.y;
    if (hv >= num_v_heads) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = v_blk * 16u + warp * 4u;
    uint32_t hk = hv / (num_v_heads / num_k_heads);

    const uint32_t key_dim = num_k_heads * 128u;
    const uint32_t val_dim = num_v_heads * 128u;
    const uint32_t qkv_stride = 2u * key_dim + val_dim;

    size_t s_head_base = static_cast<size_t>(hv) * 128u * 32u;
    const float4* sin4 = reinterpret_cast<const float4*>(state_in) + s_head_base;
    float4 s0 = sin4[static_cast<size_t>(v0 + 0u) * 32u + lane];
    float4 s1 = sin4[static_cast<size_t>(v0 + 1u) * 32u + lane];
    float4 s2 = sin4[static_cast<size_t>(v0 + 2u) * 32u + lane];
    float4 s3 = sin4[static_cast<size_t>(v0 + 3u) * 32u + lane];

    const float inv_sqrt_d = 0.08838834764831845f;
    const float LOG2E = 1.4426950408889634f;

    for (uint32_t t = 0u; t < rows; ++t) {
        const float* row_ptr = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        float4 qv = reinterpret_cast<const float4*>(row_ptr + static_cast<size_t>(hk) * 128u)[lane];
        float4 kv = reinterpret_cast<const float4*>(row_ptr + key_dim + static_cast<size_t>(hk) * 128u)[lane];

        float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
        float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        float q_inv = rsqrtf(wave32_sum(qsq) + 1e-6f) * inv_sqrt_d;
        float k_inv = rsqrtf(wave32_sum(ksq) + 1e-6f);
        qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        float decay = exp2f(g[static_cast<size_t>(t) * num_v_heads + hv] * LOG2E);
        float bt = beta[static_cast<size_t>(t) * num_v_heads + hv];
        float4 vv = *reinterpret_cast<const float4*>(row_ptr + 2u * key_dim + static_cast<size_t>(hv) * 128u + v0);

        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        float m0 = wave32_sum(fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w))));
        float m1 = wave32_sum(fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w))));
        float m2 = wave32_sum(fmaf(s2.x, kv.x, fmaf(s2.y, kv.y, fmaf(s2.z, kv.z, s2.w * kv.w))));
        float m3 = wave32_sum(fmaf(s3.x, kv.x, fmaf(s3.y, kv.y, fmaf(s3.z, kv.z, s3.w * kv.w))));

        float d0 = (vv.x - m0) * bt;
        float d1 = (vv.y - m1) * bt;
        float d2 = (vv.z - m2) * bt;
        float d3 = (vv.w - m3) * bt;

        s0.x = fmaf(kv.x, d0, s0.x); s0.y = fmaf(kv.y, d0, s0.y); s0.z = fmaf(kv.z, d0, s0.z); s0.w = fmaf(kv.w, d0, s0.w);
        s1.x = fmaf(kv.x, d1, s1.x); s1.y = fmaf(kv.y, d1, s1.y); s1.z = fmaf(kv.z, d1, s1.z); s1.w = fmaf(kv.w, d1, s1.w);
        s2.x = fmaf(kv.x, d2, s2.x); s2.y = fmaf(kv.y, d2, s2.y); s2.z = fmaf(kv.z, d2, s2.z); s2.w = fmaf(kv.w, d2, s2.w);
        s3.x = fmaf(kv.x, d3, s3.x); s3.y = fmaf(kv.y, d3, s3.y); s3.z = fmaf(kv.z, d3, s3.z); s3.w = fmaf(kv.w, d3, s3.w);

        float o0 = wave32_sum(fmaf(s0.x, qv.x, fmaf(s0.y, qv.y, fmaf(s0.z, qv.z, s0.w * qv.w))));
        float o1 = wave32_sum(fmaf(s1.x, qv.x, fmaf(s1.y, qv.y, fmaf(s1.z, qv.z, s1.w * qv.w))));
        float o2 = wave32_sum(fmaf(s2.x, qv.x, fmaf(s2.y, qv.y, fmaf(s2.z, qv.z, s2.w * qv.w))));
        float o3 = wave32_sum(fmaf(s3.x, qv.x, fmaf(s3.y, qv.y, fmaf(s3.z, qv.z, s3.w * qv.w))));

        if (lane == 0u) {
            float* op = out + (static_cast<size_t>(t) * num_v_heads + hv) * 128u + v0;
            *reinterpret_cast<float4*>(op) = make_float4(o0, o1, o2, o3);
        }
    }

    float4* sout4 = reinterpret_cast<float4*>(state_out) + s_head_base;
    sout4[static_cast<size_t>(v0 + 0u) * 32u + lane] = s0;
    sout4[static_cast<size_t>(v0 + 1u) * 32u + lane] = s1;
    sout4[static_cast<size_t>(v0 + 2u) * 32u + lane] = s2;
    sout4[static_cast<size_t>(v0 + 3u) * 32u + lane] = s3;
}

// ---------------------------------------------------------------------------
// Chunkwise Parallel WY-Representation Gated DeltaNet (C = 32) on RDNA 4 FP16 WMMA!
// Exact mathematical identity of `smalltide_qwen4_gdn_recurrent_f32`:
//   Kernel 1 (parallel over all chunks): L2-norm Q/K, solve (I + A)^{-1} in LDS, emit W, U, Q_sc, K_sc_T, P_causal, g_end.
//   Kernel 2 (register-resident S[128,16], ZERO LDS, ZERO barriers): 51 WMMAs per 32-token chunk!
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_qwen4_gdn_chunk_prep_f32(
    _Float16* __restrict__ W_buf,      // [num_v_heads * n_chunks, 32, 128]
    _Float16* __restrict__ Q_buf,      // [num_v_heads * n_chunks, 32, 128]
    _Float16* __restrict__ KT_buf,     // [num_v_heads * n_chunks, 128, 32]
    float* __restrict__ U_buf,         // [num_v_heads * n_chunks, 32, 128]
    _Float16* __restrict__ P_buf,      // [num_v_heads * n_chunks, 32, 32]
    float* __restrict__ g_end_buf,     // [num_v_heads * n_chunks]
    const float* __restrict__ qkv_conv,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t rows,
    uint32_t n_chunks
) {
    uint32_t hv = blockIdx.x;
    uint32_t c = blockIdx.y;
    if (hv >= num_v_heads || c >= n_chunks) return;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t nl = lane & 15u;
    uint32_t half_ = lane >> 4;
    uint32_t hk = hv / (num_v_heads / num_k_heads);
    const uint32_t key_dim = num_k_heads * 128u;
    const uint32_t val_dim = num_v_heads * 128u;
    const uint32_t qkv_stride = 2u * key_dim + val_dim;
    const float inv_sqrt_d = 0.08838834764831845f;
    const float LOG2E = 1.4426950408889634f;

    uint32_t t0 = c * 32u;
    uint32_t L = (t0 + 32u <= rows) ? 32u : (rows - t0);
    size_t c_idx = static_cast<size_t>(hv) * n_chunks + c;

    // Compact 32 KB LDS (zero register spills!):
    // Phase 1-2: `s_k[32][128]` (f16, 8 KB) + `u_mem.q[32][128]` (f16, 8 KB) + `s_m[32][32]` (4 KB) + `s_inv[32][32]` (4 KB)
    // Phase 4:   `s_k[32][128]` holds `bk` (f16, 8 KB) + `u_mem.bv[32][128]` (f32, 16 KB) + `s_inv[32][32]` (4 KB)
    __shared__ __align__(16) _Float16 s_k[32][128];
    __shared__ __align__(16) union {
        _Float16 q[32][128];
        float bv[32][128];
    } u_mem;
    __shared__ float s_m[32][32];
    __shared__ float s_inv[32][32];
    __shared__ float s_G[32];
    __shared__ float s_b[32];

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < L; ++t) {
            acc += g[static_cast<size_t>(t0 + t) * num_v_heads + hv];
            s_G[t] = acc;
            s_b[t] = beta[static_cast<size_t>(t0 + t) * num_v_heads + hv];
        }
        for (uint32_t t = L; t < 32u; ++t) {
            s_G[t] = acc;
            s_b[t] = 0.0f;
        }
        g_end_buf[c_idx] = exp2f(acc * LOG2E);
    }
    __syncthreads();

    float g_last = s_G[L - 1u];
    _Float16* q_out = Q_buf + c_idx * 4096u;
    _Float16* kt_out = KT_buf + c_idx * 4096u;

    // 1. Load & L2-normalize Q, K into FP16 LDS, AND immediately emit Q_buf & KT_buf!
    for (uint32_t t = wid; t < 32u; t += 4u) {
        if (t < L) {
            const float* row_ptr = qkv_conv + static_cast<size_t>(t0 + t) * qkv_stride;
            float4 qv = reinterpret_cast<const float4*>(row_ptr + static_cast<size_t>(hk) * 128u)[lane];
            float4 kv = reinterpret_cast<const float4*>(row_ptr + key_dim + static_cast<size_t>(hk) * 128u)[lane];
            float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
            float q_inv = rsqrtf(wave32_sum(qsq) + 1e-6f) * inv_sqrt_d;
            float k_inv = rsqrtf(wave32_sum(ksq) + 1e-6f);
            float q0 = qv.x * q_inv, q1 = qv.y * q_inv, q2 = qv.z * q_inv, q3 = qv.w * q_inv;
            float k0 = kv.x * k_inv, k1 = kv.y * k_inv, k2 = kv.z * k_inv, k3 = kv.w * k_inv;

            _Float16 qh[4] = { (_Float16)q0, (_Float16)q1, (_Float16)q2, (_Float16)q3 };
            _Float16 kh[4] = { (_Float16)k0, (_Float16)k1, (_Float16)k2, (_Float16)k3 };
            uint2 qpk, kpk;
            __builtin_memcpy(&qpk, qh, sizeof(qpk));
            __builtin_memcpy(&kpk, kh, sizeof(kpk));
            *reinterpret_cast<uint2*>(&u_mem.q[t][lane * 4u]) = qpk;
            *reinterpret_cast<uint2*>(&s_k[t][lane * 4u]) = kpk;

            float eq = exp2f(s_G[t] * LOG2E);
            _Float16 qsh[4] = { (_Float16)(q0 * eq), (_Float16)(q1 * eq), (_Float16)(q2 * eq), (_Float16)(q3 * eq) };
            uint2 qspk;
            __builtin_memcpy(&qspk, qsh, sizeof(qspk));
            *reinterpret_cast<uint2*>(&q_out[t * 128u + lane * 4u]) = qspk;

            float ek = exp2f((g_last - s_G[t]) * LOG2E);
            uint32_t d0 = lane * 4u;
            kt_out[(d0 + 0u) * 32u + t] = (_Float16)(k0 * ek);
            kt_out[(d0 + 1u) * 32u + t] = (_Float16)(k1 * ek);
            kt_out[(d0 + 2u) * 32u + t] = (_Float16)(k2 * ek);
            kt_out[(d0 + 3u) * 32u + t] = (_Float16)(k3 * ek);
        } else {
            *reinterpret_cast<uint2*>(&u_mem.q[t][lane * 4u]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_k[t][lane * 4u]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&q_out[t * 128u + lane * 4u]) = make_uint2(0u, 0u);
            uint32_t d0 = lane * 4u;
            kt_out[(d0 + 0u) * 32u + t] = (_Float16)0.0f;
            kt_out[(d0 + 1u) * 32u + t] = (_Float16)0.0f;
            kt_out[(d0 + 2u) * 32u + t] = (_Float16)0.0f;
            kt_out[(d0 + 3u) * 32u + t] = (_Float16)0.0f;
        }
    }
    __syncthreads();

    // 2. Compute 32x32 `P_causal = Q @ K^T` and `A = K @ K^T` on RDNA 4 FP16 WMMA!
    //    4 warps = 4 quadrants `(qi, kj) in {0,1} x {0,1}` (note quadrant (0,1) is strictly upper -> zero!).
    _Float16* p_out = P_buf + c_idx * 1024u;
    uint32_t qi = (wid >> 1) * 16u;
    uint32_t kj = (wid & 1u) * 16u;
    if (qi < kj) {
        // Strictly upper quadrant (qi=0, kj=16): both P and A are 0!
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = qi + half_ * 8u + i;
            uint32_t col = kj + nl;
            p_out[r * 32u + col] = (_Float16)0.0f;
            s_m[r][col] = 0.0f;
        }
    } else {
        st_float8 pqk = {}, akk = {};
        #pragma unroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            uint32_t d_off = kt * 16u + half_ * 8u;
            st_half8 qa, ka, kb;
            uint4 vq = *reinterpret_cast<const uint4*>(&u_mem.q[qi + nl][d_off]);
            uint4 vka = *reinterpret_cast<const uint4*>(&s_k[qi + nl][d_off]);
            uint4 vkb = *reinterpret_cast<const uint4*>(&s_k[kj + nl][d_off]);
            __builtin_memcpy(&qa, &vq, sizeof(qa));
            __builtin_memcpy(&ka, &vka, sizeof(ka));
            __builtin_memcpy(&kb, &vkb, sizeof(kb));
            pqk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, kb, pqk);
            akk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka, kb, akk);
        }
        uint32_t col = kj + nl;
        float g_col = s_G[col];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = qi + half_ * 8u + i;
            if (r < L && col <= r) {
                float dec = exp2f((s_G[r] - g_col) * LOG2E);
                p_out[r * 32u + col] = (_Float16)(dec * pqk[i]);
                s_m[r][col] = (col < r) ? (s_b[r] * dec * akk[i]) : 0.0f;
            } else {
                p_out[r * 32u + col] = (_Float16)0.0f;
                s_m[r][col] = 0.0f;
            }
        }
    }
    __syncthreads();

    // 3. Exact lower-triangular inversion M = (I + A)^{-1} directly in `s_inv[32][32]` (ZERO local arrays!).
    //    Concurrently (on warps 1..3), load `bv = beta * V` into `u_mem.bv[32][128]` and scale `s_k` -> `bk`!
    if (wid == 0u) {
        uint32_t j = lane;
        for (uint32_t i = 0u; i < 32u; ++i) s_inv[i][j] = (i == j) ? 1.0f : 0.0f;
        for (uint32_t i = 1u; i < L; ++i) {
            if (j < i) {
                float s = s_m[i][j];
                for (uint32_t k = j + 1u; k < i; ++k) {
                    s = fmaf(s_m[i][k], s_inv[k][j], s);
                }
                s_inv[i][j] = -s;
            }
        }
    } else {
        // Warps 1, 2, 3 prepare `u_mem.bv[t][d]` and scale `s_k[t][d] *= beta[t] * exp(G[t])` in parallel!
        for (uint32_t t = wid - 1u; t < 32u; t += 3u) {
            if (t < L) {
                float bt = s_b[t];
                float beg = bt * exp2f(s_G[t] * LOG2E);
                const float* vp = qkv_conv + static_cast<size_t>(t0 + t) * qkv_stride + 2u * key_dim + static_cast<size_t>(hv) * 128u;
                float4 vv = reinterpret_cast<const float4*>(vp)[lane];
                reinterpret_cast<float4*>(u_mem.bv[t])[lane] = make_float4(vv.x * bt, vv.y * bt, vv.z * bt, vv.w * bt);

                uint2 kpk = *reinterpret_cast<const uint2*>(&s_k[t][lane * 4u]);
                _Float16 kh[4];
                __builtin_memcpy(kh, &kpk, sizeof(kh));
                kh[0] = (_Float16)((float)kh[0] * beg);
                kh[1] = (_Float16)((float)kh[1] * beg);
                kh[2] = (_Float16)((float)kh[2] * beg);
                kh[3] = (_Float16)((float)kh[3] * beg);
                __builtin_memcpy(&kpk, kh, sizeof(kpk));
                *reinterpret_cast<uint2*>(&s_k[t][lane * 4u]) = kpk;
            } else {
                reinterpret_cast<float4*>(u_mem.bv[t])[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<uint2*>(&s_k[t][lane * 4u]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 4. Compute W = M @ BK and U = M @ BV directly from conflict-free LDS (128 threads = 1 dim d/thread, ZERO spills!).
    uint32_t d = tid;
    _Float16* w_out = W_buf + c_idx * 4096u;
    float* u_out = U_buf + c_idx * 4096u;

    for (uint32_t i = 0u; i < 32u; ++i) {
        if (i < L) {
            float wi = 0.0f, ui = 0.0f;
            for (uint32_t j = 0u; j <= i; ++j) {
                float mij = s_inv[i][j];
                wi = fmaf(mij, (float)s_k[j][d], wi);
                ui = fmaf(mij, u_mem.bv[j][d], ui);
            }
            w_out[i * 128u + d] = (_Float16)wi;
            u_out[i * 128u + d] = ui;
        } else {
            w_out[i * 128u + d] = (_Float16)0.0f;
            u_out[i * 128u + d] = 0.0f;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_gdn_chunk_wmma_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const _Float16* __restrict__ W_buf,
    const _Float16* __restrict__ Q_buf,
    const _Float16* __restrict__ KT_buf,
    const float* __restrict__ U_buf,
    const _Float16* __restrict__ P_buf,
    const float* __restrict__ g_end_buf,
    uint32_t num_v_heads,
    uint32_t rows,
    uint32_t n_chunks
) {
    uint32_t hv = blockIdx.x;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t l = threadIdx.x & 31u;
    uint32_t nl = l & 15u;
    uint32_t half_ = l >> 4;
    if (hv >= num_v_heads) return;

    uint32_t v0 = blockIdx.y * 32u + warp * 16u;
    uint32_t v_col = v0 + nl;

    // Load S[128 K, 16 V] directly into 8 WMMA C/B-aligned register tiles S[0..7]!
    const float* s_in_row = state_in + (static_cast<size_t>(hv) * 128u + v_col) * 128u;
    st_float8 S[8];
    #pragma unroll
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        const float4* sp = reinterpret_cast<const float4*>(s_in_row + kt * 16u + half_ * 8u);
        float4 f0 = sp[0], f1 = sp[1];
        S[kt][0] = f0.x; S[kt][1] = f0.y; S[kt][2] = f0.z; S[kt][3] = f0.w;
        S[kt][4] = f1.x; S[kt][5] = f1.y; S[kt][6] = f1.z; S[kt][7] = f1.w;
    }

    size_t head_c0 = static_cast<size_t>(hv) * n_chunks;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        size_t c_idx = head_c0 + c;
        const _Float16* wp = W_buf + c_idx * 4096u;
        const _Float16* qp = Q_buf + c_idx * 4096u;
        const _Float16* ktp = KT_buf + c_idx * 4096u;
        const float* up = U_buf + c_idx * 4096u;
        const _Float16* pp = P_buf + c_idx * 1024u;
        float decay = g_end_buf[c_idx];

        // 1. Compute ws = W @ S and qso = Q_sc @ S in ONE pass over S[0..7]!
        st_float8 ws0 = {}, ws1 = {}, o0 = {}, o1 = {};
        #pragma unroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            st_half8 sh;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) sh[i] = (_Float16)S[kt][i];

            uint32_t k_off = kt * 16u + half_ * 8u;
            st_half8 wa0, wa1, qa0, qa1;
            uint4 v_w0 = *reinterpret_cast<const uint4*>(wp + nl * 128u + k_off);
            uint4 v_w1 = *reinterpret_cast<const uint4*>(wp + (16u + nl) * 128u + k_off);
            uint4 v_q0 = *reinterpret_cast<const uint4*>(qp + nl * 128u + k_off);
            uint4 v_q1 = *reinterpret_cast<const uint4*>(qp + (16u + nl) * 128u + k_off);
            __builtin_memcpy(&wa0, &v_w0, sizeof(wa0));
            __builtin_memcpy(&wa1, &v_w1, sizeof(wa1));
            __builtin_memcpy(&qa0, &v_q0, sizeof(qa0));
            __builtin_memcpy(&qa1, &v_q1, sizeof(qa1));

            ws0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wa0, sh, ws0);
            ws1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wa1, sh, ws1);
            o0  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa0, sh, o0);
            o1  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa1, sh, o1);
        }

        // 2. V_new = U - W @ S (exact WMMA B-fragment layout!).
        st_half8 vn0_h, vn1_h;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r0 = half_ * 8u + i;
            float d0 = up[r0 * 128u + v_col] - ws0[i];
            float d1 = up[(16u + r0) * 128u + v_col] - ws1[i];
            vn0_h[i] = (_Float16)d0;
            vn1_h[i] = (_Float16)d1;
        }

        // 3. Intra-chunk causal attention: O += P_causal @ V_new (only 3 WMMAs since P01 == 0!).
        st_half8 p00, p10, p11;
        uint4 vp00 = *reinterpret_cast<const uint4*>(pp + nl * 32u + half_ * 8u);
        uint4 vp10 = *reinterpret_cast<const uint4*>(pp + (16u + nl) * 32u + half_ * 8u);
        uint4 vp11 = *reinterpret_cast<const uint4*>(pp + (16u + nl) * 32u + 16u + half_ * 8u);
        __builtin_memcpy(&p00, &vp00, sizeof(p00));
        __builtin_memcpy(&p10, &vp10, sizeof(p10));
        __builtin_memcpy(&p11, &vp11, sizeof(p11));
        o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p00, vn0_h, o0);
        o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p10, vn0_h, o1);
        o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p11, vn1_h, o1);

        // Write outputs for this chunk.
        uint32_t t0 = c * 32u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t t_a = t0 + half_ * 8u + i;
            if (t_a < rows) {
                out[(static_cast<size_t>(t_a) * num_v_heads + hv) * 128u + v_col] = o0[i];
            }
            uint32_t t_b = t_a + 16u;
            if (t_b < rows) {
                out[(static_cast<size_t>(t_b) * num_v_heads + hv) * 128u + v_col] = o1[i];
            }
        }

        // 4. Inter-chunk state update: S = exp(G_end) * S + K_sc_T @ V_new (16 WMMAs!).
        #pragma unroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) S[kt][i] *= decay;
            const _Float16* kr = ktp + (kt * 16u + nl) * 32u;
            st_half8 ka0, ka1;
            uint4 vk0 = *reinterpret_cast<const uint4*>(kr + half_ * 8u);
            uint4 vk1 = *reinterpret_cast<const uint4*>(kr + 16u + half_ * 8u);
            __builtin_memcpy(&ka0, &vk0, sizeof(ka0));
            __builtin_memcpy(&ka1, &vk1, sizeof(ka1));
            S[kt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka0, vn0_h, S[kt]);
            S[kt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka1, vn1_h, S[kt]);
        }
    }

    // Store final recurrent state S back to `state_out`.
    float* s_out_row = state_out + (static_cast<size_t>(hv) * 128u + v_col) * 128u;
    #pragma unroll
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        float4* sp = reinterpret_cast<float4*>(s_out_row + kt * 16u + half_ * 8u);
        sp[0] = make_float4(S[kt][0], S[kt][1], S[kt][2], S[kt][3]);
        sp[1] = make_float4(S[kt][4], S[kt][5], S[kt][6], S[kt][7]);
    }
}

extern "C" __global__ void smalltide_qwen4_rmsnorm_gated_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ weight,
    uint32_t num_v_heads,
    uint32_t rows,
    float eps,
    uint32_t use_silu
) {
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || h >= num_v_heads) return;

    uint32_t lane = threadIdx.x & 31u;
    size_t off4 = (static_cast<size_t>(r) * num_v_heads + h) * 32u + lane;
    float4 xv = reinterpret_cast<const float4*>(x)[off4];
    float4 zv = reinterpret_cast<const float4*>(z)[off4];
    float4 wv = reinterpret_cast<const float4*>(weight)[lane];

    float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
    float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);

    auto act = [&](float g) -> float {
        float s = sigmoid_f32(g);
        return use_silu ? (g * s) : s;
    };
    reinterpret_cast<float4*>(out)[off4] = make_float4(
        xv.x * inv * wv.x * act(zv.x),
        xv.y * inv * wv.y * act(zv.y),
        xv.z * inv * wv.z * act(zv.z),
        xv.w * inv * wv.w * act(zv.w)
    );
}

// =================================================================================================
// 5. Qwen Sparse Attention (QSA)
// =================================================================================================

#define QWEN4_KV_PAGE_POS 64u

extern "C" __global__ void smalltide_qwen4_qsa_prep_f32(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const uint32_t* __restrict__ page_table,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t b = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t pos = pos0 + r;

    __shared__ float s_buf[256];
    __shared__ float s_warp[2];
    __shared__ float s_val;

    if (b < n_q_heads) {
        uint32_t h = b;
        const float* qg_ptr = qg_in + (static_cast<size_t>(r) * n_q_heads + h) * 512u;
        float* g_ptr = gate_out + (static_cast<size_t>(r) * n_q_heads + h) * 256u;
        float4 qv = reinterpret_cast<const float4*>(qg_ptr)[tid];
        float4 gv = reinterpret_cast<const float4*>(qg_ptr + 256u)[tid];
        reinterpret_cast<float4*>(g_ptr)[tid] = gv;

        float sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
        sq = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = sq;
        __syncthreads();
        if (tid == 0u) s_val = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        __syncthreads();
        float inv = s_val;

        float4 nw = reinterpret_cast<const float4*>(q_norm_w)[tid];
        reinterpret_cast<float4*>(s_buf)[tid] = make_float4(
            qv.x * inv * (1.0f + nw.x),
            qv.y * inv * (1.0f + nw.y),
            qv.z * inv * (1.0f + nw.z),
            qv.w * inv * (1.0f + nw.w)
        );
        __syncthreads();

        if (tid < 32u) {
            float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(tid)) / 64.0f);
            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (tid % 3u)])
                : static_cast<float>(static_cast<int32_t>(pos) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + 32u];
            s_buf[tid]       = x0 * cs - x1 * sn;
            s_buf[tid + 32u] = x1 * cs + x0 * sn;
        }
        __syncthreads();

        float* qo = q_out + (static_cast<size_t>(r) * n_q_heads + h) * 256u;
        reinterpret_cast<float4*>(qo)[tid] = reinterpret_cast<const float4*>(s_buf)[tid];
    } else {
        uint32_t kvh = b - n_q_heads;
        if (kvh >= n_kv_heads) return;

        const float* kp = k_in + (static_cast<size_t>(r) * n_kv_heads + kvh) * 256u;
        const float* vp = v_in + (static_cast<size_t>(r) * n_kv_heads + kvh) * 256u;
        float4 kv = reinterpret_cast<const float4*>(kp)[tid];
        float4 vv = reinterpret_cast<const float4*>(vp)[tid];

        float sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        sq = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = sq;
        __syncthreads();
        if (tid == 0u) s_val = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        __syncthreads();
        float inv = s_val;

        float4 nw = reinterpret_cast<const float4*>(k_norm_w)[tid];
        reinterpret_cast<float4*>(s_buf)[tid] = make_float4(
            kv.x * inv * (1.0f + nw.x),
            kv.y * inv * (1.0f + nw.y),
            kv.z * inv * (1.0f + nw.z),
            kv.w * inv * (1.0f + nw.w)
        );
        __syncthreads();

        if (tid < 32u) {
            float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(tid)) / 64.0f);
            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (tid % 3u)])
                : static_cast<float>(static_cast<int32_t>(pos) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + 32u];
            s_buf[tid]       = x0 * cs - x1 * sn;
            s_buf[tid + 32u] = x1 * cs + x0 * sn;
        }
        __syncthreads();

        float4 kr = reinterpret_cast<const float4*>(s_buf)[tid];
        float kamax = fmaxf(fmaxf(fabsf(kr.x), fabsf(kr.y)), fmaxf(fabsf(kr.z), fabsf(kr.w)));
        float vamax = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
        for (int off = 16; off > 0; off >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor(kamax, off, 32));
            vamax = fmaxf(vamax, __shfl_xor(vamax, off, 32));
        }
        __shared__ float s_km[2], s_vm[2];
        if (lane == 0u) { s_km[wid] = kamax; s_vm[wid] = vamax; }
        __syncthreads();
        float ksc = fmaxf(fmaxf(s_km[0], s_km[1]) * (1.0f / 448.0f), 1e-12f);
        float vsc = fmaxf(fmaxf(s_vm[0], s_vm[1]) * (1.0f / 448.0f), 1e-12f);
        float kinv = 1.0f / ksc;
        float vinv = 1.0f / vsc;

        uint32_t phys_pos = page_table[pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (pos % QWEN4_KV_PAGE_POS);
        size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;
        if (tid == 0u) {
            k_scales[head_slot] = ksc;
            v_scales[head_slot] = vsc;
        }
        uint8_t* kd = k_cache + head_slot * 256u + tid * 4u;
        uint8_t* vd = v_cache + head_slot * 256u + tid * 4u;
        kd[0] = encode_fp8_e4m3fn(kr.x * kinv);
        kd[1] = encode_fp8_e4m3fn(kr.y * kinv);
        kd[2] = encode_fp8_e4m3fn(kr.z * kinv);
        kd[3] = encode_fp8_e4m3fn(kr.w * kinv);
        vd[0] = encode_fp8_e4m3fn(vv.x * vinv);
        vd[1] = encode_fp8_e4m3fn(vv.y * vinv);
        vd[2] = encode_fp8_e4m3fn(vv.z * vinv);
        vd[3] = encode_fp8_e4m3fn(vv.w * vinv);
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_q_f32(
    float* __restrict__ iq_out,
    const float* __restrict__ index_qk,
    const float* __restrict__ q_ln_w,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (h >= 4u || r >= rows) return;

    uint32_t lane = threadIdx.x & 31u;
    const float* src = index_qk + static_cast<size_t>(r) * 640u + static_cast<size_t>(h) * 128u;
    float4 v = reinterpret_cast<const float4*>(src)[lane];
    float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);
    float4 w = reinterpret_cast<const float4*>(q_ln_w)[lane];

    __shared__ float s_q[128];
    reinterpret_cast<float4*>(s_q)[lane] = make_float4(
        v.x * inv * (1.0f + w.x),
        v.y * inv * (1.0f + w.y),
        v.z * inv * (1.0f + w.z),
        v.w * inv * (1.0f + w.w)
    );
    __syncthreads();

    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(lane)) / 64.0f);
    float p_rope = (pos_thw != nullptr)
        ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (lane % 3u)])
        : static_cast<float>(static_cast<int32_t>(pos0 + r) + rope_delta);
    float ang = p_rope * inv_freq;
    float cs, sn;
    sincosf(ang, &sn, &cs);
    float x0 = s_q[lane];
    float x1 = s_q[lane + 32u];
    s_q[lane]       = x0 * cs - x1 * sn;
    s_q[lane + 32u] = x1 * cs + x0 * sn;
    __syncthreads();

    float* dst = iq_out + (static_cast<size_t>(r) * 4u + h) * 128u;
    reinterpret_cast<float4*>(dst)[lane] = reinterpret_cast<const float4*>(s_q)[lane];
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_k_f32(
    _Float16* __restrict__ ik_comp,
    float* __restrict__ ik_tail,
    const float* __restrict__ index_qk,
    const float* __restrict__ k_ln_w,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t lane = threadIdx.x & 31u;
    float4 nw = reinterpret_cast<const float4*>(k_ln_w)[lane];
    float4 t0 = reinterpret_cast<const float4*>(ik_tail + 0u * 128u)[lane];
    float4 t1 = reinterpret_cast<const float4*>(ik_tail + 1u * 128u)[lane];
    float4 t2 = reinterpret_cast<const float4*>(ik_tail + 2u * 128u)[lane];
    float4 t3 = reinterpret_cast<const float4*>(ik_tail + 3u * 128u)[lane];

    __shared__ float s_k[128];
    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(lane)) / 64.0f);

    for (uint32_t r = 0u; r < rows; ++r) {
        uint32_t pos = pos0 + r;
        uint32_t slot = pos & 3u;
        float4 kv = reinterpret_cast<const float4*>(index_qk + static_cast<size_t>(r) * 640u + 512u)[lane];
        if (slot == 0u) t0 = kv;
        else if (slot == 1u) t1 = kv;
        else if (slot == 2u) t2 = kv;
        else t3 = kv;

        if (slot == 3u) {
            uint32_t grp = pos >> 2;
            float4 m = make_float4(
                0.25f * (t0.x + t1.x + t2.x + t3.x),
                0.25f * (t0.y + t1.y + t2.y + t3.y),
                0.25f * (t0.z + t1.z + t2.z + t3.z),
                0.25f * (t0.w + t1.w + t2.w + t3.w)
            );
            float sq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, m.w * m.w)));
            float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);
            reinterpret_cast<float4*>(s_k)[lane] = make_float4(
                m.x * inv * (1.0f + nw.x),
                m.y * inv * (1.0f + nw.y),
                m.z * inv * (1.0f + nw.z),
                m.w * inv * (1.0f + nw.w)
            );
            __syncthreads();

            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r >= 3u ? (r - 3u) : 0u) * 3u + (lane % 3u)])
                : static_cast<float>(static_cast<int32_t>(grp * 4u) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_k[lane];
            float x1 = s_k[lane + 32u];
            s_k[lane]       = x0 * cs - x1 * sn;
            s_k[lane + 32u] = x1 * cs + x0 * sn;
            __syncthreads();

            float4 out4 = reinterpret_cast<const float4*>(s_k)[lane];
            _Float16* dst = ik_comp + static_cast<size_t>(grp) * 128u + lane * 4u;
            dst[0] = static_cast<_Float16>(out4.x);
            dst[1] = static_cast<_Float16>(out4.y);
            dst[2] = static_cast<_Float16>(out4.z);
            dst[3] = static_cast<_Float16>(out4.w);
        }
    }

    reinterpret_cast<float4*>(ik_tail + 0u * 128u)[lane] = t0;
    reinterpret_cast<float4*>(ik_tail + 1u * 128u)[lane] = t1;
    reinterpret_cast<float4*>(ik_tail + 2u * 128u)[lane] = t2;
    reinterpret_cast<float4*>(ik_tail + 3u * 128u)[lane] = t3;
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_score_f32(
    float* __restrict__ scores_out,
    const float* __restrict__ iq,
    const _Float16* __restrict__ ik_comp,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride
) {
    // RDNA 4 FP16 WMMA 16x16x16 indexer score with shared 4 KB LDS `s_iq` + 2x group tiles/warp:
    // M = 4 rows x 4 heads = 16 (loaded & converted ONCE per block!), N = 32 groups/warp = 256 groups/block.
    // Grid: (ceil(max_complete_groups / 256), ceil(rows / 4), 1), Block: 256 (8 warps = 256 groups/block).
    uint32_t r0 = blockIdx.y * 4u;
    if (r0 >= rows) return;
    uint32_t r_end = min(r0 + 4u, rows);
    uint32_t max_cg = (pos0 + r_end) >> 2;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t l = tid & 31u;
    uint32_t nl = l & 15u;
    uint32_t half_ = l >> 4;
    uint32_t g0 = (blockIdx.x * 8u + warp) * 32u;

    __shared__ __align__(16) _Float16 s_iq[16][128];
    // Cooperatively load & convert 4 rows x 4 heads x 128 dims -> FP16 LDS ONCE (256 threads x 8 floats)!
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t idx4 = pass * 256u + tid; // 0..511 -> 16 vectors x 32 float4s
        uint32_t mv = idx4 >> 5;
        uint32_t d4 = idx4 & 31u;
        uint32_t dr = mv >> 2;
        uint32_t hq = mv & 3u;
        uint32_t r_m = r0 + dr;
        if (r_m < rows) {
            float4 v = reinterpret_cast<const float4*>(iq + (static_cast<size_t>(r_m) * 4u + hq) * 128u)[d4];
            _Float16 h4[4] = { (_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w };
            uint2 pk;
            __builtin_memcpy(&pk, h4, sizeof(pk));
            *reinterpret_cast<uint2*>(&s_iq[mv][d4 * 4u]) = pk;
        } else {
            *reinterpret_cast<uint2*>(&s_iq[mv][d4 * 4u]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    if (g0 >= max_cg) return;

    uint32_t g_n0 = g0 + nl;
    uint32_t g_n1 = g0 + 16u + nl;
    bool valid_g0 = (g_n0 < max_cg);
    bool valid_g1 = (g_n1 < max_cg);
    const _Float16* krow0 = valid_g0 ? (ik_comp + static_cast<size_t>(g_n0) * 128u) : nullptr;
    const _Float16* krow1 = valid_g1 ? (ik_comp + static_cast<size_t>(g_n1) * 128u) : nullptr;

    st_float8 acc0 = {}, acc1 = {};
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        uint32_t k_off = c * 16u + half_ * 8u;
        st_half8 qa;
        uint4 qv = *reinterpret_cast<const uint4*>(&s_iq[nl][k_off]);
        __builtin_memcpy(&qa, &qv, sizeof(qa));

        st_half8 kf0, kf1;
        if (valid_g0) {
            uint4 kv = *reinterpret_cast<const uint4*>(krow0 + k_off);
            __builtin_memcpy(&kf0, &kv, sizeof(kf0));
        } else {
            kf0 = (st_half8){};
        }
        if (valid_g1) {
            uint4 kv = *reinterpret_cast<const uint4*>(krow1 + k_off);
            __builtin_memcpy(&kf1, &kv, sizeof(kf1));
        } else {
            kf1 = (st_half8){};
        }
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, kf0, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, kf1, acc1);
    }

    uint32_t r_a = r0 + half_ * 2u;
    uint32_t r_b = r_a + 1u;
    uint32_t cg_a = (r_a < rows) ? ((pos0 + r_a + 1u) >> 2) : 0u;
    uint32_t cg_b = (r_b < rows) ? ((pos0 + r_b + 1u) >> 2) : 0u;

    if (valid_g0) {
        if (g_n0 < cg_a) {
            float s = fmaxf(acc0[0], 0.0f) + fmaxf(acc0[1], 0.0f) + fmaxf(acc0[2], 0.0f) + fmaxf(acc0[3], 0.0f);
            scores_out[static_cast<size_t>(r_a) * score_stride + g_n0] = s * 0.08838834764831845f;
        }
        if (g_n0 < cg_b) {
            float s = fmaxf(acc0[4], 0.0f) + fmaxf(acc0[5], 0.0f) + fmaxf(acc0[6], 0.0f) + fmaxf(acc0[7], 0.0f);
            scores_out[static_cast<size_t>(r_b) * score_stride + g_n0] = s * 0.08838834764831845f;
        }
    }
    if (valid_g1) {
        if (g_n1 < cg_a) {
            float s = fmaxf(acc1[0], 0.0f) + fmaxf(acc1[1], 0.0f) + fmaxf(acc1[2], 0.0f) + fmaxf(acc1[3], 0.0f);
            scores_out[static_cast<size_t>(r_a) * score_stride + g_n1] = s * 0.08838834764831845f;
        }
        if (g_n1 < cg_b) {
            float s = fmaxf(acc1[4], 0.0f) + fmaxf(acc1[5], 0.0f) + fmaxf(acc1[6], 0.0f) + fmaxf(acc1[7], 0.0f);
            scores_out[static_cast<size_t>(r_b) * score_stride + g_n1] = s * 0.08838834764831845f;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_topk_groups_f32(
    uint32_t* __restrict__ topk_out,
    const float* __restrict__ scores,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t budget_groups
) {
    // Fast 2-pass 11-bit + 10-bit radix selection + 1-pass write with shared tie buffer (3 scans vs 6!).
    // All QSA indexer scores are non-negative floats (sign bit = 0).
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t complete_groups = (pos0 + r + 1u) >> 2;
    if (complete_groups <= budget_groups) return;

    const float* sc = scores + static_cast<size_t>(r) * score_stride;
    uint32_t* dst = topk_out + static_cast<size_t>(r) * budget_groups;
    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_ties[512];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_remain;
    __shared__ uint32_t s_write;
    __shared__ uint32_t s_tie_cnt;

    // Pass 1: 11-bit histogram over bits [30:20] (2048 buckets)
    for (uint32_t i = tid; i < 2048u; i += bdim) s_hist[i] = 0u;
    if (tid == 0u) {
        s_prefix = 0u;
        s_remain = budget_groups;
        s_write = 0u;
        s_tie_cnt = 0u;
    }
    __syncthreads();

    for (uint32_t g = tid; g < complete_groups; g += bdim) {
        uint32_t bits = __float_as_uint(sc[g]);
        atomicAdd(&s_hist[(bits >> 20) & 0x7FFu], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t rem = s_remain;
        uint32_t chosen = 0u;
        for (int b = 2047; b >= 0; --b) {
            uint32_t cnt = s_hist[b];
            if (cnt >= rem) {
                chosen = static_cast<uint32_t>(b);
                break;
            }
            rem -= cnt;
        }
        s_prefix = chosen << 20;
        s_remain = rem;
    }
    __syncthreads();

    // Pass 2: 10-bit histogram over bits [19:10] (1024 buckets) for matching elements
    for (uint32_t i = tid; i < 1024u; i += bdim) s_hist[i] = 0u;
    __syncthreads();

    uint32_t pfx1 = s_prefix;
    for (uint32_t g = tid; g < complete_groups; g += bdim) {
        uint32_t bits = __float_as_uint(sc[g]);
        if ((bits & 0xFFF00000u) == pfx1) {
            atomicAdd(&s_hist[(bits >> 10) & 0x3FFu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t rem = s_remain;
        uint32_t chosen = 0u;
        for (int b = 1023; b >= 0; --b) {
            uint32_t cnt = s_hist[b];
            if (cnt >= rem) {
                chosen = static_cast<uint32_t>(b);
                break;
            }
            rem -= cnt;
        }
        s_prefix = (pfx1 | (chosen << 10)) >> 10;
    }
    __syncthreads();

    // Pass 3: Single scan writes strictly-greater groups directly and buffers exact-tie groups in LDS!
    uint32_t thresh21 = s_prefix;
    for (uint32_t g = tid; g < complete_groups; g += bdim) {
        uint32_t key = __float_as_uint(sc[g]) >> 10;
        if (key > thresh21) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < budget_groups) dst[idx] = g;
        } else if (key == thresh21) {
            uint32_t ti = atomicAdd(&s_tie_cnt, 1u);
            if (ti < 512u) s_ties[ti] = g;
        }
    }
    __syncthreads();

    uint32_t written = s_write;
    uint32_t n_ties = min(s_tie_cnt, 512u);
    if (written < budget_groups) {
        uint32_t need = min(budget_groups - written, n_ties);
        for (uint32_t i = tid; i < need; i += bdim) {
            dst[written + i] = s_ties[i];
        }
    }
}

// P3b: Dedicated 2-Row Exact Sparse Union QSA Prefill Attention (<= 32 KB LDS -> 2 blocks/CU!).
// Processes 2 adjacent query rows `(r0, r1)` simultaneously in one 16x16x16 WMMA pass (0 extra VGPRs,
// 100% WMMA utilization, ~40% fewer KV reads & FP8 decodes).
// Grid: (n_kv_heads, ceil(rows / 2), 1), Block: (128, 1, 1)
extern "C" __global__ void smalltide_qwen4_qsa_attn_2row_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_groups,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t pos0,
    uint32_t rows,
    uint32_t budget_groups
) {
    const float LOG2E = 1.4426950408889634f;
    const float scale_log2 = 0.0625f * LOG2E;
    uint32_t kvh = blockIdx.x;
    uint32_t r0 = blockIdx.y * 2u;
    if (kvh >= n_kv_heads || r0 >= rows) return;
    uint32_t r1 = r0 + 1u;
    bool has_r1 = (r1 < rows);

        uint32_t tid = threadIdx.x;
        uint32_t warp = tid >> 5;
        uint32_t l = tid & 31u;
        uint32_t nl = l & 15u;
        uint32_t half_ = l >> 4;
        uint32_t qh0 = kvh * 8u;

        uint32_t pos_0 = pos0 + r0;
        uint32_t pos_1 = has_r1 ? (pos0 + r1) : pos_0;
        uint32_t cg0 = (pos_0 + 1u) >> 2;
        uint32_t cg1 = (pos_1 + 1u) >> 2;
        bool sp0 = (topk_groups != nullptr) && (cg0 > budget_groups);
        bool sp1 = has_r1 && (topk_groups != nullptr) && (cg1 > budget_groups);
        bool use_union = sp0 || sp1;

        // Compact <= 32 KB LDS layout (2 blocks/CU occupancy on RDNA 4!).
        __shared__ float s_m[4][16];
        __shared__ float s_l[4][16];
        __shared__ _Float16 s_p[4][16][16];
        __shared__ uint32_t s_n_union;
        __shared__ union {
            struct {
                _Float16 q[16][256];     // 8,192 B (rows 0..7 = r0, rows 8..15 = r1)
                uint32_t ug[1024];       // 4,096 B (unique sparse groups)
                uint8_t  um[1024];       // 1,024 B (2-bit row membership mask)
                union {
                    struct {
                        uint32_t key[2048];
                        uint32_t idx[2048];
                    } ht;                // 16,384 B (only during Phase 0 union)
                    _Float16 v[4][16][128]; // 16,384 B (only during Phase 1 key loop)
                } sub;
            } work;                      // 29,696 B
            float o[4][4][256];          // 16,384 B (only during Phase 2 reduce)
        } s_mem;

        // Load & scale all 16 Q-heads (r0: 0..7, r1: 8..15) into FP16 LDS (8 KB).
        for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) {
            uint32_t hi = idx >> 6;
            uint32_t d4 = idx & 63u;
            uint32_t rr = (hi < 8u) ? r0 : r1;
            uint32_t hh = qh0 + (hi & 7u);
            if (hi < 8u || has_r1) {
                float4 qv = reinterpret_cast<const float4*>(q + (static_cast<size_t>(rr) * n_q_heads + hh) * 256u)[d4];
                s_mem.work.q[hi][d4 * 4u + 0u] = (_Float16)(qv.x * scale_log2);
                s_mem.work.q[hi][d4 * 4u + 1u] = (_Float16)(qv.y * scale_log2);
                s_mem.work.q[hi][d4 * 4u + 2u] = (_Float16)(qv.z * scale_log2);
                s_mem.work.q[hi][d4 * 4u + 3u] = (_Float16)(qv.w * scale_log2);
            } else {
                *reinterpret_cast<uint2*>(&s_mem.work.q[hi][d4 * 4u]) = make_uint2(0u, 0u);
            }
        }

        uint32_t n_u_groups = 0u;
        uint32_t tail_kv[4];
        uint32_t tail_mk[4];
        uint32_t n_tail_keys = 0u;
        if (use_union) {
            // Phase 0: Exact LDS deduplicating union of r0's and r1's groups.
            for (uint32_t i = tid; i < 2048u; i += 128u) {
                s_mem.work.sub.ht.key[i] = 0xFFFFFFFFu;
            }
            if (tid == 0u) s_n_union = 0u;
            __syncthreads();

            uint32_t n0_g = sp0 ? budget_groups : cg0;
            const uint32_t* tg0 = sp0 ? (topk_groups + static_cast<size_t>(r0) * budget_groups) : nullptr;
            for (uint32_t i = tid; i < n0_g; i += 128u) {
                uint32_t g = sp0 ? tg0[i] : i;
                s_mem.work.ug[i] = g;
                s_mem.work.um[i] = 1u;
                uint32_t h = (g * 2654435761u) & 2047u;
                while (true) {
                    uint32_t old = atomicCAS(&s_mem.work.sub.ht.key[h], 0xFFFFFFFFu, g);
                    if (old == 0xFFFFFFFFu || old == g) {
                        s_mem.work.sub.ht.idx[h] = i;
                        break;
                    }
                    h = (h + 1u) & 2047u;
                }
            }
            __syncthreads();

            if (has_r1) {
                uint32_t n1_g = sp1 ? budget_groups : cg1;
                const uint32_t* tg1 = sp1 ? (topk_groups + static_cast<size_t>(r1) * budget_groups) : nullptr;
                for (uint32_t i = tid; i < n1_g; i += 128u) {
                    uint32_t g = sp1 ? tg1[i] : i;
                    uint32_t h = (g * 2654435761u) & 2047u;
                    bool found = false;
                    while (true) {
                        uint32_t k = s_mem.work.sub.ht.key[h];
                        if (k == g) {
                            s_mem.work.um[s_mem.work.sub.ht.idx[h]] = 3u;
                            found = true;
                            break;
                        }
                        if (k == 0xFFFFFFFFu) break;
                        h = (h + 1u) & 2047u;
                    }
                    if (!found) {
                        uint32_t dst = atomicAdd(&s_n_union, 1u);
                        s_mem.work.ug[n0_g + dst] = g;
                        s_mem.work.um[n0_g + dst] = 2u;
                    }
                }
            }
            __syncthreads();
            n_u_groups = n0_g + s_n_union;

            uint32_t ts0 = cg0 << 2;
            uint32_t tl0 = (pos_0 + 1u) - ts0;
            uint32_t ts1 = cg1 << 2;
            uint32_t tl1 = has_r1 ? ((pos_1 + 1u) - ts1) : 0u;
            if (cg0 == cg1) {
                n_tail_keys = has_r1 ? tl1 : tl0;
                for (uint32_t t = 0u; t < n_tail_keys; ++t) {
                    uint32_t kvp = ts0 + t;
                    tail_kv[t] = kvp;
                    tail_mk[t] = ((kvp <= pos_0) ? 1u : 0u) | ((has_r1 && kvp <= pos_1) ? 2u : 0u);
                }
            } else {
                // (pos_0 & 3) == 2 -> r0 has 3 tail tokens [ts0..pos_0], r1 has tl1 == 0!
                n_tail_keys = tl0;
                for (uint32_t t = 0u; t < n_tail_keys; ++t) {
                    tail_kv[t] = ts0 + t;
                    tail_mk[t] = 1u;
                }
            }
        } else {
            __syncthreads();
        }

        uint32_t sparse_main = n_u_groups * 4u;
        uint32_t n_keys = use_union ? (sparse_main + n_tail_keys) : (pos_1 + 1u);
        uint32_t n_tiles = (n_keys + 15u) >> 4;

        // `half_ == 0` owns r0's 8 Q-heads; `half_ == 1` owns r1's 8 Q-heads — ZERO extra VGPRs!
        float m_run[8], l_run[8];
        st_float8 o[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) { m_run[i] = -1e30f; l_run[i] = 0.0f; }
        #pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) o[c] = (st_float8){};

        const uint8_t* kb = k_cache + static_cast<size_t>(kvh) * 256u;
        const uint8_t* vb = v_cache + static_cast<size_t>(kvh) * 256u;
        const float* ksb = k_scales + kvh;
        const float* vsb = v_scales + kvh;
        const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 256u;
        const uint32_t my_row_bit = (half_ == 0u) ? 1u : 2u;

        for (uint32_t tile = warp; tile < n_tiles; tile += 4u) {
            uint32_t ki = tile * 16u + nl;
            bool kin = (ki < n_keys);
            uint32_t phys_pos = 0u;
            uint32_t kmask = 0u;
            if (kin) {
                uint32_t kv_pos;
                if (use_union) {
                    if (ki < sparse_main) {
                        uint32_t u = ki >> 2;
                        kv_pos = (s_mem.work.ug[u] << 2) | (ki & 3u);
                        kmask = static_cast<uint32_t>(s_mem.work.um[u]);
                    } else {
                        uint32_t ti = ki - sparse_main;
                        kv_pos = tail_kv[ti];
                        kmask = tail_mk[ti];
                    }
                } else {
                    kv_pos = ki;
                    kmask = ((kv_pos <= pos_0) ? 1u : 0u) | ((has_r1 && kv_pos <= pos_1) ? 2u : 0u);
                }
                phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
            }
            size_t slot_off = static_cast<size_t>(phys_pos) * kv_stride;
            size_t sc_off = static_cast<size_t>(phys_pos) * n_kv_heads;

            // S = Q * K^T: ALL 16 rows active (0..7 = r0, 8..15 = r1 -> 100% WMMA utilization!).
            st_float8 sacc = {};
            #pragma unroll
            for (uint32_t c = 0u; c < 16u; ++c) {
                st_half8 qa;
                const uint4* qs = reinterpret_cast<const uint4*>(&s_mem.work.q[nl][c * 16u + half_ * 8u]);
                uint4 qv = *qs;
                __builtin_memcpy(&qa, &qv, sizeof(qa));
                st_half8 kf;
                if (kin) {
                    uint2 kw = *reinterpret_cast<const uint2*>(kb + slot_off + c * 16u + half_ * 8u);
                    float4 a = decode_fp8x4(kw.x), b = decode_fp8x4(kw.y);
                    kf[0] = (_Float16)a.x; kf[1] = (_Float16)a.y; kf[2] = (_Float16)a.z; kf[3] = (_Float16)a.w;
                    kf[4] = (_Float16)b.x; kf[5] = (_Float16)b.y; kf[6] = (_Float16)b.z; kf[7] = (_Float16)b.w;
                } else {
                    kf = (st_half8){};
                }
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, kf, sacc);
            }

            float kscale = kin ? ksb[sc_off] : 0.0f;
            float vscale = kin ? vsb[sc_off] : 0.0f;
            bool my_valid = kin && ((kmask & my_row_bit) != 0u);
            // BOTH halves run online softmax in parallel (`half_==0` -> r0, `half_==1` -> r1)!
            // `__shfl_xor(..., 8/4/2/1)` stays strictly within each 16-lane half!
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                float sc = my_valid ? (sacc[i] * kscale) : -1e30f;
                float mx = sc;
                mx = fmaxf(mx, __shfl_xor(mx, 8, 32));
                mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
                mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
                mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
                if (mx > -1e29f) {
                    float mn = fmaxf(m_run[i], mx);
                    float al = exp2f(m_run[i] - mn);
                    float pv = my_valid ? exp2f(sc - mn) : 0.0f;
                    l_run[i] = l_run[i] * al + pv;
                    m_run[i] = mn;
                    #pragma unroll
                    for (uint32_t c = 0u; c < 16u; ++c) o[c][i] *= al;
                    s_p[warp][half_ * 8u + i][nl] = (_Float16)pv;
                } else {
                    s_p[warp][half_ * 8u + i][nl] = (_Float16)0.0f;
                }
            }

            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
            st_half8 pa;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pa[j] = s_p[warp][nl][half_ * 8u + j];

            // P * V: 1x V load + decode feeds BOTH r0 and r1 simultaneously!
            #pragma unroll
            for (uint32_t vh = 0u; vh < 2u; ++vh) {
                uint32_t v_dim_off = vh * 128u;
                #pragma unroll
                for (uint32_t kr = 0u; kr < 16u; ++kr) {
                    uint32_t k_idx = tile * 16u + kr;
                    uint32_t k_phys = __shfl(phys_pos, kr, 32);
                    float vsc = __shfl(vscale, kr, 32);
                    float4 vv;
                    if (k_idx < n_keys) {
                        vv = decode_fp8x4(reinterpret_cast<const uint32_t*>(vb + static_cast<size_t>(k_phys) * kv_stride + v_dim_off)[l]);
                        vv.x *= vsc; vv.y *= vsc; vv.z *= vsc; vv.w *= vsc;
                    } else {
                        vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    _Float16 h4[4] = { (_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w };
                    uint2 pk;
                    __builtin_memcpy(&pk, h4, sizeof(pk));
                    *reinterpret_cast<uint2*>(&s_mem.work.sub.v[warp][kr][l * 4u]) = pk;
                }
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    st_half8 vf;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) vf[j] = s_mem.work.sub.v[warp][half_ * 8u + j][c * 16u + nl];
                    o[vh * 8u + c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, vf, o[vh * 8u + c]);
                }
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
            }
        }

        // Phase 2: Store warp (m, l) for all 16 heads (r0: 0..7, r1: 8..15), then reduce O in 4-head slices!
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float s = l_run[i];
            s += __shfl_xor(s, 8, 32); s += __shfl_xor(s, 4, 32); s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
            if (nl == 0u) {
                s_m[warp][half_ * 8u + i] = m_run[i];
                s_l[warp][half_ * 8u + i] = s;
            }
        }
        __syncthreads();

        uint32_t n_row_passes = has_r1 ? 2u : 1u;
        for (uint32_t rp = 0u; rp < n_row_passes; ++rp) {
            uint32_t rr = (rp == 0u) ? r0 : r1;
            for (uint32_t h_blk = 0u; h_blk < 2u; ++h_blk) {
                uint32_t h_base = h_blk * 4u;
                if (half_ == rp) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        #pragma unroll
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            s_mem.o[warp][i][c * 16u + nl] = o[c][h_base + i];
                        }
                    }
                }
                __syncthreads();
                // 128 threads = 4 heads x 32 threads x 8 dims (256 dims total!).
                uint32_t hi_loc = tid >> 5;
                uint32_t dbase = (tid & 31u) * 8u;
                uint32_t hi = h_base + hi_loc;
                uint32_t h_slot = rp * 8u + hi;
                float mb = -1e30f;
                for (uint32_t w = 0u; w < 4u; ++w) if (s_l[w][h_slot] > 0.0f) mb = fmaxf(mb, s_m[w][h_slot]);
                float lb = 0.0f;
                float f[4];
                for (uint32_t w = 0u; w < 4u; ++w) {
                    f[w] = (s_l[w][h_slot] > 0.0f) ? exp2f(s_m[w][h_slot] - mb) : 0.0f;
                    lb += s_l[w][h_slot] * f[w];
                }
                float inv = (lb > 1e-30f) ? (1.0f / lb) : 0.0f;
                size_t out_base = (static_cast<size_t>(rr) * n_q_heads + (qh0 + hi)) * 256u + dbase;
                const float* gp = gate + out_base;
                float* op = out + out_base;
                #pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) {
                    float acc = 0.0f;
                    for (uint32_t w = 0u; w < 4u; ++w) acc = fmaf(s_mem.o[w][hi_loc][dbase + d], f[w], acc);
                    op[d] = acc * inv * sigmoid_f32(gp[d]);
                }
                __syncthreads();
            }
        }
}

extern "C" __global__ void smalltide_qwen4_qsa_attn_split_f32(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_groups,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t pos0,
    uint32_t rows,
    uint32_t budget_groups,
    uint32_t num_splits
) {
    const float LOG2E = 1.4426950408889634f;
    const float scale_log2 = 0.0625f * LOG2E;

    // Fast RDNA 4 FP16 WMMA prefill path (single-row fallback: rows == 1 or budget_groups > 512):
    if (num_splits == 1u && blockDim.x == 128u && n_q_heads == n_kv_heads * 8u) {
        uint32_t kvh = blockIdx.x;
        uint32_t r = blockIdx.y;
        if (kvh >= n_kv_heads || r >= rows) return;

        uint32_t warp = threadIdx.x >> 5;
        uint32_t l = threadIdx.x & 31u;
        uint32_t nl = l & 15u;
        uint32_t half_ = l >> 4;
        uint32_t qh0 = kvh * 8u;

        uint32_t pos = pos0 + r;
        uint32_t complete_groups = (pos + 1u) >> 2;
        bool is_sparse = (topk_groups != nullptr) && (complete_groups > budget_groups);
        uint32_t tail_start = complete_groups << 2;
        uint32_t tail_len = (pos + 1u) - tail_start;
        uint32_t n_keys = is_sparse ? (budget_groups * 4u + tail_len) : (pos + 1u);
        uint32_t n_tiles = (n_keys + 15u) >> 4;
        const uint32_t* tg_row = is_sparse ? (topk_groups + static_cast<size_t>(r) * budget_groups) : nullptr;
        uint32_t sparse_main = budget_groups * 4u;

        __shared__ _Float16 s_q[8][256];
        __shared__ _Float16 s_p[4][8][16];
        __shared__ float s_m[4][8];
        __shared__ float s_l[4][8];
        __shared__ union {
            _Float16 v[4][16][132];
            float o[4][8][256];
        } s_mem;

        // Cooperatively load & scale all 8 Q-heads [8][256] -> FP16 in LDS (4 KB).
        for (uint32_t idx = threadIdx.x; idx < 8u * 64u; idx += 128u) {
            uint32_t h_i = idx >> 6;
            uint32_t d4 = idx & 63u;
            float4 qv = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * n_q_heads + (qh0 + h_i)) * 256u)[d4];
            s_q[h_i][d4 * 4u + 0u] = (_Float16)(qv.x * scale_log2);
            s_q[h_i][d4 * 4u + 1u] = (_Float16)(qv.y * scale_log2);
            s_q[h_i][d4 * 4u + 2u] = (_Float16)(qv.z * scale_log2);
            s_q[h_i][d4 * 4u + 3u] = (_Float16)(qv.w * scale_log2);
        }
        __syncthreads();

        float m_run[8], l_run[8];
        st_float8 o[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) { m_run[i] = -1e30f; l_run[i] = 0.0f; }
        #pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) o[c] = (st_float8){};

        const uint8_t* kb = k_cache + static_cast<size_t>(kvh) * 256u;
        const uint8_t* vb = v_cache + static_cast<size_t>(kvh) * 256u;
        const float* ksb = k_scales + kvh;
        const float* vsb = v_scales + kvh;
        const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 256u;

        // Pre-compute key slot for this lane's key `nl` in each 16-key tile.
        for (uint32_t tile = warp; tile < n_tiles; tile += 4u) {
            uint32_t ki = tile * 16u + nl;
            bool kin = (ki < n_keys);
            uint32_t phys_pos = 0u;
            if (kin) {
                uint32_t kv_pos = is_sparse
                    ? ((ki < sparse_main) ? ((tg_row[ki >> 2] << 2) | (ki & 3u)) : (tail_start + (ki - sparse_main)))
                    : ki;
                phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
            }
            size_t slot_off = static_cast<size_t>(phys_pos) * kv_stride;
            size_t sc_off = static_cast<size_t>(phys_pos) * n_kv_heads;

            // S = Q * K^T over 16 dim chunks (head_dim = 256).
            st_float8 sacc = {};
            #pragma unroll
            for (uint32_t c = 0u; c < 16u; ++c) {
                st_half8 qa;
                if (nl < 8u) {
                    const uint4* qs = reinterpret_cast<const uint4*>(&s_q[nl][c * 16u + half_ * 8u]);
                    uint4 qv = *qs;
                    __builtin_memcpy(&qa, &qv, sizeof(qa));
                } else {
                    qa = (st_half8){};
                }
                st_half8 kf;
                if (kin) {
                    uint2 kw = *reinterpret_cast<const uint2*>(kb + slot_off + c * 16u + half_ * 8u);
                    float4 a = decode_fp8x4(kw.x), b = decode_fp8x4(kw.y);
                    kf[0] = (_Float16)a.x; kf[1] = (_Float16)a.y; kf[2] = (_Float16)a.z; kf[3] = (_Float16)a.w;
                    kf[4] = (_Float16)b.x; kf[5] = (_Float16)b.y; kf[6] = (_Float16)b.z; kf[7] = (_Float16)b.w;
                } else {
                    kf = (st_half8){};
                }
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, kf, sacc);
            }

            float kscale = kin ? ksb[sc_off] : 0.0f;
            float vscale = kin ? vsb[sc_off] : 0.0f;
            // Online softmax ONLY for rows 0..7 (`half_ == 0` holds all 8 Q-heads!); fold `vscale` into `s_p` once!
            if (half_ == 0u) {
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    float sc = kin ? (sacc[i] * kscale) : -1e30f;
                    float mx = sc;
                    mx = fmaxf(mx, __shfl_xor(mx, 8, 32));
                    mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
                    mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
                    mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
                    float mn = fmaxf(m_run[i], mx);
                    float al = exp2f(m_run[i] - mn);
                    float pv = kin ? exp2f(sc - mn) : 0.0f;
                    l_run[i] = l_run[i] * al + pv;
                    m_run[i] = mn;
                    #pragma unroll
                    for (uint32_t c = 0u; c < 16u; ++c) o[c][i] *= al;
                    s_p[warp][i][nl] = (_Float16)pv;
                }
            }

            // Share the 16 keys' `phys_pos` and `vscale` across the warp via shfl (zero duplicate global `vsb` loads!).
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
            st_half8 pa;
            if (nl < 8u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) pa[j] = s_p[warp][nl][half_ * 8u + j];
            } else {
                pa = (st_half8){};
            }

            #pragma unroll
            for (uint32_t vh = 0u; vh < 2u; ++vh) {
                uint32_t v_dim_off = vh * 128u;
                #pragma unroll
                for (uint32_t kr = 0u; kr < 16u; ++kr) {
                    uint32_t k_idx = tile * 16u + kr;
                    uint32_t k_phys = __shfl(phys_pos, kr, 32);
                    float vsc = __shfl(vscale, kr, 32);
                    float4 vv;
                    if (k_idx < n_keys) {
                        vv = decode_fp8x4(reinterpret_cast<const uint32_t*>(vb + static_cast<size_t>(k_phys) * kv_stride + v_dim_off)[l]);
                        vv.x *= vsc; vv.y *= vsc; vv.z *= vsc; vv.w *= vsc;
                    } else {
                        vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    _Float16 h4[4] = { (_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w };
                    uint2 pk;
                    __builtin_memcpy(&pk, h4, sizeof(pk));
                    *reinterpret_cast<uint2*>(&s_mem.v[warp][kr][l * 4u]) = pk;
                }
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    st_half8 vf;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) vf[j] = s_mem.v[warp][half_ * 8u + j][c * 16u + nl];
                    o[vh * 8u + c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, vf, o[vh * 8u + c]);
                }
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
            }
        }

        // Wait for all 4 warps to finish using `s_mem.v` before reusing `s_mem.o` for final reduction!
        __syncthreads();
        if (half_ == 0u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                float s = l_run[i];
                s += __shfl_xor(s, 8, 32); s += __shfl_xor(s, 4, 32); s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
                if (nl == 0u) { s_m[warp][i] = m_run[i]; s_l[warp][i] = s; }
                #pragma unroll
                for (uint32_t c = 0u; c < 16u; ++c) s_mem.o[warp][i][c * 16u + nl] = o[c][i];
            }
        }
        __syncthreads();

        // Final 4-warp reduction + gate: 128 threads = 8 Q-heads x 16 threads x 16 dims (256 dims total!).
        uint32_t hi = threadIdx.x >> 4;
        uint32_t dbase = (threadIdx.x & 15u) * 16u;
        float mb = -1e30f;
        for (uint32_t w = 0u; w < 4u; ++w) if (s_l[w][hi] > 0.0f) mb = fmaxf(mb, s_m[w][hi]);
        float lb = 0.0f;
        float f[4];
        for (uint32_t w = 0u; w < 4u; ++w) {
            f[w] = (s_l[w][hi] > 0.0f) ? exp2f(s_m[w][hi] - mb) : 0.0f;
            lb += s_l[w][hi] * f[w];
        }
        float inv = (lb > 1e-30f) ? (1.0f / lb) : 0.0f;
        size_t out_base = (static_cast<size_t>(r) * n_q_heads + (qh0 + hi)) * 256u + dbase;
        const float* gp = gate + out_base;
        float* op = out + out_base;
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            float acc = 0.0f;
            for (uint32_t w = 0u; w < 4u; ++w) acc = fmaf(s_mem.o[w][hi][dbase + d], f[w], acc);
            op[d] = acc * inv * sigmoid_f32(gp[d]);
        }
        return;
    }

    // Fallback / Split-K decode path (num_splits > 1 or non-8:1 GQA)
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.y;
    uint32_t sp = blockIdx.z;
    if (r >= rows || sp >= num_splits) return;

    const bool gqa8_shared = (blockDim.x == 256u && n_q_heads == n_kv_heads * 8u);
    uint32_t kvh = gqa8_shared ? blockIdx.x : ((blockIdx.x * 4u + warp) / (n_q_heads / n_kv_heads));
    uint32_t qh = gqa8_shared ? (kvh * 8u + warp) : (blockIdx.x * 4u + warp);
    if (qh >= n_q_heads) return;

    uint32_t pos = pos0 + r;
    uint32_t complete_groups = (pos + 1u) >> 2;
    bool is_sparse = (topk_groups != nullptr) && (complete_groups > budget_groups);
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    uint32_t n_keys = is_sparse ? (budget_groups * 4u + tail_len) : (pos + 1u);

    uint32_t k_per_sp = (n_keys + num_splits - 1u) / num_splits;
    uint32_t k_beg = sp * k_per_sp;
    uint32_t k_end = min(k_beg + k_per_sp, n_keys);

    const float4* q4p = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
    const float4 q0 = q4p[lane];
    const float4 q1 = q4p[lane + 32u];

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint32_t* tg_row = is_sparse ? (topk_groups + static_cast<size_t>(r) * budget_groups) : nullptr;
    uint32_t sparse_main = budget_groups * 4u;

    if (gqa8_shared) {
        __shared__ uint32_t s_k[4][64];
        __shared__ uint32_t s_v[4][64];
        __shared__ float s_ksc[4];
        __shared__ float s_vsc[4];

        for (uint32_t kb = k_beg; kb < k_end; kb += 4u) {
            uint32_t n_tile = min(4u, k_end - kb);
            uint32_t ti_load = warp & 3u;
            if (ti_load < n_tile) {
                uint32_t ki = kb + ti_load;
                uint32_t kv_pos;
                if (is_sparse) {
                    kv_pos = (ki < sparse_main) ? ((tg_row[ki >> 2] << 2) | (ki & 3u)) : (tail_start + (ki - sparse_main));
                } else {
                    kv_pos = ki;
                }
                uint32_t phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
                size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;
                if (warp < 4u) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_cache + head_slot * 256u);
                    s_k[ti_load][lane] = kp[lane];
                    s_k[ti_load][lane + 32u] = kp[lane + 32u];
                    if (lane == 0u) s_ksc[ti_load] = k_scales[head_slot] * scale_log2;
                } else {
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_cache + head_slot * 256u);
                    s_v[ti_load][lane] = vp[lane];
                    s_v[ti_load][lane + 32u] = vp[lane + 32u];
                    if (lane == 0u) s_vsc[ti_load] = v_scales[head_slot];
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti >= n_tile) break;
                float4 k0 = decode_fp8x4(s_k[ti][lane]);
                float4 k1 = decode_fp8x4(s_k[ti][lane + 32u]);
                float4 v0 = decode_fp8x4(s_v[ti][lane]);
                float4 v1 = decode_fp8x4(s_v[ti][lane + 32u]);

                float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
                dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
                float logit2 = wave32_sum(dot) * s_ksc[ti];

                float m_new = fmaxf(m_cur, logit2);
                float alpha = exp2f(m_cur - m_new);
                float p = exp2f(logit2 - m_new);
                float pv = p * s_vsc[ti];

                o0.x = fmaf(pv, v0.x, o0.x * alpha);
                o0.y = fmaf(pv, v0.y, o0.y * alpha);
                o0.z = fmaf(pv, v0.z, o0.z * alpha);
                o0.w = fmaf(pv, v0.w, o0.w * alpha);
                o1.x = fmaf(pv, v1.x, o1.x * alpha);
                o1.y = fmaf(pv, v1.y, o1.y * alpha);
                o1.z = fmaf(pv, v1.z, o1.z * alpha);
                o1.w = fmaf(pv, v1.w, o1.w * alpha);
                l_cur = l_cur * alpha + p;
                m_cur = m_new;
            }
            __syncthreads();
        }
    } else {
        for (uint32_t ki = k_beg; ki < k_end; ++ki) {
            uint32_t kv_pos;
            if (is_sparse) {
                kv_pos = (ki < sparse_main) ? ((tg_row[ki >> 2] << 2) | (ki & 3u)) : (tail_start + (ki - sparse_main));
            } else {
                kv_pos = ki;
            }
            uint32_t phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
            size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;

            const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_cache + head_slot * 256u);
            const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_cache + head_slot * 256u);
            float4 k0 = decode_fp8x4(kp[lane]);
            float4 k1 = decode_fp8x4(kp[lane + 32u]);
            float4 v0 = decode_fp8x4(vp[lane]);
            float4 v1 = decode_fp8x4(vp[lane + 32u]);
            float ksc = k_scales[head_slot];
            float vsc = v_scales[head_slot];

            float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
            dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
            float logit2 = wave32_sum(dot) * ksc * scale_log2;

            float m_new = fmaxf(m_cur, logit2);
            float alpha = exp2f(m_cur - m_new);
            float p = exp2f(logit2 - m_new);
            float pv = p * vsc;

            o0.x = fmaf(pv, v0.x, o0.x * alpha);
            o0.y = fmaf(pv, v0.y, o0.y * alpha);
            o0.z = fmaf(pv, v0.z, o0.z * alpha);
            o0.w = fmaf(pv, v0.w, o0.w * alpha);
            o1.x = fmaf(pv, v1.x, o1.x * alpha);
            o1.y = fmaf(pv, v1.y, o1.y * alpha);
            o1.z = fmaf(pv, v1.z, o1.z * alpha);
            o1.w = fmaf(pv, v1.w, o1.w * alpha);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
        }
    }

    if (num_splits == 1u) {
        float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        const float4* gp = reinterpret_cast<const float4*>(gate + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
        float4 g0 = gp[lane], g1 = gp[lane + 32u];
        float4* op = reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
        op[lane] = make_float4(
            o0.x * inv_l * sigmoid_f32(g0.x),
            o0.y * inv_l * sigmoid_f32(g0.y),
            o0.z * inv_l * sigmoid_f32(g0.z),
            o0.w * inv_l * sigmoid_f32(g0.w)
        );
        op[lane + 32u] = make_float4(
            o1.x * inv_l * sigmoid_f32(g1.x),
            o1.y * inv_l * sigmoid_f32(g1.y),
            o1.z * inv_l * sigmoid_f32(g1.z),
            o1.w * inv_l * sigmoid_f32(g1.w)
        );
    } else {
        size_t pidx = (static_cast<size_t>(r) * n_q_heads + qh) * num_splits + sp;
        float4* pop = reinterpret_cast<float4*>(part_o + pidx * 256u);
        pop[lane] = o0;
        pop[lane + 32u] = o1;
        if (lane == 0u) {
            part_m[pidx] = m_cur * 0.6931471805599453f;
            part_l[pidx] = l_cur;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_attn_reduce_f32(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ gate,
    uint32_t n_q_heads,
    uint32_t rows,
    uint32_t num_splits
) {
    uint32_t qh = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (qh >= n_q_heads || r >= rows) return;
    uint32_t tid = threadIdx.x;

    size_t base = (static_cast<size_t>(r) * n_q_heads + qh) * num_splits;
    float m_max = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) m_max = fmaxf(m_max, part_m[base + s]);
    }

    float l_tot = 0.0f;
    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = part_l[base + s];
        if (ls <= 0.0f) continue;
        float w = expf(part_m[base + s] - m_max);
        float4 os = reinterpret_cast<const float4*>(part_o + (base + s) * 256u)[tid];
        o_tot.x = fmaf(w, os.x, o_tot.x);
        o_tot.y = fmaf(w, os.y, o_tot.y);
        o_tot.z = fmaf(w, os.z, o_tot.z);
        o_tot.w = fmaf(w, os.w, o_tot.w);
        l_tot += w * ls;
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float4 gv = reinterpret_cast<const float4*>(gate + (static_cast<size_t>(r) * n_q_heads + qh) * 256u)[tid];
    reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * n_q_heads + qh) * 256u)[tid] = make_float4(
        o_tot.x * inv_l * sigmoid_f32(gv.x),
        o_tot.y * inv_l * sigmoid_f32(gv.y),
        o_tot.z * inv_l * sigmoid_f32(gv.z),
        o_tot.w * inv_l * sigmoid_f32(gv.w)
    );
}

// =================================================================================================
// 6. MoE: 256-Expert Softmax Top-8 Router, 256-Expert GPU Row Grouper, Shared Expert Gate Add
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_router_softmax_topk8_f32(
    uint32_t* __restrict__ route,
    const float* __restrict__ logits,
    uint32_t num_experts,
    uint32_t rows,
    uint32_t row_stride_words,
    uint32_t norm_topk_prob
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    __shared__ float s_warp[8];
    __shared__ float s_max;
    __shared__ float s_sum;

    float lg = (tid < num_experts) ? logits[static_cast<size_t>(r) * num_experts + tid] : -1e30f;

    float wmax = lg;
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor(wmax, off, 32));
    if (lane == 0u) s_warp[wid] = wmax;
    __syncthreads();
    if (tid == 0u) {
        float m = s_warp[0];
        for (uint32_t w = 1u; w < 8u; ++w) m = fmaxf(m, s_warp[w]);
        s_max = m;
    }
    __syncthreads();

    float ex = (tid < num_experts) ? expf(lg - s_max) : 0.0f;
    float wsum = wave32_sum(ex);
    if (lane == 0u) s_warp[wid] = wsum;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) s += s_warp[w];
        s_sum = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();

    float p = (tid < num_experts) ? (ex * s_sum) : -1.0f;

    __shared__ float s_wval[8];
    __shared__ uint32_t s_widx[8];
    __shared__ uint32_t s_ids[8];
    __shared__ float s_wts[8];
    float cur_p = p;
    uint32_t my_id = tid;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        float bv = cur_p;
        uint32_t bi = my_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[wid] = bv;
            s_widx[wid] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float best_v = s_wval[0];
            uint32_t best_i = s_widx[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                float ov = s_wval[w];
                uint32_t oi = s_widx[w];
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            s_ids[k] = best_i;
            s_wts[k] = best_v;
        }
        __syncthreads();
        if (my_id == s_ids[k]) cur_p = -1.0f;
    }

    if (tid < 8u) {
        float w = s_wts[tid];
        if (norm_topk_prob != 0u) {
            float tot = s_wts[0] + s_wts[1] + s_wts[2] + s_wts[3] + s_wts[4] + s_wts[5] + s_wts[6] + s_wts[7];
            if (tot > 1e-12f) w /= tot;
        }
        uint32_t* dst = route + static_cast<size_t>(r) * row_stride_words;
        dst[tid] = s_ids[tid];
        reinterpret_cast<float*>(dst + 8u)[tid] = w;
    }
}

extern "C" __global__ void smalltide_qwen4_moe_group_rows_256(
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    uint32_t rows,
    _Float16* __restrict__ x16,
    const float* __restrict__ x,
    uint32_t n_x
) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < n_x; i += 256u) {
        x16[i] = static_cast<_Float16>(x[i]);
    }

    __shared__ uint16_t s_pe[512];
    __shared__ uint32_t s_wsum[8], s_osum[8];
    __shared__ uint32_t s_tot_nw;
    const uint32_t np_total = rows * 8u;
    if (tid < np_total) s_pe[tid] = static_cast<uint16_t>(route[(tid >> 3) * 16u + (tid & 7u)]);
    if (tid + 256u < np_total) s_pe[tid + 256u] = static_cast<uint16_t>(route[((tid + 256u) >> 3) * 16u + ((tid + 256u) & 7u)]);
    __syncthreads();

    uint32_t slot = slot_table[tid];
    uint32_t cnt = 0u, nw = 0u;
    uint64_t hit_mask = 0ull;
    if (slot != 0xFFFFFFFFu) {
        if (np_total <= 64u) {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) hit_mask |= (1ull << q);
            }
            cnt = static_cast<uint32_t>(__popcll(hit_mask));
        } else {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) ++cnt;
            }
        }
        nw = (cnt + 15u) >> 4;
    }

    const uint32_t lane = tid & 31u, wid = tid >> 5;
    uint32_t w_inc = nw, o_inc = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t w_up = __shfl_up(w_inc, d, 32);
        uint32_t o_up = __shfl_up(o_inc, d, 32);
        if (lane >= d) { w_inc += w_up; o_inc += o_up; }
    }
    if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - cnt;
    __syncthreads();

    if (tid == 0u) {
        uint32_t wt = 0u, ot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t wn = s_wsum[w], on = s_osum[w];
            s_wsum[w] = wt;
            s_osum[w] = ot;
            wt += wn;
            ot += on;
        }
        s_tot_nw = wt;
    }
    __syncthreads();

    wi0 += s_wsum[wid];
    off += s_osum[wid];
    if (cnt > 0u) {
        uint32_t dst = off;
        if (np_total <= 64u) {
            uint64_t m = hit_mask;
            while (m != 0ull) {
                uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                pairs[dst++] = q;
                m &= m - 1ull;
            }
        } else {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) pairs[dst++] = q;
            }
        }
        for (uint32_t p = 0u; p < cnt; p += 16u) {
            uint32_t k = wi0 + (p >> 4);
            work[k * 4u + 0u] = slot;
            work[k * 4u + 1u] = off + p;
            work[k * 4u + 2u] = min(16u, cnt - p);
            work[k * 4u + 3u] = 0u;
        }
    }

    uint32_t cap = (rows <= 16u) ? (rows * 8u) : 256u;
    uint32_t tot_nw = s_tot_nw;
    for (uint32_t k = tot_nw + tid; k < cap; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
}

extern "C" __global__ void smalltide_qwen4_shared_gate_add_f32(
    float* __restrict__ out,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ gate_scalar,
    uint32_t rows,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;
    float s = sigmoid_f32(gate_scalar[static_cast<size_t>(r) * 16u]);
    size_t idx = static_cast<size_t>(r) * h4 + d4;
    float4 rv = reinterpret_cast<const float4*>(routed)[idx];
    float4 sv = reinterpret_cast<const float4*>(shared)[idx];
    reinterpret_cast<float4*>(out)[idx] = make_float4(
        fmaf(s, sv.x, rv.x),
        fmaf(s, sv.y, rv.y),
        fmaf(s, sv.z, rv.z),
        fmaf(s, sv.w, rv.w)
    );
}

extern "C" __global__ void smalltide_qwen4_moe_group_prefill_256(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    uint32_t rows,
    uint32_t item_pairs,
    uint32_t pairs_off_u32,
    uint32_t max_work
) {
    uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_cur[256];
    __shared__ uint32_t s_wi0[256];
    __shared__ uint32_t s_tot_nw;

    s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t total_pairs = rows * 8u;
    for (uint32_t q = tid; q < total_pairs; q += 256u) {
        uint32_t r = q >> 3;
        uint32_t k = q & 7u;
        uint32_t e = route[r * 16u + k];
        if (e < 256u) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t nw = 0u;
        for (uint32_t e = 0u; e < 256u; ++e) {
            uint32_t c = s_cnt[e];
            uint32_t sl = slot_table[e];
            s_off[e] = off;
            s_cur[e] = off;
            s_wi0[e] = nw;
            if (c > 0u && sl != 0xFFFFFFFFu) {
                off += c;
                nw += (c + item_pairs - 1u) / item_pairs;
            }
        }
        s_tot_nw = nw;
    }
    __syncthreads();

    uint32_t* work = desc;
    uint32_t* pairs = desc + pairs_off_u32;

    uint32_t cnt = s_cnt[tid];
    uint32_t slot = slot_table[tid];
    if (cnt > 0u && slot != 0xFFFFFFFFu) {
        uint32_t off = s_off[tid];
        uint32_t wi = s_wi0[tid];
        for (uint32_t p = 0u; p < cnt; p += item_pairs, ++wi) {
            if (wi < max_work) {
                work[wi * 4u + 0u] = slot;
                work[wi * 4u + 1u] = off + p;
                work[wi * 4u + 2u] = min(item_pairs, cnt - p);
                work[wi * 4u + 3u] = 0u;
            }
        }
    }
    uint32_t tot_nw = s_tot_nw;
    for (uint32_t k = tot_nw + tid; k < max_work; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }

    for (uint32_t q = tid; q < total_pairs; q += 256u) {
        uint32_t r = q >> 3;
        uint32_t k = q & 7u;
        uint32_t e = route[r * 16u + k];
        if (e < 256u && slot_table[e] != 0xFFFFFFFFu) {
            uint32_t dst = atomicAdd(&s_cur[e], 1u);
            pairs[dst] = q;
        }
    }
}

// P2b: Low-VGPR, 4 KB LDS `hc_up_mix_reduce` specialized for `rows <= 4` (e.g. MTP `K=1..3`!).
// (4x less LDS & 4x fewer live VGPRs vs 16-row version; `rows >= 4` routes to WMMA prefill kernel.)
extern "C" __global__ void smalltide_qwen4_hc_up_mix_reduce_fp8_f32(
    float* __restrict__ x_mixed,
    const float* __restrict__ hc_down,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t d = blockIdx.x * 4u + warp;
    if (d >= hidden) return;

    __shared__ __align__(16) float s_x[4][256];
    float inv_c = 1.0f / static_cast<float>(hc_count);
    uint32_t total_x = rows * 256u;
    for (uint32_t idx = tid; idx < total_x; idx += 128u) {
        float v = hc_down[idx] * inv_c;
        s_x[idx >> 8][idx & 255u] = v / (1.0f + expf(-v));
    }
    __syncthreads();

    float mix[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint32_t wrow = s * hidden + d;
        uint2 w8 = reinterpret_cast<const uint2*>(w_fp8 + static_cast<size_t>(wrow) * 256u)[lane];
        float4 w0 = decode_fp8x4(w8.x);
        float4 w1 = decode_fp8x4(w8.y);
        float sc_w = row_scales[wrow];

        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (r < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(s_x[r]);
                float4 x0 = x4[lane * 2u + 0u];
                float4 x1 = x4[lane * 2u + 1u];
                float dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, w0.w * x0.w)));
                dot = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, dot))));
                float u = wave32_sum(dot) * sc_w;
                if (lane == 0u) {
                    float hn = h_norm[(static_cast<size_t>(r) * hc_count + s) * hidden + d];
                    mix[r] = fmaf(sigmoid_f32(u), hn, mix[r]);
                }
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            x_mixed[static_cast<size_t>(r) * hidden + d] = mix[r] * inv_c;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_hc_down_inj_fp8_f32(
    float* __restrict__ y_down,
    float* __restrict__ y_inj,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ sc_down,
    const uint8_t* __restrict__ w_inj,
    const float* __restrict__ sc_inj,
    uint32_t rows,
    uint32_t n_down,
    uint32_t n_inj,
    uint32_t k_cols
) {
    uint32_t b = blockIdx.x;
    bool is_inj = (b >= n_down);
    uint32_t row_w = is_inj ? (b - n_down) : b;
    if (is_inj && row_w >= n_inj) return;

    const uint8_t* wp = (is_inj ? w_inj : w_down) + static_cast<size_t>(row_w) * k_cols;
    float sc = is_inj ? sc_inj[row_w] : sc_down[row_w];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t k16 = k_cols >> 4;
    for (uint32_t i = tid; i < k16; i += 256u) {
        uint4 wv = reinterpret_cast<const uint4*>(wp)[i];
        float4 f0 = decode_fp8x4(wv.x);
        float4 f1 = decode_fp8x4(wv.y);
        float4 f2 = decode_fp8x4(wv.z);
        float4 f3 = decode_fp8x4(wv.w);
        uint32_t x4_off = i << 2;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + x4_off;
                float4 x0 = xp[0u];
                float4 x1 = xp[1u];
                float4 x2 = xp[2u];
                float4 x3 = xp[3u];
                float s = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
                s = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, s))));
                s = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, s))));
                s = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, fmaf(f3.w, x3.w, s))));
                acc[r] += s;
            }
        }
    }

    __shared__ float s_red[8][8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < rows) {
            float ws = wave32_sum(acc[r]);
            if (lane == 0u) s_red[r][wid] = ws;
        }
    }
    __syncthreads();

    if (tid < rows) {
        float tot = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3]
                  + s_red[tid][4] + s_red[tid][5] + s_red[tid][6] + s_red[tid][7];
        if (is_inj) {
            y_inj[static_cast<size_t>(tid) * n_inj + row_w] = tot * sc;
        } else {
            y_down[static_cast<size_t>(tid) * n_down + row_w] = tot * sc;
        }
    }
}

// Fused Prefill `scale_silu(hc_down / C)` + FP8 WMMA `hc.up [C*H, 256]` + `hc_mix_reduce -> x_mixed`:
// Completely eliminates writing and reading `sc.hc_up [rows, 8192]` (5.12 GB GDDR6 traffic per 1024 tokens)!
// 2 warps/block share 16 M-rows of `hc_down` in 8 KB LDS (`s_a[16][256]` FP16), each warp covers 32 H-cols.
//   Grid: (ceil(hidden / 64), ceil(rows / 16), 1), Block: 64
extern "C" __global__ void smalltide_qwen4_hc_up_mix_reduce_prefill_fp8_f32(
    float* __restrict__ x_mixed,
    const float* __restrict__ hc_down,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t l = tid & 31u;
    uint32_t nl = l & 15u;
    uint32_t half_ = l >> 4;
    uint32_t m0 = blockIdx.y * 16u;
    uint32_t d0 = (blockIdx.x * 2u + warp) * 32u;
    if (m0 >= rows) return;

    __shared__ __align__(16) _Float16 s_a[16][256];
    float inv_c = 1.0f / static_cast<float>(hc_count);
    // Cooperatively load [16, 256] hc_down -> apply scale_silu -> store FP16 in LDS (8 KB).
    for (uint32_t idx4 = tid; idx4 < 16u * 64u; idx4 += 64u) {
        uint32_t rr = idx4 >> 6;
        uint32_t k4 = idx4 & 63u;
        uint32_t gr = m0 + rr;
        if (gr < rows) {
            float4 v = reinterpret_cast<const float4*>(hc_down + static_cast<size_t>(gr) * 256u)[k4];
            float v0 = v.x * inv_c; v0 = v0 / (1.0f + expf(-v0));
            float v1 = v.y * inv_c; v1 = v1 / (1.0f + expf(-v1));
            float v2 = v.z * inv_c; v2 = v2 / (1.0f + expf(-v2));
            float v3 = v.w * inv_c; v3 = v3 / (1.0f + expf(-v3));
            _Float16 h4[4] = { (_Float16)v0, (_Float16)v1, (_Float16)v2, (_Float16)v3 };
            uint2 pk;
            __builtin_memcpy(&pk, h4, sizeof(pk));
            *reinterpret_cast<uint2*>(&s_a[rr][k4 * 4u]) = pk;
        } else {
            *reinterpret_cast<uint2*>(&s_a[rr][k4 * 4u]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    if (d0 >= hidden) return;
    uint32_t d_col[2] = { d0 + nl, d0 + 16u + nl };
    bool d_ok[2] = { d_col[0] < hidden, d_col[1] < hidden };

    st_float8 mix[2];
    mix[0] = (st_float8){};
    mix[1] = (st_float8){};

    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    uint32_t hoff = half_ * 16u;

    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint32_t wrow0 = s * hidden + (d_ok[0] ? d_col[0] : 0u);
        uint32_t wrow1 = s * hidden + (d_ok[1] ? d_col[1] : 0u);
        const uint8_t* wr0 = w_fp8 + static_cast<size_t>(wrow0) * 256u;
        const uint8_t* wr1 = w_fp8 + static_cast<size_t>(wrow1) * 256u;

        st_float8 u0 = (st_float8){};
        st_float8 u1 = (st_float8){};
        #pragma unroll
        for (uint32_t k = 0u; k < 256u; k += 32u) {
            uint32_t base = k + hoff;
            const uint4* ap = reinterpret_cast<const uint4*>(&s_a[nl][base]);
            st_half8 a0, a1;
            uint4 av0 = ap[0], av1 = ap[1];
            __builtin_memcpy(&a0, &av0, sizeof(a0));
            __builtin_memcpy(&a1, &av1, sizeof(a1));

            uint4 wv0 = d_ok[0] ? *reinterpret_cast<const uint4*>(wr0 + base) : zero;
            float4 f0a = decode_fp8x4(wv0.x), f0b = decode_fp8x4(wv0.y);
            float4 f0c = decode_fp8x4(wv0.z), f0d = decode_fp8x4(wv0.w);
            st_half8 b00, b01;
            b00[0] = (_Float16)f0a.x; b00[1] = (_Float16)f0a.y; b00[2] = (_Float16)f0a.z; b00[3] = (_Float16)f0a.w;
            b00[4] = (_Float16)f0b.x; b00[5] = (_Float16)f0b.y; b00[6] = (_Float16)f0b.z; b00[7] = (_Float16)f0b.w;
            b01[0] = (_Float16)f0c.x; b01[1] = (_Float16)f0c.y; b01[2] = (_Float16)f0c.z; b01[3] = (_Float16)f0c.w;
            b01[4] = (_Float16)f0d.x; b01[5] = (_Float16)f0d.y; b01[6] = (_Float16)f0d.z; b01[7] = (_Float16)f0d.w;
            u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b00, u0);
            u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b01, u0);

            uint4 wv1 = d_ok[1] ? *reinterpret_cast<const uint4*>(wr1 + base) : zero;
            float4 f1a = decode_fp8x4(wv1.x), f1b = decode_fp8x4(wv1.y);
            float4 f1c = decode_fp8x4(wv1.z), f1d = decode_fp8x4(wv1.w);
            st_half8 b10, b11;
            b10[0] = (_Float16)f1a.x; b10[1] = (_Float16)f1a.y; b10[2] = (_Float16)f1a.z; b10[3] = (_Float16)f1a.w;
            b10[4] = (_Float16)f1b.x; b10[5] = (_Float16)f1b.y; b10[6] = (_Float16)f1b.z; b10[7] = (_Float16)f1b.w;
            b11[0] = (_Float16)f1c.x; b11[1] = (_Float16)f1c.y; b11[2] = (_Float16)f1c.z; b11[3] = (_Float16)f1c.w;
            b11[4] = (_Float16)f1d.x; b11[5] = (_Float16)f1d.y; b11[6] = (_Float16)f1d.z; b11[7] = (_Float16)f1d.w;
            u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b10, u1);
            u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b11, u1);
        }

        float sc0 = d_ok[0] ? row_scales[wrow0] : 0.0f;
        float sc1 = d_ok[1] ? row_scales[wrow1] : 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t mm = m0 + half_ * 8u + i;
            if (mm < rows) {
                size_t hn_base = (static_cast<size_t>(mm) * hc_count + s) * hidden;
                if (d_ok[0]) {
                    float hn = h_norm[hn_base + d_col[0]];
                    mix[0][i] = fmaf(sigmoid_f32(u0[i] * sc0), hn, mix[0][i]);
                }
                if (d_ok[1]) {
                    float hn = h_norm[hn_base + d_col[1]];
                    mix[1][i] = fmaf(sigmoid_f32(u1[i] * sc1), hn, mix[1][i]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t mm = m0 + half_ * 8u + i;
        if (mm < rows) {
            size_t out_base = static_cast<size_t>(mm) * hidden;
            if (d_ok[0]) x_mixed[out_base + d_col[0]] = mix[0][i] * inv_c;
            if (d_ok[1]) x_mixed[out_base + d_col[1]] = mix[1][i] * inv_c;
        }
    }
}

// =============================================================================
// P1b: Batched Speculative Rollback Kernels (80 sequential launches -> 2 parallel launches!)
// =============================================================================

// Replays `keep` accepted tokens across ALL `num_layers` (30) GDN layers + restores `g.conv`
// from `gdn_conv_hist + keep * qkv_stride` in ONE single parallel GPU launch!
// Descriptor per layer (`desc_u64 + gi * 8`):
//   [0]=conv_dst, [1]=conv_hist, [2]=ssm, [3]=qkv, [4]=beta, [5]=g
// Grid: (num_v_heads * 8, num_layers, 1), Block: (128, 1, 1)
extern "C" __global__ void smalltide_qwen4_gdn_rollback_batch_f32(
    const uint64_t* __restrict__ desc_u64,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t conv_elems,
    uint32_t keep
) {
    uint32_t gi = blockIdx.y;
    const uint64_t* d = desc_u64 + static_cast<size_t>(gi) * 8u;
    float* __restrict__ state_io = reinterpret_cast<float*>(d[2]);
    const float* __restrict__ qkv_conv = reinterpret_cast<const float*>(d[3]);
    const float* __restrict__ beta = reinterpret_cast<const float*>(d[4]);
    const float* __restrict__ g = reinterpret_cast<const float*>(d[5]);

    const uint32_t key_dim = num_k_heads * 128u;
    const uint32_t val_dim = num_v_heads * 128u;
    const uint32_t qkv_stride = 2u * key_dim + val_dim;

    // Block 0 of each layer concurrently restores `g.conv` from `conv_hist[keep..]`.
    if (blockIdx.x == 0u) {
        float4* __restrict__ cdst = reinterpret_cast<float4*>(d[0]);
        const float4* __restrict__ csrc = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(d[1]) + static_cast<size_t>(keep) * qkv_stride
        );
        uint32_t n4 = conv_elems >> 2;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            cdst[i] = csrc[i];
        }
    }

    uint32_t hv = blockIdx.x >> 3;
    uint32_t v_blk = blockIdx.x & 7u;
    if (hv >= num_v_heads) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = v_blk * 16u + warp * 4u;
    uint32_t hk = hv / (num_v_heads / num_k_heads);

    size_t s_head_base = static_cast<size_t>(hv) * 128u * 32u;
    float4* s4 = reinterpret_cast<float4*>(state_io) + s_head_base;
    float4 s0 = s4[static_cast<size_t>(v0 + 0u) * 32u + lane];
    float4 s1 = s4[static_cast<size_t>(v0 + 1u) * 32u + lane];
    float4 s2 = s4[static_cast<size_t>(v0 + 2u) * 32u + lane];
    float4 s3 = s4[static_cast<size_t>(v0 + 3u) * 32u + lane];

    const float LOG2E = 1.4426950408889634f;
    for (uint32_t t = 0u; t < keep; ++t) {
        const float* row_ptr = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        float4 kv = reinterpret_cast<const float4*>(row_ptr + key_dim + static_cast<size_t>(hk) * 128u)[lane];
        float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        float k_inv = rsqrtf(wave32_sum(ksq) + 1e-6f);
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        float decay = exp2f(g[static_cast<size_t>(t) * num_v_heads + hv] * LOG2E);
        float bt = beta[static_cast<size_t>(t) * num_v_heads + hv];
        float4 vv = *reinterpret_cast<const float4*>(row_ptr + 2u * key_dim + static_cast<size_t>(hv) * 128u + v0);

        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        float m0 = wave32_sum(fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w))));
        float m1 = wave32_sum(fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w))));
        float m2 = wave32_sum(fmaf(s2.x, kv.x, fmaf(s2.y, kv.y, fmaf(s2.z, kv.z, s2.w * kv.w))));
        float m3 = wave32_sum(fmaf(s3.x, kv.x, fmaf(s3.y, kv.y, fmaf(s3.z, kv.z, s3.w * kv.w))));

        float d0 = (vv.x - m0) * bt;
        float d1 = (vv.y - m1) * bt;
        float d2 = (vv.z - m2) * bt;
        float d3 = (vv.w - m3) * bt;

        s0.x = fmaf(kv.x, d0, s0.x); s0.y = fmaf(kv.y, d0, s0.y); s0.z = fmaf(kv.z, d0, s0.z); s0.w = fmaf(kv.w, d0, s0.w);
        s1.x = fmaf(kv.x, d1, s1.x); s1.y = fmaf(kv.y, d1, s1.y); s1.z = fmaf(kv.z, d1, s1.z); s1.w = fmaf(kv.w, d1, s1.w);
        s2.x = fmaf(kv.x, d2, s2.x); s2.y = fmaf(kv.y, d2, s2.y); s2.z = fmaf(kv.z, d2, s2.z); s2.w = fmaf(kv.w, d2, s2.w);
        s3.x = fmaf(kv.x, d3, s3.x); s3.y = fmaf(kv.y, d3, s3.y); s3.z = fmaf(kv.z, d3, s3.z); s3.w = fmaf(kv.w, d3, s3.w);
    }

    s4[static_cast<size_t>(v0 + 0u) * 32u + lane] = s0;
    s4[static_cast<size_t>(v0 + 1u) * 32u + lane] = s1;
    s4[static_cast<size_t>(v0 + 2u) * 32u + lane] = s2;
    s4[static_cast<size_t>(v0 + 3u) * 32u + lane] = s3;
}

// Restores `ik_tail` from `ik_tail_snap` and replays `keep` accepted tokens into `ik_comp`
// across ALL `num_layers` (10) QSA layers in ONE single parallel GPU launch!
// Descriptor per layer (`desc_u64 + qi * 6`):
//   [0]=ik_comp, [1]=ik_tail, [2]=ik_tail_snap, [3]=index_qk, [4]=k_ln_w, [5]=0
// Grid: (num_layers, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void smalltide_qwen4_qsa_rollback_batch_f32(
    const uint64_t* __restrict__ desc_u64,
    uint32_t pos0,
    uint32_t keep,
    float log2_theta,
    float eps,
    int32_t rope_delta
) {
    uint32_t qi = blockIdx.x;
    const uint64_t* d = desc_u64 + static_cast<size_t>(qi) * 6u;
    _Float16* __restrict__ ik_comp = reinterpret_cast<_Float16*>(d[0]);
    float* __restrict__ ik_tail = reinterpret_cast<float*>(d[1]);
    const float* __restrict__ ik_tail_snap = reinterpret_cast<const float*>(d[2]);
    const float* __restrict__ index_qk = reinterpret_cast<const float*>(d[3]);
    const float* __restrict__ k_ln_w = reinterpret_cast<const float*>(d[4]);

    uint32_t lane = threadIdx.x & 31u;
    float4 nw = reinterpret_cast<const float4*>(k_ln_w)[lane];
    float4 t0 = reinterpret_cast<const float4*>(ik_tail_snap + 0u * 128u)[lane];
    float4 t1 = reinterpret_cast<const float4*>(ik_tail_snap + 1u * 128u)[lane];
    float4 t2 = reinterpret_cast<const float4*>(ik_tail_snap + 2u * 128u)[lane];
    float4 t3 = reinterpret_cast<const float4*>(ik_tail_snap + 3u * 128u)[lane];

    __shared__ float s_k[128];
    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(lane)) / 64.0f);

    for (uint32_t r = 0u; r < keep; ++r) {
        uint32_t pos = pos0 + r;
        uint32_t slot = pos & 3u;
        float4 kv = reinterpret_cast<const float4*>(index_qk + static_cast<size_t>(r) * 640u + 512u)[lane];
        if (slot == 0u) t0 = kv;
        else if (slot == 1u) t1 = kv;
        else if (slot == 2u) t2 = kv;
        else t3 = kv;

        if (slot == 3u) {
            uint32_t grp = pos >> 2;
            float4 m = make_float4(
                0.25f * (t0.x + t1.x + t2.x + t3.x),
                0.25f * (t0.y + t1.y + t2.y + t3.y),
                0.25f * (t0.z + t1.z + t2.z + t3.z),
                0.25f * (t0.w + t1.w + t2.w + t3.w)
            );
            float sq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, m.w * m.w)));
            float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);
            reinterpret_cast<float4*>(s_k)[lane] = make_float4(
                m.x * inv * (1.0f + nw.x),
                m.y * inv * (1.0f + nw.y),
                m.z * inv * (1.0f + nw.z),
                m.w * inv * (1.0f + nw.w)
            );
            __syncthreads();

            float p_rope = static_cast<float>(static_cast<int32_t>(grp * 4u) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_k[lane];
            float x1 = s_k[lane + 32u];
            s_k[lane]       = x0 * cs - x1 * sn;
            s_k[lane + 32u] = x1 * cs + x0 * sn;
            __syncthreads();

            float4 out4 = reinterpret_cast<const float4*>(s_k)[lane];
            _Float16* dst = ik_comp + static_cast<size_t>(grp) * 128u + lane * 4u;
            dst[0] = static_cast<_Float16>(out4.x);
            dst[1] = static_cast<_Float16>(out4.y);
            dst[2] = static_cast<_Float16>(out4.z);
            dst[3] = static_cast<_Float16>(out4.w);
        }
    }

    reinterpret_cast<float4*>(ik_tail + 0u * 128u)[lane] = t0;
    reinterpret_cast<float4*>(ik_tail + 1u * 128u)[lane] = t1;
    reinterpret_cast<float4*>(ik_tail + 2u * 128u)[lane] = t2;
    reinterpret_cast<float4*>(ik_tail + 3u * 128u)[lane] = t3;
}

// =============================================================================
// P2a: Fused `moe_post_rows` + `shared_gate_add` + `qwen4_hc_inject` + next `hc_norm`
// Eliminates 40 kernel launches/step AND 100% of `sc.block_out` DRAM round-trips!
// Grid: (hc_count, rows, 1), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ void smalltide_qwen4_moe_post_hc_inject_f32(
    float* __restrict__ hyper,
    const float* __restrict__ moe_tmp,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ route,
    const float* __restrict__ inj_raw,
    float* __restrict__ h_norm_out,
    const float* __restrict__ norm_w,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden,
    float eps
) {
    uint32_t s = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || s >= hc_count) return;

    uint32_t tid = threadIdx.x;
    uint32_t h4 = hidden >> 2;
    float inv_c = 1.0f / static_cast<float>(hc_count);
    float w = 2.0f * sigmoid_f32(inj_raw[static_cast<size_t>(r) * 16u + s] * inv_c);
    bool has_sh = (shared_out != nullptr);
    float sh_g = has_sh ? sigmoid_f32(shared_gate[static_cast<size_t>(r) * 16u]) : 0.0f;

    __shared__ float s_wt[8];
    __shared__ uint32_t s_mask;
    if (tid == 0u) {
        const uint32_t* ids = route + static_cast<size_t>(r) * 16u;
        const float* wts = reinterpret_cast<const float*>(ids + 8u);
        float tot = 0.0f, ex = 0.0f;
        uint32_t mask = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float wk = wts[k];
            tot += wk;
            if (slot_table[ids[k]] != 0xFFFFFFFFu) {
                ex += wk;
                mask |= (1u << k);
            }
        }
        float renorm = (ex > 1e-8f) ? (tot / ex) : 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            s_wt[k] = (mask & (1u << k)) ? (wts[k] * renorm) : 0.0f;
        }
        s_mask = mask;
    }
    __syncthreads();
    uint32_t mask = s_mask;

    const float4* sp = has_sh ? reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(r) * hidden) : nullptr;
    float4* hp = reinterpret_cast<float4*>(hyper + (static_cast<size_t>(r) * hc_count + s) * hidden);
    const float4* tmp_base = reinterpret_cast<const float4*>(moe_tmp + static_cast<size_t>(r) * 8u * hidden);

    if (h_norm_out == nullptr) {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_sh) {
                float4 sv = sp[i];
                yv = make_float4(sh_g * sv.x, sh_g * sv.y, sh_g * sv.z, sh_g * sv.w);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (mask & (1u << k)) {
                    float wk = s_wt[k];
                    float4 tv = tmp_base[static_cast<size_t>(k) * h4 + i];
                    yv.x = fmaf(wk, tv.x, yv.x);
                    yv.y = fmaf(wk, tv.y, yv.y);
                    yv.z = fmaf(wk, tv.z, yv.z);
                    yv.w = fmaf(wk, tv.w, yv.w);
                }
            }
            float4 hv = hp[i];
            hp[i] = make_float4(
                fmaf(w, yv.x, hv.x),
                fmaf(w, yv.y, hv.y),
                fmaf(w, yv.z, hv.z),
                fmaf(w, yv.w, hv.w)
            );
        }
        return;
    }

    float sq = 0.0f;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h4 == 512u) {
        float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_sh) {
            float4 s0 = sp[tid], s1 = sp[tid + 256u];
            y0 = make_float4(sh_g * s0.x, sh_g * s0.y, sh_g * s0.z, sh_g * s0.w);
            y1 = make_float4(sh_g * s1.x, sh_g * s1.y, sh_g * s1.z, sh_g * s1.w);
        }
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (mask & (1u << k)) {
                float wk = s_wt[k];
                const float4* tk = tmp_base + static_cast<size_t>(k) * 512u;
                float4 t0 = tk[tid], t1 = tk[tid + 256u];
                y0.x = fmaf(wk, t0.x, y0.x); y0.y = fmaf(wk, t0.y, y0.y);
                y0.z = fmaf(wk, t0.z, y0.z); y0.w = fmaf(wk, t0.w, y0.w);
                y1.x = fmaf(wk, t1.x, y1.x); y1.y = fmaf(wk, t1.y, y1.y);
                y1.z = fmaf(wk, t1.z, y1.z); y1.w = fmaf(wk, t1.w, y1.w);
            }
        }
        float4 h0 = hp[tid], h1 = hp[tid + 256u];
        r0 = make_float4(fmaf(w, y0.x, h0.x), fmaf(w, y0.y, h0.y), fmaf(w, y0.z, h0.z), fmaf(w, y0.w, h0.w));
        hp[tid] = r0;
        r1 = make_float4(fmaf(w, y1.x, h1.x), fmaf(w, y1.y, h1.y), fmaf(w, y1.z, h1.z), fmaf(w, y1.w, h1.w));
        hp[tid + 256u] = r1;
        sq = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)));
        sq = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq))));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_sh) {
                float4 sv = sp[i];
                yv = make_float4(sh_g * sv.x, sh_g * sv.y, sh_g * sv.z, sh_g * sv.w);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (mask & (1u << k)) {
                    float wk = s_wt[k];
                    float4 tv = tmp_base[static_cast<size_t>(k) * h4 + i];
                    yv.x = fmaf(wk, tv.x, yv.x);
                    yv.y = fmaf(wk, tv.y, yv.y);
                    yv.z = fmaf(wk, tv.z, yv.z);
                    yv.w = fmaf(wk, tv.w, yv.w);
                }
            }
            float4 hv = hp[i];
            float4 nv = make_float4(fmaf(w, yv.x, hv.x), fmaf(w, yv.y, hv.y), fmaf(w, yv.z, hv.z), fmaf(w, yv.w, hv.w));
            hp[i] = nv;
            sq = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, sq))));
        }
    }

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    const float4* wp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(s) * hidden);
    float4* op = reinterpret_cast<float4*>(h_norm_out + (static_cast<size_t>(r) * hc_count + s) * hidden);
    if (h4 == 512u) {
        float4 w0 = wp[tid];
        op[tid] = make_float4(r0.x * inv * (1.0f + w0.x), r0.y * inv * (1.0f + w0.y), r0.z * inv * (1.0f + w0.z), r0.w * inv * (1.0f + w0.w));
        float4 w1 = wp[tid + 256u];
        op[tid + 256u] = make_float4(r1.x * inv * (1.0f + w1.x), r1.y * inv * (1.0f + w1.y), r1.z * inv * (1.0f + w1.z), r1.w * inv * (1.0f + w1.w));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 hv = hp[i], wv = wp[i];
            op[i] = make_float4(hv.x * inv * (1.0f + wv.x), hv.y * inv * (1.0f + wv.y), hv.z * inv * (1.0f + wv.z), hv.w * inv * (1.0f + wv.w));
        }
    }
}
