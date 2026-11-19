// E65: llama.cpp b9246 k-quant reference quantizers (no imatrix: the path llama-quantize takes for plain Q3_K_M /
// Q4_K_M), copied from ggml/src/ggml-quants.c (quantize_row_q{3,4,5,6}_K_ref, make_q3_quants, make_qkx2_quants,
// make_qx_quants, nearest_int) and ggml-impl.h (fp32<->fp16), with ONE change: the final integer code of every weight
// (the `l = nearest_int(...)` after the block scales are fixed) goes through rnd_code(), which with mode 0 is exactly
// nearest_int (so mode 0 must reproduce the GGUF bytes bit-exactly). Scales, mins and super-block scales are always
// llama.cpp's. Randomisation (counter-based RNG: splitmix64 of (seed, salt, element index) -> reproducible, no state):
//   mode 1  SR  stochastic rounding: l = floor(v + u), u ~ U[0,1)  (unbiased; error variance ~2x RTN)
//   mode 2  NT  near-tie random rounding: if |frac(v) - 0.5| < delta, l = floor(v) + Bernoulli(1/2), else nearest
//   (both are clamped to the code range afterwards, exactly as the RTN code).
// Build: gcc -O2 -ffp-contract=off -fPIC -shared -o kq65.so kq65.c -lm   (no -march / fast-math: keep float order)
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>

#define QK_K 256
#define GROUP_MAX_EPS 1e-15f
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
typedef uint16_t ggml_half;

typedef struct { uint8_t hmask[QK_K/8]; uint8_t qs[QK_K/4]; uint8_t scales[12]; ggml_half d; } block_q3_K;
typedef struct { ggml_half d; ggml_half dmin; uint8_t scales[12]; uint8_t qs[QK_K/2]; } block_q4_K;
typedef struct { ggml_half d; ggml_half dmin; uint8_t scales[12]; uint8_t qh[QK_K/8]; uint8_t qs[QK_K/2]; } block_q5_K;
typedef struct { uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; ggml_half d; } block_q6_K;
_Static_assert(sizeof(block_q3_K) == 110, "q3"); _Static_assert(sizeof(block_q4_K) == 144, "q4");
_Static_assert(sizeof(block_q5_K) == 176, "q5"); _Static_assert(sizeof(block_q6_K) == 210, "q6");

static inline float fp32_from_bits(uint32_t w) { float f; memcpy(&f, &w, 4); return f; }
static inline uint32_t fp32_to_bits(float f) { uint32_t w; memcpy(&w, &f, 4); return w; }
static inline float FP16_TO_FP32(ggml_half h) {
    const uint32_t w = (uint32_t) h << 16; const uint32_t sign = w & UINT32_C(0x80000000); const uint32_t two_w = w + w;
    const uint32_t exp_offset = UINT32_C(0xE0) << 23; const float exp_scale = 0x1.0p-112f;
    const float normalized_value = fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = UINT32_C(126) << 23; const float magic_bias = 0.5f;
    const float denormalized_value = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;
    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign | (two_w < denormalized_cutoff ? fp32_to_bits(denormalized_value) : fp32_to_bits(normalized_value));
    return fp32_from_bits(result);
}
static inline ggml_half FP32_TO_FP16(float f) {
    const float scale_to_inf = 0x1.0p+112f; const float scale_to_zero = 0x1.0p-110f;
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w = fp32_to_bits(f); const uint32_t shl1_w = w + w; const uint32_t sign = w & UINT32_C(0x80000000);
    uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000)) bias = UINT32_C(0x71000000);
    base = fp32_from_bits((bias >> 1) + UINT32_C(0x07800000)) + base;
    const uint32_t bits = fp32_to_bits(base);
    const uint32_t exp_bits = (bits >> 13) & UINT32_C(0x00007C00); const uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign);
}

static inline int nearest_int(float fval) {
    float val = fval + 12582912.f; int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// ---------------- randomised final code ----------------
static int g_mode = 0; static float g_delta = 0.1f; static uint64_t g_seed = 0, g_salt = 0;
static int64_t g_count[3];   // [0] codes evaluated, [1] codes differing from RTN (before clamp), [2] reserved
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL; x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static inline float unif(int64_t idx) {
    uint64_t h = splitmix64(splitmix64(g_seed * 0x100000001B3ULL + g_salt) ^ (uint64_t) idx);
    return (float) (h >> 40) * (1.0f / 16777216.0f);   // 24 random bits -> [0, 1)
}
static inline int rnd_code(float v, int64_t idx) {
    int l0 = nearest_int(v);
    if (g_mode == 0) return l0;
    int l;
    float fl = floorf(v), fr = v - fl;
    if (g_mode == 1) l = (int) fl + (unif(idx) < fr ? 1 : 0);
    else l = fabsf(fr - 0.5f) < g_delta ? (int) fl + (unif(idx) < 0.5f ? 1 : 0) : l0;
    g_count[0]++; if (l != l0) g_count[1]++;
    return l;
}

// ---------------- verbatim helpers ----------------
static float make_qx_quants(int n, int nmax, const float * x, int8_t * L, int rmse_type, const float * qw) {
    float max = 0; float amax = 0;
    for (int i = 0; i < n; ++i) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < GROUP_MAX_EPS) { for (int i = 0; i < n; ++i) L[i] = 0; return 0.f; }
    float iscale = -nmax / max;
    if (rmse_type == 0) {
        for (int i = 0; i < n; ++i) { int l = nearest_int(iscale * x[i]); L[i] = nmax + MAX(-nmax, MIN(nmax-1, l)); }
        return 1/iscale;
    }
    bool return_early = false;
    if (rmse_type < 0) { rmse_type = -rmse_type; return_early = true; }
    float sumlx = 0; float suml2 = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * x[i]); l = MAX(-nmax, MIN(nmax-1, l)); L[i] = l + nmax;
        float w = qw ? qw[i] : rmse_type == 1 ? x[i] * x[i] : rmse_type == 2 ? 1 : rmse_type == 3 ? fabsf(x[i]) : sqrtf(fabsf(x[i]));
        sumlx += w*x[i]*l; suml2 += w*l*l;
    }
    float scale = suml2 ? sumlx/suml2 : 0.0f;
    if (return_early) return suml2 > 0 ? 0.5f*(scale + 1/iscale) : 1/iscale;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        iscale = -(nmax + 0.1f*is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]); l = MAX(-nmax, MIN(nmax-1, l));
            float w = qw ? qw[i] : rmse_type == 1 ? x[i] * x[i] : rmse_type == 2 ? 1 : rmse_type == 3 ? fabsf(x[i]) : sqrtf(fabsf(x[i]));
            sumlx += w*x[i]*l; suml2 += w*l*l;
        }
        if (suml2 > 0 && sumlx*sumlx > best*suml2) {
            for (int i = 0; i < n; ++i) { int l = nearest_int(iscale * x[i]); L[i] = nmax + MAX(-nmax, MIN(nmax-1, l)); }
            scale = sumlx/suml2; best = scale*sumlx;
        }
    }
    return scale;
}

static float make_q3_quants(int n, int nmax, const float * x, int8_t * L, bool do_rmse) {
    float max = 0; float amax = 0;
    for (int i = 0; i < n; ++i) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < GROUP_MAX_EPS) { for (int i = 0; i < n; ++i) { L[i] = 0; } return 0.f; }
    float iscale = -nmax / max;
    if (do_rmse) {
        float sumlx = 0; float suml2 = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]); l = MAX(-nmax, MIN(nmax-1, l)); L[i] = l;
            float w = x[i]*x[i]; sumlx += w*x[i]*l; suml2 += w*l*l;
        }
        for (int itry = 0; itry < 5; ++itry) {
            int n_changed = 0;
            for (int i = 0; i < n; ++i) {
                float w = x[i]*x[i];
                float slx = sumlx - w*x[i]*L[i];
                if (slx > 0) {
                    float sl2 = suml2 - w*L[i]*L[i];
                    int new_l = nearest_int(x[i] * sl2 / slx);
                    new_l = MAX(-nmax, MIN(nmax-1, new_l));
                    if (new_l != L[i]) {
                        slx += w*x[i]*new_l; sl2 += w*new_l*new_l;
                        if (sl2 > 0 && slx*slx*suml2 > sumlx*sumlx*sl2) { L[i] = new_l; sumlx = slx; suml2 = sl2; ++n_changed; }
                    }
                }
            }
            if (!n_changed) break;
        }
        for (int i = 0; i < n; ++i) L[i] += nmax;
        return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
    }
    for (int i = 0; i < n; ++i) { int l = nearest_int(iscale * x[i]); l = MAX(-nmax, MIN(nmax-1, l)); L[i] = l + nmax; }
    return 1/iscale;
}

static float make_qkx2_quants(int n, int nmax, const float * x, const float * weights, uint8_t * L, float * the_min,
        uint8_t * Laux, float rmin, float rdelta, int nstep, bool use_mad) {
    float min = x[0]; float max = x[0]; float sum_w = weights[0]; float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i]; sum_w += w; sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) { for (int i = 0; i < n; ++i) L[i] = 0; *the_min = -min; return 0.f; }
    float iscale = nmax/(max - min);
    float scale = 1/iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale*(x[i] - min)); L[i] = MAX(0, MIN(nmax, l));
        float diff = scale * L[i] + min - x[i]; diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights[i]; best_error += w * diff;
    }
    if (nstep < 1) { *the_min = -min; return scale; }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta*is + nmax)/(max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale*(x[i] - min)); l = MAX(0, MIN(nmax, l)); Laux[i] = l;
            float w = weights[i]; sum_l += w*l; sum_l2 += w*l*l; sum_xl += w*l*x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l)/D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl)/D;
            if (this_min > 0) { this_min = 0; this_scale = sum_xl / sum_l2; }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i]; diff = use_mad ? fabsf(diff) : diff * diff;
                float w = weights[i]; cur_error += w * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error; scale = this_scale; min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); *m = (q[j+4] >> 4) | ((q[j-0] >> 6) << 4); }
}

// ---------------- row quantizers (k elements, k % 256 == 0); idx0 = global element offset for the RNG ----------------
static void q3_K(const float * x, block_q3_K * y, int64_t k) {
    const int nb = k / QK_K; int8_t L[QK_K]; float scales[QK_K / 16];
    for (int i = 0; i < nb; i++) {
        float max_scale = 0; float amax = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            scales[j] = make_q3_quants(16, 4, x + 16*j, L + 16*j, true);
            float scale = fabsf(scales[j]);
            if (scale > amax) { amax = scale; max_scale = scales[j]; }
        }
        memset(y[i].scales, 0, 12);
        if (max_scale) {
            float iscale = -32.f/max_scale;
            for (int j = 0; j < QK_K/16; ++j) {
                int8_t l = nearest_int(iscale*scales[j]);
                l = MAX(-32, MIN(31, l)) + 32;
                if (j < 8) y[i].scales[j] = l & 0xF; else y[i].scales[j-8] |= ((l & 0xF) << 4);
                l >>= 4;
                y[i].scales[j%4 + 8] |= (l << (2*(j/4)));
            }
            y[i].d = FP32_TO_FP16(1/iscale);
        } else {
            y[i].d = FP32_TO_FP16(0.f);
        }
        int8_t sc;
        for (int j = 0; j < QK_K/16; ++j) {
            sc = j < 8 ? y[i].scales[j] & 0xF : y[i].scales[j-8] >> 4;
            sc = (sc | (((y[i].scales[8 + j%4] >> (2*(j/4))) & 3) << 4)) - 32;
            float d = FP16_TO_FP32(y[i].d) * sc;
            if (!d) continue;
            for (int ii = 0; ii < 16; ++ii) {
                int l = rnd_code(x[16*j + ii]/d, (int64_t) i*QK_K + 16*j + ii);
                l = MAX(-4, MIN(3, l));
                L[16*j + ii] = l + 4;
            }
        }
        memset(y[i].hmask, 0, QK_K/8);
        int m = 0; uint8_t hm = 1;
        for (int j = 0; j < QK_K; ++j) {
            if (L[j] > 3) { y[i].hmask[m] |= hm; L[j] -= 4; }
            if (++m == QK_K/8) { m = 0; hm <<= 1; }
        }
        for (int j = 0; j < QK_K; j += 128)
            for (int l = 0; l < 32; ++l)
                y[i].qs[j/4 + l] = L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6);
        x += QK_K;
    }
}

static void q45_K(const float * x, void * yv, int64_t k, int five) {
    const int nb = k / QK_K; uint8_t L[QK_K]; uint8_t Laux[32]; float weights[32]; float mins[QK_K/32]; float scales[QK_K/32];
    const int nmax = five ? 31 : 15;
    for (int i = 0; i < nb; i++) {
        uint8_t *ysc; ggml_half *yd, *ydmin;
        if (five) { block_q5_K *y = (block_q5_K *) yv + i; ysc = y->scales; yd = &y->d; ydmin = &y->dmin; }
        else      { block_q4_K *y = (block_q4_K *) yv + i; ysc = y->scales; yd = &y->d; ydmin = &y->dmin; }
        memset(ysc, 0, 12);  // (llama.cpp writes every byte below; zeroing first is harmless: |= only into bytes set before)
        float max_scale = 0; float max_min = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32*j + l] * x[32*j + l];
            float av_x = sqrtf(sum_x2/32);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32*j + l]);
            scales[j] = five ? make_qkx2_quants(32, 31, x + 32*j, weights, L + 32*j, &mins[j], Laux, -0.5f, 0.1f, 15, false)
                             : make_qkx2_quants(32, 15, x + 32*j, weights, L + 32*j, &mins[j], Laux, -1.f, 0.1f, 20, false);
            float scale = scales[j];
            if (scale > max_scale) max_scale = scale;
            float min = mins[j];
            if (min > max_min) max_min = min;
        }
        float inv_scale = max_scale > 0 ? 63.f/max_scale : 0.f;
        float inv_min   = max_min   > 0 ? 63.f/max_min   : 0.f;
        for (int j = 0; j < QK_K/32; ++j) {
            uint8_t ls = nearest_int(inv_scale*scales[j]);
            uint8_t lm = nearest_int(inv_min*mins[j]);
            ls = MIN(63, ls); lm = MIN(63, lm);
            if (j < 4) { ysc[j] = ls; ysc[j+4] = lm; }
            else { ysc[j+4] = (ls & 0xF) | ((lm & 0xF) << 4); ysc[j-4] |= ((ls >> 4) << 6); ysc[j-0] |= ((lm >> 4) << 6); }
        }
        *yd = FP32_TO_FP16(max_scale/63.f);
        *ydmin = FP32_TO_FP16(max_min/63.f);
        uint8_t sc, m;
        for (int j = 0; j < QK_K/32; ++j) {
            get_scale_min_k4(j, ysc, &sc, &m);
            const float d = FP16_TO_FP32(*yd) * sc;
            if (!d) continue;
            const float dm = FP16_TO_FP32(*ydmin) * m;
            for (int ii = 0; ii < 32; ++ii) {
                int l = rnd_code((x[32*j + ii] + dm)/d, (int64_t) i*QK_K + 32*j + ii);
                l = MAX(0, MIN(nmax, l));
                L[32*j + ii] = l;
            }
        }
        if (!five) {
            uint8_t * q = ((block_q4_K *) yv + i)->qs;
            for (int j = 0; j < QK_K; j += 64) { for (int l = 0; l < 32; ++l) q[l] = L[j + l] | (L[j + l + 32] << 4); q += 32; }
        } else {
            block_q5_K *y = (block_q5_K *) yv + i;
            uint8_t * qh = y->qh; uint8_t * ql = y->qs;
            memset(qh, 0, QK_K/8);
            uint8_t m1 = 1, m2 = 2;
            for (int n = 0; n < QK_K; n += 64) {
                for (int j = 0; j < 32; ++j) {
                    int l1 = L[n + j]; if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
                    int l2 = L[n + j + 32]; if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
                    ql[j] = l1 | (l2 << 4);
                }
                m1 <<= 2; m2 <<= 2; ql += 32;
            }
        }
        x += QK_K;
    }
}

static void q6_K(const float * x, block_q6_K * y, int64_t k) {
    const int64_t nb = k / QK_K; int8_t L[QK_K]; float scales[QK_K/16];
    for (int i = 0; i < nb; i++) {
        float max_scale = 0; float max_abs_scale = 0;
        for (int ib = 0; ib < QK_K/16; ++ib) {
            const float scale = make_qx_quants(16, 32, x + 16*ib, L + 16*ib, 1, NULL);
            scales[ib] = scale;
            const float abs_scale = fabsf(scale);
            if (abs_scale > max_abs_scale) { max_abs_scale = abs_scale; max_scale = scale; }
        }
        if (max_abs_scale < GROUP_MAX_EPS) {
            memset(&y[i], 0, sizeof(block_q6_K)); y[i].d = FP32_TO_FP16(0.f); x += QK_K; continue;
        }
        float iscale = -128.f/max_scale;
        y[i].d = FP32_TO_FP16(1/iscale);
        for (int ib = 0; ib < QK_K/16; ++ib) y[i].scales[ib] = MIN(127, nearest_int(iscale*scales[ib]));
        for (int j = 0; j < QK_K/16; ++j) {
            float d = FP16_TO_FP32(y[i].d) * y[i].scales[j];
            if (!d) continue;
            for (int ii = 0; ii < 16; ++ii) {
                int l = rnd_code(x[16*j + ii]/d, (int64_t) i*QK_K + 16*j + ii);
                l = MAX(-32, MIN(31, l));
                L[16*j + ii] = l + 32;
            }
        }
        uint8_t * ql = y[i].ql; uint8_t * qh = y[i].qh;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t q1 = L[j + l +  0] & 0xF; const uint8_t q2 = L[j + l + 32] & 0xF;
                const uint8_t q3 = L[j + l + 64] & 0xF; const uint8_t q4 = L[j + l + 96] & 0xF;
                ql[l+ 0] = q1 | (q3 << 4); ql[l+32] = q2 | (q4 << 4);
                qh[l] = (L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6);
            }
            ql += 64; qh += 32;
        }
        x += QK_K;
    }
}

// Python entry point. type: 11 = Q3_K, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K (GGMLQuantizationType values; fixed 2026-11-16, was off by one).
// The global element index (RNG counter) runs over the whole tensor, so a draw does not depend on the row order of calls.
// Returns 0 on success; counts[0..1] = codes randomised, codes changed vs nearest.
int kq65_quantize(int type, const float * x, void * out, int64_t n, int mode, float delta, uint64_t seed, uint64_t salt,
                  int64_t * counts) {
    if (n % QK_K) return -1;
    g_mode = mode; g_delta = delta; g_seed = seed; g_salt = salt; g_count[0] = g_count[1] = 0;
    // one call over the whole tensor: block i of the tensor -> RNG index i*256 + j (as in the row functions above,
    // whose i runs over all blocks of x)
    switch (type) {
        case 11: q3_K(x, (block_q3_K *) out, n); break;
        case 12: q45_K(x, out, n, 0); break;
        case 13: q45_K(x, out, n, 1); break;
        case 14: q6_K(x, (block_q6_K *) out, n); break;
        default: return -2;
    }
    if (counts) { counts[0] = g_count[0]; counts[1] = g_count[1]; }
    return 0;
}
