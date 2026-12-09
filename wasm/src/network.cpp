// LearnedOptimizer.forward (nedo/nn/network.py) for width W, depth 1, in float32.
// Linear layers: 4-row x 16-column register tiles; clang vectorizes the 16-wide inner loop to SIMD
// (f32x4 under -msimd128, AVX on x86).
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "nedo.h"
#include "npz.h"

static constexpr int BLOCK = 64;  // rows per work item

#include <chrono>
// NEDO_NET_PROF: per-part network time (single-threaded runs), printed by the test harness
double net_prof[4];  // gemm, activations, layernorm, neighbor mean
struct ProfScope {
    double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit ProfScope(double& a) : acc(a) {}
    ~ProfScope() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

static void load_linear(const Npz& z, const std::string& name, int in, int out, std::vector<float>& wt,
                        std::vector<float>& b) {
    const NpyArray& w = z["net." + name + ".weight"];
    if (w.shape.size() != 2 || w.shape[0] != out || w.shape[1] != in)
        throw std::runtime_error("network: bad shape for " + name);
    const float* p = w.as<float>();
    wt.resize(size_t(in) * out);
    for (int o = 0; o < out; ++o)
        for (int i = 0; i < in; ++i) wt[size_t(i) * out + o] = p[size_t(o) * in + i];
    const NpyArray& bb = z["net." + name + ".bias"];
    b.assign(bb.as<float>(), bb.as<float>() + out);
}

static void load_vec(const Npz& z, const std::string& name, int n, std::vector<float>& v) {
    const NpyArray& a = z["net." + name];
    if (int(a.count()) != n) throw std::runtime_error("network: bad size for " + name);
    v.assign(a.as<float>(), a.as<float>() + n);
}

void Network::load(const Npz& z) {
    W = int(z["net.input_encoder.0.weight"].shape[0]);
    if (z.has("net.blocks.1.norm1.weight")) throw std::runtime_error("network: depth > 1 not supported");
    load_linear(z, "input_encoder.0", 9, W, enc0, enc0_b);
    load_linear(z, "input_encoder.2", W, W, enc2, enc2_b);
    load_vec(z, "blocks.0.norm1.weight", W, n1_w);
    load_vec(z, "blocks.0.norm1.bias", W, n1_b);
    load_linear(z, "blocks.0.projection", W, W, proj, proj_b);
    load_vec(z, "blocks.0.norm2.weight", W, n2_w);
    load_vec(z, "blocks.0.norm2.bias", W, n2_b);
    load_linear(z, "blocks.0.mlp.0", W, 4 * W, mlp0, mlp0_b);
    load_linear(z, "blocks.0.mlp.2", 4 * W, W, mlp2, mlp2_b);
    load_vec(z, "output_norm.weight", W, out_w);
    load_vec(z, "output_norm.bias", W, out_b);
    load_linear(z, "direction_head.0", W, W, dir0, dir0_b);
    load_linear(z, "direction_head.2", W, 3, dir2, dir2_b);
    load_linear(z, "scale_head.0", W, W, sc0, sc0_b);
    load_linear(z, "scale_head.2", W, 3, sc2, sc2_b);
}

#if defined(__AVX__)
constexpr int VL = 8;  // native AVX
#else
constexpr int VL = 4;  // wasm v128 / SSE
#endif
typedef float f4 __attribute__((vector_size(VL * 4), aligned(4)));
static inline f4 load4(const float* p) { f4 v; memcpy(&v, p, sizeof(v)); return v; }
static inline void store4(float* p, f4 v) { memcpy(p, &v, sizeof(v)); }

// Y[r][o] = sum_k X[r][k] * WT[k][o] + b[o]   for r < rows (rows <= BLOCK). 4 rows x 2 vectors register tile (8 accumulators, fits 16 SIMD registers).
static void linear(const float* X, int rows, int I, const std::vector<float>& wtv, const std::vector<float>& bv, int O,
                   float* Y) {
    ProfScope ps(net_prof[0]);
    const float* WT = wtv.data();
    const float* b = bv.data();
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float* x = X + size_t(r) * I;
        float* y = Y + size_t(r) * O;
        int o0 = 0;
        for (; o0 + 2 * VL <= O; o0 += 2 * VL) {
            f4 a00 = {}, a01 = {}, a10 = {}, a11 = {}, a20 = {}, a21 = {}, a30 = {}, a31 = {};
            const float* w = WT + o0;
            for (int k = 0; k < I; ++k, w += O) {
                const f4 w0 = load4(w), w1 = load4(w + VL);
                const f4 x0 = x[k] - (f4){}, x1 = x[I + k] - (f4){}, x2 = x[2 * I + k] - (f4){},
                         x3 = x[3 * I + k] - (f4){};
                a00 += x0 * w0; a01 += x0 * w1;
                a10 += x1 * w0; a11 += x1 * w1;
                a20 += x2 * w0; a21 += x2 * w1;
                a30 += x3 * w0; a31 += x3 * w1;
            }
            const f4 b0 = load4(b + o0), b1 = load4(b + o0 + VL);
            float* y0 = y + o0;
            store4(y0, a00 + b0); store4(y0 + VL, a01 + b1); y0 += O;
            store4(y0, a10 + b0); store4(y0 + VL, a11 + b1); y0 += O;
            store4(y0, a20 + b0); store4(y0 + VL, a21 + b1); y0 += O;
            store4(y0, a30 + b0); store4(y0 + VL, a31 + b1);
        }
        for (; o0 < O; ++o0)
            for (int rr = 0; rr < 4; ++rr) {
                float acc = 0.0f;
                for (int k = 0; k < I; ++k) acc += x[rr * I + k] * WT[size_t(k) * O + o0];
                y[rr * O + o0] = acc + b[o0];
            }
    }
    for (; r < rows; ++r)
        for (int o = 0; o < O; ++o) {
            float acc = 0.0f;
            for (int k = 0; k < I; ++k) acc += X[size_t(r) * I + k] * WT[size_t(k) * O + o];
            Y[size_t(r) * O + o] = acc + b[o];
        }
}

static void layer_norm(const float* x, int rows, int W, const std::vector<float>& g, const std::vector<float>& b,
                       float* y) {
    ProfScope ps(net_prof[2]);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + size_t(r) * W;
        float mean = 0.0f;
        for (int i = 0; i < W; ++i) mean += xr[i];
        mean /= float(W);
        float var = 0.0f;
        for (int i = 0; i < W; ++i) var += (xr[i] - mean) * (xr[i] - mean);
        var /= float(W);
        float inv = 1.0f / std::sqrt(var + 1e-5f);
        float* yr = y + size_t(r) * W;
        for (int i = 0; i < W; ++i) yr[i] = (xr[i] - mean) * inv * g[i] + b[i];
    }
}

// Branch-free expf/erff so the element-wise loops vectorize (libm calls do not). expf: Cephes polynomial,
// ~1 ulp; erff: Abramowitz-Stegun 7.1.26 as in ATen's vectorized erf, |abs err| < 1.5e-7.
static inline float vexp(float x) {
    x = std::min(std::max(x, -87.3f), 88.3f);
    float fx = std::floor(x * 1.44269504088896341f + 0.5f);
    x = x - fx * 0.693359375f - fx * -2.12194440e-4f;
    float y = ((((1.9875691500e-4f * x + 1.3981999507e-3f) * x + 8.3334519073e-3f) * x + 4.1665795894e-2f) * x +
               1.6666665459e-1f) * x + 5.0000001201e-1f;
    y = y * x * x + x + 1.0f;
    int32_t e = (int32_t(fx) + 127) << 23;
    float scale;
    memcpy(&scale, &e, 4);
    return y * scale;
}
static inline float verf(float x) {
    float a = std::fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float r = 1.0f - p * vexp(-a * a);
    return std::copysign(r, x);
}
static inline float silu(float x) { return x / (1.0f + vexp(-x)); }
static inline float gelu(float x) { return 0.5f * x * (1.0f + verf(x * 0.70710678118654752f)); }
static inline float soft_clip(float x) { return 10.0f * std::tanh(x / 10.0f); }

void Network::forward(Pool& pool, int nv, const vec3* gradient, const uint8_t* pinned, const int32_t* row_ptr,
                      const int32_t* neighbors, History& hist, vec3* update, float log_scale_out[3]) {
    // node_features: free_rms over the masked gradient, per-axis update scale
    float peak = 0.0f;
    int free_count = 0;
    for (int i = 0; i < nv; ++i) {
        if (pinned[i]) continue;
        ++free_count;
        for (int c = 0; c < 3; ++c) peak = std::max(peak, std::fabs(gradient[i][c]));
    }
    float div = peak > 0.0f ? peak : 1.0f;
    double ss = 0.0;
    for (int i = 0; i < nv; ++i)
        if (!pinned[i])
            for (int c = 0; c < 3; ++c) {
                float s = gradient[i][c] / div;
                ss += double(s * s);
            }
    float mean_square = float(ss) / float(std::max(free_count * 3, 1));
    float rms = std::max(peak * std::sqrt(std::max(mean_square, FLT_MIN)), FLT_MIN);
    float uscale[3];
    for (int c = 0; c < 3; ++c) uscale[c] = std::max(std::exp(hist.log_scale[c]), FLT_MIN);

    h.resize(size_t(nv) * W);
    n1.resize(size_t(nv) * W);
    dir.resize(size_t(nv) * 3);
    const int blocks = (nv + BLOCK - 1) / BLOCK;
    pooled_parts.assign(size_t(blocks) * W, 0.0);

    // phase A: features -> input encoder -> h; LN1(h) -> n1
    pool.for_each(blocks, [&](int blk) {
        thread_local std::vector<float> feat, t0;
        const int r0 = blk * BLOCK, rows = std::min(BLOCK, nv - r0);
        feat.resize(size_t(BLOCK) * 9);
        t0.resize(size_t(BLOCK) * W);
        for (int r = 0; r < rows; ++r) {
            const int i = r0 + r;
            float* f = &feat[size_t(r) * 9];
            for (int c = 0; c < 3; ++c) {
                float g = pinned[i] ? 0.0f : gradient[i][c];
                float lg = pinned[i] ? 0.0f : hist.last_gradient[i][c];
                float lu = pinned[i] ? 0.0f : hist.last_update[i][c];
                f[c] = soft_clip(g / rms);
                f[3 + c] = soft_clip(lg / rms);
                f[6 + c] = soft_clip(lu / uscale[c]);
                hist.last_gradient[i][c] = g;  // History(raw_gradient, ...)
            }
        }
        linear(feat.data(), rows, 9, enc0, enc0_b, W, t0.data());
        { ProfScope ps(net_prof[1]); for (int k = 0; k < rows * W; ++k) t0[k] = silu(t0[k]); }
        float* hb = &h[size_t(r0) * W];
        linear(t0.data(), rows, W, enc2, enc2_b, W, hb);
        layer_norm(hb, rows, W, n1_w, n1_b, &n1[size_t(r0) * W]);
    });

    // phase B: neighbor mean, projection, MLP, output norm, direction head
    pool.for_each(blocks, [&](int blk) {
        thread_local std::vector<float> mean, t0, t1, wide;
        const int r0 = blk * BLOCK, rows = std::min(BLOCK, nv - r0);
        mean.resize(size_t(BLOCK) * W);
        t0.resize(size_t(BLOCK) * W);
        t1.resize(size_t(BLOCK) * W);
        wide.resize(size_t(BLOCK) * 4 * W);
        { ProfScope ps(net_prof[3]);
        for (int r = 0; r < rows; ++r) {  // embedding_bag(mode="mean") over the CSR graph
            const int i = r0 + r, a = row_ptr[i], e = row_ptr[i + 1];
            float* m = &mean[size_t(r) * W];
            for (int k = 0; k < W; ++k) m[k] = 0.0f;
            for (int j = a; j < e; ++j) {
                const float* src = &n1[size_t(neighbors[j]) * W];
                for (int k = 0; k < W; ++k) m[k] += src[k];
            }
            const float cnt = float(std::max(e - a, 1));
            for (int k = 0; k < W; ++k) m[k] /= cnt;
        } }
        float* hb = &h[size_t(r0) * W];
        linear(mean.data(), rows, W, proj, proj_b, W, t0.data());
        for (int k = 0; k < rows * W; ++k) hb[k] += t0[k];
        layer_norm(hb, rows, W, n2_w, n2_b, t0.data());
        linear(t0.data(), rows, W, mlp0, mlp0_b, 4 * W, wide.data());
        { ProfScope ps(net_prof[1]); for (int k = 0; k < rows * 4 * W; ++k) wide[k] = gelu(wide[k]); }
        linear(wide.data(), rows, 4 * W, mlp2, mlp2_b, W, t0.data());
        for (int k = 0; k < rows * W; ++k) hb[k] += t0[k];
        layer_norm(hb, rows, W, out_w, out_b, t1.data());  // normalized hidden
        double* pooled = &pooled_parts[size_t(blk) * W];
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < W; ++k) pooled[k] += t1[size_t(r) * W + k];
        linear(t1.data(), rows, W, dir0, dir0_b, W, t0.data());
        for (int k = 0; k < rows * W; ++k) t0[k] = silu(t0[k]);
        float d[BLOCK * 3];
        linear(t0.data(), rows, W, dir2, dir2_b, 3, d);
        for (int k = 0; k < rows * 3; ++k) dir[size_t(r0) * 3 + k] = std::tanh(d[k]);
    });

    // phase C: scale controller on the vertex mean, new log scale, update
    std::vector<float> pooled(W), s0(W), s1(3);
    for (int k = 0; k < W; ++k) {
        double s = 0.0;
        for (int b = 0; b < blocks; ++b) s += pooled_parts[size_t(b) * W + k];
        pooled[k] = float(s / nv);
    }
    linear(pooled.data(), 1, W, sc0, sc0_b, W, s0.data());
    for (float& v : s0) v = silu(v);
    linear(s0.data(), 1, W, sc2, sc2_b, 3, s1.data());
    float scale[3];
    for (int c = 0; c < 3; ++c) {
        float controller = 2.0f * std::tanh(s1[c] / 2.0f) - 1.0f;
        log_scale_out[c] = std::max(hist.log_scale[c] + controller, -20.0f);
        scale[c] = std::exp(log_scale_out[c]);
    }
    for (int i = 0; i < nv; ++i)
        for (int c = 0; c < 3; ++c) update[i][c] = scale[c] * dir[size_t(i) * 3 + c];
}
