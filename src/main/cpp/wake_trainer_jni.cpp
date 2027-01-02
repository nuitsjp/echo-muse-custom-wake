#include <jni.h>
#ifdef __ANDROID__
#include <android/log.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define USE_NEON 1
#if defined(__ARM_FEATURE_FMA) || defined(__aarch64__)
#define NEON_FMA(acc, a, b) vfmaq_f32((acc), (a), (b))
#define NEON_FMS(acc, a, b) vfmsq_f32((acc), (a), (b))
#else
#define NEON_FMA(acc, a, b) vmlaq_f32((acc), (a), (b))
#define NEON_FMS(acc, a, b) vmlsq_f32((acc), (a), (b))
#endif
#else
#define USE_NEON 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define USE_AVX2 1
#define USE_SSE 1
#if defined(__FMA__)
#define AVX2_FMA(acc, a, b) _mm256_fmadd_ps((a), (b), (acc))
#define SSE_FMA(acc, a, b) _mm_fmadd_ps((a), (b), (acc))
#else
#define AVX2_FMA(acc, a, b) _mm256_add_ps((acc), _mm256_mul_ps((a), (b)))
#define SSE_FMA(acc, a, b) _mm_add_ps((acc), _mm_mul_ps((a), (b)))
#endif
#elif defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#define USE_AVX2 0
#define USE_SSE 1
#define SSE_FMA(acc, a, b) _mm_add_ps((acc), _mm_mul_ps((a), (b)))
#else
#define USE_AVX2 0
#define USE_SSE 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

namespace {

constexpr int kChannels = 96;
constexpr int kSteps = 16;
constexpr int kInputs = kSteps * kChannels;       // 1536
constexpr int kProjDim = 16;
constexpr int kProjInputs = kSteps * kProjDim;    // 256
constexpr int kProjStride = kProjInputs + 16;     // 272 (1088 B = 17 cache lines, avoids 1 KB power-of-2 L1D aliasing)
constexpr int kHiddenDim = 32;
constexpr int kPwSize = kChannels * kProjDim;     // 1536
constexpr int kW1Size = kProjInputs * kHiddenDim; // 8192
constexpr int kTotalWeights = kPwSize + kProjDim + kW1Size + kHiddenDim + kHiddenDim + 1; // 9809

constexpr float kInputDropout = 0.22f;
constexpr uint32_t kInputDropoutInt = static_cast<uint32_t>(kInputDropout * 16777216.0f);
constexpr float kProjDropout = 0.15f;
constexpr uint32_t kProjDropoutInt = static_cast<uint32_t>(kProjDropout * 16777216.0f);
constexpr float kHiddenDropout = 0.25f;
constexpr uint32_t kHiddenDropoutInt = static_cast<uint32_t>(kHiddenDropout * 16777216.0f);
constexpr float kWeightDecay = 0.003f;
constexpr int kBatchSize = 32;
constexpr int kMicroBatch = kBatchSize; // Full mini-batch: 1 w1 sweep/batch + fused register-resident gW1/AdamW
constexpr int kMaxSynthCore = 36;

constexpr uint32_t kKindNegPack = 0;
constexpr uint32_t kKindLocal = 1;
constexpr uint32_t kKindSynth = 2;

static inline uint32_t packHandle(uint32_t kind, uint32_t a, uint32_t b = 0) {
    return (kind << 30) | (kind == kKindSynth ? a : ((a << 12) | (b & 0xFFFu)));
}
static inline uint32_t handleKind(uint32_t h) { return (h >> 30) & 3u; }
static inline uint32_t handleClip(uint32_t h) { return (h >> 12) & 0x3FFFFu; }
static inline uint32_t handleStep(uint32_t h) { return h & 0xFFFu; }
static inline uint32_t handleSynthIdx(uint32_t h) { return h & 0x3FFFFFFFu; }

static inline float fastSigmoid(float x) {
    if (x < -30.0f) x = -30.0f;
    else if (x > 30.0f) x = 30.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

#if USE_NEON
static inline float hsum4(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    float32x2_t r = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    r = vpadd_f32(r, r);
    return vget_lane_f32(r, 0);
#endif
}
#endif

#if USE_SSE
static inline float hsum4_sse(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

#if USE_AVX2
static inline float hsum8_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    return hsum4_sse(_mm_add_ps(lo, hi));
}
#endif

struct FastRng {
    uint32_t state;
    explicit FastRng(uint32_t seed) : state(seed ? seed : 0x6D2B79F5u) {}

    inline uint32_t nextU32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }

    inline float nextFloat() {
        return static_cast<float>(nextU32() >> 8) * (1.0f / 16777216.0f);
    }

    inline int nextInt(int bound) {
        return static_cast<int>((static_cast<uint64_t>(nextU32()) * static_cast<uint32_t>(bound)) >> 32);
    }

    inline float nextUnitNoise() {
        return (nextFloat() + nextFloat() - 1.0f) * 2.4494898f;
    }
};

struct SynthSpec {
    int op;
    int coreIdx;
    uint32_t negHandle;
    int cut;
    int cut2;
};

constexpr int kShuffleOrders[4][4] = {
    {2, 3, 0, 1},
    {1, 0, 3, 2},
    {3, 1, 2, 0},
    {0, 2, 1, 3},
};

struct TopKHeap {
    int cap;
    int size = 0;
    std::vector<uint32_t> handles;
    std::vector<float> scores;

    explicit TopKHeap(int capacity) : cap(capacity), handles(capacity), scores(capacity) {}

    inline void swapIdx(int a, int b) {
        std::swap(handles[a], handles[b]);
        std::swap(scores[a], scores[b]);
    }

    void offer(uint32_t h, float s) {
        if (cap <= 0) return;
        if (size < cap) {
            int i = size++;
            handles[i] = h;
            scores[i] = s;
            while (i > 0) {
                int p = (i - 1) >> 1;
                if (scores[i] >= scores[p]) break;
                swapIdx(i, p);
                i = p;
            }
        } else if (s > scores[0]) {
            handles[0] = h;
            scores[0] = s;
            int i = 0;
            int half = size >> 1;
            while (i < half) {
                int c = (i << 1) + 1;
                int r = c + 1;
                if (r < size && scores[r] < scores[c]) c = r;
                if (scores[i] <= scores[c]) break;
                swapIdx(i, c);
                i = c;
            }
        }
    }
};

static inline void extractAffineFromLut(
    const float* __restrict lut,
    float* __restrict normBias,
    float* __restrict normScale
) {
    for (int c = 0; c < kChannels; ++c) {
        float b = lut[c << 8];
        float s = (lut[(c << 8) + 254] - b) * (1.0f / 254.0f);
        normBias[c] = b;
        normScale[c] = s;
    }
}

static inline void dequantNormFrame(
    const uint8_t* __restrict src,
    const float* __restrict normBias,
    const float* __restrict normScale,
    float* __restrict dst
) {
#if USE_NEON
    for (int c = 0; c < kChannels; c += 8) {
        uint8x8_t u8 = vld1_u8(src + c);
        uint16x8_t u16 = vmovl_u8(u8);
        float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
        float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));
        vst1q_f32(dst + c, NEON_FMA(vld1q_f32(normBias + c), f0, vld1q_f32(normScale + c)));
        vst1q_f32(dst + c + 4, NEON_FMA(vld1q_f32(normBias + c + 4), f1, vld1q_f32(normScale + c + 4)));
    }
#elif USE_AVX2
    for (int c = 0; c < kChannels; c += 8) {
        __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + c));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u8));
        _mm256_storeu_ps(dst + c, AVX2_FMA(_mm256_load_ps(normBias + c), f, _mm256_load_ps(normScale + c)));
    }
#elif USE_SSE
    __m128i zero = _mm_setzero_si128();
    for (int c = 0; c < kChannels; c += 8) {
        __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + c));
        __m128i u16 = _mm_unpacklo_epi8(u8, zero);
        __m128 f0 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(u16, zero));
        __m128 f1 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(u16, zero));
        _mm_storeu_ps(dst + c, SSE_FMA(_mm_load_ps(normBias + c), f0, _mm_load_ps(normScale + c)));
        _mm_storeu_ps(dst + c + 4, SSE_FMA(_mm_load_ps(normBias + c + 4), f1, _mm_load_ps(normScale + c + 4)));
    }
#else
    for (int c = 0; c < kChannels; ++c) {
        dst[c] = normBias[c] + static_cast<float>(src[c]) * normScale[c];
    }
#endif
}

static inline void projectFloatFrame(
    const float* __restrict src,
    const float* __restrict pw,
    const float* __restrict pb,
    float* __restrict dst
) {
#if USE_NEON
    float32x4_t p0 = vld1q_f32(pb + 0);
    float32x4_t p1 = vld1q_f32(pb + 4);
    float32x4_t p2 = vld1q_f32(pb + 8);
    float32x4_t p3 = vld1q_f32(pb + 12);
    const float* w = pw;
    for (int c = 0; c < kChannels; ++c) {
        float32x4_t vx = vdupq_n_f32(src[c]);
        p0 = NEON_FMA(p0, vx, vld1q_f32(w + 0));
        p1 = NEON_FMA(p1, vx, vld1q_f32(w + 4));
        p2 = NEON_FMA(p2, vx, vld1q_f32(w + 8));
        p3 = NEON_FMA(p3, vx, vld1q_f32(w + 12));
        w += kProjDim;
    }
    float32x4_t zero = vdupq_n_f32(0.0f);
    vst1q_f32(dst + 0, vmaxq_f32(p0, zero));
    vst1q_f32(dst + 4, vmaxq_f32(p1, zero));
    vst1q_f32(dst + 8, vmaxq_f32(p2, zero));
    vst1q_f32(dst + 12, vmaxq_f32(p3, zero));
#elif USE_AVX2
    __m256 p0 = _mm256_loadu_ps(pb + 0);
    __m256 p1 = _mm256_loadu_ps(pb + 8);
    const float* w = pw;
    for (int c = 0; c < kChannels; ++c) {
        __m256 vx = _mm256_set1_ps(src[c]);
        p0 = AVX2_FMA(p0, vx, _mm256_loadu_ps(w + 0));
        p1 = AVX2_FMA(p1, vx, _mm256_loadu_ps(w + 8));
        w += kProjDim;
    }
    __m256 zero = _mm256_setzero_ps();
    _mm256_storeu_ps(dst + 0, _mm256_max_ps(p0, zero));
    _mm256_storeu_ps(dst + 8, _mm256_max_ps(p1, zero));
#elif USE_SSE
    __m128 p0 = _mm_loadu_ps(pb + 0);
    __m128 p1 = _mm_loadu_ps(pb + 4);
    __m128 p2 = _mm_loadu_ps(pb + 8);
    __m128 p3 = _mm_loadu_ps(pb + 12);
    const float* w = pw;
    for (int c = 0; c < kChannels; ++c) {
        __m128 vx = _mm_set1_ps(src[c]);
        p0 = SSE_FMA(p0, vx, _mm_loadu_ps(w + 0));
        p1 = SSE_FMA(p1, vx, _mm_loadu_ps(w + 4));
        p2 = SSE_FMA(p2, vx, _mm_loadu_ps(w + 8));
        p3 = SSE_FMA(p3, vx, _mm_loadu_ps(w + 12));
        w += kProjDim;
    }
    __m128 zero = _mm_setzero_ps();
    _mm_storeu_ps(dst + 0, _mm_max_ps(p0, zero));
    _mm_storeu_ps(dst + 4, _mm_max_ps(p1, zero));
    _mm_storeu_ps(dst + 8, _mm_max_ps(p2, zero));
    _mm_storeu_ps(dst + 12, _mm_max_ps(p3, zero));
#else
    for (int k = 0; k < kProjDim; ++k) dst[k] = pb[k];
    for (int c = 0; c < kChannels; ++c) {
        float x = src[c];
        const float* w = pw + c * kProjDim;
        for (int k = 0; k < kProjDim; ++k) dst[k] += x * w[k];
    }
    for (int k = 0; k < kProjDim; ++k) if (dst[k] < 0.0f) dst[k] = 0.0f;
#endif
}

// Batched float clip projection: projects 2-4 frames per pw sweep (2x-4x less pw traffic).
static NOINLINE void projectFloatFramesBatch(
    const float* __restrict src,
    int steps,
    const float* __restrict pw,
    const float* __restrict pb,
    float* __restrict dst
) {
    int s = 0;
#if USE_AVX2
    for (; s + 4 <= steps; s += 4) {
        const float* x0 = src + (s + 0) * kChannels;
        const float* x1 = src + (s + 1) * kChannels;
        const float* x2 = src + (s + 2) * kChannels;
        const float* x3 = src + (s + 3) * kChannels;
        __m256 b0 = _mm256_loadu_ps(pb + 0), b1 = _mm256_loadu_ps(pb + 8);
        __m256 p00 = b0, p01 = b1;
        __m256 p10 = b0, p11 = b1;
        __m256 p20 = b0, p21 = b1;
        __m256 p30 = b0, p31 = b1;
        const float* w = pw;
        for (int c = 0; c < kChannels; ++c) {
            __m256 w0 = _mm256_loadu_ps(w + 0);
            __m256 w1 = _mm256_loadu_ps(w + 8);
            __m256 v0 = _mm256_set1_ps(x0[c]);
            __m256 v1 = _mm256_set1_ps(x1[c]);
            __m256 v2 = _mm256_set1_ps(x2[c]);
            __m256 v3 = _mm256_set1_ps(x3[c]);
            p00 = AVX2_FMA(p00, v0, w0); p01 = AVX2_FMA(p01, v0, w1);
            p10 = AVX2_FMA(p10, v1, w0); p11 = AVX2_FMA(p11, v1, w1);
            p20 = AVX2_FMA(p20, v2, w0); p21 = AVX2_FMA(p21, v2, w1);
            p30 = AVX2_FMA(p30, v3, w0); p31 = AVX2_FMA(p31, v3, w1);
            w += kProjDim;
        }
        __m256 z = _mm256_setzero_ps();
        float* d = dst + s * kProjDim;
        _mm256_storeu_ps(d + 0, _mm256_max_ps(p00, z)); _mm256_storeu_ps(d + 8, _mm256_max_ps(p01, z));
        _mm256_storeu_ps(d + 16, _mm256_max_ps(p10, z)); _mm256_storeu_ps(d + 24, _mm256_max_ps(p11, z));
        _mm256_storeu_ps(d + 32, _mm256_max_ps(p20, z)); _mm256_storeu_ps(d + 40, _mm256_max_ps(p21, z));
        _mm256_storeu_ps(d + 48, _mm256_max_ps(p30, z)); _mm256_storeu_ps(d + 56, _mm256_max_ps(p31, z));
    }
#elif USE_NEON && defined(__aarch64__)
    for (; s + 4 <= steps; s += 4) {
        const float* x0 = src + (s + 0) * kChannels;
        const float* x1 = src + (s + 1) * kChannels;
        const float* x2 = src + (s + 2) * kChannels;
        const float* x3 = src + (s + 3) * kChannels;
        float32x4_t b0 = vld1q_f32(pb + 0), b1 = vld1q_f32(pb + 4);
        float32x4_t b2 = vld1q_f32(pb + 8), b3 = vld1q_f32(pb + 12);
        float32x4_t p00 = b0, p01 = b1, p02 = b2, p03 = b3;
        float32x4_t p10 = b0, p11 = b1, p12 = b2, p13 = b3;
        float32x4_t p20 = b0, p21 = b1, p22 = b2, p23 = b3;
        float32x4_t p30 = b0, p31 = b1, p32 = b2, p33 = b3;
        const float* w = pw;
        for (int c = 0; c < kChannels; ++c) {
            float32x4_t w0 = vld1q_f32(w + 0), w1 = vld1q_f32(w + 4);
            float32x4_t w2 = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
            float32x4_t v0 = vdupq_n_f32(x0[c]), v1 = vdupq_n_f32(x1[c]);
            float32x4_t v2 = vdupq_n_f32(x2[c]), v3 = vdupq_n_f32(x3[c]);
            p00 = vfmaq_f32(p00, v0, w0); p01 = vfmaq_f32(p01, v0, w1);
            p02 = vfmaq_f32(p02, v0, w2); p03 = vfmaq_f32(p03, v0, w3);
            p10 = vfmaq_f32(p10, v1, w0); p11 = vfmaq_f32(p11, v1, w1);
            p12 = vfmaq_f32(p12, v1, w2); p13 = vfmaq_f32(p13, v1, w3);
            p20 = vfmaq_f32(p20, v2, w0); p21 = vfmaq_f32(p21, v2, w1);
            p22 = vfmaq_f32(p22, v2, w2); p23 = vfmaq_f32(p23, v2, w3);
            p30 = vfmaq_f32(p30, v3, w0); p31 = vfmaq_f32(p31, v3, w1);
            p32 = vfmaq_f32(p32, v3, w2); p33 = vfmaq_f32(p33, v3, w3);
            w += kProjDim;
        }
        float32x4_t z = vdupq_n_f32(0.0f);
        float* d = dst + s * kProjDim;
        vst1q_f32(d + 0, vmaxq_f32(p00, z)); vst1q_f32(d + 4, vmaxq_f32(p01, z));
        vst1q_f32(d + 8, vmaxq_f32(p02, z)); vst1q_f32(d + 12, vmaxq_f32(p03, z));
        vst1q_f32(d + 16, vmaxq_f32(p10, z)); vst1q_f32(d + 20, vmaxq_f32(p11, z));
        vst1q_f32(d + 24, vmaxq_f32(p12, z)); vst1q_f32(d + 28, vmaxq_f32(p13, z));
        vst1q_f32(d + 32, vmaxq_f32(p20, z)); vst1q_f32(d + 36, vmaxq_f32(p21, z));
        vst1q_f32(d + 40, vmaxq_f32(p22, z)); vst1q_f32(d + 44, vmaxq_f32(p23, z));
        vst1q_f32(d + 48, vmaxq_f32(p30, z)); vst1q_f32(d + 52, vmaxq_f32(p31, z));
        vst1q_f32(d + 56, vmaxq_f32(p32, z)); vst1q_f32(d + 60, vmaxq_f32(p33, z));
    }
#elif USE_NEON
    // ARMv7: 2 frames x 16 proj = 8 Q (p) + 4 Q (w) + 2 Q (v) = 14 Q <= 16 (zero spills)
    for (; s + 2 <= steps; s += 2) {
        const float* x0 = src + (s + 0) * kChannels;
        const float* x1 = src + (s + 1) * kChannels;
        float32x4_t p00 = vld1q_f32(pb + 0), p01 = vld1q_f32(pb + 4);
        float32x4_t p02 = vld1q_f32(pb + 8), p03 = vld1q_f32(pb + 12);
        float32x4_t p10 = p00, p11 = p01, p12 = p02, p13 = p03;
        const float* w = pw;
        for (int c = 0; c < kChannels; ++c) {
            float32x4_t w0 = vld1q_f32(w + 0), w1 = vld1q_f32(w + 4);
            float32x4_t w2 = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
            float32x4_t v0 = vdupq_n_f32(x0[c]);
            float32x4_t v1 = vdupq_n_f32(x1[c]);
            p00 = NEON_FMA(p00, v0, w0); p01 = NEON_FMA(p01, v0, w1);
            p02 = NEON_FMA(p02, v0, w2); p03 = NEON_FMA(p03, v0, w3);
            p10 = NEON_FMA(p10, v1, w0); p11 = NEON_FMA(p11, v1, w1);
            p12 = NEON_FMA(p12, v1, w2); p13 = NEON_FMA(p13, v1, w3);
            w += kProjDim;
        }
        float32x4_t z = vdupq_n_f32(0.0f);
        float* d = dst + s * kProjDim;
        vst1q_f32(d + 0, vmaxq_f32(p00, z)); vst1q_f32(d + 4, vmaxq_f32(p01, z));
        vst1q_f32(d + 8, vmaxq_f32(p02, z)); vst1q_f32(d + 12, vmaxq_f32(p03, z));
        vst1q_f32(d + 16, vmaxq_f32(p10, z)); vst1q_f32(d + 20, vmaxq_f32(p11, z));
        vst1q_f32(d + 24, vmaxq_f32(p12, z)); vst1q_f32(d + 28, vmaxq_f32(p13, z));
    }
#elif USE_SSE
    for (; s + 2 <= steps; s += 2) {
        const float* x0 = src + (s + 0) * kChannels;
        const float* x1 = src + (s + 1) * kChannels;
        __m128 p00 = _mm_loadu_ps(pb + 0), p01 = _mm_loadu_ps(pb + 4);
        __m128 p02 = _mm_loadu_ps(pb + 8), p03 = _mm_loadu_ps(pb + 12);
        __m128 p10 = p00, p11 = p01, p12 = p02, p13 = p03;
        const float* w = pw;
        for (int c = 0; c < kChannels; ++c) {
            __m128 w0 = _mm_loadu_ps(w + 0), w1 = _mm_loadu_ps(w + 4);
            __m128 w2 = _mm_loadu_ps(w + 8), w3 = _mm_loadu_ps(w + 12);
            __m128 v0 = _mm_set1_ps(x0[c]);
            __m128 v1 = _mm_set1_ps(x1[c]);
            p00 = SSE_FMA(p00, v0, w0); p01 = SSE_FMA(p01, v0, w1);
            p02 = SSE_FMA(p02, v0, w2); p03 = SSE_FMA(p03, v0, w3);
            p10 = SSE_FMA(p10, v1, w0); p11 = SSE_FMA(p11, v1, w1);
            p12 = SSE_FMA(p12, v1, w2); p13 = SSE_FMA(p13, v1, w3);
            w += kProjDim;
        }
        __m128 z = _mm_setzero_ps();
        float* d = dst + s * kProjDim;
        _mm_storeu_ps(d + 0, _mm_max_ps(p00, z)); _mm_storeu_ps(d + 4, _mm_max_ps(p01, z));
        _mm_storeu_ps(d + 8, _mm_max_ps(p02, z)); _mm_storeu_ps(d + 12, _mm_max_ps(p03, z));
        _mm_storeu_ps(d + 16, _mm_max_ps(p10, z)); _mm_storeu_ps(d + 20, _mm_max_ps(p11, z));
        _mm_storeu_ps(d + 24, _mm_max_ps(p12, z)); _mm_storeu_ps(d + 28, _mm_max_ps(p13, z));
    }
#endif
    for (; s < steps; ++s) {
        projectFloatFrame(src + s * kChannels, pw, pb, dst + s * kProjDim);
    }
}

static inline void prepareFusedQuantProjection(
    const float* __restrict normBias,
    const float* __restrict normScale,
    const float* __restrict pw,
    const float* __restrict pb,
    float* __restrict pwFused,
    float* __restrict pbFused
) {
    double acc[kProjDim];
    for (int k = 0; k < kProjDim; ++k) acc[k] = static_cast<double>(pb[k]);
    for (int c = 0; c < kChannels; ++c) {
        double b = static_cast<double>(normBias[c]);
        float s = normScale[c];
        const float* w = pw + c * kProjDim;
        float* wf = pwFused + c * kProjDim;
        for (int k = 0; k < kProjDim; ++k) {
            acc[k] += b * static_cast<double>(w[k]);
            wf[k] = s * w[k];
        }
    }
    for (int k = 0; k < kProjDim; ++k) pbFused[k] = static_cast<float>(acc[k]);
}

static inline void projectQuantizedFrameFused(
    const uint8_t* __restrict src,
    const float* __restrict pwFused,
    const float* __restrict pbFused,
    float* __restrict dst
) {
#if USE_NEON
    float32x4_t p0 = vld1q_f32(pbFused + 0);
    float32x4_t p1 = vld1q_f32(pbFused + 4);
    float32x4_t p2 = vld1q_f32(pbFused + 8);
    float32x4_t p3 = vld1q_f32(pbFused + 12);
    const float* w = pwFused;
    for (int c = 0; c < kChannels; c += 4) {
        uint16x4_t u16 = vget_low_u16(vmovl_u8(vld1_u8(src + c)));
        float32x4_t f = vcvtq_f32_u32(vmovl_u16(u16));
        float32x2_t lo = vget_low_f32(f);
        float32x2_t hi = vget_high_f32(f);
        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 0), lo, 0);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 4), lo, 0);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 8), lo, 0);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 12), lo, 0);
        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 16), lo, 1);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 20), lo, 1);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 24), lo, 1);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 28), lo, 1);
        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 32), hi, 0);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 36), hi, 0);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 40), hi, 0);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 44), hi, 0);
        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 48), hi, 1);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 52), hi, 1);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 56), hi, 1);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 60), hi, 1);
        w += 64;
    }
    float32x4_t zero = vdupq_n_f32(0.0f);
    vst1q_f32(dst + 0, vmaxq_f32(p0, zero));
    vst1q_f32(dst + 4, vmaxq_f32(p1, zero));
    vst1q_f32(dst + 8, vmaxq_f32(p2, zero));
    vst1q_f32(dst + 12, vmaxq_f32(p3, zero));
#elif USE_AVX2
    __m256 p0 = _mm256_load_ps(pbFused + 0);
    __m256 p1 = _mm256_load_ps(pbFused + 8);
    const float* w = pwFused;
    for (int c = 0; c < kChannels; ++c) {
        __m256 vx = _mm256_set1_ps(static_cast<float>(src[c]));
        p0 = AVX2_FMA(p0, vx, _mm256_load_ps(w + 0));
        p1 = AVX2_FMA(p1, vx, _mm256_load_ps(w + 8));
        w += kProjDim;
    }
    __m256 zero = _mm256_setzero_ps();
    _mm256_storeu_ps(dst + 0, _mm256_max_ps(p0, zero));
    _mm256_storeu_ps(dst + 8, _mm256_max_ps(p1, zero));
#elif USE_SSE
    __m128 p0 = _mm_load_ps(pbFused + 0);
    __m128 p1 = _mm_load_ps(pbFused + 4);
    __m128 p2 = _mm_load_ps(pbFused + 8);
    __m128 p3 = _mm_load_ps(pbFused + 12);
    const float* w = pwFused;
    for (int c = 0; c < kChannels; ++c) {
        __m128 vx = _mm_set1_ps(static_cast<float>(src[c]));
        p0 = SSE_FMA(p0, vx, _mm_load_ps(w + 0));
        p1 = SSE_FMA(p1, vx, _mm_load_ps(w + 4));
        p2 = SSE_FMA(p2, vx, _mm_load_ps(w + 8));
        p3 = SSE_FMA(p3, vx, _mm_load_ps(w + 12));
        w += kProjDim;
    }
    __m128 zero = _mm_setzero_ps();
    _mm_storeu_ps(dst + 0, _mm_max_ps(p0, zero));
    _mm_storeu_ps(dst + 4, _mm_max_ps(p1, zero));
    _mm_storeu_ps(dst + 8, _mm_max_ps(p2, zero));
    _mm_storeu_ps(dst + 12, _mm_max_ps(p3, zero));
#else
    for (int k = 0; k < kProjDim; ++k) dst[k] = pbFused[k];
    for (int c = 0; c < kChannels; ++c) {
        float x = static_cast<float>(src[c]);
        const float* w = pwFused + c * kProjDim;
        for (int k = 0; k < kProjDim; ++k) dst[k] += x * w[k];
    }
    for (int k = 0; k < kProjDim; ++k) if (dst[k] < 0.0f) dst[k] = 0.0f;
#endif
}

// Batched quantized clip projection: projects 2-4 uint8 frames per pwFused sweep (2x-4x less pw traffic).
static NOINLINE void projectQuantizedFramesFusedBatch(
    const uint8_t* __restrict src,
    int steps,
    const float* __restrict pwFused,
    const float* __restrict pbFused,
    float* __restrict dst
) {
    int s = 0;
#if USE_AVX2
    for (; s + 4 <= steps; s += 4) {
        const uint8_t* q0 = src + (s + 0) * kChannels;
        const uint8_t* q1 = src + (s + 1) * kChannels;
        const uint8_t* q2 = src + (s + 2) * kChannels;
        const uint8_t* q3 = src + (s + 3) * kChannels;
        __m256 b0 = _mm256_load_ps(pbFused + 0), b1 = _mm256_load_ps(pbFused + 8);
        __m256 p00 = b0, p01 = b1;
        __m256 p10 = b0, p11 = b1;
        __m256 p20 = b0, p21 = b1;
        __m256 p30 = b0, p31 = b1;
        const float* w = pwFused;
        for (int c = 0; c < kChannels; ++c) {
            __m256 w0 = _mm256_load_ps(w + 0);
            __m256 w1 = _mm256_load_ps(w + 8);
            __m256 v0 = _mm256_set1_ps(static_cast<float>(q0[c]));
            __m256 v1 = _mm256_set1_ps(static_cast<float>(q1[c]));
            __m256 v2 = _mm256_set1_ps(static_cast<float>(q2[c]));
            __m256 v3 = _mm256_set1_ps(static_cast<float>(q3[c]));
            p00 = AVX2_FMA(p00, v0, w0); p01 = AVX2_FMA(p01, v0, w1);
            p10 = AVX2_FMA(p10, v1, w0); p11 = AVX2_FMA(p11, v1, w1);
            p20 = AVX2_FMA(p20, v2, w0); p21 = AVX2_FMA(p21, v2, w1);
            p30 = AVX2_FMA(p30, v3, w0); p31 = AVX2_FMA(p31, v3, w1);
            w += kProjDim;
        }
        __m256 z = _mm256_setzero_ps();
        float* d = dst + s * kProjDim;
        _mm256_storeu_ps(d + 0, _mm256_max_ps(p00, z)); _mm256_storeu_ps(d + 8, _mm256_max_ps(p01, z));
        _mm256_storeu_ps(d + 16, _mm256_max_ps(p10, z)); _mm256_storeu_ps(d + 24, _mm256_max_ps(p11, z));
        _mm256_storeu_ps(d + 32, _mm256_max_ps(p20, z)); _mm256_storeu_ps(d + 40, _mm256_max_ps(p21, z));
        _mm256_storeu_ps(d + 48, _mm256_max_ps(p30, z)); _mm256_storeu_ps(d + 56, _mm256_max_ps(p31, z));
    }
#elif USE_NEON && defined(__aarch64__)
    for (; s + 4 <= steps; s += 4) {
        const uint8_t* q0 = src + (s + 0) * kChannels;
        const uint8_t* q1 = src + (s + 1) * kChannels;
        const uint8_t* q2 = src + (s + 2) * kChannels;
        const uint8_t* q3 = src + (s + 3) * kChannels;
        float32x4_t b0 = vld1q_f32(pbFused + 0), b1 = vld1q_f32(pbFused + 4);
        float32x4_t b2 = vld1q_f32(pbFused + 8), b3 = vld1q_f32(pbFused + 12);
        float32x4_t p00 = b0, p01 = b1, p02 = b2, p03 = b3;
        float32x4_t p10 = b0, p11 = b1, p12 = b2, p13 = b3;
        float32x4_t p20 = b0, p21 = b1, p22 = b2, p23 = b3;
        float32x4_t p30 = b0, p31 = b1, p32 = b2, p33 = b3;
        const float* w = pwFused;
        for (int c = 0; c < kChannels; ++c) {
            float32x4_t w0 = vld1q_f32(w + 0), w1 = vld1q_f32(w + 4);
            float32x4_t w2 = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
            float32x4_t v0 = vdupq_n_f32(static_cast<float>(q0[c]));
            float32x4_t v1 = vdupq_n_f32(static_cast<float>(q1[c]));
            float32x4_t v2 = vdupq_n_f32(static_cast<float>(q2[c]));
            float32x4_t v3 = vdupq_n_f32(static_cast<float>(q3[c]));
            p00 = vfmaq_f32(p00, v0, w0); p01 = vfmaq_f32(p01, v0, w1);
            p02 = vfmaq_f32(p02, v0, w2); p03 = vfmaq_f32(p03, v0, w3);
            p10 = vfmaq_f32(p10, v1, w0); p11 = vfmaq_f32(p11, v1, w1);
            p12 = vfmaq_f32(p12, v1, w2); p13 = vfmaq_f32(p13, v1, w3);
            p20 = vfmaq_f32(p20, v2, w0); p21 = vfmaq_f32(p21, v2, w1);
            p22 = vfmaq_f32(p22, v2, w2); p23 = vfmaq_f32(p23, v2, w3);
            p30 = vfmaq_f32(p30, v3, w0); p31 = vfmaq_f32(p31, v3, w1);
            p32 = vfmaq_f32(p32, v3, w2); p33 = vfmaq_f32(p33, v3, w3);
            w += kProjDim;
        }
        float32x4_t z = vdupq_n_f32(0.0f);
        float* d = dst + s * kProjDim;
        vst1q_f32(d + 0, vmaxq_f32(p00, z)); vst1q_f32(d + 4, vmaxq_f32(p01, z));
        vst1q_f32(d + 8, vmaxq_f32(p02, z)); vst1q_f32(d + 12, vmaxq_f32(p03, z));
        vst1q_f32(d + 16, vmaxq_f32(p10, z)); vst1q_f32(d + 20, vmaxq_f32(p11, z));
        vst1q_f32(d + 24, vmaxq_f32(p12, z)); vst1q_f32(d + 28, vmaxq_f32(p13, z));
        vst1q_f32(d + 32, vmaxq_f32(p20, z)); vst1q_f32(d + 36, vmaxq_f32(p21, z));
        vst1q_f32(d + 40, vmaxq_f32(p22, z)); vst1q_f32(d + 44, vmaxq_f32(p23, z));
        vst1q_f32(d + 48, vmaxq_f32(p30, z)); vst1q_f32(d + 52, vmaxq_f32(p31, z));
        vst1q_f32(d + 56, vmaxq_f32(p32, z)); vst1q_f32(d + 60, vmaxq_f32(p33, z));
    }
#elif USE_NEON
    // ARMv7: 2 frames x 16 proj = 14 Q regs <= 16 (zero spills)
    for (; s + 2 <= steps; s += 2) {
        const uint8_t* q0 = src + (s + 0) * kChannels;
        const uint8_t* q1 = src + (s + 1) * kChannels;
        float32x4_t p00 = vld1q_f32(pbFused + 0), p01 = vld1q_f32(pbFused + 4);
        float32x4_t p02 = vld1q_f32(pbFused + 8), p03 = vld1q_f32(pbFused + 12);
        float32x4_t p10 = p00, p11 = p01, p12 = p02, p13 = p03;
        const float* w = pwFused;
        for (int c = 0; c < kChannels; ++c) {
            float32x4_t w0 = vld1q_f32(w + 0), w1 = vld1q_f32(w + 4);
            float32x4_t w2 = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
            float32x4_t v0 = vdupq_n_f32(static_cast<float>(q0[c]));
            float32x4_t v1 = vdupq_n_f32(static_cast<float>(q1[c]));
            p00 = NEON_FMA(p00, v0, w0); p01 = NEON_FMA(p01, v0, w1);
            p02 = NEON_FMA(p02, v0, w2); p03 = NEON_FMA(p03, v0, w3);
            p10 = NEON_FMA(p10, v1, w0); p11 = NEON_FMA(p11, v1, w1);
            p12 = NEON_FMA(p12, v1, w2); p13 = NEON_FMA(p13, v1, w3);
            w += kProjDim;
        }
        float32x4_t z = vdupq_n_f32(0.0f);
        float* d = dst + s * kProjDim;
        vst1q_f32(d + 0, vmaxq_f32(p00, z)); vst1q_f32(d + 4, vmaxq_f32(p01, z));
        vst1q_f32(d + 8, vmaxq_f32(p02, z)); vst1q_f32(d + 12, vmaxq_f32(p03, z));
        vst1q_f32(d + 16, vmaxq_f32(p10, z)); vst1q_f32(d + 20, vmaxq_f32(p11, z));
        vst1q_f32(d + 24, vmaxq_f32(p12, z)); vst1q_f32(d + 28, vmaxq_f32(p13, z));
    }
#elif USE_SSE
    for (; s + 2 <= steps; s += 2) {
        const uint8_t* q0 = src + (s + 0) * kChannels;
        const uint8_t* q1 = src + (s + 1) * kChannels;
        __m128 p00 = _mm_load_ps(pbFused + 0), p01 = _mm_load_ps(pbFused + 4);
        __m128 p02 = _mm_load_ps(pbFused + 8), p03 = _mm_load_ps(pbFused + 12);
        __m128 p10 = p00, p11 = p01, p12 = p02, p13 = p03;
        const float* w = pwFused;
        for (int c = 0; c < kChannels; ++c) {
            __m128 w0 = _mm_load_ps(w + 0), w1 = _mm_load_ps(w + 4);
            __m128 w2 = _mm_load_ps(w + 8), w3 = _mm_load_ps(w + 12);
            __m128 v0 = _mm_set1_ps(static_cast<float>(q0[c]));
            __m128 v1 = _mm_set1_ps(static_cast<float>(q1[c]));
            p00 = SSE_FMA(p00, v0, w0); p01 = SSE_FMA(p01, v0, w1);
            p02 = SSE_FMA(p02, v0, w2); p03 = SSE_FMA(p03, v0, w3);
            p10 = SSE_FMA(p10, v1, w0); p11 = SSE_FMA(p11, v1, w1);
            p12 = SSE_FMA(p12, v1, w2); p13 = SSE_FMA(p13, v1, w3);
            w += kProjDim;
        }
        __m128 z = _mm_setzero_ps();
        float* d = dst + s * kProjDim;
        _mm_storeu_ps(d + 0, _mm_max_ps(p00, z)); _mm_storeu_ps(d + 4, _mm_max_ps(p01, z));
        _mm_storeu_ps(d + 8, _mm_max_ps(p02, z)); _mm_storeu_ps(d + 12, _mm_max_ps(p03, z));
        _mm_storeu_ps(d + 16, _mm_max_ps(p10, z)); _mm_storeu_ps(d + 20, _mm_max_ps(p11, z));
        _mm_storeu_ps(d + 24, _mm_max_ps(p12, z)); _mm_storeu_ps(d + 28, _mm_max_ps(p13, z));
    }
#endif
    for (; s < steps; ++s) {
        projectQuantizedFrameFused(src + s * kChannels, pwFused, pbFused, dst + s * kProjDim);
    }
}

static NOINLINE float scoreProjected(
    const float* __restrict proj,
    const float* __restrict w1,
    const float* __restrict b1,
    const float* __restrict w2,
    float b2
) {
#if USE_NEON
    float32x4_t h0 = vld1q_f32(b1 + 0), h1 = vld1q_f32(b1 + 4);
    float32x4_t h2 = vld1q_f32(b1 + 8), h3 = vld1q_f32(b1 + 12);
    float32x4_t h4 = vld1q_f32(b1 + 16), h5 = vld1q_f32(b1 + 20);
    float32x4_t h6 = vld1q_f32(b1 + 24), h7 = vld1q_f32(b1 + 28);
    for (int i = 0; i < kProjInputs; ++i) {
        float pv = proj[i];
        if (pv == 0.0f) continue;
        float32x4_t vp = vdupq_n_f32(pv);
        const float* w = w1 + i * kHiddenDim;
        h0 = NEON_FMA(h0, vp, vld1q_f32(w + 0));
        h1 = NEON_FMA(h1, vp, vld1q_f32(w + 4));
        h2 = NEON_FMA(h2, vp, vld1q_f32(w + 8));
        h3 = NEON_FMA(h3, vp, vld1q_f32(w + 12));
        h4 = NEON_FMA(h4, vp, vld1q_f32(w + 16));
        h5 = NEON_FMA(h5, vp, vld1q_f32(w + 20));
        h6 = NEON_FMA(h6, vp, vld1q_f32(w + 24));
        h7 = NEON_FMA(h7, vp, vld1q_f32(w + 28));
    }
    float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t acc = vmulq_f32(vmaxq_f32(h0, zero), vld1q_f32(w2 + 0));
    acc = NEON_FMA(acc, vmaxq_f32(h1, zero), vld1q_f32(w2 + 4));
    acc = NEON_FMA(acc, vmaxq_f32(h2, zero), vld1q_f32(w2 + 8));
    acc = NEON_FMA(acc, vmaxq_f32(h3, zero), vld1q_f32(w2 + 12));
    acc = NEON_FMA(acc, vmaxq_f32(h4, zero), vld1q_f32(w2 + 16));
    acc = NEON_FMA(acc, vmaxq_f32(h5, zero), vld1q_f32(w2 + 20));
    acc = NEON_FMA(acc, vmaxq_f32(h6, zero), vld1q_f32(w2 + 24));
    acc = NEON_FMA(acc, vmaxq_f32(h7, zero), vld1q_f32(w2 + 28));
    return fastSigmoid(b2 + hsum4(acc));
#elif USE_AVX2
    __m256 h0 = _mm256_loadu_ps(b1 + 0), h1 = _mm256_loadu_ps(b1 + 8);
    __m256 h2 = _mm256_loadu_ps(b1 + 16), h3 = _mm256_loadu_ps(b1 + 24);
    for (int i = 0; i < kProjInputs; ++i) {
        float pv = proj[i];
        if (pv == 0.0f) continue;
        __m256 vp = _mm256_set1_ps(pv);
        const float* w = w1 + i * kHiddenDim;
        h0 = AVX2_FMA(h0, vp, _mm256_loadu_ps(w + 0));
        h1 = AVX2_FMA(h1, vp, _mm256_loadu_ps(w + 8));
        h2 = AVX2_FMA(h2, vp, _mm256_loadu_ps(w + 16));
        h3 = AVX2_FMA(h3, vp, _mm256_loadu_ps(w + 24));
    }
    __m256 zero = _mm256_setzero_ps();
    __m256 acc = _mm256_mul_ps(_mm256_max_ps(h0, zero), _mm256_loadu_ps(w2 + 0));
    acc = AVX2_FMA(acc, _mm256_max_ps(h1, zero), _mm256_loadu_ps(w2 + 8));
    acc = AVX2_FMA(acc, _mm256_max_ps(h2, zero), _mm256_loadu_ps(w2 + 16));
    acc = AVX2_FMA(acc, _mm256_max_ps(h3, zero), _mm256_loadu_ps(w2 + 24));
    return fastSigmoid(b2 + hsum8_avx2(acc));
#elif USE_SSE
    __m128 h0 = _mm_loadu_ps(b1 + 0), h1 = _mm_loadu_ps(b1 + 4);
    __m128 h2 = _mm_loadu_ps(b1 + 8), h3 = _mm_loadu_ps(b1 + 12);
    __m128 h4 = _mm_loadu_ps(b1 + 16), h5 = _mm_loadu_ps(b1 + 20);
    __m128 h6 = _mm_loadu_ps(b1 + 24), h7 = _mm_loadu_ps(b1 + 28);
    for (int i = 0; i < kProjInputs; ++i) {
        float pv = proj[i];
        if (pv == 0.0f) continue;
        __m128 vp = _mm_set1_ps(pv);
        const float* w = w1 + i * kHiddenDim;
        h0 = SSE_FMA(h0, vp, _mm_loadu_ps(w + 0));
        h1 = SSE_FMA(h1, vp, _mm_loadu_ps(w + 4));
        h2 = SSE_FMA(h2, vp, _mm_loadu_ps(w + 8));
        h3 = SSE_FMA(h3, vp, _mm_loadu_ps(w + 12));
        h4 = SSE_FMA(h4, vp, _mm_loadu_ps(w + 16));
        h5 = SSE_FMA(h5, vp, _mm_loadu_ps(w + 20));
        h6 = SSE_FMA(h6, vp, _mm_loadu_ps(w + 24));
        h7 = SSE_FMA(h7, vp, _mm_loadu_ps(w + 28));
    }
    __m128 zero = _mm_setzero_ps();
    __m128 acc = _mm_mul_ps(_mm_max_ps(h0, zero), _mm_loadu_ps(w2 + 0));
    acc = SSE_FMA(acc, _mm_max_ps(h1, zero), _mm_loadu_ps(w2 + 4));
    acc = SSE_FMA(acc, _mm_max_ps(h2, zero), _mm_loadu_ps(w2 + 8));
    acc = SSE_FMA(acc, _mm_max_ps(h3, zero), _mm_loadu_ps(w2 + 12));
    acc = SSE_FMA(acc, _mm_max_ps(h4, zero), _mm_loadu_ps(w2 + 16));
    acc = SSE_FMA(acc, _mm_max_ps(h5, zero), _mm_loadu_ps(w2 + 20));
    acc = SSE_FMA(acc, _mm_max_ps(h6, zero), _mm_loadu_ps(w2 + 24));
    acc = SSE_FMA(acc, _mm_max_ps(h7, zero), _mm_loadu_ps(w2 + 28));
    return fastSigmoid(b2 + hsum4_sse(acc));
#else
    float h[kHiddenDim];
    std::memcpy(h, b1, sizeof(h));
    for (int i = 0; i < kProjInputs; ++i) {
        float pv = proj[i];
        if (pv == 0.0f) continue;
        const float* w = w1 + i * kHiddenDim;
        for (int j = 0; j < kHiddenDim; ++j) h[j] += pv * w[j];
    }
    float logit = b2;
    for (int j = 0; j < kHiddenDim; ++j) if (h[j] > 0.0f) logit += h[j] * w2[j];
    return fastSigmoid(logit);
#endif
}

// Batched 4-window scorer: sweeps 32 KB w1 only 1/4th as often and eliminates 50% branch mispredicts.
static NOINLINE void scoreProjected4(
    const float* __restrict p0,
    const float* __restrict p1,
    const float* __restrict p2,
    const float* __restrict p3,
    const float* __restrict w1,
    const float* __restrict b1,
    const float* __restrict w2,
    float b2,
    float out[4]
) {
#if USE_AVX2
    // 4 windows x 16 hidden = 8 YMM (h) + 2 YMM (w) + 1 YMM (v) = 11 YMM <= 16 (zero spills)
    float logits[4] = {b2, b2, b2, b2};
    for (int jOff = 0; jOff < kHiddenDim; jOff += 16) {
        __m256 b0 = _mm256_loadu_ps(b1 + jOff);
        __m256 b1v = _mm256_loadu_ps(b1 + jOff + 8);
        __m256 h00 = b0, h01 = b1v;
        __m256 h10 = b0, h11 = b1v;
        __m256 h20 = b0, h21 = b1v;
        __m256 h30 = b0, h31 = b1v;
        const float* w = w1 + jOff;
        for (int i = 0; i < kProjInputs; ++i) {
            float a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            if ((a0 + a1 + a2 + a3) != 0.0f) { // ReLU outputs are >= 0, so sum == 0 iff all 4 == 0
                __m256 w0 = _mm256_loadu_ps(w + 0);
                __m256 w1v = _mm256_loadu_ps(w + 8);
                __m256 v = _mm256_set1_ps(a0);
                h00 = AVX2_FMA(h00, v, w0); h01 = AVX2_FMA(h01, v, w1v);
                v = _mm256_set1_ps(a1);
                h10 = AVX2_FMA(h10, v, w0); h11 = AVX2_FMA(h11, v, w1v);
                v = _mm256_set1_ps(a2);
                h20 = AVX2_FMA(h20, v, w0); h21 = AVX2_FMA(h21, v, w1v);
                v = _mm256_set1_ps(a3);
                h30 = AVX2_FMA(h30, v, w0); h31 = AVX2_FMA(h31, v, w1v);
            }
            w += kHiddenDim;
        }
        __m256 z = _mm256_setzero_ps();
        __m256 o0 = _mm256_loadu_ps(w2 + jOff);
        __m256 o1 = _mm256_loadu_ps(w2 + jOff + 8);
        logits[0] += hsum8_avx2(AVX2_FMA(_mm256_mul_ps(_mm256_max_ps(h00, z), o0), _mm256_max_ps(h01, z), o1));
        logits[1] += hsum8_avx2(AVX2_FMA(_mm256_mul_ps(_mm256_max_ps(h10, z), o0), _mm256_max_ps(h11, z), o1));
        logits[2] += hsum8_avx2(AVX2_FMA(_mm256_mul_ps(_mm256_max_ps(h20, z), o0), _mm256_max_ps(h21, z), o1));
        logits[3] += hsum8_avx2(AVX2_FMA(_mm256_mul_ps(_mm256_max_ps(h30, z), o0), _mm256_max_ps(h31, z), o1));
    }
    out[0] = fastSigmoid(logits[0]);
    out[1] = fastSigmoid(logits[1]);
    out[2] = fastSigmoid(logits[2]);
    out[3] = fastSigmoid(logits[3]);
#elif USE_NEON && defined(__aarch64__)
    // ARM64: 4 windows x 16 hidden = 16 V (h) + 4 V (w) + 4 V (v) = 24 V <= 32 (zero spills)
    float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t l0 = z, l1 = z, l2 = z, l3 = z;
    for (int jOff = 0; jOff < kHiddenDim; jOff += 16) {
        float32x4_t b0 = vld1q_f32(b1 + jOff + 0), b1v = vld1q_f32(b1 + jOff + 4);
        float32x4_t b2v = vld1q_f32(b1 + jOff + 8), b3v = vld1q_f32(b1 + jOff + 12);
        float32x4_t h00 = b0, h01 = b1v, h02 = b2v, h03 = b3v;
        float32x4_t h10 = b0, h11 = b1v, h12 = b2v, h13 = b3v;
        float32x4_t h20 = b0, h21 = b1v, h22 = b2v, h23 = b3v;
        float32x4_t h30 = b0, h31 = b1v, h32 = b2v, h33 = b3v;
        const float* w = w1 + jOff;
        for (int i = 0; i < kProjInputs; ++i) {
            float a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            if ((a0 + a1 + a2 + a3) != 0.0f) {
                float32x4_t w0 = vld1q_f32(w + 0), w1v = vld1q_f32(w + 4);
                float32x4_t w2v = vld1q_f32(w + 8), w3v = vld1q_f32(w + 12);
                float32x4_t v0 = vdupq_n_f32(a0), v1 = vdupq_n_f32(a1);
                float32x4_t v2 = vdupq_n_f32(a2), v3 = vdupq_n_f32(a3);
                h00 = vfmaq_f32(h00, v0, w0); h01 = vfmaq_f32(h01, v0, w1v);
                h02 = vfmaq_f32(h02, v0, w2v); h03 = vfmaq_f32(h03, v0, w3v);
                h10 = vfmaq_f32(h10, v1, w0); h11 = vfmaq_f32(h11, v1, w1v);
                h12 = vfmaq_f32(h12, v1, w2v); h13 = vfmaq_f32(h13, v1, w3v);
                h20 = vfmaq_f32(h20, v2, w0); h21 = vfmaq_f32(h21, v2, w1v);
                h22 = vfmaq_f32(h22, v2, w2v); h23 = vfmaq_f32(h23, v2, w3v);
                h30 = vfmaq_f32(h30, v3, w0); h31 = vfmaq_f32(h31, v3, w1v);
                h32 = vfmaq_f32(h32, v3, w2v); h33 = vfmaq_f32(h33, v3, w3v);
            }
            w += kHiddenDim;
        }
        float32x4_t o0 = vld1q_f32(w2 + jOff + 0), o1 = vld1q_f32(w2 + jOff + 4);
        float32x4_t o2 = vld1q_f32(w2 + jOff + 8), o3 = vld1q_f32(w2 + jOff + 12);
        l0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(l0, vmaxq_f32(h00, z), o0), vmaxq_f32(h01, z), o1), vmaxq_f32(h02, z), o2), vmaxq_f32(h03, z), o3);
        l1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(l1, vmaxq_f32(h10, z), o0), vmaxq_f32(h11, z), o1), vmaxq_f32(h12, z), o2), vmaxq_f32(h13, z), o3);
        l2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(l2, vmaxq_f32(h20, z), o0), vmaxq_f32(h21, z), o1), vmaxq_f32(h22, z), o2), vmaxq_f32(h23, z), o3);
        l3 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(l3, vmaxq_f32(h30, z), o0), vmaxq_f32(h31, z), o1), vmaxq_f32(h32, z), o2), vmaxq_f32(h33, z), o3);
    }
    out[0] = fastSigmoid(b2 + hsum4(l0));
    out[1] = fastSigmoid(b2 + hsum4(l1));
    out[2] = fastSigmoid(b2 + hsum4(l2));
    out[3] = fastSigmoid(b2 + hsum4(l3));
#elif USE_NEON
    // ARMv7: 4 windows x 8 hidden = 8 Q (h) + 2 Q (w) + 4 Q (v) = 14 Q <= 16 (zero spills)
    float logits[4] = {b2, b2, b2, b2};
    for (int jOff = 0; jOff < kHiddenDim; jOff += 8) {
        float32x4_t b0 = vld1q_f32(b1 + jOff + 0);
        float32x4_t b1v = vld1q_f32(b1 + jOff + 4);
        float32x4_t h00 = b0, h01 = b1v;
        float32x4_t h10 = b0, h11 = b1v;
        float32x4_t h20 = b0, h21 = b1v;
        float32x4_t h30 = b0, h31 = b1v;
        const float* w = w1 + jOff;
        for (int i = 0; i < kProjInputs; ++i) {
            float a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            if ((a0 + a1 + a2 + a3) != 0.0f) {
                float32x4_t w0 = vld1q_f32(w + 0);
                float32x4_t w1v = vld1q_f32(w + 4);
                float32x4_t v0 = vdupq_n_f32(a0), v1 = vdupq_n_f32(a1);
                float32x4_t v2 = vdupq_n_f32(a2), v3 = vdupq_n_f32(a3);
                h00 = NEON_FMA(h00, v0, w0); h01 = NEON_FMA(h01, v0, w1v);
                h10 = NEON_FMA(h10, v1, w0); h11 = NEON_FMA(h11, v1, w1v);
                h20 = NEON_FMA(h20, v2, w0); h21 = NEON_FMA(h21, v2, w1v);
                h30 = NEON_FMA(h30, v3, w0); h31 = NEON_FMA(h31, v3, w1v);
            }
            w += kHiddenDim;
        }
        float32x4_t z = vdupq_n_f32(0.0f);
        float32x4_t o0 = vld1q_f32(w2 + jOff + 0);
        float32x4_t o1 = vld1q_f32(w2 + jOff + 4);
        logits[0] += hsum4(NEON_FMA(vmulq_f32(vmaxq_f32(h00, z), o0), vmaxq_f32(h01, z), o1));
        logits[1] += hsum4(NEON_FMA(vmulq_f32(vmaxq_f32(h10, z), o0), vmaxq_f32(h11, z), o1));
        logits[2] += hsum4(NEON_FMA(vmulq_f32(vmaxq_f32(h20, z), o0), vmaxq_f32(h21, z), o1));
        logits[3] += hsum4(NEON_FMA(vmulq_f32(vmaxq_f32(h30, z), o0), vmaxq_f32(h31, z), o1));
    }
    out[0] = fastSigmoid(logits[0]);
    out[1] = fastSigmoid(logits[1]);
    out[2] = fastSigmoid(logits[2]);
    out[3] = fastSigmoid(logits[3]);
#elif USE_SSE
    float logits[4] = {b2, b2, b2, b2};
    for (int jOff = 0; jOff < kHiddenDim; jOff += 8) {
        __m128 b0 = _mm_loadu_ps(b1 + jOff + 0);
        __m128 b1v = _mm_loadu_ps(b1 + jOff + 4);
        __m128 h00 = b0, h01 = b1v;
        __m128 h10 = b0, h11 = b1v;
        __m128 h20 = b0, h21 = b1v;
        __m128 h30 = b0, h31 = b1v;
        const float* w = w1 + jOff;
        for (int i = 0; i < kProjInputs; ++i) {
            float a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            if ((a0 + a1 + a2 + a3) != 0.0f) {
                __m128 w0 = _mm_loadu_ps(w + 0);
                __m128 w1v = _mm_loadu_ps(w + 4);
                __m128 v0 = _mm_set1_ps(a0), v1 = _mm_set1_ps(a1);
                __m128 v2 = _mm_set1_ps(a2), v3 = _mm_set1_ps(a3);
                h00 = SSE_FMA(h00, v0, w0); h01 = SSE_FMA(h01, v0, w1v);
                h10 = SSE_FMA(h10, v1, w0); h11 = SSE_FMA(h11, v1, w1v);
                h20 = SSE_FMA(h20, v2, w0); h21 = SSE_FMA(h21, v2, w1v);
                h30 = SSE_FMA(h30, v3, w0); h31 = SSE_FMA(h31, v3, w1v);
            }
            w += kHiddenDim;
        }
        __m128 z = _mm_setzero_ps();
        __m128 o0 = _mm_loadu_ps(w2 + jOff + 0);
        __m128 o1 = _mm_loadu_ps(w2 + jOff + 4);
        logits[0] += hsum4_sse(SSE_FMA(_mm_mul_ps(_mm_max_ps(h00, z), o0), _mm_max_ps(h01, z), o1));
        logits[1] += hsum4_sse(SSE_FMA(_mm_mul_ps(_mm_max_ps(h10, z), o0), _mm_max_ps(h11, z), o1));
        logits[2] += hsum4_sse(SSE_FMA(_mm_mul_ps(_mm_max_ps(h20, z), o0), _mm_max_ps(h21, z), o1));
        logits[3] += hsum4_sse(SSE_FMA(_mm_mul_ps(_mm_max_ps(h30, z), o0), _mm_max_ps(h31, z), o1));
    }
    out[0] = fastSigmoid(logits[0]);
    out[1] = fastSigmoid(logits[1]);
    out[2] = fastSigmoid(logits[2]);
    out[3] = fastSigmoid(logits[3]);
#else
    out[0] = scoreProjected(p0, w1, b1, w2, b2);
    out[1] = scoreProjected(p1, w1, b1, w2, b2);
    out[2] = scoreProjected(p2, w1, b1, w2, b2);
    out[3] = scoreProjected(p3, w1, b1, w2, b2);
#endif
}

// Assemble a synthetic hard negative directly in projected (16-dim/step) space.
// Because project(x) is purely step-wise and every SynthSpec only copies whole steps,
// splicing pre-projected corePos and negative steps is identical to projecting raw spliced steps.
static inline void assembleSynthProjected(
    const SynthSpec& sp,
    const float* __restrict coreProj,
    const float* __restrict negProj,
    float* __restrict dst
) {
    const float* p = coreProj + sp.coreIdx * kProjInputs;
    if (sp.op == 0) {
        for (int s = 0; s < kSteps; ++s) {
            std::memcpy(dst + s * kProjDim, p + (kSteps - 1 - s) * kProjDim, kProjDim * sizeof(float));
        }
    } else if (sp.op >= 1 && sp.op <= 4) {
        const int* ord = kShuffleOrders[sp.op - 1];
        for (int b = 0; b < 4; ++b) {
            std::memcpy(dst + b * 4 * kProjDim, p + ord[b] * 4 * kProjDim, 4 * kProjDim * sizeof(float));
        }
    } else if (sp.op == 5) {
        int cutF = sp.cut * kProjDim;
        std::memcpy(dst, p, cutF * sizeof(float));
        std::memcpy(dst + cutF, negProj + cutF, (kProjInputs - cutF) * sizeof(float));
    } else if (sp.op == 6) {
        int suffF = (kSteps - sp.cut) * kProjDim;
        std::memcpy(dst, negProj, suffF * sizeof(float));
        std::memcpy(dst + suffF, p + suffF, (kProjInputs - suffF) * sizeof(float));
    } else if (sp.op == 8) {
        int shift = sp.cut2;
        int cutF = sp.cut * kProjDim;
        std::memcpy(dst, p + shift * kProjDim, cutF * sizeof(float));
        std::memcpy(dst + cutF, negProj + cutF, (kProjInputs - cutF) * sizeof(float));
    } else if (sp.op >= 10 && sp.op <= 12) {
        int shift = sp.op - 10;
        int rem = kSteps - shift;
        std::memcpy(dst, p + shift * kProjDim, rem * kProjDim * sizeof(float));
        for (int s = rem; s < kSteps; ++s) {
            std::memcpy(dst + s * kProjDim, p + (kSteps - 1) * kProjDim, kProjDim * sizeof(float));
        }
        int a = sp.cut * kProjDim;
        int len = std::max(0, sp.cut2 - sp.cut) * kProjDim;
        std::memcpy(dst + a, negProj + a, len * sizeof(float));
    } else {
        std::memcpy(dst, p, kProjInputs * sizeof(float));
        int a = sp.cut * kProjDim;
        int len = (sp.cut2 - sp.cut) * kProjDim;
        std::memcpy(dst + a, negProj + a, len * sizeof(float));
    }
}

// Standalone noinline micro-batch kernels keep register pressure minimal on 16-reg ARMv7 & x86-64.

// Forward projection for one sample: 2-4 steps per pw sweep, factoring out invKeepIn until epilogue.
static NOINLINE void pwForwardSample(
    const float* __restrict xMat,
    const int* __restrict kept,
    int nKept,
    const float* __restrict pw,
    const float* __restrict pb,
    float invKeepIn,
    float* __restrict pMat
) {
#if USE_AVX2
    __m256 b0 = _mm256_load_ps(pb + 0);
    __m256 b1 = _mm256_load_ps(pb + 8);
    __m256 vScale = _mm256_set1_ps(invKeepIn);
    for (int s = 0; s < kSteps; s += 4) {
        const float* x0 = xMat + (s + 0) * kChannels;
        const float* x1 = xMat + (s + 1) * kChannels;
        const float* x2 = xMat + (s + 2) * kChannels;
        const float* x3 = xMat + (s + 3) * kChannels;
        __m256 p00 = _mm256_setzero_ps(), p01 = _mm256_setzero_ps();
        __m256 p10 = _mm256_setzero_ps(), p11 = _mm256_setzero_ps();
        __m256 p20 = _mm256_setzero_ps(), p21 = _mm256_setzero_ps();
        __m256 p30 = _mm256_setzero_ps(), p31 = _mm256_setzero_ps();
        for (int ki = 0; ki < nKept; ++ki) {
            int c = kept[ki];
            const float* w = pw + c * kProjDim;
            __m256 w0 = _mm256_load_ps(w + 0);
            __m256 w1 = _mm256_load_ps(w + 8);
            __m256 v0 = _mm256_set1_ps(x0[c]);
            __m256 v1 = _mm256_set1_ps(x1[c]);
            __m256 v2 = _mm256_set1_ps(x2[c]);
            __m256 v3 = _mm256_set1_ps(x3[c]);
            p00 = AVX2_FMA(p00, v0, w0); p01 = AVX2_FMA(p01, v0, w1);
            p10 = AVX2_FMA(p10, v1, w0); p11 = AVX2_FMA(p11, v1, w1);
            p20 = AVX2_FMA(p20, v2, w0); p21 = AVX2_FMA(p21, v2, w1);
            p30 = AVX2_FMA(p30, v3, w0); p31 = AVX2_FMA(p31, v3, w1);
        }
        float* d = pMat + s * kProjDim;
        _mm256_store_ps(d + 0, AVX2_FMA(b0, p00, vScale)); _mm256_store_ps(d + 8, AVX2_FMA(b1, p01, vScale));
        _mm256_store_ps(d + 16, AVX2_FMA(b0, p10, vScale)); _mm256_store_ps(d + 24, AVX2_FMA(b1, p11, vScale));
        _mm256_store_ps(d + 32, AVX2_FMA(b0, p20, vScale)); _mm256_store_ps(d + 40, AVX2_FMA(b1, p21, vScale));
        _mm256_store_ps(d + 48, AVX2_FMA(b0, p30, vScale)); _mm256_store_ps(d + 56, AVX2_FMA(b1, p31, vScale));
    }
#elif USE_NEON && defined(__aarch64__)
    float32x4_t b0 = vld1q_f32(pb + 0), b1 = vld1q_f32(pb + 4);
    float32x4_t b2 = vld1q_f32(pb + 8), b3 = vld1q_f32(pb + 12);
    float32x4_t vScale = vdupq_n_f32(invKeepIn);
    for (int s = 0; s < kSteps; s += 4) {
        const float* x0 = xMat + (s + 0) * kChannels;
        const float* x1 = xMat + (s + 1) * kChannels;
        const float* x2 = xMat + (s + 2) * kChannels;
        const float* x3 = xMat + (s + 3) * kChannels;
        float32x4_t z = vdupq_n_f32(0.0f);
        float32x4_t p00 = z, p01 = z, p02 = z, p03 = z;
        float32x4_t p10 = z, p11 = z, p12 = z, p13 = z;
        float32x4_t p20 = z, p21 = z, p22 = z, p23 = z;
        float32x4_t p30 = z, p31 = z, p32 = z, p33 = z;
        for (int ki = 0; ki < nKept; ++ki) {
            int c = kept[ki];
            const float* w = pw + c * kProjDim;
            float32x4_t w0 = vld1q_f32(w + 0), w1 = vld1q_f32(w + 4);
            float32x4_t w2 = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
            float32x4_t v0 = vdupq_n_f32(x0[c]), v1 = vdupq_n_f32(x1[c]);
            float32x4_t v2 = vdupq_n_f32(x2[c]), v3 = vdupq_n_f32(x3[c]);
            p00 = vfmaq_f32(p00, v0, w0); p01 = vfmaq_f32(p01, v0, w1);
            p02 = vfmaq_f32(p02, v0, w2); p03 = vfmaq_f32(p03, v0, w3);
            p10 = vfmaq_f32(p10, v1, w0); p11 = vfmaq_f32(p11, v1, w1);
            p12 = vfmaq_f32(p12, v1, w2); p13 = vfmaq_f32(p13, v1, w3);
            p20 = vfmaq_f32(p20, v2, w0); p21 = vfmaq_f32(p21, v2, w1);
            p22 = vfmaq_f32(p22, v2, w2); p23 = vfmaq_f32(p23, v2, w3);
            p30 = vfmaq_f32(p30, v3, w0); p31 = vfmaq_f32(p31, v3, w1);
            p32 = vfmaq_f32(p32, v3, w2); p33 = vfmaq_f32(p33, v3, w3);
        }
        float* d = pMat + s * kProjDim;
        vst1q_f32(d + 0, vfmaq_f32(b0, p00, vScale)); vst1q_f32(d + 4, vfmaq_f32(b1, p01, vScale));
        vst1q_f32(d + 8, vfmaq_f32(b2, p02, vScale)); vst1q_f32(d + 12, vfmaq_f32(b3, p03, vScale));
        vst1q_f32(d + 16, vfmaq_f32(b0, p10, vScale)); vst1q_f32(d + 20, vfmaq_f32(b1, p11, vScale));
        vst1q_f32(d + 24, vfmaq_f32(b2, p12, vScale)); vst1q_f32(d + 28, vfmaq_f32(b3, p13, vScale));
        vst1q_f32(d + 32, vfmaq_f32(b0, p20, vScale)); vst1q_f32(d + 36, vfmaq_f32(b1, p21, vScale));
        vst1q_f32(d + 40, vfmaq_f32(b2, p22, vScale)); vst1q_f32(d + 44, vfmaq_f32(b3, p23, vScale));
        vst1q_f32(d + 48, vfmaq_f32(b0, p30, vScale)); vst1q_f32(d + 52, vfmaq_f32(b1, p31, vScale));
        vst1q_f32(d + 56, vfmaq_f32(b2, p32, vScale)); vst1q_f32(d + 60, vfmaq_f32(b3, p33, vScale));
    }
#elif USE_NEON
    // ARMv7: 4 steps x 8 proj = 8 Q (acc) + 2 Q (w) + 4 Q (v) = 14 Q <= 16 (zero spills, 4x less pw traffic)
    float32x4_t vScale = vdupq_n_f32(invKeepIn);
    for (int s = 0; s < kSteps; s += 4) {
        const float* x0 = xMat + (s + 0) * kChannels;
        const float* x1 = xMat + (s + 1) * kChannels;
        const float* x2 = xMat + (s + 2) * kChannels;
        const float* x3 = xMat + (s + 3) * kChannels;
        for (int kOff = 0; kOff < kProjDim; kOff += 8) {
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t p00 = z, p01 = z;
            float32x4_t p10 = z, p11 = z;
            float32x4_t p20 = z, p21 = z;
            float32x4_t p30 = z, p31 = z;
            for (int ki = 0; ki < nKept; ++ki) {
                int c = kept[ki];
                const float* w = pw + c * kProjDim + kOff;
                float32x4_t w0 = vld1q_f32(w + 0);
                float32x4_t w1 = vld1q_f32(w + 4);
                float32x4_t v0 = vdupq_n_f32(x0[c]), v1 = vdupq_n_f32(x1[c]);
                float32x4_t v2 = vdupq_n_f32(x2[c]), v3 = vdupq_n_f32(x3[c]);
                p00 = NEON_FMA(p00, v0, w0); p01 = NEON_FMA(p01, v0, w1);
                p10 = NEON_FMA(p10, v1, w0); p11 = NEON_FMA(p11, v1, w1);
                p20 = NEON_FMA(p20, v2, w0); p21 = NEON_FMA(p21, v2, w1);
                p30 = NEON_FMA(p30, v3, w0); p31 = NEON_FMA(p31, v3, w1);
            }
            float32x4_t b0 = vld1q_f32(pb + kOff + 0);
            float32x4_t b1 = vld1q_f32(pb + kOff + 4);
            float* d = pMat + s * kProjDim + kOff;
            vst1q_f32(d + 0, NEON_FMA(b0, p00, vScale)); vst1q_f32(d + 4, NEON_FMA(b1, p01, vScale));
            vst1q_f32(d + 16, NEON_FMA(b0, p10, vScale)); vst1q_f32(d + 20, NEON_FMA(b1, p11, vScale));
            vst1q_f32(d + 32, NEON_FMA(b0, p20, vScale)); vst1q_f32(d + 36, NEON_FMA(b1, p21, vScale));
            vst1q_f32(d + 48, NEON_FMA(b0, p30, vScale)); vst1q_f32(d + 52, NEON_FMA(b1, p31, vScale));
        }
    }
#elif USE_SSE
    __m128 vScale = _mm_set1_ps(invKeepIn);
    for (int s = 0; s < kSteps; s += 4) {
        const float* x0 = xMat + (s + 0) * kChannels;
        const float* x1 = xMat + (s + 1) * kChannels;
        const float* x2 = xMat + (s + 2) * kChannels;
        const float* x3 = xMat + (s + 3) * kChannels;
        for (int kOff = 0; kOff < kProjDim; kOff += 8) {
            __m128 z = _mm_setzero_ps();
            __m128 p00 = z, p01 = z;
            __m128 p10 = z, p11 = z;
            __m128 p20 = z, p21 = z;
            __m128 p30 = z, p31 = z;
            for (int ki = 0; ki < nKept; ++ki) {
                int c = kept[ki];
                const float* w = pw + c * kProjDim + kOff;
                __m128 w0 = _mm_load_ps(w + 0);
                __m128 w1 = _mm_load_ps(w + 4);
                __m128 v0 = _mm_set1_ps(x0[c]), v1 = _mm_set1_ps(x1[c]);
                __m128 v2 = _mm_set1_ps(x2[c]), v3 = _mm_set1_ps(x3[c]);
                p00 = SSE_FMA(p00, v0, w0); p01 = SSE_FMA(p01, v0, w1);
                p10 = SSE_FMA(p10, v1, w0); p11 = SSE_FMA(p11, v1, w1);
                p20 = SSE_FMA(p20, v2, w0); p21 = SSE_FMA(p21, v2, w1);
                p30 = SSE_FMA(p30, v3, w0); p31 = SSE_FMA(p31, v3, w1);
            }
            __m128 b0 = _mm_load_ps(pb + kOff + 0);
            __m128 b1 = _mm_load_ps(pb + kOff + 4);
            float* d = pMat + s * kProjDim + kOff;
            _mm_store_ps(d + 0, SSE_FMA(b0, p00, vScale)); _mm_store_ps(d + 4, SSE_FMA(b1, p01, vScale));
            _mm_store_ps(d + 16, SSE_FMA(b0, p10, vScale)); _mm_store_ps(d + 20, SSE_FMA(b1, p11, vScale));
            _mm_store_ps(d + 32, SSE_FMA(b0, p20, vScale)); _mm_store_ps(d + 36, SSE_FMA(b1, p21, vScale));
            _mm_store_ps(d + 48, SSE_FMA(b0, p30, vScale)); _mm_store_ps(d + 52, SSE_FMA(b1, p31, vScale));
        }
    }
#else
    for (int s = 0; s < kSteps; ++s) {
        const float* xRow = xMat + s * kChannels;
        float* pRow = pMat + s * kProjDim;
        std::memset(pRow, 0, kProjDim * sizeof(float));
        for (int ki = 0; ki < nKept; ++ki) {
            int c = kept[ki];
            float xv = xRow[c];
            const float* w = pw + c * kProjDim;
            for (int k = 0; k < kProjDim; ++k) pRow[k] += xv * w[k];
        }
        for (int k = 0; k < kProjDim; ++k) pRow[k] = pb[k] + pRow[k] * invKeepIn;
    }
#endif
}

// Register-resident w1 forward GEMM: holds mbHid in SIMD registers across all active i (zero mbHid L1 reload/store).
static NOINLINE void w1ForwardMicroBatch(
    const float mbProj[kMicroBatch][kProjStride],
    int mCount,
    const int* __restrict actI,
    int nActI,
    const float* __restrict w1,
    const float* __restrict b1,
    float mbHid[kMicroBatch][kHiddenDim]
) {
    int m0 = 0;
#if USE_AVX2
    for (; m0 + 4 <= mCount; m0 += 4) {
        const float* p0 = mbProj[m0 + 0];
        const float* p1 = mbProj[m0 + 1];
        const float* p2 = mbProj[m0 + 2];
        const float* p3 = mbProj[m0 + 3];
        for (int jOff = 0; jOff < kHiddenDim; jOff += 16) {
            __m256 b0 = _mm256_load_ps(b1 + jOff + 0);
            __m256 b1v = _mm256_load_ps(b1 + jOff + 8);
            __m256 h00 = b0, h01 = b1v;
            __m256 h10 = b0, h11 = b1v;
            __m256 h20 = b0, h21 = b1v;
            __m256 h30 = b0, h31 = b1v;
            for (int ai = 0; ai < nActI; ++ai) {
                int i = actI[ai];
                const float* w = w1 + i * kHiddenDim + jOff;
                __m256 w0 = _mm256_load_ps(w + 0);
                __m256 w1v = _mm256_load_ps(w + 8);
                __m256 v = _mm256_set1_ps(p0[i]);
                h00 = AVX2_FMA(h00, v, w0); h01 = AVX2_FMA(h01, v, w1v);
                v = _mm256_set1_ps(p1[i]);
                h10 = AVX2_FMA(h10, v, w0); h11 = AVX2_FMA(h11, v, w1v);
                v = _mm256_set1_ps(p2[i]);
                h20 = AVX2_FMA(h20, v, w0); h21 = AVX2_FMA(h21, v, w1v);
                v = _mm256_set1_ps(p3[i]);
                h30 = AVX2_FMA(h30, v, w0); h31 = AVX2_FMA(h31, v, w1v);
            }
            _mm256_store_ps(mbHid[m0 + 0] + jOff + 0, h00); _mm256_store_ps(mbHid[m0 + 0] + jOff + 8, h01);
            _mm256_store_ps(mbHid[m0 + 1] + jOff + 0, h10); _mm256_store_ps(mbHid[m0 + 1] + jOff + 8, h11);
            _mm256_store_ps(mbHid[m0 + 2] + jOff + 0, h20); _mm256_store_ps(mbHid[m0 + 2] + jOff + 8, h21);
            _mm256_store_ps(mbHid[m0 + 3] + jOff + 0, h30); _mm256_store_ps(mbHid[m0 + 3] + jOff + 8, h31);
        }
    }
#elif USE_NEON && defined(__aarch64__)
    for (; m0 + 4 <= mCount; m0 += 4) {
        const float* p0 = mbProj[m0 + 0];
        const float* p1 = mbProj[m0 + 1];
        const float* p2 = mbProj[m0 + 2];
        const float* p3 = mbProj[m0 + 3];
        for (int jOff = 0; jOff < kHiddenDim; jOff += 16) {
            float32x4_t b0 = vld1q_f32(b1 + jOff + 0), b1v = vld1q_f32(b1 + jOff + 4);
            float32x4_t b2v = vld1q_f32(b1 + jOff + 8), b3v = vld1q_f32(b1 + jOff + 12);
            float32x4_t h00 = b0, h01 = b1v, h02 = b2v, h03 = b3v;
            float32x4_t h10 = b0, h11 = b1v, h12 = b2v, h13 = b3v;
            float32x4_t h20 = b0, h21 = b1v, h22 = b2v, h23 = b3v;
            float32x4_t h30 = b0, h31 = b1v, h32 = b2v, h33 = b3v;
            for (int ai = 0; ai < nActI; ++ai) {
                int i = actI[ai];
                const float* w = w1 + i * kHiddenDim + jOff;
                float32x4_t w0 = vld1q_f32(w + 0), w1v = vld1q_f32(w + 4);
                float32x4_t w2v = vld1q_f32(w + 8), w3v = vld1q_f32(w + 12);
                float32x4_t v0 = vdupq_n_f32(p0[i]), v1 = vdupq_n_f32(p1[i]);
                float32x4_t v2 = vdupq_n_f32(p2[i]), v3 = vdupq_n_f32(p3[i]);
                h00 = vfmaq_f32(h00, v0, w0); h01 = vfmaq_f32(h01, v0, w1v);
                h02 = vfmaq_f32(h02, v0, w2v); h03 = vfmaq_f32(h03, v0, w3v);
                h10 = vfmaq_f32(h10, v1, w0); h11 = vfmaq_f32(h11, v1, w1v);
                h12 = vfmaq_f32(h12, v1, w2v); h13 = vfmaq_f32(h13, v1, w3v);
                h20 = vfmaq_f32(h20, v2, w0); h21 = vfmaq_f32(h21, v2, w1v);
                h22 = vfmaq_f32(h22, v2, w2v); h23 = vfmaq_f32(h23, v2, w3v);
                h30 = vfmaq_f32(h30, v3, w0); h31 = vfmaq_f32(h31, v3, w1v);
                h32 = vfmaq_f32(h32, v3, w2v); h33 = vfmaq_f32(h33, v3, w3v);
            }
            vst1q_f32(mbHid[m0 + 0] + jOff + 0, h00); vst1q_f32(mbHid[m0 + 0] + jOff + 4, h01);
            vst1q_f32(mbHid[m0 + 0] + jOff + 8, h02); vst1q_f32(mbHid[m0 + 0] + jOff + 12, h03);
            vst1q_f32(mbHid[m0 + 1] + jOff + 0, h10); vst1q_f32(mbHid[m0 + 1] + jOff + 4, h11);
            vst1q_f32(mbHid[m0 + 1] + jOff + 8, h12); vst1q_f32(mbHid[m0 + 1] + jOff + 12, h13);
            vst1q_f32(mbHid[m0 + 2] + jOff + 0, h20); vst1q_f32(mbHid[m0 + 2] + jOff + 4, h21);
            vst1q_f32(mbHid[m0 + 2] + jOff + 8, h22); vst1q_f32(mbHid[m0 + 2] + jOff + 12, h23);
            vst1q_f32(mbHid[m0 + 3] + jOff + 0, h30); vst1q_f32(mbHid[m0 + 3] + jOff + 4, h31);
            vst1q_f32(mbHid[m0 + 3] + jOff + 8, h32); vst1q_f32(mbHid[m0 + 3] + jOff + 12, h33);
        }
    }
#elif USE_NEON
    // ARMv7: 2 samples x 16 hidden = 8 Q (h) + 4 Q (w) + 2 Q (v) = 14 Q <= 16 & only 2 sample ptrs (zero spills!)
    for (; m0 + 2 <= mCount; m0 += 2) {
        const float* p0 = mbProj[m0 + 0];
        const float* p1 = mbProj[m0 + 1];
        for (int jOff = 0; jOff < kHiddenDim; jOff += 16) {
            float32x4_t b0 = vld1q_f32(b1 + jOff + 0), b1v = vld1q_f32(b1 + jOff + 4);
            float32x4_t b2v = vld1q_f32(b1 + jOff + 8), b3v = vld1q_f32(b1 + jOff + 12);
            float32x4_t h00 = b0, h01 = b1v, h02 = b2v, h03 = b3v;
            float32x4_t h10 = b0, h11 = b1v, h12 = b2v, h13 = b3v;
            for (int ai = 0; ai < nActI; ++ai) {
                int i = actI[ai];
                const float* w = w1 + i * kHiddenDim + jOff;
                float32x4_t w0 = vld1q_f32(w + 0), w1v = vld1q_f32(w + 4);
                float32x4_t w2v = vld1q_f32(w + 8), w3v = vld1q_f32(w + 12);
                float32x4_t v0 = vdupq_n_f32(p0[i]);
                float32x4_t v1 = vdupq_n_f32(p1[i]);
                h00 = NEON_FMA(h00, v0, w0); h01 = NEON_FMA(h01, v0, w1v);
                h02 = NEON_FMA(h02, v0, w2v); h03 = NEON_FMA(h03, v0, w3v);
                h10 = NEON_FMA(h10, v1, w0); h11 = NEON_FMA(h11, v1, w1v);
                h12 = NEON_FMA(h12, v1, w2v); h13 = NEON_FMA(h13, v1, w3v);
            }
            vst1q_f32(mbHid[m0 + 0] + jOff + 0, h00); vst1q_f32(mbHid[m0 + 0] + jOff + 4, h01);
            vst1q_f32(mbHid[m0 + 0] + jOff + 8, h02); vst1q_f32(mbHid[m0 + 0] + jOff + 12, h03);
            vst1q_f32(mbHid[m0 + 1] + jOff + 0, h10); vst1q_f32(mbHid[m0 + 1] + jOff + 4, h11);
            vst1q_f32(mbHid[m0 + 1] + jOff + 8, h12); vst1q_f32(mbHid[m0 + 1] + jOff + 12, h13);
        }
    }
#elif USE_SSE
    for (; m0 + 4 <= mCount; m0 += 4) {
        const float* p0 = mbProj[m0 + 0];
        const float* p1 = mbProj[m0 + 1];
        const float* p2 = mbProj[m0 + 2];
        const float* p3 = mbProj[m0 + 3];
        for (int jOff = 0; jOff < kHiddenDim; jOff += 8) {
            __m128 b0 = _mm_load_ps(b1 + jOff + 0);
            __m128 b1v = _mm_load_ps(b1 + jOff + 4);
            __m128 h00 = b0, h01 = b1v;
            __m128 h10 = b0, h11 = b1v;
            __m128 h20 = b0, h21 = b1v;
            __m128 h30 = b0, h31 = b1v;
            for (int ai = 0; ai < nActI; ++ai) {
                int i = actI[ai];
                const float* w = w1 + i * kHiddenDim + jOff;
                __m128 w0 = _mm_load_ps(w + 0);
                __m128 w1v = _mm_load_ps(w + 4);
                __m128 v0 = _mm_set1_ps(p0[i]), v1 = _mm_set1_ps(p1[i]);
                __m128 v2 = _mm_set1_ps(p2[i]), v3 = _mm_set1_ps(p3[i]);
                h00 = SSE_FMA(h00, v0, w0); h01 = SSE_FMA(h01, v0, w1v);
                h10 = SSE_FMA(h10, v1, w0); h11 = SSE_FMA(h11, v1, w1v);
                h20 = SSE_FMA(h20, v2, w0); h21 = SSE_FMA(h21, v2, w1v);
                h30 = SSE_FMA(h30, v3, w0); h31 = SSE_FMA(h31, v3, w1v);
            }
            _mm_store_ps(mbHid[m0 + 0] + jOff + 0, h00); _mm_store_ps(mbHid[m0 + 0] + jOff + 4, h01);
            _mm_store_ps(mbHid[m0 + 1] + jOff + 0, h10); _mm_store_ps(mbHid[m0 + 1] + jOff + 4, h11);
            _mm_store_ps(mbHid[m0 + 2] + jOff + 0, h20); _mm_store_ps(mbHid[m0 + 2] + jOff + 4, h21);
            _mm_store_ps(mbHid[m0 + 3] + jOff + 0, h30); _mm_store_ps(mbHid[m0 + 3] + jOff + 4, h31);
        }
    }
#endif
    for (int m = m0; m < mCount; ++m) {
        std::memcpy(mbHid[m], b1, kHiddenDim * sizeof(float));
        const float* p = mbProj[m];
        float* h = mbHid[m];
        for (int ai = 0; ai < nActI; ++ai) {
            int i = actI[ai];
            float pv = p[i];
            if (pv == 0.0f) continue;
            const float* w = w1 + i * kHiddenDim;
            for (int j = 0; j < kHiddenDim; ++j) h[j] += pv * w[j];
        }
    }
}

// Compact non-unrolled AdamW row helpers (keeps all 9 vector constants register-resident with 0 spills).
static inline void adamWRow32(
    float* __restrict w,
    const float* __restrict g,
    float* __restrict mw,
    float* __restrict vw,
    float lr,
    float invBc1,
    float invBc2
) {
#if USE_AVX2
    __m256 c09 = _mm256_set1_ps(0.9f), c01 = _mm256_set1_ps(0.1f);
    __m256 c999 = _mm256_set1_ps(0.999f), c001 = _mm256_set1_ps(0.001f);
    __m256 vLr = _mm256_set1_ps(lr);
    __m256 vInvBc1 = _mm256_set1_ps(invBc1), vInvBc2 = _mm256_set1_ps(invBc2);
    __m256 vDecay = _mm256_set1_ps(kWeightDecay), vEps = _mm256_set1_ps(1e-8f);
#pragma clang loop unroll(disable)
    for (int j = 0; j < kHiddenDim; j += 8) {
        __m256 gi = _mm256_load_ps(g + j);
        __m256 wi = _mm256_load_ps(w + j);
        __m256 mi = AVX2_FMA(_mm256_mul_ps(c09, _mm256_load_ps(mw + j)), c01, gi);
        __m256 vi = AVX2_FMA(_mm256_mul_ps(c999, _mm256_load_ps(vw + j)), c001, _mm256_mul_ps(gi, gi));
        _mm256_store_ps(mw + j, mi);
        _mm256_store_ps(vw + j, vi);
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vi, vInvBc2)), vEps);
        __m256 step = AVX2_FMA(_mm256_div_ps(_mm256_mul_ps(mi, vInvBc1), denom), vDecay, wi);
        _mm256_store_ps(w + j, _mm256_sub_ps(wi, _mm256_mul_ps(vLr, step)));
    }
#elif USE_NEON
    float32x4_t c09 = vdupq_n_f32(0.9f), c01 = vdupq_n_f32(0.1f);
    float32x4_t c999 = vdupq_n_f32(0.999f), c001 = vdupq_n_f32(0.001f);
    float32x4_t vLr = vdupq_n_f32(lr);
    float32x4_t vInvBc1 = vdupq_n_f32(invBc1), vInvBc2 = vdupq_n_f32(invBc2);
    float32x4_t vDecay = vdupq_n_f32(kWeightDecay), vTiny = vdupq_n_f32(1e-16f);
#pragma clang loop unroll(disable)
    for (int j = 0; j < kHiddenDim; j += 4) {
        float32x4_t gi = vld1q_f32(g + j);
        float32x4_t wi = vld1q_f32(w + j);
        float32x4_t mi = NEON_FMA(vmulq_f32(c09, vld1q_f32(mw + j)), c01, gi);
        float32x4_t vi = NEON_FMA(vmulq_f32(c999, vld1q_f32(vw + j)), c001, vmulq_f32(gi, gi));
        vst1q_f32(mw + j, mi);
        vst1q_f32(vw + j, vi);
        float32x4_t vhat = vaddq_f32(vmulq_f32(vi, vInvBc2), vTiny);
        float32x4_t rsq = vrsqrteq_f32(vhat);
        rsq = vmulq_f32(rsq, vrsqrtsq_f32(vmulq_f32(vhat, rsq), rsq));
        rsq = vmulq_f32(rsq, vrsqrtsq_f32(vmulq_f32(vhat, rsq), rsq));
        float32x4_t step = NEON_FMA(vmulq_f32(vmulq_f32(mi, vInvBc1), rsq), vDecay, wi);
        vst1q_f32(w + j, NEON_FMS(wi, vLr, step));
    }
#elif USE_SSE
    __m128 c09 = _mm_set1_ps(0.9f), c01 = _mm_set1_ps(0.1f);
    __m128 c999 = _mm_set1_ps(0.999f), c001 = _mm_set1_ps(0.001f);
    __m128 vLr = _mm_set1_ps(lr);
    __m128 vInvBc1 = _mm_set1_ps(invBc1), vInvBc2 = _mm_set1_ps(invBc2);
    __m128 vDecay = _mm_set1_ps(kWeightDecay), vEps = _mm_set1_ps(1e-8f);
#pragma clang loop unroll(disable)
    for (int j = 0; j < kHiddenDim; j += 4) {
        __m128 gi = _mm_load_ps(g + j);
        __m128 wi = _mm_load_ps(w + j);
        __m128 mi = SSE_FMA(_mm_mul_ps(c09, _mm_load_ps(mw + j)), c01, gi);
        __m128 vi = SSE_FMA(_mm_mul_ps(c999, _mm_load_ps(vw + j)), c001, _mm_mul_ps(gi, gi));
        _mm_store_ps(mw + j, mi);
        _mm_store_ps(vw + j, vi);
        __m128 denom = _mm_add_ps(_mm_sqrt_ps(_mm_mul_ps(vi, vInvBc2)), vEps);
        __m128 step = SSE_FMA(_mm_div_ps(_mm_mul_ps(mi, vInvBc1), denom), vDecay, wi);
        _mm_store_ps(w + j, _mm_sub_ps(wi, _mm_mul_ps(vLr, step)));
    }
#else
    for (int j = 0; j < kHiddenDim; ++j) {
        float gi = g[j];
        float mi = 0.9f * mw[j] + 0.1f * gi;
        float vi = 0.999f * vw[j] + 0.001f * gi * gi;
        mw[j] = mi; vw[j] = vi;
        w[j] -= lr * ((mi * invBc1) / (std::sqrt(vi * invBc2) + 1e-8f) + kWeightDecay * w[j]);
    }
#endif
}

static inline void adamWZeroRow32(
    float* __restrict w,
    float* __restrict mw,
    float* __restrict vw,
    float lr,
    float invBc1,
    float invBc2
) {
#if USE_AVX2
    __m256 c09 = _mm256_set1_ps(0.9f), c999 = _mm256_set1_ps(0.999f);
    __m256 vLr = _mm256_set1_ps(lr);
    __m256 vInvBc1 = _mm256_set1_ps(invBc1), vInvBc2 = _mm256_set1_ps(invBc2);
    __m256 vDecay = _mm256_set1_ps(kWeightDecay), vEps = _mm256_set1_ps(1e-8f);
#pragma clang loop unroll(disable)
    for (int j = 0; j < kHiddenDim; j += 8) {
        __m256 wi = _mm256_load_ps(w + j);
        __m256 mi = _mm256_mul_ps(c09, _mm256_load_ps(mw + j));
        __m256 vi = _mm256_mul_ps(c999, _mm256_load_ps(vw + j));
        _mm256_store_ps(mw + j, mi);
        _mm256_store_ps(vw + j, vi);
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vi, vInvBc2)), vEps);
        __m256 step = AVX2_FMA(_mm256_div_ps(_mm256_mul_ps(mi, vInvBc1), denom), vDecay, wi);
        _mm256_store_ps(w + j, _mm256_sub_ps(wi, _mm256_mul_ps(vLr, step)));
    }
#elif USE_NEON
    float32x4_t c09 = vdupq_n_f32(0.9f), c999 = vdupq_n_f32(0.999f);
    float32x4_t vLr = vdupq_n_f32(lr);
    float32x4_t vInvBc1 = vdupq_n_f32(invBc1), vInvBc2 = vdupq_n_f32(invBc2);
    float32x4_t vDecay = vdupq_n_f32(kWeightDecay), vTiny = vdupq_n_f32(1e-16f);
#pragma clang loop unroll(disable)
    for (int j = 0; j < kHiddenDim; j += 4) {
        float32x4_t wi = vld1q_f32(w + j);
        float32x4_t mi = vmulq_f32(c09, vld1q_f32(mw + j));
        float32x4_t vi = vmulq_f32(c999, vld1q_f32(vw + j));
        vst1q_f32(mw + j, mi);
        vst1q_f32(vw + j, vi);
        float32x4_t vhat = vaddq_f32(vmulq_f32(vi, vInvBc2), vTiny);
        float32x4_t rsq = vrsqrteq_f32(vhat);
        rsq = vmulq_f32(rsq, vrsqrtsq_f32(vmulq_f32(vhat, rsq), rsq));
        rsq = vmulq_f32(rsq, vrsqrtsq_f32(vmulq_f32(vhat, rsq), rsq));
        float32x4_t step = NEON_FMA(vmulq_f32(vmulq_f32(mi, vInvBc1), rsq), vDecay, wi);
        vst1q_f32(w + j, NEON_FMS(wi, vLr, step));
    }
#elif USE_SSE
    __m128 c09 = _mm_set1_ps(0.9f), c999 = _mm_set1_ps(0.999f);
    __m128 vLr = _mm_set1_ps(lr);
    __m128 vInvBc1 = _mm_set1_ps(invBc1), vInvBc2 = _mm_set1_ps(invBc2);
    __m128 vDecay = _mm_set1_ps(kWeightDecay), vEps = _mm_set1_ps(1e-8f);
#pragma clang loop unroll(disable)
    for (int j = 0; j < kHiddenDim; j += 4) {
        __m128 wi = _mm_load_ps(w + j);
        __m128 mi = _mm_mul_ps(c09, _mm_load_ps(mw + j));
        __m128 vi = _mm_mul_ps(c999, _mm_load_ps(vw + j));
        _mm_store_ps(mw + j, mi);
        _mm_store_ps(vw + j, vi);
        __m128 denom = _mm_add_ps(_mm_sqrt_ps(_mm_mul_ps(vi, vInvBc2)), vEps);
        __m128 step = SSE_FMA(_mm_div_ps(_mm_mul_ps(mi, vInvBc1), denom), vDecay, wi);
        _mm_store_ps(w + j, _mm_sub_ps(wi, _mm_mul_ps(vLr, step)));
    }
#else
    for (int j = 0; j < kHiddenDim; ++j) {
        float mi = 0.9f * mw[j];
        float vi = 0.999f * vw[j];
        mw[j] = mi; vw[j] = vi;
        w[j] -= lr * ((mi * invBc1) / (std::sqrt(vi * invBc2) + 1e-8f) + kWeightDecay * w[j]);
    }
#endif
}

// Fused w1 backward + AdamW update over full mini-batch (kMicroBatch == kBatchSize):
// Eliminates the 32 KB gW1 buffer completely (128 KB/batch less L1/L2 traffic) by accumulating
// gradients in registers, computing dProj against pre-update w1[i], then applying AdamW in-place.
static NOINLINE void w1BackwardAndAdamW(
    const float mbProj[kMicroBatch][kProjStride],
    const float mbProjMask[kMicroBatch][kProjStride],
    const float mbDPreHid[kMicroBatch][kHiddenDim],
    const uint8_t mbAnyHid[kMicroBatch],
    int mCount,
    float* __restrict w1,
    float* __restrict mW1,
    float* __restrict vW1,
    float mbDProj[kMicroBatch][kProjStride],
    float lr,
    float invBc1,
    float invBc2
) {
    alignas(32) float gRow[kHiddenDim];
    for (int i = 0; i < kProjInputs; ++i) {
        int actM[kMicroBatch];
        float actPv[kMicroBatch];
        int nAct = 0;
        for (int m = 0; m < mCount; ++m) {
            float pv = mbProj[m][i];
            if (mbAnyHid[m] && pv != 0.0f) {
                actM[nAct] = m;
                actPv[nAct] = pv;
                ++nAct;
            } else {
                mbDProj[m][i] = 0.0f;
            }
        }

        float* w = w1 + i * kHiddenDim;
        float* mw = mW1 + i * kHiddenDim;
        float* vw = vW1 + i * kHiddenDim;

        if (nAct == 0) {
            adamWZeroRow32(w, mw, vw, lr, invBc1, invBc2);
            continue;
        }

#if USE_AVX2
        // 4(w) + 4(g) + 4(acc) + 2(d) + 1(vp) = 15 YMM <= 16 (zero inner-loop spills!)
        __m256 w0 = _mm256_load_ps(w + 0), w1v = _mm256_load_ps(w + 8);
        __m256 w2v = _mm256_load_ps(w + 16), w3 = _mm256_load_ps(w + 24);
        __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
        __m256 g2 = _mm256_setzero_ps(), g3 = _mm256_setzero_ps();
        int a = 0;
        for (; a + 4 <= nAct; a += 4) {
            int m0 = actM[a + 0], m1 = actM[a + 1], m2 = actM[a + 2], m3 = actM[a + 3];
            __m256 acc0, acc1, acc2, acc3;
            {
                const float* dh = mbDPreHid[m0];
                __m256 vp = _mm256_set1_ps(actPv[a + 0]);
                __m256 d0 = _mm256_load_ps(dh + 0), d1 = _mm256_load_ps(dh + 8);
                g0 = AVX2_FMA(g0, vp, d0); g1 = AVX2_FMA(g1, vp, d1);
                acc0 = AVX2_FMA(_mm256_mul_ps(w0, d0), w1v, d1);
                d0 = _mm256_load_ps(dh + 16); d1 = _mm256_load_ps(dh + 24);
                g2 = AVX2_FMA(g2, vp, d0); g3 = AVX2_FMA(g3, vp, d1);
                acc0 = AVX2_FMA(AVX2_FMA(acc0, w2v, d0), w3, d1);
            }
            {
                const float* dh = mbDPreHid[m1];
                __m256 vp = _mm256_set1_ps(actPv[a + 1]);
                __m256 d0 = _mm256_load_ps(dh + 0), d1 = _mm256_load_ps(dh + 8);
                g0 = AVX2_FMA(g0, vp, d0); g1 = AVX2_FMA(g1, vp, d1);
                acc1 = AVX2_FMA(_mm256_mul_ps(w0, d0), w1v, d1);
                d0 = _mm256_load_ps(dh + 16); d1 = _mm256_load_ps(dh + 24);
                g2 = AVX2_FMA(g2, vp, d0); g3 = AVX2_FMA(g3, vp, d1);
                acc1 = AVX2_FMA(AVX2_FMA(acc1, w2v, d0), w3, d1);
            }
            {
                const float* dh = mbDPreHid[m2];
                __m256 vp = _mm256_set1_ps(actPv[a + 2]);
                __m256 d0 = _mm256_load_ps(dh + 0), d1 = _mm256_load_ps(dh + 8);
                g0 = AVX2_FMA(g0, vp, d0); g1 = AVX2_FMA(g1, vp, d1);
                acc2 = AVX2_FMA(_mm256_mul_ps(w0, d0), w1v, d1);
                d0 = _mm256_load_ps(dh + 16); d1 = _mm256_load_ps(dh + 24);
                g2 = AVX2_FMA(g2, vp, d0); g3 = AVX2_FMA(g3, vp, d1);
                acc2 = AVX2_FMA(AVX2_FMA(acc2, w2v, d0), w3, d1);
            }
            {
                const float* dh = mbDPreHid[m3];
                __m256 vp = _mm256_set1_ps(actPv[a + 3]);
                __m256 d0 = _mm256_load_ps(dh + 0), d1 = _mm256_load_ps(dh + 8);
                g0 = AVX2_FMA(g0, vp, d0); g1 = AVX2_FMA(g1, vp, d1);
                acc3 = AVX2_FMA(_mm256_mul_ps(w0, d0), w1v, d1);
                d0 = _mm256_load_ps(dh + 16); d1 = _mm256_load_ps(dh + 24);
                g2 = AVX2_FMA(g2, vp, d0); g3 = AVX2_FMA(g3, vp, d1);
                acc3 = AVX2_FMA(AVX2_FMA(acc3, w2v, d0), w3, d1);
            }
            __m256 s01 = _mm256_hadd_ps(acc0, acc1);
            __m256 s23 = _mm256_hadd_ps(acc2, acc3);
            __m256 s0123 = _mm256_hadd_ps(s01, s23);
            __m128 sums = _mm_add_ps(_mm256_castps256_ps128(s0123), _mm256_extractf128_ps(s0123, 1));
            alignas(16) float dp4[4];
            _mm_store_ps(dp4, sums);
            mbDProj[m0][i] = dp4[0] * mbProjMask[m0][i];
            mbDProj[m1][i] = dp4[1] * mbProjMask[m1][i];
            mbDProj[m2][i] = dp4[2] * mbProjMask[m2][i];
            mbDProj[m3][i] = dp4[3] * mbProjMask[m3][i];
        }
        for (; a < nAct; ++a) {
            int m = actM[a];
            const float* dh = mbDPreHid[m];
            __m256 vp = _mm256_set1_ps(actPv[a]);
            __m256 d0 = _mm256_load_ps(dh + 0), d1 = _mm256_load_ps(dh + 8);
            g0 = AVX2_FMA(g0, vp, d0); g1 = AVX2_FMA(g1, vp, d1);
            __m256 acc = AVX2_FMA(_mm256_mul_ps(w0, d0), w1v, d1);
            d0 = _mm256_load_ps(dh + 16); d1 = _mm256_load_ps(dh + 24);
            g2 = AVX2_FMA(g2, vp, d0); g3 = AVX2_FMA(g3, vp, d1);
            acc = AVX2_FMA(AVX2_FMA(acc, w2v, d0), w3, d1);
            mbDProj[m][i] = hsum8_avx2(acc) * mbProjMask[m][i];
        }
        _mm256_store_ps(gRow + 0, g0); _mm256_store_ps(gRow + 8, g1);
        _mm256_store_ps(gRow + 16, g2); _mm256_store_ps(gRow + 24, g3);
        adamWRow32(w, gRow, mw, vw, lr, invBc1, invBc2);
#elif USE_NEON && defined(__aarch64__)
        float32x4_t w0 = vld1q_f32(w + 0), w1v = vld1q_f32(w + 4);
        float32x4_t w2v = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
        float32x4_t w4 = vld1q_f32(w + 16), w5 = vld1q_f32(w + 20);
        float32x4_t w6 = vld1q_f32(w + 24), w7 = vld1q_f32(w + 28);
        float32x4_t z = vdupq_n_f32(0.0f);
        float32x4_t g0 = z, g1 = z, g2 = z, g3 = z;
        float32x4_t g4 = z, g5 = z, g6 = z, g7 = z;
        for (int a = 0; a < nAct; ++a) {
            int m = actM[a];
            const float* dh = mbDPreHid[m];
            float32x4_t vp = vdupq_n_f32(actPv[a]);
            float32x4_t d0 = vld1q_f32(dh + 0), d1 = vld1q_f32(dh + 4);
            float32x4_t d2 = vld1q_f32(dh + 8), d3 = vld1q_f32(dh + 12);
            g0 = vfmaq_f32(g0, vp, d0); g1 = vfmaq_f32(g1, vp, d1);
            g2 = vfmaq_f32(g2, vp, d2); g3 = vfmaq_f32(g3, vp, d3);
            float32x4_t acc0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(w0, d0), w1v, d1), w2v, d2), w3, d3);

            d0 = vld1q_f32(dh + 16); d1 = vld1q_f32(dh + 20);
            d2 = vld1q_f32(dh + 24); d3 = vld1q_f32(dh + 28);
            g4 = vfmaq_f32(g4, vp, d0); g5 = vfmaq_f32(g5, vp, d1);
            g6 = vfmaq_f32(g6, vp, d2); g7 = vfmaq_f32(g7, vp, d3);
            float32x4_t acc1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(w4, d0), w5, d1), w6, d2), w7, d3);
            mbDProj[m][i] = vaddvq_f32(vaddq_f32(acc0, acc1)) * mbProjMask[m][i];
        }
        vst1q_f32(gRow + 0, g0); vst1q_f32(gRow + 4, g1);
        vst1q_f32(gRow + 8, g2); vst1q_f32(gRow + 12, g3);
        vst1q_f32(gRow + 16, g4); vst1q_f32(gRow + 20, g5);
        vst1q_f32(gRow + 24, g6); vst1q_f32(gRow + 28, g7);
        adamWRow32(w, gRow, mw, vw, lr, invBc1, invBc2);
#elif USE_NEON
        // ARMv7 (16 Q regs): 2x16 tiling -> 4(w)+4(g)+4(dh)+1(vp)+1(acc) = 14 Q <= 16 (zero inner spills!)
        float dpPart[kMicroBatch];
        {
            float32x4_t w0 = vld1q_f32(w + 0), w1v = vld1q_f32(w + 4);
            float32x4_t w2v = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t g0 = z, g1 = z, g2 = z, g3 = z;
            for (int a = 0; a < nAct; ++a) {
                const float* dh = mbDPreHid[actM[a]];
                float32x4_t vp = vdupq_n_f32(actPv[a]);
                float32x4_t d0 = vld1q_f32(dh + 0), d1 = vld1q_f32(dh + 4);
                float32x4_t d2 = vld1q_f32(dh + 8), d3 = vld1q_f32(dh + 12);
                g0 = NEON_FMA(g0, vp, d0); g1 = NEON_FMA(g1, vp, d1);
                g2 = NEON_FMA(g2, vp, d2); g3 = NEON_FMA(g3, vp, d3);
                float32x4_t acc = NEON_FMA(NEON_FMA(NEON_FMA(vmulq_f32(w0, d0), w1v, d1), w2v, d2), w3, d3);
                dpPart[a] = hsum4(acc);
            }
            vst1q_f32(gRow + 0, g0); vst1q_f32(gRow + 4, g1);
            vst1q_f32(gRow + 8, g2); vst1q_f32(gRow + 12, g3);
        }
        {
            float32x4_t w0 = vld1q_f32(w + 16), w1v = vld1q_f32(w + 20);
            float32x4_t w2v = vld1q_f32(w + 24), w3 = vld1q_f32(w + 28);
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t g0 = z, g1 = z, g2 = z, g3 = z;
            for (int a = 0; a < nAct; ++a) {
                int m = actM[a];
                const float* dh = mbDPreHid[m] + 16;
                float32x4_t vp = vdupq_n_f32(actPv[a]);
                float32x4_t d0 = vld1q_f32(dh + 0), d1 = vld1q_f32(dh + 4);
                float32x4_t d2 = vld1q_f32(dh + 8), d3 = vld1q_f32(dh + 12);
                g0 = NEON_FMA(g0, vp, d0); g1 = NEON_FMA(g1, vp, d1);
                g2 = NEON_FMA(g2, vp, d2); g3 = NEON_FMA(g3, vp, d3);
                float32x4_t acc = NEON_FMA(NEON_FMA(NEON_FMA(vmulq_f32(w0, d0), w1v, d1), w2v, d2), w3, d3);
                mbDProj[m][i] = (dpPart[a] + hsum4(acc)) * mbProjMask[m][i];
            }
            vst1q_f32(gRow + 16, g0); vst1q_f32(gRow + 20, g1);
            vst1q_f32(gRow + 24, g2); vst1q_f32(gRow + 28, g3);
        }
        adamWRow32(w, gRow, mw, vw, lr, invBc1, invBc2);
#elif USE_SSE
        float dpPart[kMicroBatch];
        {
            __m128 w0 = _mm_load_ps(w + 0), w1v = _mm_load_ps(w + 4);
            __m128 w2v = _mm_load_ps(w + 8), w3 = _mm_load_ps(w + 12);
            __m128 z = _mm_setzero_ps();
            __m128 g0 = z, g1 = z, g2 = z, g3 = z;
            for (int a = 0; a < nAct; ++a) {
                const float* dh = mbDPreHid[actM[a]];
                __m128 vp = _mm_set1_ps(actPv[a]);
                __m128 d0 = _mm_load_ps(dh + 0), d1 = _mm_load_ps(dh + 4);
                __m128 d2 = _mm_load_ps(dh + 8), d3 = _mm_load_ps(dh + 12);
                g0 = SSE_FMA(g0, vp, d0); g1 = SSE_FMA(g1, vp, d1);
                g2 = SSE_FMA(g2, vp, d2); g3 = SSE_FMA(g3, vp, d3);
                __m128 acc = SSE_FMA(SSE_FMA(SSE_FMA(_mm_mul_ps(w0, d0), w1v, d1), w2v, d2), w3, d3);
                dpPart[a] = hsum4_sse(acc);
            }
            _mm_store_ps(gRow + 0, g0); _mm_store_ps(gRow + 4, g1);
            _mm_store_ps(gRow + 8, g2); _mm_store_ps(gRow + 12, g3);
        }
        {
            __m128 w0 = _mm_load_ps(w + 16), w1v = _mm_load_ps(w + 20);
            __m128 w2v = _mm_load_ps(w + 24), w3 = _mm_load_ps(w + 28);
            __m128 z = _mm_setzero_ps();
            __m128 g0 = z, g1 = z, g2 = z, g3 = z;
            for (int a = 0; a < nAct; ++a) {
                int m = actM[a];
                const float* dh = mbDPreHid[m] + 16;
                __m128 vp = _mm_set1_ps(actPv[a]);
                __m128 d0 = _mm_load_ps(dh + 0), d1 = _mm_load_ps(dh + 4);
                __m128 d2 = _mm_load_ps(dh + 8), d3 = _mm_load_ps(dh + 12);
                g0 = SSE_FMA(g0, vp, d0); g1 = SSE_FMA(g1, vp, d1);
                g2 = SSE_FMA(g2, vp, d2); g3 = SSE_FMA(g3, vp, d3);
                __m128 acc = SSE_FMA(SSE_FMA(SSE_FMA(_mm_mul_ps(w0, d0), w1v, d1), w2v, d2), w3, d3);
                mbDProj[m][i] = (dpPart[a] + hsum4_sse(acc)) * mbProjMask[m][i];
            }
            _mm_store_ps(gRow + 16, g0); _mm_store_ps(gRow + 20, g1);
            _mm_store_ps(gRow + 24, g2); _mm_store_ps(gRow + 28, g3);
        }
        adamWRow32(w, gRow, mw, vw, lr, invBc1, invBc2);
#else
        std::memset(gRow, 0, sizeof(gRow));
        for (int a = 0; a < nAct; ++a) {
            int m = actM[a];
            float pv = actPv[a];
            const float* dh = mbDPreHid[m];
            float dp = 0.0f;
            for (int j = 0; j < kHiddenDim; ++j) {
                gRow[j] += pv * dh[j];
                dp += w[j] * dh[j];
            }
            mbDProj[m][i] = dp * mbProjMask[m][i];
        }
        adamWRow32(w, gRow, mw, vw, lr, invBc1, invBc2);
#endif
    }
}

// Register-resident channel-outer pw backward: holds 2-4 channels of gPw in SIMD registers across all active steps,
// cutting gPw read-modify-writes by 4x (AVX2/ARM64) to 8x (ARMv7/SSE2) while keeping 13 KB working set in L1D.
static NOINLINE void pwBackwardSample(
    const float* __restrict xMat,
    const float* __restrict dpMat,
    const int* __restrict kept,
    int nKept,
    float invKeepIn,
    float* __restrict gPb,
    float* __restrict gPw
) {
    alignas(32) float actDp[kSteps][kProjDim];
    const float* actX[kSteps];
    int nAct = 0;

#if USE_AVX2
    __m256 pb0 = _mm256_load_ps(gPb + 0), pb1 = _mm256_load_ps(gPb + 8);
    __m256 vScale = _mm256_set1_ps(invKeepIn);
    for (int s = 0; s < kSteps; ++s) {
        const float* dpRow = dpMat + s * kProjDim;
        __m256 d0 = _mm256_load_ps(dpRow + 0), d1 = _mm256_load_ps(dpRow + 8);
        __m256 nz = _mm256_or_ps(d0, d1);
        if (_mm256_testz_ps(nz, nz)) continue;
        pb0 = _mm256_add_ps(pb0, d0); pb1 = _mm256_add_ps(pb1, d1);
        _mm256_store_ps(actDp[nAct] + 0, _mm256_mul_ps(d0, vScale));
        _mm256_store_ps(actDp[nAct] + 8, _mm256_mul_ps(d1, vScale));
        actX[nAct++] = xMat + s * kChannels;
    }
    _mm256_store_ps(gPb + 0, pb0); _mm256_store_ps(gPb + 8, pb1);
    if (nAct == 0) return;

    int ki = 0;
    // 4 channels x 16 proj = 8 YMM (g) + 2 YMM (d) + 1 YMM (v) = 11 YMM <= 16 (zero spills, 1 gPw load/store per sample!)
    for (; ki + 4 <= nKept; ki += 4) {
        int c0 = kept[ki + 0], c1 = kept[ki + 1], c2 = kept[ki + 2], c3 = kept[ki + 3];
        float* gw0 = gPw + c0 * kProjDim;
        float* gw1 = gPw + c1 * kProjDim;
        float* gw2 = gPw + c2 * kProjDim;
        float* gw3 = gPw + c3 * kProjDim;
        __m256 g00 = _mm256_load_ps(gw0 + 0), g01 = _mm256_load_ps(gw0 + 8);
        __m256 g10 = _mm256_load_ps(gw1 + 0), g11 = _mm256_load_ps(gw1 + 8);
        __m256 g20 = _mm256_load_ps(gw2 + 0), g21 = _mm256_load_ps(gw2 + 8);
        __m256 g30 = _mm256_load_ps(gw3 + 0), g31 = _mm256_load_ps(gw3 + 8);
        for (int si = 0; si < nAct; ++si) {
            const float* xr = actX[si];
            __m256 d0 = _mm256_load_ps(actDp[si] + 0), d1 = _mm256_load_ps(actDp[si] + 8);
            __m256 v = _mm256_set1_ps(xr[c0]);
            g00 = AVX2_FMA(g00, v, d0); g01 = AVX2_FMA(g01, v, d1);
            v = _mm256_set1_ps(xr[c1]);
            g10 = AVX2_FMA(g10, v, d0); g11 = AVX2_FMA(g11, v, d1);
            v = _mm256_set1_ps(xr[c2]);
            g20 = AVX2_FMA(g20, v, d0); g21 = AVX2_FMA(g21, v, d1);
            v = _mm256_set1_ps(xr[c3]);
            g30 = AVX2_FMA(g30, v, d0); g31 = AVX2_FMA(g31, v, d1);
        }
        _mm256_store_ps(gw0 + 0, g00); _mm256_store_ps(gw0 + 8, g01);
        _mm256_store_ps(gw1 + 0, g10); _mm256_store_ps(gw1 + 8, g11);
        _mm256_store_ps(gw2 + 0, g20); _mm256_store_ps(gw2 + 8, g21);
        _mm256_store_ps(gw3 + 0, g30); _mm256_store_ps(gw3 + 8, g31);
    }
    for (; ki < nKept; ++ki) {
        int c0 = kept[ki];
        float* gw0 = gPw + c0 * kProjDim;
        __m256 g00 = _mm256_load_ps(gw0 + 0), g01 = _mm256_load_ps(gw0 + 8);
        for (int si = 0; si < nAct; ++si) {
            __m256 v = _mm256_set1_ps(actX[si][c0]);
            g00 = AVX2_FMA(g00, v, _mm256_load_ps(actDp[si] + 0));
            g01 = AVX2_FMA(g01, v, _mm256_load_ps(actDp[si] + 8));
        }
        _mm256_store_ps(gw0 + 0, g00); _mm256_store_ps(gw0 + 8, g01);
    }
#elif USE_NEON && defined(__aarch64__)
    float32x4_t pb0 = vld1q_f32(gPb + 0), pb1 = vld1q_f32(gPb + 4);
    float32x4_t pb2 = vld1q_f32(gPb + 8), pb3 = vld1q_f32(gPb + 12);
    float32x4_t vScale = vdupq_n_f32(invKeepIn);
    for (int s = 0; s < kSteps; ++s) {
        const float* dpRow = dpMat + s * kProjDim;
        float32x4_t d0 = vld1q_f32(dpRow + 0), d1 = vld1q_f32(dpRow + 4);
        float32x4_t d2 = vld1q_f32(dpRow + 8), d3 = vld1q_f32(dpRow + 12);
        uint32x4_t nz = vorrq_u32(
            vorrq_u32(vreinterpretq_u32_f32(d0), vreinterpretq_u32_f32(d1)),
            vorrq_u32(vreinterpretq_u32_f32(d2), vreinterpretq_u32_f32(d3)));
        if (vmaxvq_u32(nz) == 0u) continue;
        pb0 = vaddq_f32(pb0, d0); pb1 = vaddq_f32(pb1, d1);
        pb2 = vaddq_f32(pb2, d2); pb3 = vaddq_f32(pb3, d3);
        vst1q_f32(actDp[nAct] + 0, vmulq_f32(d0, vScale));
        vst1q_f32(actDp[nAct] + 4, vmulq_f32(d1, vScale));
        vst1q_f32(actDp[nAct] + 8, vmulq_f32(d2, vScale));
        vst1q_f32(actDp[nAct] + 12, vmulq_f32(d3, vScale));
        actX[nAct++] = xMat + s * kChannels;
    }
    vst1q_f32(gPb + 0, pb0); vst1q_f32(gPb + 4, pb1);
    vst1q_f32(gPb + 8, pb2); vst1q_f32(gPb + 12, pb3);
    if (nAct == 0) return;

    int ki = 0;
    // ARM64: 4 channels x 16 proj = 16 V (g) + 4 V (d) + 4 V (v) = 24 V <= 32 (zero spills, 1 gPw RMW per sample!)
    for (; ki + 4 <= nKept; ki += 4) {
        int c0 = kept[ki + 0], c1 = kept[ki + 1], c2 = kept[ki + 2], c3 = kept[ki + 3];
        float* gw0 = gPw + c0 * kProjDim;
        float* gw1 = gPw + c1 * kProjDim;
        float* gw2 = gPw + c2 * kProjDim;
        float* gw3 = gPw + c3 * kProjDim;
        float32x4_t g00 = vld1q_f32(gw0 + 0), g01 = vld1q_f32(gw0 + 4), g02 = vld1q_f32(gw0 + 8), g03 = vld1q_f32(gw0 + 12);
        float32x4_t g10 = vld1q_f32(gw1 + 0), g11 = vld1q_f32(gw1 + 4), g12 = vld1q_f32(gw1 + 8), g13 = vld1q_f32(gw1 + 12);
        float32x4_t g20 = vld1q_f32(gw2 + 0), g21 = vld1q_f32(gw2 + 4), g22 = vld1q_f32(gw2 + 8), g23 = vld1q_f32(gw2 + 12);
        float32x4_t g30 = vld1q_f32(gw3 + 0), g31 = vld1q_f32(gw3 + 4), g32 = vld1q_f32(gw3 + 8), g33 = vld1q_f32(gw3 + 12);
        for (int si = 0; si < nAct; ++si) {
            const float* xr = actX[si];
            float32x4_t d0 = vld1q_f32(actDp[si] + 0), d1 = vld1q_f32(actDp[si] + 4);
            float32x4_t d2 = vld1q_f32(actDp[si] + 8), d3 = vld1q_f32(actDp[si] + 12);
            float32x4_t v0 = vdupq_n_f32(xr[c0]), v1 = vdupq_n_f32(xr[c1]);
            float32x4_t v2 = vdupq_n_f32(xr[c2]), v3 = vdupq_n_f32(xr[c3]);
            g00 = vfmaq_f32(g00, v0, d0); g01 = vfmaq_f32(g01, v0, d1); g02 = vfmaq_f32(g02, v0, d2); g03 = vfmaq_f32(g03, v0, d3);
            g10 = vfmaq_f32(g10, v1, d0); g11 = vfmaq_f32(g11, v1, d1); g12 = vfmaq_f32(g12, v1, d2); g13 = vfmaq_f32(g13, v1, d3);
            g20 = vfmaq_f32(g20, v2, d0); g21 = vfmaq_f32(g21, v2, d1); g22 = vfmaq_f32(g22, v2, d2); g23 = vfmaq_f32(g23, v2, d3);
            g30 = vfmaq_f32(g30, v3, d0); g31 = vfmaq_f32(g31, v3, d1); g32 = vfmaq_f32(g32, v3, d2); g33 = vfmaq_f32(g33, v3, d3);
        }
        vst1q_f32(gw0 + 0, g00); vst1q_f32(gw0 + 4, g01); vst1q_f32(gw0 + 8, g02); vst1q_f32(gw0 + 12, g03);
        vst1q_f32(gw1 + 0, g10); vst1q_f32(gw1 + 4, g11); vst1q_f32(gw1 + 8, g12); vst1q_f32(gw1 + 12, g13);
        vst1q_f32(gw2 + 0, g20); vst1q_f32(gw2 + 4, g21); vst1q_f32(gw2 + 8, g22); vst1q_f32(gw2 + 12, g23);
        vst1q_f32(gw3 + 0, g30); vst1q_f32(gw3 + 4, g31); vst1q_f32(gw3 + 8, g32); vst1q_f32(gw3 + 12, g33);
    }
    for (; ki < nKept; ++ki) {
        int c0 = kept[ki];
        float* gw0 = gPw + c0 * kProjDim;
        float32x4_t g00 = vld1q_f32(gw0 + 0), g01 = vld1q_f32(gw0 + 4);
        float32x4_t g02 = vld1q_f32(gw0 + 8), g03 = vld1q_f32(gw0 + 12);
        for (int si = 0; si < nAct; ++si) {
            float32x4_t v0 = vdupq_n_f32(actX[si][c0]);
            g00 = vfmaq_f32(g00, v0, vld1q_f32(actDp[si] + 0));
            g01 = vfmaq_f32(g01, v0, vld1q_f32(actDp[si] + 4));
            g02 = vfmaq_f32(g02, v0, vld1q_f32(actDp[si] + 8));
            g03 = vfmaq_f32(g03, v0, vld1q_f32(actDp[si] + 12));
        }
        vst1q_f32(gw0 + 0, g00); vst1q_f32(gw0 + 4, g01);
        vst1q_f32(gw0 + 8, g02); vst1q_f32(gw0 + 12, g03);
    }
#elif USE_NEON
    // ARMv7: 2 channels x 16 proj = 8 Q (g) + 4 Q (d) + 2 Q (v) = 14 Q <= 16 (zero spills, 8x less gPw RMW!)
    float32x4_t pb0 = vld1q_f32(gPb + 0), pb1 = vld1q_f32(gPb + 4);
    float32x4_t pb2 = vld1q_f32(gPb + 8), pb3 = vld1q_f32(gPb + 12);
    float32x4_t vScale = vdupq_n_f32(invKeepIn);
    for (int s = 0; s < kSteps; ++s) {
        const float* dpRow = dpMat + s * kProjDim;
        float32x4_t d0 = vld1q_f32(dpRow + 0), d1 = vld1q_f32(dpRow + 4);
        float32x4_t d2 = vld1q_f32(dpRow + 8), d3 = vld1q_f32(dpRow + 12);
        uint32x4_t nz = vorrq_u32(
            vorrq_u32(vreinterpretq_u32_f32(d0), vreinterpretq_u32_f32(d1)),
            vorrq_u32(vreinterpretq_u32_f32(d2), vreinterpretq_u32_f32(d3)));
        uint32x2_t nz2 = vorr_u32(vget_low_u32(nz), vget_high_u32(nz));
        if ((vget_lane_u32(nz2, 0) | vget_lane_u32(nz2, 1)) == 0u) continue;
        pb0 = vaddq_f32(pb0, d0); pb1 = vaddq_f32(pb1, d1);
        pb2 = vaddq_f32(pb2, d2); pb3 = vaddq_f32(pb3, d3);
        vst1q_f32(actDp[nAct] + 0, vmulq_f32(d0, vScale));
        vst1q_f32(actDp[nAct] + 4, vmulq_f32(d1, vScale));
        vst1q_f32(actDp[nAct] + 8, vmulq_f32(d2, vScale));
        vst1q_f32(actDp[nAct] + 12, vmulq_f32(d3, vScale));
        actX[nAct++] = xMat + s * kChannels;
    }
    vst1q_f32(gPb + 0, pb0); vst1q_f32(gPb + 4, pb1);
    vst1q_f32(gPb + 8, pb2); vst1q_f32(gPb + 12, pb3);
    if (nAct == 0) return;

    int ki = 0;
    for (; ki + 2 <= nKept; ki += 2) {
        int c0 = kept[ki + 0], c1 = kept[ki + 1];
        float* gw0 = gPw + c0 * kProjDim;
        float* gw1 = gPw + c1 * kProjDim;
        float32x4_t g00 = vld1q_f32(gw0 + 0), g01 = vld1q_f32(gw0 + 4), g02 = vld1q_f32(gw0 + 8), g03 = vld1q_f32(gw0 + 12);
        float32x4_t g10 = vld1q_f32(gw1 + 0), g11 = vld1q_f32(gw1 + 4), g12 = vld1q_f32(gw1 + 8), g13 = vld1q_f32(gw1 + 12);
        for (int si = 0; si < nAct; ++si) {
            const float* xr = actX[si];
            float32x4_t d0 = vld1q_f32(actDp[si] + 0), d1 = vld1q_f32(actDp[si] + 4);
            float32x4_t d2 = vld1q_f32(actDp[si] + 8), d3 = vld1q_f32(actDp[si] + 12);
            float32x4_t v0 = vdupq_n_f32(xr[c0]), v1 = vdupq_n_f32(xr[c1]);
            g00 = NEON_FMA(g00, v0, d0); g01 = NEON_FMA(g01, v0, d1); g02 = NEON_FMA(g02, v0, d2); g03 = NEON_FMA(g03, v0, d3);
            g10 = NEON_FMA(g10, v1, d0); g11 = NEON_FMA(g11, v1, d1); g12 = NEON_FMA(g12, v1, d2); g13 = NEON_FMA(g13, v1, d3);
        }
        vst1q_f32(gw0 + 0, g00); vst1q_f32(gw0 + 4, g01); vst1q_f32(gw0 + 8, g02); vst1q_f32(gw0 + 12, g03);
        vst1q_f32(gw1 + 0, g10); vst1q_f32(gw1 + 4, g11); vst1q_f32(gw1 + 8, g12); vst1q_f32(gw1 + 12, g13);
    }
    for (; ki < nKept; ++ki) {
        int c0 = kept[ki];
        float* gw0 = gPw + c0 * kProjDim;
        float32x4_t g00 = vld1q_f32(gw0 + 0), g01 = vld1q_f32(gw0 + 4);
        float32x4_t g02 = vld1q_f32(gw0 + 8), g03 = vld1q_f32(gw0 + 12);
        for (int si = 0; si < nAct; ++si) {
            float32x4_t v0 = vdupq_n_f32(actX[si][c0]);
            g00 = NEON_FMA(g00, v0, vld1q_f32(actDp[si] + 0));
            g01 = NEON_FMA(g01, v0, vld1q_f32(actDp[si] + 4));
            g02 = NEON_FMA(g02, v0, vld1q_f32(actDp[si] + 8));
            g03 = NEON_FMA(g03, v0, vld1q_f32(actDp[si] + 12));
        }
        vst1q_f32(gw0 + 0, g00); vst1q_f32(gw0 + 4, g01);
        vst1q_f32(gw0 + 8, g02); vst1q_f32(gw0 + 12, g03);
    }
#elif USE_SSE
    __m128 pb0 = _mm_load_ps(gPb + 0), pb1 = _mm_load_ps(gPb + 4);
    __m128 pb2 = _mm_load_ps(gPb + 8), pb3 = _mm_load_ps(gPb + 12);
    __m128 vScale = _mm_set1_ps(invKeepIn);
    for (int s = 0; s < kSteps; ++s) {
        const float* dpRow = dpMat + s * kProjDim;
        __m128 d0 = _mm_load_ps(dpRow + 0), d1 = _mm_load_ps(dpRow + 4);
        __m128 d2 = _mm_load_ps(dpRow + 8), d3 = _mm_load_ps(dpRow + 12);
        __m128 nz = _mm_or_ps(_mm_or_ps(d0, d1), _mm_or_ps(d2, d3));
        if (_mm_movemask_ps(_mm_cmpneq_ps(nz, _mm_setzero_ps())) == 0) continue;
        pb0 = _mm_add_ps(pb0, d0); pb1 = _mm_add_ps(pb1, d1);
        pb2 = _mm_add_ps(pb2, d2); pb3 = _mm_add_ps(pb3, d3);
        _mm_store_ps(actDp[nAct] + 0, _mm_mul_ps(d0, vScale));
        _mm_store_ps(actDp[nAct] + 4, _mm_mul_ps(d1, vScale));
        _mm_store_ps(actDp[nAct] + 8, _mm_mul_ps(d2, vScale));
        _mm_store_ps(actDp[nAct] + 12, _mm_mul_ps(d3, vScale));
        actX[nAct++] = xMat + s * kChannels;
    }
    _mm_store_ps(gPb + 0, pb0); _mm_store_ps(gPb + 4, pb1);
    _mm_store_ps(gPb + 8, pb2); _mm_store_ps(gPb + 12, pb3);
    if (nAct == 0) return;

    int ki = 0;
    for (; ki + 2 <= nKept; ki += 2) {
        int c0 = kept[ki + 0], c1 = kept[ki + 1];
        float* gw0 = gPw + c0 * kProjDim;
        float* gw1 = gPw + c1 * kProjDim;
        __m128 g00 = _mm_load_ps(gw0 + 0), g01 = _mm_load_ps(gw0 + 4), g02 = _mm_load_ps(gw0 + 8), g03 = _mm_load_ps(gw0 + 12);
        __m128 g10 = _mm_load_ps(gw1 + 0), g11 = _mm_load_ps(gw1 + 4), g12 = _mm_load_ps(gw1 + 8), g13 = _mm_load_ps(gw1 + 12);
        for (int si = 0; si < nAct; ++si) {
            const float* xr = actX[si];
            __m128 d0 = _mm_load_ps(actDp[si] + 0), d1 = _mm_load_ps(actDp[si] + 4);
            __m128 d2 = _mm_load_ps(actDp[si] + 8), d3 = _mm_load_ps(actDp[si] + 12);
            __m128 v0 = _mm_set1_ps(xr[c0]), v1 = _mm_set1_ps(xr[c1]);
            g00 = SSE_FMA(g00, v0, d0); g01 = SSE_FMA(g01, v0, d1); g02 = SSE_FMA(g02, v0, d2); g03 = SSE_FMA(g03, v0, d3);
            g10 = SSE_FMA(g10, v1, d0); g11 = SSE_FMA(g11, v1, d1); g12 = SSE_FMA(g12, v1, d2); g13 = SSE_FMA(g13, v1, d3);
        }
        _mm_store_ps(gw0 + 0, g00); _mm_store_ps(gw0 + 4, g01); _mm_store_ps(gw0 + 8, g02); _mm_store_ps(gw0 + 12, g03);
        _mm_store_ps(gw1 + 0, g10); _mm_store_ps(gw1 + 4, g11); _mm_store_ps(gw1 + 8, g12); _mm_store_ps(gw1 + 12, g13);
    }
    for (; ki < nKept; ++ki) {
        int c0 = kept[ki];
        float* gw0 = gPw + c0 * kProjDim;
        __m128 g00 = _mm_load_ps(gw0 + 0), g01 = _mm_load_ps(gw0 + 4);
        __m128 g02 = _mm_load_ps(gw0 + 8), g03 = _mm_load_ps(gw0 + 12);
        for (int si = 0; si < nAct; ++si) {
            __m128 v0 = _mm_set1_ps(actX[si][c0]);
            g00 = SSE_FMA(g00, v0, _mm_load_ps(actDp[si] + 0));
            g01 = SSE_FMA(g01, v0, _mm_load_ps(actDp[si] + 4));
            g02 = SSE_FMA(g02, v0, _mm_load_ps(actDp[si] + 8));
            g03 = SSE_FMA(g03, v0, _mm_load_ps(actDp[si] + 12));
        }
        _mm_store_ps(gw0 + 0, g00); _mm_store_ps(gw0 + 4, g01);
        _mm_store_ps(gw0 + 8, g02); _mm_store_ps(gw0 + 12, g03);
    }
#else
    for (int s = 0; s < kSteps; ++s) {
        const float* dpRow = dpMat + s * kProjDim;
        bool any = false;
        for (int k = 0; k < kProjDim; ++k) if (dpRow[k] != 0.0f) { any = true; break; }
        if (!any) continue;
        for (int k = 0; k < kProjDim; ++k) {
            gPb[k] += dpRow[k];
            actDp[nAct][k] = dpRow[k] * invKeepIn;
        }
        actX[nAct++] = xMat + s * kChannels;
    }
    for (int ki = 0; ki < nKept; ++ki) {
        int c = kept[ki];
        float* gw = gPw + c * kProjDim;
        for (int si = 0; si < nAct; ++si) {
            float xv = actX[si][c];
            const float* dp = actDp[si];
            for (int k = 0; k < kProjDim; ++k) gw[k] += xv * dp[k];
        }
    }
#endif
}

struct TrainerContext {
    const uint8_t* negBytes;
    const int32_t* trainStarts;
    const int32_t* trainSteps;
    int trainClipCount;
    alignas(32) float normBias[kChannels];
    alignas(32) float normScale[kChannels];

    const float* speakerWins;
    std::vector<int> speakerStartIdx;
    std::vector<int> speakerCounts;
    int numSpeakers;

    const float* corePos;
    int coreCount;
    int alignedSpeechEnd;
    const float* bgFrame;

    const float* localClips;
    const int32_t* localOffsets;
    const int32_t* localSteps;
    int localClipCount;

    std::vector<uint32_t> hhHandles;
    std::vector<uint32_t> talkHandles;
    std::vector<uint32_t> simHandles;
    std::vector<uint32_t> genHandles;
    std::vector<uint32_t> speechTailHandles;
    std::vector<SynthSpec> synthSpecs;
    int totalNegPoolSize = 0;

    alignas(32) float pw[kPwSize];
    alignas(32) float pb[kProjDim];
    alignas(32) float w1[kW1Size];
    alignas(32) float b1[kHiddenDim];
    alignas(32) float w2[kHiddenDim];
    float b2 = -1.5f;

    alignas(32) float pwFused[kPwSize];
    alignas(32) float pbFused[kProjDim];

    alignas(32) float mPw[kPwSize]{};
    alignas(32) float vPw[kPwSize]{};
    alignas(32) float mPb[kProjDim]{};
    alignas(32) float vPb[kProjDim]{};
    alignas(32) float mW1[kW1Size]{};
    alignas(32) float vW1[kW1Size]{};
    alignas(32) float mB1[kHiddenDim]{};
    alignas(32) float vB1[kHiddenDim]{};
    alignas(32) float mW2[kHiddenDim]{};
    alignas(32) float vW2[kHiddenDim]{};
    float mB2 = 0.0f;
    float vB2 = 0.0f;
    int adamStep = 0;

    alignas(32) float gPw[kPwSize];
    alignas(32) float gPb[kProjDim];
    alignas(32) float gB1[kHiddenDim];
    alignas(32) float gW2[kHiddenDim];
    float gB2 = 0.0f;

    alignas(32) float mbX[kMicroBatch][kInputs];
    alignas(32) float mbProj[kMicroBatch][kProjStride];
    alignas(32) float mbProjMask[kMicroBatch][kProjStride];
    alignas(32) float mbHid[kMicroBatch][kHiddenDim];
    alignas(32) float mbHidMask[kMicroBatch][kHiddenDim];
    alignas(32) float mbDPreHid[kMicroBatch][kHiddenDim];
    alignas(32) float mbDProj[kMicroBatch][kProjStride];
    int mbKeptCh[kMicroBatch][kChannels];
    int mbNKept[kMicroBatch];
    float mbTarget[kMicroBatch];
    uint8_t mbAnyHid[kMicroBatch];

    alignas(32) float tmpBg[kInputs];
    alignas(32) float tmpAux[kInputs];

    // Pre-sized flat projection caches reused across hard-negative mining stages (zero per-mine alloc).
    std::vector<int> trainProjOffsets;
    std::vector<int> localProjOffsets;
    std::vector<float> allTrainProj;
    std::vector<float> allLocalProj;
    std::vector<float> coreProjBuf;

    FastRng rng;
    FastRng dropRng;

    explicit TrainerContext(uint32_t seed)
        : rng(seed), dropRng(seed ^ 0x243F6A88u) {}

    void initWeights() {
        auto initGlorot = [&](float* arr, int count, int fanIn, int fanOut) {
            float limit = std::sqrt(6.0f / static_cast<float>(fanIn + fanOut));
            for (int i = 0; i < count; ++i) arr[i] = (rng.nextFloat() * 2.0f - 1.0f) * limit;
        };
        initGlorot(pw, kPwSize, kChannels, kProjDim);
        std::memset(pb, 0, sizeof(pb));
        initGlorot(w1, kW1Size, kProjInputs, kHiddenDim);
        std::memset(b1, 0, sizeof(b1));
        initGlorot(w2, kHiddenDim, kHiddenDim, 1);
        b2 = -1.5f;
    }

    void loadWarmWeights(const float* initW) {
        int off = 0;
        std::memcpy(pw, initW + off, sizeof(pw)); off += kPwSize;
        std::memcpy(pb, initW + off, sizeof(pb)); off += kProjDim;
        std::memcpy(w1, initW + off, sizeof(w1)); off += kW1Size;
        std::memcpy(b1, initW + off, sizeof(b1)); off += kHiddenDim;
        std::memcpy(w2, initW + off, sizeof(w2)); off += kHiddenDim;
        b2 = initW[off];
    }

    inline void readNegPackWindow(int clipIdx, int stepOff, float* __restrict dst) const {
        const uint8_t* src = negBytes + trainStarts[clipIdx] + stepOff * kChannels;
        for (int s = 0; s < kSteps; ++s) {
            dequantNormFrame(src + s * kChannels, normBias, normScale, dst + s * kChannels);
        }
    }

    void readHandle(uint32_t h, float* __restrict dst, float* __restrict tmp) const {
        uint32_t kind = handleKind(h);
        if (kind == kKindNegPack) {
            readNegPackWindow(static_cast<int>(handleClip(h)), static_cast<int>(handleStep(h)), dst);
        } else if (kind == kKindLocal) {
            int ci = static_cast<int>(handleClip(h));
            int st = static_cast<int>(handleStep(h));
            std::memcpy(dst, localClips + localOffsets[ci] + st * kChannels, kInputs * sizeof(float));
        } else {
            const SynthSpec& sp = synthSpecs[handleSynthIdx(h)];
            const float* p = corePos + sp.coreIdx * kInputs;
            if (sp.op == 0) {
                for (int s = 0; s < kSteps; ++s) {
                    std::memcpy(dst + s * kChannels, p + (kSteps - 1 - s) * kChannels, kChannels * sizeof(float));
                }
            } else if (sp.op >= 1 && sp.op <= 4) {
                const int* ord = kShuffleOrders[sp.op - 1];
                for (int b = 0; b < 4; ++b) {
                    std::memcpy(dst + b * 4 * kChannels, p + ord[b] * 4 * kChannels, 4 * kChannels * sizeof(float));
                }
            } else if (sp.op == 5) {
                readHandle(sp.negHandle, tmp, dst);
                int cutFloats = sp.cut * kChannels;
                std::memcpy(dst, p, cutFloats * sizeof(float));
                std::memcpy(dst + cutFloats, tmp + cutFloats, (kInputs - cutFloats) * sizeof(float));
            } else if (sp.op == 6) {
                readHandle(sp.negHandle, tmp, dst);
                int suffFloats = (kSteps - sp.cut) * kChannels;
                std::memcpy(dst, tmp, suffFloats * sizeof(float));
                std::memcpy(dst + suffFloats, p + suffFloats, (kInputs - suffFloats) * sizeof(float));
            } else if (sp.op == 8) {
                readHandle(sp.negHandle, tmp, dst);
                int shift = sp.cut2;
                int cutFloats = sp.cut * kChannels;
                std::memcpy(dst, p + shift * kChannels, cutFloats * sizeof(float));
                std::memcpy(dst + cutFloats, tmp + cutFloats, (kInputs - cutFloats) * sizeof(float));
            } else if (sp.op >= 10 && sp.op <= 12) {
                readHandle(sp.negHandle, tmp, dst);
                int shift = sp.op - 10;
                int rem = kSteps - shift;
                std::memcpy(dst, p + shift * kChannels, rem * kChannels * sizeof(float));
                for (int s = rem; s < kSteps; ++s) {
                    std::memcpy(dst + s * kChannels, p + (kSteps - 1) * kChannels, kChannels * sizeof(float));
                }
                int a = sp.cut * kChannels;
                int len = std::max(0, sp.cut2 - sp.cut) * kChannels;
                std::memcpy(dst + a, tmp + a, len * sizeof(float));
            } else {
                readHandle(sp.negHandle, tmp, dst);
                std::memcpy(dst, p, kInputs * sizeof(float));
                int a = sp.cut * kChannels;
                int len = (sp.cut2 - sp.cut) * kChannels;
                std::memcpy(dst + a, tmp + a, len * sizeof(float));
            }
        }
    }

    NOINLINE void materializePositive(int speakerIdx, float* __restrict dst) {
        int startW = speakerStartIdx[speakerIdx];
        int countW = speakerCounts[speakerIdx];
        const float* a = speakerWins + (startW + rng.nextInt(countW)) * kInputs;
        if (rng.nextFloat() < 0.12f) {
            std::memcpy(dst, a, kInputs * sizeof(float));
            return;
        }
        bool stretch = rng.nextFloat() < 0.55f;
        float rate = stretch ? (0.86f + rng.nextFloat() * 0.28f) : 1.0f;
        int spB = speakerIdx;
        if (numSpeakers > 1 && rng.nextFloat() < 0.18f) {
            spB = (speakerIdx + 1 + rng.nextInt(numSpeakers - 1)) % numSpeakers;
        }
        int startB = speakerStartIdx[spB];
        int countB = speakerCounts[spB];
        const float* b = speakerWins + (startB + rng.nextInt(countB)) * kInputs;
        float mixPos = (spB != speakerIdx)
            ? (0.12f + rng.nextFloat() * 0.15f)
            : ((rng.nextFloat() < 0.5f) ? 0.0f : (rng.nextFloat() * 0.32f));
        bool anyBg = !hhHandles.empty() || !genHandles.empty();
        bool farMode = anyBg && (rng.nextFloat() < 0.34f);
        bool useHh = !hhHandles.empty() && (genHandles.empty() || rng.nextFloat() < (farMode ? 0.35f : 0.50f));
        bool hasBg = useHh || !genHandles.empty();
        float mixBg = 0.0f;
        if (hasBg) {
            uint32_t bgH = useHh
                ? hhHandles[rng.nextInt(static_cast<int>(hhHandles.size()))]
                : genHandles[rng.nextInt(static_cast<int>(genHandles.size()))];
            readHandle(bgH, tmpBg, tmpAux);
            mixBg = farMode ? (0.14f + rng.nextFloat() * 0.20f) : (rng.nextFloat() * 0.20f);
        }
        float gain = farMode ? (0.64f + rng.nextFloat() * 0.34f) : (0.86f + rng.nextFloat() * 0.34f);
        float noiseStd = farMode ? (0.05f + rng.nextFloat() * 0.14f) : (0.05f + rng.nextFloat() * 0.13f);
        float oneMinusMixPos = 1.0f - mixPos;
        float oneMinusMixBg = 1.0f - mixBg;
        float wA = oneMinusMixPos * oneMinusMixBg * gain;
        float wB = mixPos * oneMinusMixBg * gain;
        float wBg = mixBg * gain;
        float nScale = noiseStd * 1.7320508f * (1.0f / 2147483648.0f);

        // Seed SIMD xorshift32 lanes from rng.state with zero stack round-trip inside inner loops.
        uint32_t s0 = rng.nextU32();
        uint32_t s1 = rng.nextU32();
        uint32_t s2 = rng.nextU32();
        uint32_t s3 = rng.nextU32();

#if USE_NEON
        alignas(16) uint32_t initLanes[4] = {s0, s1, s2, s3};
        uint32x4_t vRng = vld1q_u32(initLanes);
        auto nextNoise4 = [&]() -> float32x4_t {
            vRng = veorq_u32(vRng, vshlq_n_u32(vRng, 13));
            vRng = veorq_u32(vRng, vshrq_n_u32(vRng, 17));
            vRng = veorq_u32(vRng, vshlq_n_u32(vRng, 5));
            return vcvtq_f32_s32(vreinterpretq_s32_u32(vRng));
        };
        float32x4_t vWB = vdupq_n_f32(wB);
        float32x4_t vWG = vdupq_n_f32(wBg);
        float32x4_t vNS = vdupq_n_f32(nScale);
        if (stretch) {
            float center = (kSteps - 1) * 0.5f;
            for (int s = 0; s < kSteps; ++s) {
                float src = center + (s - center) * rate;
                int dstOff = s * kChannels;
                const float* bRow = b + dstOff;
                const float* bgRow = tmpBg + dstOff;
                float* dRow = dst + dstOff;
                if (src < 0.0f || src > static_cast<float>(kSteps - 1)) {
                    float32x4_t vWA = vdupq_n_f32(wA);
                    if (hasBg) {
                        for (int c = 0; c < kChannels; c += 4) {
                            float32x4_t v = NEON_FMA(vmulq_f32(vld1q_f32(bgFrame + c), vWA), vld1q_f32(bRow + c), vWB);
                            v = NEON_FMA(v, vld1q_f32(bgRow + c), vWG);
                            vst1q_f32(dRow + c, NEON_FMA(v, nextNoise4(), vNS));
                        }
                    } else {
                        for (int c = 0; c < kChannels; c += 4) {
                            float32x4_t v = NEON_FMA(vmulq_f32(vld1q_f32(bgFrame + c), vWA), vld1q_f32(bRow + c), vWB);
                            vst1q_f32(dRow + c, NEON_FMA(v, nextNoise4(), vNS));
                        }
                    }
                } else {
                    int lo = static_cast<int>(std::floor(src));
                    int hi = std::min(kSteps - 1, lo + 1);
                    float alpha = src - static_cast<float>(lo);
                    float32x4_t vLo = vdupq_n_f32((1.0f - alpha) * wA);
                    float32x4_t vHi = vdupq_n_f32(alpha * wA);
                    const float* aLo = a + lo * kChannels;
                    const float* aHi = a + hi * kChannels;
                    if (hasBg) {
                        for (int c = 0; c < kChannels; c += 4) {
                            float32x4_t v = NEON_FMA(vmulq_f32(vld1q_f32(aLo + c), vLo), vld1q_f32(aHi + c), vHi);
                            v = NEON_FMA(v, vld1q_f32(bRow + c), vWB);
                            v = NEON_FMA(v, vld1q_f32(bgRow + c), vWG);
                            vst1q_f32(dRow + c, NEON_FMA(v, nextNoise4(), vNS));
                        }
                    } else {
                        for (int c = 0; c < kChannels; c += 4) {
                            float32x4_t v = NEON_FMA(vmulq_f32(vld1q_f32(aLo + c), vLo), vld1q_f32(aHi + c), vHi);
                            v = NEON_FMA(v, vld1q_f32(bRow + c), vWB);
                            vst1q_f32(dRow + c, NEON_FMA(v, nextNoise4(), vNS));
                        }
                    }
                }
            }
        } else {
            float32x4_t vWA = vdupq_n_f32(wA);
            if (hasBg) {
                for (int i = 0; i < kInputs; i += 4) {
                    float32x4_t v = NEON_FMA(vmulq_f32(vld1q_f32(a + i), vWA), vld1q_f32(b + i), vWB);
                    v = NEON_FMA(v, vld1q_f32(tmpBg + i), vWG);
                    vst1q_f32(dst + i, NEON_FMA(v, nextNoise4(), vNS));
                }
            } else {
                for (int i = 0; i < kInputs; i += 4) {
                    float32x4_t v = NEON_FMA(vmulq_f32(vld1q_f32(a + i), vWA), vld1q_f32(b + i), vWB);
                    vst1q_f32(dst + i, NEON_FMA(v, nextNoise4(), vNS));
                }
            }
        }
        rng.state = vgetq_lane_u32(vRng, 3);
#elif USE_AVX2
        uint32_t s4 = rng.nextU32(), s5 = rng.nextU32(), s6 = rng.nextU32(), s7 = rng.nextU32();
        __m256i vRng = _mm256_setr_epi32(
            static_cast<int32_t>(s0), static_cast<int32_t>(s1), static_cast<int32_t>(s2), static_cast<int32_t>(s3),
            static_cast<int32_t>(s4), static_cast<int32_t>(s5), static_cast<int32_t>(s6), static_cast<int32_t>(s7));
        auto nextNoise8 = [&]() -> __m256 {
            vRng = _mm256_xor_si256(vRng, _mm256_slli_epi32(vRng, 13));
            vRng = _mm256_xor_si256(vRng, _mm256_srli_epi32(vRng, 17));
            vRng = _mm256_xor_si256(vRng, _mm256_slli_epi32(vRng, 5));
            return _mm256_cvtepi32_ps(vRng);
        };
        __m256 vWB = _mm256_set1_ps(wB);
        __m256 vWG = _mm256_set1_ps(wBg);
        __m256 vNS = _mm256_set1_ps(nScale);
        if (stretch) {
            float center = (kSteps - 1) * 0.5f;
            for (int s = 0; s < kSteps; ++s) {
                float src = center + (s - center) * rate;
                int dstOff = s * kChannels;
                const float* bRow = b + dstOff;
                const float* bgRow = tmpBg + dstOff;
                float* dRow = dst + dstOff;
                if (src < 0.0f || src > static_cast<float>(kSteps - 1)) {
                    __m256 vWA = _mm256_set1_ps(wA);
                    if (hasBg) {
                        for (int c = 0; c < kChannels; c += 8) {
                            __m256 v = AVX2_FMA(_mm256_mul_ps(_mm256_loadu_ps(bgFrame + c), vWA), _mm256_loadu_ps(bRow + c), vWB);
                            v = AVX2_FMA(v, _mm256_load_ps(bgRow + c), vWG);
                            _mm256_store_ps(dRow + c, AVX2_FMA(v, nextNoise8(), vNS));
                        }
                    } else {
                        for (int c = 0; c < kChannels; c += 8) {
                            __m256 v = AVX2_FMA(_mm256_mul_ps(_mm256_loadu_ps(bgFrame + c), vWA), _mm256_loadu_ps(bRow + c), vWB);
                            _mm256_store_ps(dRow + c, AVX2_FMA(v, nextNoise8(), vNS));
                        }
                    }
                } else {
                    int lo = static_cast<int>(std::floor(src));
                    int hi = std::min(kSteps - 1, lo + 1);
                    float alpha = src - static_cast<float>(lo);
                    __m256 vLo = _mm256_set1_ps((1.0f - alpha) * wA);
                    __m256 vHi = _mm256_set1_ps(alpha * wA);
                    const float* aLo = a + lo * kChannels;
                    const float* aHi = a + hi * kChannels;
                    if (hasBg) {
                        for (int c = 0; c < kChannels; c += 8) {
                            __m256 v = AVX2_FMA(_mm256_mul_ps(_mm256_loadu_ps(aLo + c), vLo), _mm256_loadu_ps(aHi + c), vHi);
                            v = AVX2_FMA(v, _mm256_loadu_ps(bRow + c), vWB);
                            v = AVX2_FMA(v, _mm256_load_ps(bgRow + c), vWG);
                            _mm256_store_ps(dRow + c, AVX2_FMA(v, nextNoise8(), vNS));
                        }
                    } else {
                        for (int c = 0; c < kChannels; c += 8) {
                            __m256 v = AVX2_FMA(_mm256_mul_ps(_mm256_loadu_ps(aLo + c), vLo), _mm256_loadu_ps(aHi + c), vHi);
                            v = AVX2_FMA(v, _mm256_loadu_ps(bRow + c), vWB);
                            _mm256_store_ps(dRow + c, AVX2_FMA(v, nextNoise8(), vNS));
                        }
                    }
                }
            }
        } else {
            __m256 vWA = _mm256_set1_ps(wA);
            if (hasBg) {
                for (int i = 0; i < kInputs; i += 8) {
                    __m256 v = AVX2_FMA(_mm256_mul_ps(_mm256_loadu_ps(a + i), vWA), _mm256_loadu_ps(b + i), vWB);
                    v = AVX2_FMA(v, _mm256_load_ps(tmpBg + i), vWG);
                    _mm256_store_ps(dst + i, AVX2_FMA(v, nextNoise8(), vNS));
                }
            } else {
                for (int i = 0; i < kInputs; i += 8) {
                    __m256 v = AVX2_FMA(_mm256_mul_ps(_mm256_loadu_ps(a + i), vWA), _mm256_loadu_ps(b + i), vWB);
                    _mm256_store_ps(dst + i, AVX2_FMA(v, nextNoise8(), vNS));
                }
            }
        }
        rng.state = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(vRng, 1)));
#elif USE_SSE
        __m128i vRng = _mm_setr_epi32(
            static_cast<int32_t>(s0), static_cast<int32_t>(s1), static_cast<int32_t>(s2), static_cast<int32_t>(s3));
        auto nextNoise4 = [&]() -> __m128 {
            vRng = _mm_xor_si128(vRng, _mm_slli_epi32(vRng, 13));
            vRng = _mm_xor_si128(vRng, _mm_srli_epi32(vRng, 17));
            vRng = _mm_xor_si128(vRng, _mm_slli_epi32(vRng, 5));
            return _mm_cvtepi32_ps(vRng);
        };
        __m128 vWB = _mm_set1_ps(wB);
        __m128 vWG = _mm_set1_ps(wBg);
        __m128 vNS = _mm_set1_ps(nScale);
        if (stretch) {
            float center = (kSteps - 1) * 0.5f;
            for (int s = 0; s < kSteps; ++s) {
                float src = center + (s - center) * rate;
                int dstOff = s * kChannels;
                const float* bRow = b + dstOff;
                const float* bgRow = tmpBg + dstOff;
                float* dRow = dst + dstOff;
                if (src < 0.0f || src > static_cast<float>(kSteps - 1)) {
                    __m128 vWA = _mm_set1_ps(wA);
                    if (hasBg) {
                        for (int c = 0; c < kChannels; c += 4) {
                            __m128 v = SSE_FMA(_mm_mul_ps(_mm_loadu_ps(bgFrame + c), vWA), _mm_loadu_ps(bRow + c), vWB);
                            v = SSE_FMA(v, _mm_load_ps(bgRow + c), vWG);
                            _mm_store_ps(dRow + c, SSE_FMA(v, nextNoise4(), vNS));
                        }
                    } else {
                        for (int c = 0; c < kChannels; c += 4) {
                            __m128 v = SSE_FMA(_mm_mul_ps(_mm_loadu_ps(bgFrame + c), vWA), _mm_loadu_ps(bRow + c), vWB);
                            _mm_store_ps(dRow + c, SSE_FMA(v, nextNoise4(), vNS));
                        }
                    }
                } else {
                    int lo = static_cast<int>(std::floor(src));
                    int hi = std::min(kSteps - 1, lo + 1);
                    float alpha = src - static_cast<float>(lo);
                    __m128 vLo = _mm_set1_ps((1.0f - alpha) * wA);
                    __m128 vHi = _mm_set1_ps(alpha * wA);
                    const float* aLo = a + lo * kChannels;
                    const float* aHi = a + hi * kChannels;
                    if (hasBg) {
                        for (int c = 0; c < kChannels; c += 4) {
                            __m128 v = SSE_FMA(_mm_mul_ps(_mm_loadu_ps(aLo + c), vLo), _mm_loadu_ps(aHi + c), vHi);
                            v = SSE_FMA(v, _mm_loadu_ps(bRow + c), vWB);
                            v = SSE_FMA(v, _mm_load_ps(bgRow + c), vWG);
                            _mm_store_ps(dRow + c, SSE_FMA(v, nextNoise4(), vNS));
                        }
                    } else {
                        for (int c = 0; c < kChannels; c += 4) {
                            __m128 v = SSE_FMA(_mm_mul_ps(_mm_loadu_ps(aLo + c), vLo), _mm_loadu_ps(aHi + c), vHi);
                            v = SSE_FMA(v, _mm_loadu_ps(bRow + c), vWB);
                            _mm_store_ps(dRow + c, SSE_FMA(v, nextNoise4(), vNS));
                        }
                    }
                }
            }
        } else {
            __m128 vWA = _mm_set1_ps(wA);
            if (hasBg) {
                for (int i = 0; i < kInputs; i += 4) {
                    __m128 v = SSE_FMA(_mm_mul_ps(_mm_loadu_ps(a + i), vWA), _mm_loadu_ps(b + i), vWB);
                    v = SSE_FMA(v, _mm_load_ps(tmpBg + i), vWG);
                    _mm_store_ps(dst + i, SSE_FMA(v, nextNoise4(), vNS));
                }
            } else {
                for (int i = 0; i < kInputs; i += 4) {
                    __m128 v = SSE_FMA(_mm_mul_ps(_mm_loadu_ps(a + i), vWA), _mm_loadu_ps(b + i), vWB);
                    _mm_store_ps(dst + i, SSE_FMA(v, nextNoise4(), vNS));
                }
            }
        }
        rng.state = static_cast<uint32_t>(_mm_cvtsi128_si32(vRng));
#else
        uint32_t ns = s3;
        if (stretch) {
            float center = (kSteps - 1) * 0.5f;
            for (int s = 0; s < kSteps; ++s) {
                float src = center + (s - center) * rate;
                int dstOff = s * kChannels;
                if (src < 0.0f || src > static_cast<float>(kSteps - 1)) {
                    for (int c = 0; c < kChannels; ++c) {
                        float v = bgFrame[c] * wA + b[dstOff + c] * wB + (hasBg ? tmpBg[dstOff + c] * wBg : 0.0f);
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5;
                        dst[dstOff + c] = v + static_cast<float>(static_cast<int32_t>(ns)) * nScale;
                    }
                } else {
                    int lo = static_cast<int>(std::floor(src));
                    int hi = std::min(kSteps - 1, lo + 1);
                    float alpha = src - static_cast<float>(lo);
                    const float* aLo = a + lo * kChannels;
                    const float* aHi = a + hi * kChannels;
                    for (int c = 0; c < kChannels; ++c) {
                        float av = aLo[c] * (1.0f - alpha) + aHi[c] * alpha;
                        float v = av * wA + b[dstOff + c] * wB + (hasBg ? tmpBg[dstOff + c] * wBg : 0.0f);
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5;
                        dst[dstOff + c] = v + static_cast<float>(static_cast<int32_t>(ns)) * nScale;
                    }
                }
            }
        } else {
            for (int i = 0; i < kInputs; ++i) {
                float v = a[i] * wA + b[i] * wB + (hasBg ? tmpBg[i] * wBg : 0.0f);
                ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5;
                dst[i] = v + static_cast<float>(static_cast<int32_t>(ns)) * nScale;
            }
        }
        rng.state = ns;
#endif

        if (!speechTailHandles.empty() && rng.nextFloat() < 0.30f) {
            int shiftLeft = (alignedSpeechEnd >= 14) ? (1 + rng.nextInt(2)) : 1;
            int tailStart = std::max(13, std::min(14, alignedSpeechEnd - shiftLeft));
            int copySteps = std::min(kSteps - shiftLeft, tailStart + 1);
            std::memmove(dst, dst + shiftLeft * kChannels, copySteps * kChannels * sizeof(float));
            uint32_t th = speechTailHandles[rng.nextInt(static_cast<int>(speechTailHandles.size()))];
            readHandle(th, tmpAux, tmpBg);
            float contScale = 0.72f + rng.nextFloat() * 0.42f;
            int tailSteps = kSteps - tailStart;
            int srcStepOff = rng.nextInt(std::max(1, kSteps - tailSteps));
            for (int s = 0; s < tailSteps; ++s) {
                const float* srcRow = tmpAux + (srcStepOff + s) * kChannels;
                float* dstRow = dst + (tailStart + s) * kChannels;
                if (s == 0 && tailStart < copySteps) {
                    float tailWeight = contScale * 0.60f;
                    for (int c = 0; c < kChannels; ++c) {
                        dstRow[c] = dstRow[c] * 0.40f + srcRow[c] * tailWeight + rng.nextUnitNoise() * 0.05f;
                    }
                } else {
                    for (int c = 0; c < kChannels; ++c) {
                        dstRow[c] = srcRow[c] * contScale + rng.nextUnitNoise() * 0.05f;
                    }
                }
            }
        }
    }

    NOINLINE void trainBatchAndStep(int mCount, float invBatch, float lr) {
        constexpr float invKeepIn = 1.0f / (1.0f - kInputDropout);
        constexpr float invKeepProj = 1.0f / (1.0f - kProjDropout);
        constexpr float invKeepHid = 1.0f / (1.0f - kHiddenDropout);

        uint8_t projActive[kProjInputs];
        std::memset(projActive, 0, sizeof(projActive));

        for (int m = 0; m < mCount; ++m) {
            int nKept = 0;
            int* kept = mbKeptCh[m];
            for (int c = 0; c < kChannels; ++c) {
                if ((dropRng.nextU32() >> 8) >= kInputDropoutInt) {
                    kept[nKept++] = c;
                }
            }
            mbNKept[m] = nKept;
            float* pMat = mbProj[m];
            float* pmMat = mbProjMask[m];

            pwForwardSample(mbX[m], kept, nKept, pw, pb, invKeepIn, pMat);

            for (int i = 0; i < kProjInputs; ++i) {
                float v = pMat[i];
                if (v <= 0.0f || (dropRng.nextU32() >> 8) < kProjDropoutInt) {
                    pMat[i] = 0.0f;
                    pmMat[i] = 0.0f;
                } else {
                    pMat[i] = v * invKeepProj;
                    pmMat[i] = invKeepProj;
                    projActive[i] = 1;
                }
            }
        }

        int actI[kProjInputs];
        int nActI = 0;
        for (int i = 0; i < kProjInputs; ++i) {
            if (projActive[i]) actI[nActI++] = i;
        }

        w1ForwardMicroBatch(mbProj, mCount, actI, nActI, w1, b1, mbHid);

        std::memset(gPw, 0, sizeof(gPw));
        std::memset(gPb, 0, sizeof(gPb));
        std::memset(gB1, 0, sizeof(gB1));
        std::memset(gW2, 0, sizeof(gW2));
        gB2 = 0.0f;

        bool anyMicroActive = false;
        for (int m = 0; m < mCount; ++m) {
            float* h = mbHid[m];
            float* hm = mbHidMask[m];
            float logit = b2;
            for (int j = 0; j < kHiddenDim; ++j) {
                float v = h[j];
                if (v <= 0.0f || (dropRng.nextU32() >> 8) < kHiddenDropoutInt) {
                    h[j] = 0.0f;
                    hm[j] = 0.0f;
                } else {
                    float hv = v * invKeepHid;
                    h[j] = hv;
                    hm[j] = invKeepHid;
                    logit += hv * w2[j];
                }
            }
            float pred = fastSigmoid(logit);
            float dLogit = (pred - mbTarget[m]) * invBatch;
            gB2 += dLogit;

            float* dhRow = mbDPreHid[m];
            uint8_t active = 0;
            for (int j = 0; j < kHiddenDim; ++j) {
                float hj = h[j];
                if (hj != 0.0f) {
                    gW2[j] += hj * dLogit;
                    float dh = w2[j] * dLogit * hm[j];
                    dhRow[j] = dh;
                    gB1[j] += dh;
                    active = 1;
                } else {
                    dhRow[j] = 0.0f;
                }
            }
            mbAnyHid[m] = active;
            if (active) anyMicroActive = true;
        }

        ++adamStep;
        float invBc1 = 1.0f / (1.0f - std::pow(0.9f, static_cast<float>(adamStep)));
        float invBc2 = 1.0f / (1.0f - std::pow(0.999f, static_cast<float>(adamStep)));

        w1BackwardAndAdamW(mbProj, mbProjMask, mbDPreHid, mbAnyHid, mCount, w1, mW1, vW1, mbDProj, lr, invBc1, invBc2);
        if (anyMicroActive) {
            for (int m = 0; m < mCount; ++m) {
                if (!mbAnyHid[m]) continue;
                pwBackwardSample(mbX[m], mbDProj[m], mbKeptCh[m], mbNKept[m], invKeepIn, gPb, gPw);
            }
        }
        adamWUpdate(pw, gPw, mPw, vPw, kPwSize, lr, invBc1, invBc2, kWeightDecay);
        adamWUpdate(pb, gPb, mPb, vPb, kProjDim, lr, invBc1, invBc2, 0.0f);
        adamWUpdate(b1, gB1, mB1, vB1, kHiddenDim, lr, invBc1, invBc2, 0.0f);
        adamWUpdate(w2, gW2, mW2, vW2, kHiddenDim, lr, invBc1, invBc2, kWeightDecay);
        mB2 = 0.9f * mB2 + 0.1f * gB2;
        vB2 = 0.999f * vB2 + 0.001f * gB2 * gB2;
        b2 -= lr * ((mB2 * invBc1) / (std::sqrt(vB2 * invBc2) + 1e-8f));
    }

    static NOINLINE void adamWUpdate(
        float* __restrict p,
        const float* __restrict g,
        float* __restrict m,
        float* __restrict v,
        int n,
        float lr,
        float invBc1,
        float invBc2,
        float decay
    ) {
#if USE_AVX2
        __m256 c09 = _mm256_set1_ps(0.9f);
        __m256 c01 = _mm256_set1_ps(0.1f);
        __m256 c999 = _mm256_set1_ps(0.999f);
        __m256 c001 = _mm256_set1_ps(0.001f);
        __m256 vLr = _mm256_set1_ps(lr);
        __m256 vInvBc1 = _mm256_set1_ps(invBc1);
        __m256 vInvBc2 = _mm256_set1_ps(invBc2);
        __m256 vDecay = _mm256_set1_ps(decay);
        __m256 vEps = _mm256_set1_ps(1e-8f);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 gi = _mm256_load_ps(g + i);
            __m256 mi = AVX2_FMA(_mm256_mul_ps(c09, _mm256_load_ps(m + i)), c01, gi);
            __m256 vi = AVX2_FMA(_mm256_mul_ps(c999, _mm256_load_ps(v + i)), c001, _mm256_mul_ps(gi, gi));
            _mm256_store_ps(m + i, mi);
            _mm256_store_ps(v + i, vi);
            __m256 pi = _mm256_load_ps(p + i);
            __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vi, vInvBc2)), vEps);
            __m256 step = AVX2_FMA(_mm256_div_ps(_mm256_mul_ps(mi, vInvBc1), denom), vDecay, pi);
            _mm256_store_ps(p + i, _mm256_sub_ps(pi, _mm256_mul_ps(vLr, step)));
        }
        for (; i < n; ++i) {
            float gi = g[i];
            float mi = 0.9f * m[i] + 0.1f * gi;
            float vi = 0.999f * v[i] + 0.001f * gi * gi;
            m[i] = mi;
            v[i] = vi;
            p[i] -= lr * ((mi * invBc1) / (std::sqrt(vi * invBc2) + 1e-8f) + decay * p[i]);
        }
#elif USE_NEON
        float32x4_t c09 = vdupq_n_f32(0.9f);
        float32x4_t c01 = vdupq_n_f32(0.1f);
        float32x4_t c999 = vdupq_n_f32(0.999f);
        float32x4_t c001 = vdupq_n_f32(0.001f);
        float32x4_t vLr = vdupq_n_f32(lr);
        float32x4_t vInvBc1 = vdupq_n_f32(invBc1);
        float32x4_t vInvBc2 = vdupq_n_f32(invBc2);
        float32x4_t vDecay = vdupq_n_f32(decay);
        float32x4_t vTiny = vdupq_n_f32(1e-16f);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            float32x4_t gi = vld1q_f32(g + i);
            float32x4_t mi = NEON_FMA(vmulq_f32(c09, vld1q_f32(m + i)), c01, gi);
            float32x4_t vi = NEON_FMA(vmulq_f32(c999, vld1q_f32(v + i)), c001, vmulq_f32(gi, gi));
            vst1q_f32(m + i, mi);
            vst1q_f32(v + i, vi);
            float32x4_t pi = vld1q_f32(p + i);
            float32x4_t vhat = vaddq_f32(vmulq_f32(vi, vInvBc2), vTiny);
            float32x4_t rsq = vrsqrteq_f32(vhat);
            rsq = vmulq_f32(rsq, vrsqrtsq_f32(vmulq_f32(vhat, rsq), rsq));
            rsq = vmulq_f32(rsq, vrsqrtsq_f32(vmulq_f32(vhat, rsq), rsq));
            float32x4_t step = NEON_FMA(vmulq_f32(vmulq_f32(mi, vInvBc1), rsq), vDecay, pi);
            vst1q_f32(p + i, NEON_FMS(pi, vLr, step));
        }
        for (; i < n; ++i) {
            float gi = g[i];
            float mi = 0.9f * m[i] + 0.1f * gi;
            float vi = 0.999f * v[i] + 0.001f * gi * gi;
            m[i] = mi;
            v[i] = vi;
            p[i] -= lr * ((mi * invBc1) / (std::sqrt(vi * invBc2) + 1e-8f) + decay * p[i]);
        }
#elif USE_SSE
        __m128 c09 = _mm_set1_ps(0.9f);
        __m128 c01 = _mm_set1_ps(0.1f);
        __m128 c999 = _mm_set1_ps(0.999f);
        __m128 c001 = _mm_set1_ps(0.001f);
        __m128 vLr = _mm_set1_ps(lr);
        __m128 vInvBc1 = _mm_set1_ps(invBc1);
        __m128 vInvBc2 = _mm_set1_ps(invBc2);
        __m128 vDecay = _mm_set1_ps(decay);
        __m128 vEps = _mm_set1_ps(1e-8f);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            __m128 gi = _mm_load_ps(g + i);
            __m128 mi = SSE_FMA(_mm_mul_ps(c09, _mm_load_ps(m + i)), c01, gi);
            __m128 vi = SSE_FMA(_mm_mul_ps(c999, _mm_load_ps(v + i)), c001, _mm_mul_ps(gi, gi));
            _mm_store_ps(m + i, mi);
            _mm_store_ps(v + i, vi);
            __m128 pi = _mm_load_ps(p + i);
            __m128 denom = _mm_add_ps(_mm_sqrt_ps(_mm_mul_ps(vi, vInvBc2)), vEps);
            __m128 step = SSE_FMA(_mm_div_ps(_mm_mul_ps(mi, vInvBc1), denom), vDecay, pi);
            _mm_store_ps(p + i, _mm_sub_ps(pi, _mm_mul_ps(vLr, step)));
        }
        for (; i < n; ++i) {
            float gi = g[i];
            float mi = 0.9f * m[i] + 0.1f * gi;
            float vi = 0.999f * v[i] + 0.001f * gi * gi;
            m[i] = mi;
            v[i] = vi;
            p[i] -= lr * ((mi * invBc1) / (std::sqrt(vi * invBc2) + 1e-8f) + decay * p[i]);
        }
#else
        for (int i = 0; i < n; ++i) {
            float gi = g[i];
            float mi = 0.9f * m[i] + 0.1f * gi;
            float vi = 0.999f * v[i] + 0.001f * gi * gi;
            m[i] = mi;
            v[i] = vi;
            p[i] -= lr * ((mi * invBc1) / (std::sqrt(vi * invBc2) + 1e-8f) + decay * p[i]);
        }
#endif
    }

    const float* getProjectedNegWindow(uint32_t h) const {
        uint32_t kind = handleKind(h);
        int ci = static_cast<int>(handleClip(h));
        int st = static_cast<int>(handleStep(h));
        if (kind == kKindNegPack) {
            return allTrainProj.data() + (trainProjOffsets[ci] + st) * kProjDim;
        }
        return allLocalProj.data() + (localProjOffsets[ci] + st) * kProjDim;
    }

    NOINLINE std::vector<uint32_t> mineTopHardNegatives(int realQuota, int synthQuota) {
        int realPoolSize = totalNegPoolSize - static_cast<int>(synthSpecs.size());
        TopKHeap realHeap(std::min(realQuota, realPoolSize));
        TopKHeap synthHeap(std::min(synthQuota, static_cast<int>(synthSpecs.size())));
        prepareFusedQuantProjection(normBias, normScale, pw, pb, pwFused, pbFused);

        // 1. Project & 4-window-batch score all train clips (retained in allTrainProj for synth splice reuse).
        for (int ci = 0; ci < trainClipCount; ++ci) {
            int steps = trainSteps[ci];
            if (steps < kSteps) continue;
            float* buf = allTrainProj.data() + trainProjOffsets[ci] * kProjDim;
            projectQuantizedFramesFusedBatch(negBytes + trainStarts[ci], steps, pwFused, pbFused, buf);
            int maxS = steps - kSteps;
            int s = 0;
            for (; s + 6 <= maxS; s += 8) {
                float sc[4];
                scoreProjected4(
                    buf + (s + 0) * kProjDim,
                    buf + (s + 2) * kProjDim,
                    buf + (s + 4) * kProjDim,
                    buf + (s + 6) * kProjDim,
                    w1, b1, w2, b2, sc);
                realHeap.offer(packHandle(kKindNegPack, static_cast<uint32_t>(ci), static_cast<uint32_t>(s + 0)), sc[0]);
                realHeap.offer(packHandle(kKindNegPack, static_cast<uint32_t>(ci), static_cast<uint32_t>(s + 2)), sc[1]);
                realHeap.offer(packHandle(kKindNegPack, static_cast<uint32_t>(ci), static_cast<uint32_t>(s + 4)), sc[2]);
                realHeap.offer(packHandle(kKindNegPack, static_cast<uint32_t>(ci), static_cast<uint32_t>(s + 6)), sc[3]);
            }
            for (; s <= maxS; s += 2) {
                float sc = scoreProjected(buf + s * kProjDim, w1, b1, w2, b2);
                realHeap.offer(packHandle(kKindNegPack, static_cast<uint32_t>(ci), static_cast<uint32_t>(s)), sc);
            }
        }

        // 2. Project & 4-window-batch score all local clips (retained in allLocalProj for synth splice reuse).
        for (int ci = 0; ci < localClipCount; ++ci) {
            int steps = localSteps[ci];
            if (steps < kSteps) continue;
            float* buf = allLocalProj.data() + localProjOffsets[ci] * kProjDim;
            projectFloatFramesBatch(localClips + localOffsets[ci], steps, pw, pb, buf);
            int maxS = steps - kSteps;
            int s = 0;
            for (; s + 3 <= maxS; s += 4) {
                float sc[4];
                scoreProjected4(
                    buf + (s + 0) * kProjDim,
                    buf + (s + 1) * kProjDim,
                    buf + (s + 2) * kProjDim,
                    buf + (s + 3) * kProjDim,
                    w1, b1, w2, b2, sc);
                realHeap.offer(packHandle(kKindLocal, static_cast<uint32_t>(ci), static_cast<uint32_t>(s + 0)), sc[0]);
                realHeap.offer(packHandle(kKindLocal, static_cast<uint32_t>(ci), static_cast<uint32_t>(s + 1)), sc[1]);
                realHeap.offer(packHandle(kKindLocal, static_cast<uint32_t>(ci), static_cast<uint32_t>(s + 2)), sc[2]);
                realHeap.offer(packHandle(kKindLocal, static_cast<uint32_t>(ci), static_cast<uint32_t>(s + 3)), sc[3]);
            }
            for (; s <= maxS; ++s) {
                float sc = scoreProjected(buf + s * kProjDim, w1, b1, w2, b2);
                realHeap.offer(packHandle(kKindLocal, static_cast<uint32_t>(ci), static_cast<uint32_t>(s)), sc);
            }
        }

        // 3. Pre-project corePos ONCE (<= 36 clips) and assemble+score synthetic hard negatives in 4-window batches.
        int synthN = static_cast<int>(synthSpecs.size());
        if (synthN > 0 && coreCount > 0) {
            projectFloatFramesBatch(corePos, coreCount * kSteps, pw, pb, coreProjBuf.data());
            int si = 0;
            for (; si + 4 <= synthN; si += 4) {
                for (int b = 0; b < 4; ++b) {
                    const SynthSpec& sp = synthSpecs[si + b];
                    const float* negP = (sp.op >= 5) ? getProjectedNegWindow(sp.negHandle) : nullptr;
                    assembleSynthProjected(sp, coreProjBuf.data(), negP, mbProj[b]);
                }
                float sc[4];
                scoreProjected4(mbProj[0], mbProj[1], mbProj[2], mbProj[3], w1, b1, w2, b2, sc);
                for (int b = 0; b < 4; ++b) {
                    synthHeap.offer(packHandle(kKindSynth, static_cast<uint32_t>(si + b)), sc[b]);
                }
            }
            for (; si < synthN; ++si) {
                const SynthSpec& sp = synthSpecs[si];
                const float* negP = (sp.op >= 5) ? getProjectedNegWindow(sp.negHandle) : nullptr;
                assembleSynthProjected(sp, coreProjBuf.data(), negP, mbProj[0]);
                float sc = scoreProjected(mbProj[0], w1, b1, w2, b2);
                synthHeap.offer(packHandle(kKindSynth, static_cast<uint32_t>(si)), sc);
            }
        }

        std::vector<uint32_t> merged;
        merged.reserve(realHeap.size + synthHeap.size);
        merged.insert(merged.end(), realHeap.handles.begin(), realHeap.handles.begin() + realHeap.size);
        merged.insert(merged.end(), synthHeap.handles.begin(), synthHeap.handles.begin() + synthHeap.size);
        return merged;
    }

    std::vector<uint32_t> buildStageNegatives(
        const std::vector<uint32_t>* hard,
        int genSampleCount,
        bool includeAllSynth
    ) {
        std::vector<uint32_t> out;
        out.reserve(1700);
        if (hard != nullptr) {
            out.insert(out.end(), hard->begin(), hard->end());
            int randCount = std::min(440, totalNegPoolSize);
            int gLen = static_cast<int>(genHandles.size());
            int hLen = static_cast<int>(hhHandles.size());
            int tLen = static_cast<int>(talkHandles.size());
            int sLen = static_cast<int>(simHandles.size());
            for (int i = 0; i < randCount; ++i) {
                int r = rng.nextInt(totalNegPoolSize);
                if (r < gLen) out.push_back(genHandles[r]);
                else if (r - gLen < hLen) out.push_back(hhHandles[r - gLen]);
                else if (r - gLen - hLen < tLen) out.push_back(talkHandles[r - gLen - hLen]);
                else if (r - gLen - hLen - tLen < sLen) out.push_back(simHandles[r - gLen - hLen - tLen]);
                else out.push_back(packHandle(kKindSynth, static_cast<uint32_t>(r - gLen - hLen - tLen - sLen)));
            }
        } else if (!genHandles.empty()) {
            int n = std::min(genSampleCount, static_cast<int>(genHandles.size()));
            for (int i = 0; i < n; ++i) {
                out.push_back(genHandles[rng.nextInt(static_cast<int>(genHandles.size()))]);
            }
        }
        for (int rep = 0; rep < 2; ++rep) {
            out.insert(out.end(), hhHandles.begin(), hhHandles.end());
        }
        for (int rep = 0; rep < 3; ++rep) {
            out.insert(out.end(), talkHandles.begin(), talkHandles.end());
            out.insert(out.end(), simHandles.begin(), simHandles.end());
        }
        if (includeAllSynth) {
            for (int i = 0; i < static_cast<int>(synthSpecs.size()); ++i) {
                out.push_back(packHandle(kKindSynth, static_cast<uint32_t>(i)));
            }
        }
        return out;
    }

    NOINLINE bool fitStage(
        int posCount,
        const std::vector<uint32_t>& negHandles,
        float lrStart,
        float lrEnd,
        int epochs,
        JNIEnv* env,
        jintArray jCancelFlag,
        jobject progressObj,
        jmethodID progressMethod
    ) {
        if (epochs <= 0) return true;
        int total = posCount + static_cast<int>(negHandles.size());
        if (total <= 0) return true;
        std::vector<int> order(total);
        for (int i = 0; i < total; ++i) order[i] = i;

        for (int ep = 0; ep < epochs; ++ep) {
            jint cancelled = 0;
            if (jCancelFlag != nullptr) {
                env->GetIntArrayRegion(jCancelFlag, 0, 1, &cancelled);
                if (cancelled != 0) return false;
            }
            float progress = (epochs > 1) ? (static_cast<float>(ep) / static_cast<float>(epochs - 1)) : 0.0f;
            float lr = lrEnd + 0.5f * (lrStart - lrEnd) * (1.0f + std::cos(3.14159265f * progress));

            for (int i = total - 1; i > 0; --i) {
                int j = rng.nextInt(i + 1);
                std::swap(order[i], order[j]);
            }

            for (int batchStart = 0; batchStart < total; batchStart += kBatchSize) {
                int batchEnd = std::min(total, batchStart + kBatchSize);
                int mCount = batchEnd - batchStart;
                float invBatch = 1.0f / static_cast<float>(mCount);
                for (int m = 0; m < mCount; ++m) {
                    int idx = order[batchStart + m];
                    if (idx < posCount) {
                        materializePositive(idx % numSpeakers, mbX[m]);
                        mbTarget[m] = 1.0f;
                    } else {
                        readHandle(negHandles[idx - posCount], mbX[m], tmpAux);
                        mbTarget[m] = 0.0f;
                    }
                }
                trainBatchAndStep(mCount, invBatch, lr);
            }

            if (progressObj != nullptr && progressMethod != nullptr) {
                env->CallVoidMethod(progressObj, progressMethod);
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    return false;
                }
            }
        }
        return true;
    }
};

static jint runNativeTrainHead(
    JNIEnv* env,
    jint seed,
    jbyteArray jNegPackBytes,
    jintArray jTrainClipStarts,
    jintArray jTrainClipSteps,
    jfloatArray jNormLut,
    jfloatArray jNormBias,
    jfloatArray jNormScale,
    jfloatArray jSpeakerWindows,
    jintArray jSpeakerWinCounts,
    jfloatArray jCorePos,
    jint coreCount,
    jint alignedSpeechEnd,
    jfloatArray jBgFrame,
    jfloatArray jLocalClips,
    jintArray jLocalClipOffsets,
    jintArray jLocalClipSteps,
    jint hhClipCount,
    jint talkClipCount,
    jint simClipCount,
    jint posTarget,
    jint stage1Epochs,
    jint stage2Epochs,
    jint stage3Epochs,
    jfloatArray jInitWeights,
    jfloatArray jOutWeights,
    jintArray jCancelFlag,
    jobject progressCallback
) {
    if (env->GetArrayLength(jOutWeights) < kTotalWeights) return -1;

    jmethodID onEpochMethod = nullptr;
    if (progressCallback != nullptr) {
        jclass cbClass = env->GetObjectClass(progressCallback);
        onEpochMethod = env->GetMethodID(cbClass, "onEpochDone", "()V");
        env->DeleteLocalRef(cbClass);
    }

    jbyte* rawNeg = env->GetByteArrayElements(jNegPackBytes, nullptr);
    if (!rawNeg) return -2;

    int trainClipCount = env->GetArrayLength(jTrainClipStarts);
    std::vector<int32_t> trainStarts(trainClipCount);
    std::vector<int32_t> trainSteps(trainClipCount);
    if (trainClipCount > 0) {
        env->GetIntArrayRegion(jTrainClipStarts, 0, trainClipCount, trainStarts.data());
        env->GetIntArrayRegion(jTrainClipSteps, 0, trainClipCount, trainSteps.data());
    }

    TrainerContext ctx(static_cast<uint32_t>(seed));
    ctx.negBytes = reinterpret_cast<const uint8_t*>(rawNeg);
    ctx.trainStarts = trainStarts.data();
    ctx.trainSteps = trainSteps.data();
    ctx.trainClipCount = trainClipCount;

    if (jNormBias != nullptr && jNormScale != nullptr) {
        env->GetFloatArrayRegion(jNormBias, 0, kChannels, ctx.normBias);
        env->GetFloatArrayRegion(jNormScale, 0, kChannels, ctx.normScale);
    } else if (jNormLut != nullptr) {
        std::vector<float> lut(kChannels * 256);
        env->GetFloatArrayRegion(jNormLut, 0, kChannels * 256, lut.data());
        extractAffineFromLut(lut.data(), ctx.normBias, ctx.normScale);
    } else {
        env->ReleaseByteArrayElements(jNegPackBytes, rawNeg, JNI_ABORT);
        return -4;
    }

    int numSpeakers = env->GetArrayLength(jSpeakerWinCounts);
    std::vector<int32_t> spCounts(numSpeakers);
    env->GetIntArrayRegion(jSpeakerWinCounts, 0, numSpeakers, spCounts.data());
    int totalSpWins = 0;
    for (int c : spCounts) totalSpWins += c;
    std::vector<float> speakerWins(totalSpWins * kInputs);
    if (totalSpWins > 0) {
        env->GetFloatArrayRegion(jSpeakerWindows, 0, totalSpWins * kInputs, speakerWins.data());
    }

    std::vector<float> corePos(coreCount * kInputs);
    if (coreCount > 0) {
        env->GetFloatArrayRegion(jCorePos, 0, coreCount * kInputs, corePos.data());
    }

    alignas(32) float bgFrame[kChannels];
    env->GetFloatArrayRegion(jBgFrame, 0, kChannels, bgFrame);

    int localClipCount = env->GetArrayLength(jLocalClipOffsets);
    std::vector<int32_t> localOffsets(localClipCount);
    std::vector<int32_t> localSteps(localClipCount);
    if (localClipCount > 0) {
        env->GetIntArrayRegion(jLocalClipOffsets, 0, localClipCount, localOffsets.data());
        env->GetIntArrayRegion(jLocalClipSteps, 0, localClipCount, localSteps.data());
    }
    int localFloatLen = env->GetArrayLength(jLocalClips);
    std::vector<float> localClips(localFloatLen);
    if (localFloatLen > 0) {
        env->GetFloatArrayRegion(jLocalClips, 0, localFloatLen, localClips.data());
    }

    ctx.speakerWins = speakerWins.data();
    ctx.numSpeakers = numSpeakers;
    ctx.speakerStartIdx.resize(numSpeakers);
    ctx.speakerCounts.resize(numSpeakers);
    int spOff = 0;
    for (int i = 0; i < numSpeakers; ++i) {
        ctx.speakerStartIdx[i] = spOff;
        ctx.speakerCounts[i] = spCounts[i];
        spOff += spCounts[i];
    }
    ctx.corePos = corePos.data();
    ctx.coreCount = coreCount;
    ctx.alignedSpeechEnd = alignedSpeechEnd;
    ctx.bgFrame = bgFrame;
    ctx.localClips = localClips.data();
    ctx.localOffsets = localOffsets.data();
    ctx.localSteps = localSteps.data();
    ctx.localClipCount = localClipCount;

    ctx.trainProjOffsets.resize(trainClipCount);
    int totalTrainSteps = 0;
    for (int i = 0; i < trainClipCount; ++i) {
        ctx.trainProjOffsets[i] = totalTrainSteps;
        int st = trainSteps[i];
        totalTrainSteps += st;
        for (int s = 0; s + kSteps <= st; s += 2) {
            ctx.genHandles.push_back(packHandle(kKindNegPack, static_cast<uint32_t>(i), static_cast<uint32_t>(s)));
        }
        if (i < std::min(80, trainClipCount)) {
            for (int s = 0; s + kSteps <= st; s += 3) {
                ctx.speechTailHandles.push_back(packHandle(kKindNegPack, static_cast<uint32_t>(i), static_cast<uint32_t>(s)));
            }
        }
    }
    if (ctx.speechTailHandles.empty()) ctx.speechTailHandles = ctx.genHandles;

    ctx.localProjOffsets.resize(localClipCount);
    int totalLocalSteps = 0;
    for (int i = 0; i < localClipCount; ++i) {
        ctx.localProjOffsets[i] = totalLocalSteps;
        int st = localSteps[i];
        totalLocalSteps += st;
        auto& targetVec = (i < hhClipCount)
            ? ctx.hhHandles
            : ((i < hhClipCount + talkClipCount) ? ctx.talkHandles : ctx.simHandles);
        for (int s = 0; s + kSteps <= st; ++s) {
            targetVec.push_back(packHandle(kKindLocal, static_cast<uint32_t>(i), static_cast<uint32_t>(s)));
        }
    }
    (void)simClipCount;
    ctx.allTrainProj.resize(static_cast<size_t>(totalTrainSteps) * kProjDim);
    ctx.allLocalProj.resize(static_cast<size_t>(totalLocalSteps) * kProjDim);
    ctx.coreProjBuf.resize(static_cast<size_t>(coreCount) * kProjInputs);

    int synthCores = std::min(coreCount, kMaxSynthCore);
    const auto& splicePool = !ctx.genHandles.empty() ? ctx.genHandles : ctx.hhHandles;

    for (int idx = 0; idx < synthCores; ++idx) {
        int ci = (coreCount <= kMaxSynthCore)
            ? idx
            : std::min(coreCount - 1, static_cast<int>(idx * static_cast<float>(coreCount) / static_cast<float>(synthCores)));
        ctx.synthSpecs.push_back({0, ci, 0, 0, 0});
        for (int op = 1; op <= 4; ++op) ctx.synthSpecs.push_back({op, ci, 0, 0, 0});
        if (!splicePool.empty()) {
            for (int k = 0; k < 3; ++k) {
                uint32_t nh = splicePool[ctx.rng.nextInt(static_cast<int>(splicePool.size()))];
                int cut = 5 + ctx.rng.nextInt(4);
                ctx.synthSpecs.push_back({5, ci, nh, cut, 0});
                ctx.synthSpecs.push_back({6, ci, nh, cut, 0});
            }
            int deepMax = std::min(10, alignedSpeechEnd - 2);
            int deepMin = std::max(9, deepMax - 1);
            for (int k = 0; k < 2; ++k) {
                uint32_t nh = splicePool[ctx.rng.nextInt(static_cast<int>(splicePool.size()))];
                int cut = deepMin + ctx.rng.nextInt(std::max(1, deepMax - deepMin + 1));
                ctx.synthSpecs.push_back({5, ci, nh, cut, 0});
                ctx.synthSpecs.push_back({6, ci, nh, cut, 0});
            }
            for (int k = 0; k < 3; ++k) {
                uint32_t nh = splicePool[ctx.rng.nextInt(static_cast<int>(splicePool.size()))];
                int c1 = 5 + ctx.rng.nextInt(3);
                int c2 = std::min(kSteps - 2, c1 + 4);
                ctx.synthSpecs.push_back({7, ci, nh, c1, c2});
            }
        }
    }
    ctx.totalNegPoolSize = static_cast<int>(
        ctx.genHandles.size() + ctx.hhHandles.size() + ctx.talkHandles.size() +
        ctx.simHandles.size() + ctx.synthSpecs.size());

    if (jInitWeights != nullptr && env->GetArrayLength(jInitWeights) >= kTotalWeights) {
        std::vector<float> initW(kTotalWeights);
        env->GetFloatArrayRegion(jInitWeights, 0, kTotalWeights, initW.data());
        ctx.loadWarmWeights(initW.data());
    } else {
        ctx.initWeights();
    }

    jint resultCode = 0;
    do {
        if (stage1Epochs > 0) {
            auto s1Neg = ctx.buildStageNegatives(nullptr, 840, true);
            if (!ctx.fitStage(posTarget, s1Neg, 0.0024f, 0.0012f, stage1Epochs, env, jCancelFlag, progressCallback, onEpochMethod)) {
                resultCode = 1;
                break;
            }
        }
        if (stage2Epochs > 0) {
            auto hard1 = ctx.mineTopHardNegatives(500, 180);
            auto s2Neg = ctx.buildStageNegatives(&hard1, 0, false);
            if (!ctx.fitStage(posTarget + 60, s2Neg, 0.0011f, 0.00055f, stage2Epochs, env, jCancelFlag, progressCallback, onEpochMethod)) {
                resultCode = 1;
                break;
            }
        }
        if (stage3Epochs > 0) {
            auto hard2 = ctx.mineTopHardNegatives(500, 180);
            auto s3Neg = ctx.buildStageNegatives(&hard2, 0, false);
            float lrStart3 = (stage1Epochs == 0 && stage2Epochs == 0) ? 0.00075f : 0.00050f;
            if (!ctx.fitStage(posTarget + 60, s3Neg, lrStart3, 0.00015f, stage3Epochs, env, jCancelFlag, progressCallback, onEpochMethod)) {
                resultCode = 1;
                break;
            }
        }

        std::vector<float> packed(kTotalWeights);
        int off = 0;
        std::memcpy(packed.data() + off, ctx.pw, sizeof(ctx.pw)); off += kPwSize;
        std::memcpy(packed.data() + off, ctx.pb, sizeof(ctx.pb)); off += kProjDim;
        std::memcpy(packed.data() + off, ctx.w1, sizeof(ctx.w1)); off += kW1Size;
        std::memcpy(packed.data() + off, ctx.b1, sizeof(ctx.b1)); off += kHiddenDim;
        std::memcpy(packed.data() + off, ctx.w2, sizeof(ctx.w2)); off += kHiddenDim;
        packed[off] = ctx.b2;
        env->SetFloatArrayRegion(jOutWeights, 0, kTotalWeights, packed.data());
    } while (false);

    env->ReleaseByteArrayElements(jNegPackBytes, rawNeg, JNI_ABORT);
    return resultCode;
}

} // namespace

extern "C" JNIEXPORT jint JNICALL
Java_jp_nuits_echomuse_customwake_NativeWakeTrainer_nativeTrainSingleHead(
    JNIEnv* env,
    jclass /*clazz*/,
    jint seed,
    jbyteArray jNegPackBytes,
    jintArray jTrainClipStarts,
    jintArray jTrainClipSteps,
    jfloatArray jNormLut,
    jfloatArray jSpeakerWindows,
    jintArray jSpeakerWinCounts,
    jfloatArray jCorePos,
    jint coreCount,
    jint alignedSpeechEnd,
    jfloatArray jBgFrame,
    jfloatArray jLocalClips,
    jintArray jLocalClipOffsets,
    jintArray jLocalClipSteps,
    jint hhClipCount,
    jint talkClipCount,
    jint simClipCount,
    jint posTarget,
    jint stage1Epochs,
    jint stage2Epochs,
    jint stage3Epochs,
    jfloatArray jOutWeights,
    jintArray jCancelFlag,
    jobject progressCallback
) {
    return runNativeTrainHead(
        env, seed, jNegPackBytes, jTrainClipStarts, jTrainClipSteps,
        jNormLut, nullptr, nullptr,
        jSpeakerWindows, jSpeakerWinCounts, jCorePos, coreCount, alignedSpeechEnd, jBgFrame,
        jLocalClips, jLocalClipOffsets, jLocalClipSteps, hhClipCount, talkClipCount, simClipCount,
        posTarget, stage1Epochs, stage2Epochs, stage3Epochs,
        nullptr, jOutWeights, jCancelFlag, progressCallback
    );
}

extern "C" JNIEXPORT jint JNICALL
Java_jp_nuits_echomuse_customwake_NativeWakeTrainer_nativeTrainHead(
    JNIEnv* env,
    jclass /*clazz*/,
    jint seed,
    jbyteArray jNegPackBytes,
    jintArray jTrainClipStarts,
    jintArray jTrainClipSteps,
    jfloatArray jNormBias,
    jfloatArray jNormScale,
    jfloatArray jSpeakerWindows,
    jintArray jSpeakerWinCounts,
    jfloatArray jCorePos,
    jint coreCount,
    jint alignedSpeechEnd,
    jfloatArray jBgFrame,
    jfloatArray jLocalClips,
    jintArray jLocalClipOffsets,
    jintArray jLocalClipSteps,
    jint hhClipCount,
    jint talkClipCount,
    jint simClipCount,
    jint posTarget,
    jint stage1Epochs,
    jint stage2Epochs,
    jint stage3Epochs,
    jfloatArray jInitWeights,
    jfloatArray jOutWeights,
    jintArray jCancelFlag,
    jobject progressCallback
) {
    return runNativeTrainHead(
        env, seed, jNegPackBytes, jTrainClipStarts, jTrainClipSteps,
        nullptr, jNormBias, jNormScale,
        jSpeakerWindows, jSpeakerWinCounts, jCorePos, coreCount, alignedSpeechEnd, jBgFrame,
        jLocalClips, jLocalClipOffsets, jLocalClipSteps, hhClipCount, talkClipCount, simClipCount,
        posTarget, stage1Epochs, stage2Epochs, stage3Epochs,
        jInitWeights, jOutWeights, jCancelFlag, progressCallback
    );
}

extern "C" JNIEXPORT jint JNICALL
Java_jp_nuits_echomuse_customwake_NativeWakeTrainer_nativeScoreValPack(
    JNIEnv* env,
    jclass /*clazz*/,
    jbyteArray jNegPackBytes,
    jintArray jValClipStarts,
    jintArray jValClipSteps,
    jfloatArray jNormLut,
    jfloatArray jWeights,
    jfloatArray jOutScores
) {
    if (env->GetArrayLength(jWeights) < kTotalWeights) return -1;
    int valCount = env->GetArrayLength(jValClipStarts);
    if (env->GetArrayLength(jOutScores) < valCount) return -1;

    jbyte* rawNeg = env->GetByteArrayElements(jNegPackBytes, nullptr);
    if (!rawNeg) return -2;

    std::vector<int32_t> valStarts(valCount);
    std::vector<int32_t> valSteps(valCount);
    if (valCount > 0) {
        env->GetIntArrayRegion(jValClipStarts, 0, valCount, valStarts.data());
        env->GetIntArrayRegion(jValClipSteps, 0, valCount, valSteps.data());
    }
    std::vector<float> lut(kChannels * 256);
    env->GetFloatArrayRegion(jNormLut, 0, kChannels * 256, lut.data());
    alignas(32) float normBias[kChannels];
    alignas(32) float normScale[kChannels];
    extractAffineFromLut(lut.data(), normBias, normScale);

    std::vector<float> w(kTotalWeights);
    env->GetFloatArrayRegion(jWeights, 0, kTotalWeights, w.data());

    const float* pw = w.data();
    const float* pb = pw + kPwSize;
    const float* w1 = pb + kProjDim;
    const float* b1 = w1 + kW1Size;
    const float* w2 = b1 + kHiddenDim;
    float b2 = w2[kHiddenDim];

    alignas(32) float pwFused[kPwSize];
    alignas(32) float pbFused[kProjDim];
    prepareFusedQuantProjection(normBias, normScale, pw, pb, pwFused, pbFused);

    int maxSteps = kSteps;
    for (int st : valSteps) if (st > maxSteps) maxSteps = st;
    std::vector<float> projBuf(maxSteps * kProjDim);
    std::vector<float> outScores(valCount, 0.0f);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rawNeg);

    for (int vi = 0; vi < valCount; ++vi) {
        int steps = valSteps[vi];
        if (steps < kSteps) continue;
        projectQuantizedFramesFusedBatch(bytes + valStarts[vi], steps, pwFused, pbFused, projBuf.data());
        int numWins = steps - kSteps + 1;
        if (numWins == 1) {
            outScores[vi] = scoreProjected(projBuf.data(), w1, b1, w2, b2);
            continue;
        }
        float prev = 0.0f;
        float best = 0.0f;
        int wi = 0;
        for (; wi + 4 <= numWins; wi += 4) {
            float sc[4];
            scoreProjected4(
                projBuf.data() + (wi + 0) * kProjDim,
                projBuf.data() + (wi + 1) * kProjDim,
                projBuf.data() + (wi + 2) * kProjDim,
                projBuf.data() + (wi + 3) * kProjDim,
                w1, b1, w2, b2, sc);
            for (int b = 0; b < 4; ++b) {
                if (wi + b > 0) best = std::max(best, std::min(prev, sc[b]));
                prev = sc[b];
            }
        }
        for (; wi < numWins; ++wi) {
            float raw = scoreProjected(projBuf.data() + wi * kProjDim, w1, b1, w2, b2);
            if (wi > 0) best = std::max(best, std::min(prev, raw));
            prev = raw;
        }
        outScores[vi] = best;
    }

    if (valCount > 0) {
        env->SetFloatArrayRegion(jOutScores, 0, valCount, outScores.data());
    }
    env->ReleaseByteArrayElements(jNegPackBytes, rawNeg, JNI_ABORT);
    return 0;
}

extern "C" JNIEXPORT jint JNICALL
Java_jp_nuits_echomuse_customwake_NativeWakeTrainer_nativeScoreValPackEnsemble(
    JNIEnv* env,
    jclass /*clazz*/,
    jbyteArray jNegPackBytes,
    jintArray jValClipStarts,
    jintArray jValClipSteps,
    jfloatArray jNormBias,
    jfloatArray jNormScale,
    jfloatArray jPackedHeads,
    jint headCount,
    jfloatArray jOutScores
) {
    if (headCount < 1 || headCount > 8) return -1;
    if (env->GetArrayLength(jPackedHeads) < headCount * kTotalWeights) return -1;
    int valCount = env->GetArrayLength(jValClipStarts);
    if (env->GetArrayLength(jOutScores) < valCount) return -1;

    jbyte* rawNeg = env->GetByteArrayElements(jNegPackBytes, nullptr);
    if (!rawNeg) return -2;

    std::vector<int32_t> valStarts(valCount);
    std::vector<int32_t> valSteps(valCount);
    if (valCount > 0) {
        env->GetIntArrayRegion(jValClipStarts, 0, valCount, valStarts.data());
        env->GetIntArrayRegion(jValClipSteps, 0, valCount, valSteps.data());
    }

    alignas(32) float normBias[kChannels];
    alignas(32) float normScale[kChannels];
    env->GetFloatArrayRegion(jNormBias, 0, kChannels, normBias);
    env->GetFloatArrayRegion(jNormScale, 0, kChannels, normScale);

    std::vector<float> weights(headCount * kTotalWeights);
    env->GetFloatArrayRegion(jPackedHeads, 0, headCount * kTotalWeights, weights.data());

    struct FusedHead {
        alignas(32) float pwFused[kPwSize];
        alignas(32) float pbFused[kProjDim];
        const float* w1;
        const float* b1;
        const float* w2;
        float b2;
    };
    std::vector<FusedHead> heads(headCount);
    for (int h = 0; h < headCount; ++h) {
        const float* base = weights.data() + h * kTotalWeights;
        const float* pw = base;
        const float* pb = pw + kPwSize;
        heads[h].w1 = pb + kProjDim;
        heads[h].b1 = heads[h].w1 + kW1Size;
        heads[h].w2 = heads[h].b1 + kHiddenDim;
        heads[h].b2 = heads[h].w2[kHiddenDim];
        prepareFusedQuantProjection(normBias, normScale, pw, pb, heads[h].pwFused, heads[h].pbFused);
    }

    int maxSteps = kSteps;
    int totalWins = 0;
    std::vector<int> clipWinOffsets(valCount);
    for (int vi = 0; vi < valCount; ++vi) {
        clipWinOffsets[vi] = totalWins;
        int st = valSteps[vi];
        if (st > maxSteps) maxSteps = st;
        if (st >= kSteps) totalWins += (st - kSteps + 1);
    }
    std::vector<float> projBuf(maxSteps * kProjDim);
    std::vector<float> allWinSum(totalWins, 0.0f);
    std::vector<float> allWinMax(totalWins, -1.0f);
    std::vector<float> outScores(valCount, 0.0f);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rawNeg);

    // Head-outer loop across the ENTIRE validation pack keeps each head's 6 KB pwFused + 32 KB w1
    // L1/L2-hot for all clips instead of reloading all 4 heads (152 KB) on every clip.
    for (int h = 0; h < headCount; ++h) {
        const float* pwF = heads[h].pwFused;
        const float* pbF = heads[h].pbFused;
        const float* w1 = heads[h].w1;
        const float* b1 = heads[h].b1;
        const float* w2 = heads[h].w2;
        float b2 = heads[h].b2;
        for (int vi = 0; vi < valCount; ++vi) {
            int steps = valSteps[vi];
            if (steps < kSteps) continue;
            int numWins = steps - kSteps + 1;
            projectQuantizedFramesFusedBatch(bytes + valStarts[vi], steps, pwF, pbF, projBuf.data());
            float* wSum = allWinSum.data() + clipWinOffsets[vi];
            float* wMax = allWinMax.data() + clipWinOffsets[vi];
            int wi = 0;
            for (; wi + 4 <= numWins; wi += 4) {
                float sc[4];
                scoreProjected4(
                    projBuf.data() + (wi + 0) * kProjDim,
                    projBuf.data() + (wi + 1) * kProjDim,
                    projBuf.data() + (wi + 2) * kProjDim,
                    projBuf.data() + (wi + 3) * kProjDim,
                    w1, b1, w2, b2, sc);
                for (int b = 0; b < 4; ++b) {
                    wSum[wi + b] += sc[b];
                    if (sc[b] > wMax[wi + b]) wMax[wi + b] = sc[b];
                }
            }
            for (; wi < numWins; ++wi) {
                float sc = scoreProjected(projBuf.data() + wi * kProjDim, w1, b1, w2, b2);
                wSum[wi] += sc;
                if (sc > wMax[wi]) wMax[wi] = sc;
            }
        }
    }

    float invDenom = (headCount >= 3) ? (1.0f / static_cast<float>(headCount - 1)) : (1.0f / static_cast<float>(headCount));
    for (int vi = 0; vi < valCount; ++vi) {
        int steps = valSteps[vi];
        if (steps < kSteps) continue;
        int numWins = steps - kSteps + 1;
        const float* wSum = allWinSum.data() + clipWinOffsets[vi];
        const float* wMax = allWinMax.data() + clipWinOffsets[vi];
        if (numWins == 1) {
            outScores[vi] = (headCount >= 3) ? ((wSum[0] - wMax[0]) * invDenom) : (wSum[0] * invDenom);
            continue;
        }
        float prev = 0.0f;
        float best = 0.0f;
        for (int wi = 0; wi < numWins; ++wi) {
            float raw = (headCount >= 3) ? ((wSum[wi] - wMax[wi]) * invDenom) : (wSum[wi] * invDenom);
            if (wi > 0) best = std::max(best, std::min(prev, raw));
            prev = raw;
        }
        outScores[vi] = best;
    }

    if (valCount > 0) {
        env->SetFloatArrayRegion(jOutScores, 0, valCount, outScores.data());
    }
    env->ReleaseByteArrayElements(jNegPackBytes, rawNeg, JNI_ABORT);
    return 0;
}
