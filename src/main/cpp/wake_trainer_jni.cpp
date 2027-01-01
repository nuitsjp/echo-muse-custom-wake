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
#else
#define USE_NEON 0
#endif

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define USE_SSE 1
#else
#define USE_SSE 0
#endif

namespace {

constexpr int kChannels = 96;
constexpr int kSteps = 16;
constexpr int kInputs = kSteps * kChannels;       // 1536
constexpr int kProjDim = 16;
constexpr int kProjInputs = kSteps * kProjDim;    // 256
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
constexpr int kMicroBatch = 8; // Processes 8 samples per w1/gW1 sweep -> 8x less L2/DDR traffic on Cortex-A53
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
        vst1q_f32(dst + c, vmlaq_f32(vld1q_f32(normBias + c), f0, vld1q_f32(normScale + c)));
        vst1q_f32(dst + c + 4, vmlaq_f32(vld1q_f32(normBias + c + 4), f1, vld1q_f32(normScale + c + 4)));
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
        p0 = vmlaq_f32(p0, vx, vld1q_f32(w + 0));
        p1 = vmlaq_f32(p1, vx, vld1q_f32(w + 4));
        p2 = vmlaq_f32(p2, vx, vld1q_f32(w + 8));
        p3 = vmlaq_f32(p3, vx, vld1q_f32(w + 12));
        w += kProjDim;
    }
    float32x4_t zero = vdupq_n_f32(0.0f);
    vst1q_f32(dst + 0, vmaxq_f32(p0, zero));
    vst1q_f32(dst + 4, vmaxq_f32(p1, zero));
    vst1q_f32(dst + 8, vmaxq_f32(p2, zero));
    vst1q_f32(dst + 12, vmaxq_f32(p3, zero));
#elif USE_SSE
    __m128 p0 = _mm_loadu_ps(pb + 0);
    __m128 p1 = _mm_loadu_ps(pb + 4);
    __m128 p2 = _mm_loadu_ps(pb + 8);
    __m128 p3 = _mm_loadu_ps(pb + 12);
    const float* w = pw;
    for (int c = 0; c < kChannels; ++c) {
        __m128 vx = _mm_set1_ps(src[c]);
        p0 = _mm_add_ps(p0, _mm_mul_ps(vx, _mm_loadu_ps(w + 0)));
        p1 = _mm_add_ps(p1, _mm_mul_ps(vx, _mm_loadu_ps(w + 4)));
        p2 = _mm_add_ps(p2, _mm_mul_ps(vx, _mm_loadu_ps(w + 8)));
        p3 = _mm_add_ps(p3, _mm_mul_ps(vx, _mm_loadu_ps(w + 12)));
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

// Pre-fuses channel affine normalization (normBias, normScale) into (pw, pb) once per scan,
// eliminating the 384-byte intermediate tmp[96] buffer and 192 per-frame affine FP operations.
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
    for (int c = 0; c < kChannels; c += 8) {
        uint8x8_t u8 = vld1_u8(src + c);
        uint16x8_t u16 = vmovl_u8(u8);
        float32x4_t fLo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
        float32x4_t fHi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));

        float32x2_t lo01 = vget_low_f32(fLo);
        float32x2_t lo23 = vget_high_f32(fLo);
        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 0), lo01, 0);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 4), lo01, 0);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 8), lo01, 0);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 12), lo01, 0);

        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 16), lo01, 1);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 20), lo01, 1);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 24), lo01, 1);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 28), lo01, 1);

        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 32), lo23, 0);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 36), lo23, 0);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 40), lo23, 0);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 44), lo23, 0);

        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 48), lo23, 1);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 52), lo23, 1);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 56), lo23, 1);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 60), lo23, 1);

        float32x2_t hi01 = vget_low_f32(fHi);
        float32x2_t hi23 = vget_high_f32(fHi);
        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 64), hi01, 0);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 68), hi01, 0);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 72), hi01, 0);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 76), hi01, 0);

        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 80), hi01, 1);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 84), hi01, 1);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 88), hi01, 1);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 92), hi01, 1);

        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 96), hi23, 0);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 100), hi23, 0);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 104), hi23, 0);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 108), hi23, 0);

        p0 = vmlaq_lane_f32(p0, vld1q_f32(w + 112), hi23, 1);
        p1 = vmlaq_lane_f32(p1, vld1q_f32(w + 116), hi23, 1);
        p2 = vmlaq_lane_f32(p2, vld1q_f32(w + 120), hi23, 1);
        p3 = vmlaq_lane_f32(p3, vld1q_f32(w + 124), hi23, 1);
        w += 128;
    }
    float32x4_t zero = vdupq_n_f32(0.0f);
    vst1q_f32(dst + 0, vmaxq_f32(p0, zero));
    vst1q_f32(dst + 4, vmaxq_f32(p1, zero));
    vst1q_f32(dst + 8, vmaxq_f32(p2, zero));
    vst1q_f32(dst + 12, vmaxq_f32(p3, zero));
#elif USE_SSE
    __m128 p0 = _mm_load_ps(pbFused + 0);
    __m128 p1 = _mm_load_ps(pbFused + 4);
    __m128 p2 = _mm_load_ps(pbFused + 8);
    __m128 p3 = _mm_load_ps(pbFused + 12);
    const float* w = pwFused;
    for (int c = 0; c < kChannels; ++c) {
        __m128 vx = _mm_set1_ps(static_cast<float>(src[c]));
        p0 = _mm_add_ps(p0, _mm_mul_ps(vx, _mm_load_ps(w + 0)));
        p1 = _mm_add_ps(p1, _mm_mul_ps(vx, _mm_load_ps(w + 4)));
        p2 = _mm_add_ps(p2, _mm_mul_ps(vx, _mm_load_ps(w + 8)));
        p3 = _mm_add_ps(p3, _mm_mul_ps(vx, _mm_load_ps(w + 12)));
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

static inline float scoreProjected(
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
        h0 = vmlaq_f32(h0, vp, vld1q_f32(w + 0));
        h1 = vmlaq_f32(h1, vp, vld1q_f32(w + 4));
        h2 = vmlaq_f32(h2, vp, vld1q_f32(w + 8));
        h3 = vmlaq_f32(h3, vp, vld1q_f32(w + 12));
        h4 = vmlaq_f32(h4, vp, vld1q_f32(w + 16));
        h5 = vmlaq_f32(h5, vp, vld1q_f32(w + 20));
        h6 = vmlaq_f32(h6, vp, vld1q_f32(w + 24));
        h7 = vmlaq_f32(h7, vp, vld1q_f32(w + 28));
    }
    float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t acc = vmulq_f32(vmaxq_f32(h0, zero), vld1q_f32(w2 + 0));
    acc = vmlaq_f32(acc, vmaxq_f32(h1, zero), vld1q_f32(w2 + 4));
    acc = vmlaq_f32(acc, vmaxq_f32(h2, zero), vld1q_f32(w2 + 8));
    acc = vmlaq_f32(acc, vmaxq_f32(h3, zero), vld1q_f32(w2 + 12));
    acc = vmlaq_f32(acc, vmaxq_f32(h4, zero), vld1q_f32(w2 + 16));
    acc = vmlaq_f32(acc, vmaxq_f32(h5, zero), vld1q_f32(w2 + 20));
    acc = vmlaq_f32(acc, vmaxq_f32(h6, zero), vld1q_f32(w2 + 24));
    acc = vmlaq_f32(acc, vmaxq_f32(h7, zero), vld1q_f32(w2 + 28));
    return fastSigmoid(b2 + hsum4(acc));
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

struct TrainerContext {
    const uint8_t* negBytes;
    const int32_t* trainStarts;
    const int32_t* trainSteps;
    int trainClipCount;
    alignas(16) float normBias[kChannels];
    alignas(16) float normScale[kChannels];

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

    alignas(16) float pw[kPwSize];
    alignas(16) float pb[kProjDim];
    alignas(16) float w1[kW1Size];
    alignas(16) float b1[kHiddenDim];
    alignas(16) float w2[kHiddenDim];
    float b2 = -1.5f;

    alignas(16) float pwFused[kPwSize];
    alignas(16) float pbFused[kProjDim];

    alignas(16) float mPw[kPwSize]{};
    alignas(16) float vPw[kPwSize]{};
    alignas(16) float mPb[kProjDim]{};
    alignas(16) float vPb[kProjDim]{};
    alignas(16) float mW1[kW1Size]{};
    alignas(16) float vW1[kW1Size]{};
    alignas(16) float mB1[kHiddenDim]{};
    alignas(16) float vB1[kHiddenDim]{};
    alignas(16) float mW2[kHiddenDim]{};
    alignas(16) float vW2[kHiddenDim]{};
    float mB2 = 0.0f;
    float vB2 = 0.0f;
    int adamStep = 0;

    alignas(16) float gPw[kPwSize];
    alignas(16) float gPb[kProjDim];
    alignas(16) float gW1[kW1Size];
    alignas(16) float gB1[kHiddenDim];
    alignas(16) float gW2[kHiddenDim];
    float gB2 = 0.0f;

    alignas(16) float mbX[kMicroBatch][kInputs];
    alignas(16) float mbProj[kMicroBatch][kProjInputs];
    alignas(16) float mbProjMask[kMicroBatch][kProjInputs];
    alignas(16) float mbHid[kMicroBatch][kHiddenDim];
    alignas(16) float mbHidMask[kMicroBatch][kHiddenDim];
    alignas(16) float mbDPreHid[kMicroBatch][kHiddenDim];
    alignas(16) float mbDProj[kMicroBatch][kProjInputs];
    int mbKeptCh[kMicroBatch][kChannels];
    int mbNKept[kMicroBatch];
    float mbTarget[kMicroBatch];
    uint8_t mbAnyHid[kMicroBatch];

    alignas(16) float tmpBg[kInputs];
    alignas(16) float tmpAux[kInputs];
    std::vector<float> clipProjBuf;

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

    void materializePositive(int speakerIdx, float* __restrict dst) {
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
        uint32_t ns = rng.state;

        if (stretch) {
            float center = (kSteps - 1) * 0.5f;
#if USE_NEON
            float32x4_t vWB = vdupq_n_f32(wB);
            float32x4_t vWG = vdupq_n_f32(wBg);
            float32x4_t vNS = vdupq_n_f32(nScale);
            for (int s = 0; s < kSteps; ++s) {
                float src = center + (s - center) * rate;
                int dstOff = s * kChannels;
                if (src < 0.0f || src > static_cast<float>(kSteps - 1)) {
                    float32x4_t vWA = vdupq_n_f32(wA);
                    for (int c = 0; c < kChannels; c += 4) {
                        float32x4_t v = vmlaq_f32(vmulq_f32(vld1q_f32(bgFrame + c), vWA), vld1q_f32(b + dstOff + c), vWB);
                        if (hasBg) v = vmlaq_f32(v, vld1q_f32(tmpBg + dstOff + c), vWG);
                        int32_t lanes[4];
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[0] = static_cast<int32_t>(ns);
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[1] = static_cast<int32_t>(ns);
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[2] = static_cast<int32_t>(ns);
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[3] = static_cast<int32_t>(ns);
                        vst1q_f32(dst + dstOff + c, vmlaq_f32(v, vcvtq_f32_s32(vld1q_s32(lanes)), vNS));
                    }
                } else {
                    int lo = static_cast<int>(std::floor(src));
                    int hi = std::min(kSteps - 1, lo + 1);
                    float alpha = src - static_cast<float>(lo);
                    float32x4_t vLo = vdupq_n_f32((1.0f - alpha) * wA);
                    float32x4_t vHi = vdupq_n_f32(alpha * wA);
                    const float* aLo = a + lo * kChannels;
                    const float* aHi = a + hi * kChannels;
                    for (int c = 0; c < kChannels; c += 4) {
                        float32x4_t v = vmlaq_f32(vmulq_f32(vld1q_f32(aLo + c), vLo), vld1q_f32(aHi + c), vHi);
                        v = vmlaq_f32(v, vld1q_f32(b + dstOff + c), vWB);
                        if (hasBg) v = vmlaq_f32(v, vld1q_f32(tmpBg + dstOff + c), vWG);
                        int32_t lanes[4];
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[0] = static_cast<int32_t>(ns);
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[1] = static_cast<int32_t>(ns);
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[2] = static_cast<int32_t>(ns);
                        ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[3] = static_cast<int32_t>(ns);
                        vst1q_f32(dst + dstOff + c, vmlaq_f32(v, vcvtq_f32_s32(vld1q_s32(lanes)), vNS));
                    }
                }
            }
#else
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
#endif
        } else {
#if USE_NEON
            float32x4_t vWA = vdupq_n_f32(wA);
            float32x4_t vWB = vdupq_n_f32(wB);
            float32x4_t vWG = vdupq_n_f32(wBg);
            float32x4_t vNS = vdupq_n_f32(nScale);
            for (int i = 0; i < kInputs; i += 4) {
                float32x4_t v = vmlaq_f32(vmulq_f32(vld1q_f32(a + i), vWA), vld1q_f32(b + i), vWB);
                if (hasBg) v = vmlaq_f32(v, vld1q_f32(tmpBg + i), vWG);
                int32_t lanes[4];
                ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[0] = static_cast<int32_t>(ns);
                ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[1] = static_cast<int32_t>(ns);
                ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[2] = static_cast<int32_t>(ns);
                ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5; lanes[3] = static_cast<int32_t>(ns);
                vst1q_f32(dst + i, vmlaq_f32(v, vcvtq_f32_s32(vld1q_s32(lanes)), vNS));
            }
#else
            for (int i = 0; i < kInputs; ++i) {
                float v = a[i] * wA + b[i] * wB + (hasBg ? tmpBg[i] * wBg : 0.0f);
                ns ^= ns << 13; ns ^= ns >> 17; ns ^= ns << 5;
                dst[i] = v + static_cast<float>(static_cast<int32_t>(ns)) * nScale;
            }
#endif
        }
        rng.state = ns;

        if (!speechTailHandles.empty() && rng.nextFloat() < 0.30f) {
            // One-breath command: preserve full wake trajectory including final syllable and append trailing speech at steps 13..15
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

    void trainMicroBatch(int mCount, float invBatch) {
        constexpr float invKeepIn = 1.0f / (1.0f - kInputDropout);
        constexpr float invKeepProj = 1.0f / (1.0f - kProjDropout);
        constexpr float invKeepHid = 1.0f / (1.0f - kHiddenDropout);

        for (int m = 0; m < mCount; ++m) {
            int nKept = 0;
            int* kept = mbKeptCh[m];
            for (int c = 0; c < kChannels; ++c) {
                if ((dropRng.nextU32() >> 8) >= kInputDropoutInt) kept[nKept++] = c;
            }
            mbNKept[m] = nKept;
            const float* xMat = mbX[m];
            float* pMat = mbProj[m];
            float* pmMat = mbProjMask[m];

            for (int s = 0; s < kSteps; ++s) {
                const float* xRow = xMat + s * kChannels;
                float* pRow = pMat + s * kProjDim;
                float* pmRow = pmMat + s * kProjDim;
#if USE_NEON
                float32x4_t p0 = vld1q_f32(pb + 0);
                float32x4_t p1 = vld1q_f32(pb + 4);
                float32x4_t p2 = vld1q_f32(pb + 8);
                float32x4_t p3 = vld1q_f32(pb + 12);
                for (int ki = 0; ki < nKept; ++ki) {
                    int c = kept[ki];
                    float32x4_t vx = vdupq_n_f32(xRow[c] * invKeepIn);
                    const float* w = pw + c * kProjDim;
                    p0 = vmlaq_f32(p0, vx, vld1q_f32(w + 0));
                    p1 = vmlaq_f32(p1, vx, vld1q_f32(w + 4));
                    p2 = vmlaq_f32(p2, vx, vld1q_f32(w + 8));
                    p3 = vmlaq_f32(p3, vx, vld1q_f32(w + 12));
                }
                vst1q_f32(pRow + 0, p0);
                vst1q_f32(pRow + 4, p1);
                vst1q_f32(pRow + 8, p2);
                vst1q_f32(pRow + 12, p3);
#elif USE_SSE
                __m128 p0 = _mm_load_ps(pb + 0);
                __m128 p1 = _mm_load_ps(pb + 4);
                __m128 p2 = _mm_load_ps(pb + 8);
                __m128 p3 = _mm_load_ps(pb + 12);
                for (int ki = 0; ki < nKept; ++ki) {
                    int c = kept[ki];
                    __m128 vx = _mm_set1_ps(xRow[c] * invKeepIn);
                    const float* w = pw + c * kProjDim;
                    p0 = _mm_add_ps(p0, _mm_mul_ps(vx, _mm_load_ps(w + 0)));
                    p1 = _mm_add_ps(p1, _mm_mul_ps(vx, _mm_load_ps(w + 4)));
                    p2 = _mm_add_ps(p2, _mm_mul_ps(vx, _mm_load_ps(w + 8)));
                    p3 = _mm_add_ps(p3, _mm_mul_ps(vx, _mm_load_ps(w + 12)));
                }
                _mm_store_ps(pRow + 0, p0);
                _mm_store_ps(pRow + 4, p1);
                _mm_store_ps(pRow + 8, p2);
                _mm_store_ps(pRow + 12, p3);
#else
                std::memcpy(pRow, pb, kProjDim * sizeof(float));
                for (int ki = 0; ki < nKept; ++ki) {
                    int c = kept[ki];
                    float xv = xRow[c] * invKeepIn;
                    const float* w = pw + c * kProjDim;
                    for (int k = 0; k < kProjDim; ++k) pRow[k] += xv * w[k];
                }
#endif
                for (int k = 0; k < kProjDim; ++k) {
                    float v = pRow[k];
                    if (v <= 0.0f || (dropRng.nextU32() >> 8) < kProjDropoutInt) {
                        pRow[k] = 0.0f;
                        pmRow[k] = 0.0f;
                    } else {
                        pRow[k] = v * invKeepProj;
                        pmRow[k] = invKeepProj;
                    }
                }
            }
            std::memcpy(mbHid[m], b1, kHiddenDim * sizeof(float));
        }

        for (int i = 0; i < kProjInputs; ++i) {
            const float* w = w1 + i * kHiddenDim;
#if USE_NEON
            bool anyNonZero = false;
            for (int m = 0; m < mCount; ++m) {
                if (mbProj[m][i] != 0.0f) { anyNonZero = true; break; }
            }
            if (!anyNonZero) continue;
            float32x4_t w0 = vld1q_f32(w + 0), w1v = vld1q_f32(w + 4);
            float32x4_t w2v = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
            float32x4_t w4 = vld1q_f32(w + 16), w5 = vld1q_f32(w + 20);
            float32x4_t w6 = vld1q_f32(w + 24), w7 = vld1q_f32(w + 28);
            for (int m = 0; m < mCount; ++m) {
                float pv = mbProj[m][i];
                if (pv == 0.0f) continue;
                float32x4_t vp = vdupq_n_f32(pv);
                float* h = mbHid[m];
                vst1q_f32(h + 0, vmlaq_f32(vld1q_f32(h + 0), vp, w0));
                vst1q_f32(h + 4, vmlaq_f32(vld1q_f32(h + 4), vp, w1v));
                vst1q_f32(h + 8, vmlaq_f32(vld1q_f32(h + 8), vp, w2v));
                vst1q_f32(h + 12, vmlaq_f32(vld1q_f32(h + 12), vp, w3));
                vst1q_f32(h + 16, vmlaq_f32(vld1q_f32(h + 16), vp, w4));
                vst1q_f32(h + 20, vmlaq_f32(vld1q_f32(h + 20), vp, w5));
                vst1q_f32(h + 24, vmlaq_f32(vld1q_f32(h + 24), vp, w6));
                vst1q_f32(h + 28, vmlaq_f32(vld1q_f32(h + 28), vp, w7));
            }
#else
            for (int m = 0; m < mCount; ++m) {
                float pv = mbProj[m][i];
                if (pv == 0.0f) continue;
                float* h = mbHid[m];
                for (int j = 0; j < kHiddenDim; ++j) h[j] += pv * w[j];
            }
#endif
        }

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
        if (!anyMicroActive) return;

        for (int i = 0; i < kProjInputs; ++i) {
            bool anyActive = false;
            for (int m = 0; m < mCount; ++m) {
                if (mbAnyHid[m] && mbProj[m][i] != 0.0f) {
                    anyActive = true;
                } else {
                    mbDProj[m][i] = 0.0f;
                }
            }
            if (!anyActive) continue;
            const float* w = w1 + i * kHiddenDim;
            float* gw = gW1 + i * kHiddenDim;
#if USE_NEON
            float32x4_t w0 = vld1q_f32(w + 0), w1v = vld1q_f32(w + 4);
            float32x4_t w2v = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
            float32x4_t w4 = vld1q_f32(w + 16), w5 = vld1q_f32(w + 20);
            float32x4_t w6 = vld1q_f32(w + 24), w7 = vld1q_f32(w + 28);

            float32x4_t g0 = vld1q_f32(gw + 0), g1 = vld1q_f32(gw + 4);
            float32x4_t g2 = vld1q_f32(gw + 8), g3 = vld1q_f32(gw + 12);
            float32x4_t g4 = vld1q_f32(gw + 16), g5 = vld1q_f32(gw + 20);
            float32x4_t g6 = vld1q_f32(gw + 24), g7 = vld1q_f32(gw + 28);

            for (int m = 0; m < mCount; ++m) {
                if (!mbAnyHid[m]) continue;
                float pv = mbProj[m][i];
                if (pv == 0.0f) continue;
                const float* dh = mbDPreHid[m];
                float32x4_t dh0 = vld1q_f32(dh + 0), dh1 = vld1q_f32(dh + 4);
                float32x4_t dh2 = vld1q_f32(dh + 8), dh3 = vld1q_f32(dh + 12);
                float32x4_t dh4 = vld1q_f32(dh + 16), dh5 = vld1q_f32(dh + 20);
                float32x4_t dh6 = vld1q_f32(dh + 24), dh7 = vld1q_f32(dh + 28);
                float32x4_t vp = vdupq_n_f32(pv);

                g0 = vmlaq_f32(g0, vp, dh0); g1 = vmlaq_f32(g1, vp, dh1);
                g2 = vmlaq_f32(g2, vp, dh2); g3 = vmlaq_f32(g3, vp, dh3);
                g4 = vmlaq_f32(g4, vp, dh4); g5 = vmlaq_f32(g5, vp, dh5);
                g6 = vmlaq_f32(g6, vp, dh6); g7 = vmlaq_f32(g7, vp, dh7);

                float32x4_t acc = vmulq_f32(w0, dh0);
                acc = vmlaq_f32(acc, w1v, dh1);
                acc = vmlaq_f32(acc, w2v, dh2);
                acc = vmlaq_f32(acc, w3, dh3);
                acc = vmlaq_f32(acc, w4, dh4);
                acc = vmlaq_f32(acc, w5, dh5);
                acc = vmlaq_f32(acc, w6, dh6);
                acc = vmlaq_f32(acc, w7, dh7);
                mbDProj[m][i] = hsum4(acc) * mbProjMask[m][i];
            }

            vst1q_f32(gw + 0, g0); vst1q_f32(gw + 4, g1);
            vst1q_f32(gw + 8, g2); vst1q_f32(gw + 12, g3);
            vst1q_f32(gw + 16, g4); vst1q_f32(gw + 20, g5);
            vst1q_f32(gw + 24, g6); vst1q_f32(gw + 28, g7);
#else
            for (int m = 0; m < mCount; ++m) {
                if (!mbAnyHid[m]) continue;
                float pv = mbProj[m][i];
                if (pv == 0.0f) continue;
                const float* dh = mbDPreHid[m];
                float dp = 0.0f;
                for (int j = 0; j < kHiddenDim; ++j) {
                    gw[j] += pv * dh[j];
                    dp += w[j] * dh[j];
                }
                mbDProj[m][i] = dp * mbProjMask[m][i];
            }
#endif
        }

        for (int m = 0; m < mCount; ++m) {
            if (!mbAnyHid[m]) continue;
            const float* dpMat = mbDProj[m];
            const float* xMat = mbX[m];
            const int* kept = mbKeptCh[m];
            int nKept = mbNKept[m];
#if USE_NEON
            float32x4_t pb0 = vld1q_f32(gPb + 0), pb1 = vld1q_f32(gPb + 4);
            float32x4_t pb2 = vld1q_f32(gPb + 8), pb3 = vld1q_f32(gPb + 12);
            int activeSteps[kSteps];
            int nActSteps = 0;
            for (int s = 0; s < kSteps; ++s) {
                const float* dpRow = dpMat + s * kProjDim;
                pb0 = vaddq_f32(pb0, vld1q_f32(dpRow + 0));
                pb1 = vaddq_f32(pb1, vld1q_f32(dpRow + 4));
                pb2 = vaddq_f32(pb2, vld1q_f32(dpRow + 8));
                pb3 = vaddq_f32(pb3, vld1q_f32(dpRow + 12));
                bool any = false;
                for (int k = 0; k < kProjDim; ++k) {
                    if (dpRow[k] != 0.0f) { any = true; break; }
                }
                if (any) activeSteps[nActSteps++] = s;
            }
            vst1q_f32(gPb + 0, pb0); vst1q_f32(gPb + 4, pb1);
            vst1q_f32(gPb + 8, pb2); vst1q_f32(gPb + 12, pb3);
            if (nActSteps == 0) continue;

            for (int ki = 0; ki < nKept; ++ki) {
                int c = kept[ki];
                float* gw = gPw + c * kProjDim;
                float32x4_t g0 = vld1q_f32(gw + 0), g1 = vld1q_f32(gw + 4);
                float32x4_t g2 = vld1q_f32(gw + 8), g3 = vld1q_f32(gw + 12);
                for (int si = 0; si < nActSteps; ++si) {
                    int s = activeSteps[si];
                    float32x4_t vx = vdupq_n_f32(xMat[s * kChannels + c] * invKeepIn);
                    const float* dpRow = dpMat + s * kProjDim;
                    g0 = vmlaq_f32(g0, vx, vld1q_f32(dpRow + 0));
                    g1 = vmlaq_f32(g1, vx, vld1q_f32(dpRow + 4));
                    g2 = vmlaq_f32(g2, vx, vld1q_f32(dpRow + 8));
                    g3 = vmlaq_f32(g3, vx, vld1q_f32(dpRow + 12));
                }
                vst1q_f32(gw + 0, g0); vst1q_f32(gw + 4, g1);
                vst1q_f32(gw + 8, g2); vst1q_f32(gw + 12, g3);
            }
#else
            for (int s = 0; s < kSteps; ++s) {
                const float* dpRow = dpMat + s * kProjDim;
                for (int k = 0; k < kProjDim; ++k) gPb[k] += dpRow[k];
                const float* xRow = xMat + s * kChannels;
                for (int ki = 0; ki < nKept; ++ki) {
                    int c = kept[ki];
                    float xv = xRow[c] * invKeepIn;
                    float* gw = gPw + c * kProjDim;
                    for (int k = 0; k < kProjDim; ++k) gw[k] += xv * dpRow[k];
                }
            }
#endif
        }
    }

    static inline void adamWUpdate(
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
#if USE_NEON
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
            float32x4_t mi = vmlaq_f32(vmulq_f32(c09, vld1q_f32(m + i)), c01, gi);
            float32x4_t vi = vmlaq_f32(vmulq_f32(c999, vld1q_f32(v + i)), c001, vmulq_f32(gi, gi));
            vst1q_f32(m + i, mi);
            vst1q_f32(v + i, vi);
            float32x4_t pi = vld1q_f32(p + i);
            float32x4_t vhat = vaddq_f32(vmulq_f32(vi, vInvBc2), vTiny);
            float32x4_t rsq = vrsqrteq_f32(vhat);
            rsq = vmulq_f32(rsq, vrsqrtsq_f32(vmulq_f32(vhat, rsq), rsq));
            rsq = vmulq_f32(rsq, vrsqrtsq_f32(vmulq_f32(vhat, rsq), rsq));
            float32x4_t step = vmlaq_f32(vmulq_f32(vmulq_f32(mi, vInvBc1), rsq), vDecay, pi);
            vst1q_f32(p + i, vmlsq_f32(pi, vLr, step));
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
            __m128 mi = _mm_add_ps(_mm_mul_ps(c09, _mm_load_ps(m + i)), _mm_mul_ps(c01, gi));
            __m128 vi = _mm_add_ps(_mm_mul_ps(c999, _mm_load_ps(v + i)), _mm_mul_ps(c001, _mm_mul_ps(gi, gi)));
            _mm_store_ps(m + i, mi);
            _mm_store_ps(v + i, vi);
            __m128 pi = _mm_load_ps(p + i);
            __m128 denom = _mm_add_ps(_mm_sqrt_ps(_mm_mul_ps(vi, vInvBc2)), vEps);
            __m128 step = _mm_add_ps(_mm_div_ps(_mm_mul_ps(mi, vInvBc1), denom), _mm_mul_ps(vDecay, pi));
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

    void stepAdamW(float lr) {
        ++adamStep;
        float invBc1 = 1.0f / (1.0f - std::pow(0.9f, static_cast<float>(adamStep)));
        float invBc2 = 1.0f / (1.0f - std::pow(0.999f, static_cast<float>(adamStep)));
        adamWUpdate(pw, gPw, mPw, vPw, kPwSize, lr, invBc1, invBc2, kWeightDecay);
        adamWUpdate(pb, gPb, mPb, vPb, kProjDim, lr, invBc1, invBc2, 0.0f);
        adamWUpdate(w1, gW1, mW1, vW1, kW1Size, lr, invBc1, invBc2, kWeightDecay);
        adamWUpdate(b1, gB1, mB1, vB1, kHiddenDim, lr, invBc1, invBc2, 0.0f);
        adamWUpdate(w2, gW2, mW2, vW2, kHiddenDim, lr, invBc1, invBc2, kWeightDecay);
        mB2 = 0.9f * mB2 + 0.1f * gB2;
        vB2 = 0.999f * vB2 + 0.001f * gB2 * gB2;
        b2 -= lr * ((mB2 * invBc1) / (std::sqrt(vB2 * invBc2) + 1e-8f));
    }

    std::vector<uint32_t> mineTopHardNegatives(int realQuota, int synthQuota) {
        int realPoolSize = totalNegPoolSize - static_cast<int>(synthSpecs.size());
        TopKHeap realHeap(std::min(realQuota, realPoolSize));
        TopKHeap synthHeap(std::min(synthQuota, static_cast<int>(synthSpecs.size())));
        float* buf = clipProjBuf.data();
        prepareFusedQuantProjection(normBias, normScale, pw, pb, pwFused, pbFused);

        for (int ci = 0; ci < trainClipCount; ++ci) {
            int steps = trainSteps[ci];
            const uint8_t* src = negBytes + trainStarts[ci];
            for (int s = 0; s < steps; ++s) {
                projectQuantizedFrameFused(src + s * kChannels, pwFused, pbFused, buf + s * kProjDim);
            }
            for (int s = 0; s + kSteps <= steps; s += 2) {
                float sc = scoreProjected(buf + s * kProjDim, w1, b1, w2, b2);
                realHeap.offer(packHandle(kKindNegPack, static_cast<uint32_t>(ci), static_cast<uint32_t>(s)), sc);
            }
        }

        for (int ci = 0; ci < localClipCount; ++ci) {
            int steps = localSteps[ci];
            const float* src = localClips + localOffsets[ci];
            for (int s = 0; s < steps; ++s) {
                projectFloatFrame(src + s * kChannels, pw, pb, buf + s * kProjDim);
            }
            for (int s = 0; s + kSteps <= steps; ++s) {
                float sc = scoreProjected(buf + s * kProjDim, w1, b1, w2, b2);
                realHeap.offer(packHandle(kKindLocal, static_cast<uint32_t>(ci), static_cast<uint32_t>(s)), sc);
            }
        }

        int synthN = static_cast<int>(synthSpecs.size());
        for (int si = 0; si < synthN; ++si) {
            uint32_t h = packHandle(kKindSynth, static_cast<uint32_t>(si));
            readHandle(h, mbX[0], tmpAux);
            for (int s = 0; s < kSteps; ++s) {
                projectFloatFrame(mbX[0] + s * kChannels, pw, pb, mbProj[0] + s * kProjDim);
            }
            float sc = scoreProjected(mbProj[0], w1, b1, w2, b2);
            synthHeap.offer(h, sc);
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

    bool fitStage(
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
                float invBatch = 1.0f / static_cast<float>(batchEnd - batchStart);
                std::memset(gPw, 0, sizeof(gPw));
                std::memset(gPb, 0, sizeof(gPb));
                std::memset(gW1, 0, sizeof(gW1));
                std::memset(gB1, 0, sizeof(gB1));
                std::memset(gW2, 0, sizeof(gW2));
                gB2 = 0.0f;

                for (int mbStart = batchStart; mbStart < batchEnd; mbStart += kMicroBatch) {
                    int mCount = std::min(kMicroBatch, batchEnd - mbStart);
                    for (int m = 0; m < mCount; ++m) {
                        int idx = order[mbStart + m];
                        if (idx < posCount) {
                            materializePositive(idx % numSpeakers, mbX[m]);
                            mbTarget[m] = 1.0f;
                        } else {
                            readHandle(negHandles[idx - posCount], mbX[m], tmpAux);
                            mbTarget[m] = 0.0f;
                        }
                    }
                    trainMicroBatch(mCount, invBatch);
                }
                stepAdamW(lr);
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

    float bgFrame[kChannels];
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

    int maxSteps = kSteps;
    for (int i = 0; i < trainClipCount; ++i) {
        int st = trainSteps[i];
        if (st > maxSteps) maxSteps = st;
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

    for (int i = 0; i < localClipCount; ++i) {
        int st = localSteps[i];
        if (st > maxSteps) maxSteps = st;
        auto& targetVec = (i < hhClipCount)
            ? ctx.hhHandles
            : ((i < hhClipCount + talkClipCount) ? ctx.talkHandles : ctx.simHandles);
        for (int s = 0; s + kSteps <= st; ++s) {
            targetVec.push_back(packHandle(kKindLocal, static_cast<uint32_t>(i), static_cast<uint32_t>(s)));
        }
    }
    (void)simClipCount;
    ctx.clipProjBuf.resize(maxSteps * kProjDim);

    int synthCores = std::min(coreCount, kMaxSynthCore);
    const auto& splicePool = !ctx.genHandles.empty() ? ctx.genHandles : ctx.hhHandles;
    const auto& speechPool = !ctx.speechTailHandles.empty() ? ctx.speechTailHandles : splicePool;
    auto pickSuffixSpeech = [&]() -> uint32_t {
        if (!ctx.simHandles.empty() && ctx.rng.nextFloat() < 0.50f) {
            return ctx.simHandles[ctx.rng.nextInt(static_cast<int>(ctx.simHandles.size()))];
        }
        return speechPool[ctx.rng.nextInt(static_cast<int>(speechPool.size()))];
    };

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
    alignas(16) float normBias[kChannels];
    alignas(16) float normScale[kChannels];
    extractAffineFromLut(lut.data(), normBias, normScale);

    std::vector<float> w(kTotalWeights);
    env->GetFloatArrayRegion(jWeights, 0, kTotalWeights, w.data());

    const float* pw = w.data();
    const float* pb = pw + kPwSize;
    const float* w1 = pb + kProjDim;
    const float* b1 = w1 + kW1Size;
    const float* w2 = b1 + kHiddenDim;
    float b2 = w2[kHiddenDim];

    alignas(16) float pwFused[kPwSize];
    alignas(16) float pbFused[kProjDim];
    prepareFusedQuantProjection(normBias, normScale, pw, pb, pwFused, pbFused);

    int maxSteps = kSteps;
    for (int st : valSteps) if (st > maxSteps) maxSteps = st;
    std::vector<float> projBuf(maxSteps * kProjDim);
    std::vector<float> outScores(valCount, 0.0f);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rawNeg);

    for (int vi = 0; vi < valCount; ++vi) {
        int steps = valSteps[vi];
        if (steps < kSteps) continue;
        const uint8_t* src = bytes + valStarts[vi];
        for (int s = 0; s < steps; ++s) {
            projectQuantizedFrameFused(src + s * kChannels, pwFused, pbFused, projBuf.data() + s * kProjDim);
        }
        int numWins = steps - kSteps + 1;
        float prev = 0.0f;
        float best = 0.0f;
        for (int wi = 0; wi < numWins; ++wi) {
            float raw = scoreProjected(projBuf.data() + wi * kProjDim, w1, b1, w2, b2);
            if (numWins == 1) {
                best = raw;
                break;
            }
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

    alignas(16) float normBias[kChannels];
    alignas(16) float normScale[kChannels];
    env->GetFloatArrayRegion(jNormBias, 0, kChannels, normBias);
    env->GetFloatArrayRegion(jNormScale, 0, kChannels, normScale);

    std::vector<float> weights(headCount * kTotalWeights);
    env->GetFloatArrayRegion(jPackedHeads, 0, headCount * kTotalWeights, weights.data());

    struct FusedHead {
        alignas(16) float pwFused[kPwSize];
        alignas(16) float pbFused[kProjDim];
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
    for (int st : valSteps) if (st > maxSteps) maxSteps = st;
    std::vector<float> projBuf(headCount * maxSteps * kProjDim);
    std::vector<float> outScores(valCount, 0.0f);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rawNeg);

    for (int vi = 0; vi < valCount; ++vi) {
        int steps = valSteps[vi];
        if (steps < kSteps) continue;
        const uint8_t* src = bytes + valStarts[vi];
        for (int h = 0; h < headCount; ++h) {
            float* hBuf = projBuf.data() + h * maxSteps * kProjDim;
            for (int s = 0; s < steps; ++s) {
                projectQuantizedFrameFused(src + s * kChannels, heads[h].pwFused, heads[h].pbFused, hBuf + s * kProjDim);
            }
        }
        int numWins = steps - kSteps + 1;
        float prev = 0.0f;
        float best = 0.0f;
        for (int wi = 0; wi < numWins; ++wi) {
            float sum = 0.0f;
            float maxSc = -1.0f;
            for (int h = 0; h < headCount; ++h) {
                const float* hBuf = projBuf.data() + h * maxSteps * kProjDim + wi * kProjDim;
                float sc = scoreProjected(hBuf, heads[h].w1, heads[h].b1, heads[h].w2, heads[h].b2);
                sum += sc;
                if (sc > maxSc) maxSc = sc;
            }
            float raw = (headCount >= 3) ? ((sum - maxSc) / static_cast<float>(headCount - 1)) : (sum / static_cast<float>(headCount));
            if (numWins == 1) {
                best = raw;
                break;
            }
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
