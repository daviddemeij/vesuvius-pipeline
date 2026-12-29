// PHerc0846B WSM v3, PyTorch 2.5.1. One warp per 48-feature row.
// The lane reduction order follows aten/src/ATen/native/cuda/Reduce.cuh
// in pytorch/pytorch v2.5.1, with float inputs and a unit-stride last axis.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using BF = __nv_bfloat16;
constexpr unsigned mask = 0xffffffffu;
constexpr int warps = 8;
constexpr float epsilon = 9.98377799987793e-7f;  // 1e-6 cast to BF16

__device__ __forceinline__ float rounded(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ BF rotate(float a, float b, float s, float c, bool negate) {
    // Includes negation of the padded +0 on prefix tokens.
    return __float2bfloat16_rn(__fadd_rn(__fmul_rn(a, c), __fmul_rn(b, negate ? -s : s)));
}

__global__ void assemble(const BF* x, const float* sn, const float* cs,
                         const float* qw, const float* kw, BF* q, BF* k, BF* v,
                         int rows, int tokens) {
    const int row = blockIdx.x * warps + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const int head = row / tokens % 10, time = row % tokens;
    const int tile = row / (tokens * 10);
    const int part = blockIdx.y;
    const BF* src = x + (tile * tokens + time) * 1440 + part * 480 + head * 48;
    BF* dst = (part == 0 ? q : part == 1 ? k : v) + row * 64;
    const BF zero = __float2bfloat16_rn(0.f);
    if (part == 2) {
        dst[lane] = src[lane];
        dst[lane + 32] = lane < 16 ? src[lane + 32] : zero;
        return;
    }
    const float* weight = part == 0 ? qw : kw;
    const float lo = __bfloat162float(src[lane]);
    const float hi = lane < 16 ? __bfloat162float(src[lane + 32]) : 0.f;
    float sum = __fadd_rn(__fmul_rn(lo, lo), __fmul_rn(hi, hi));
    // Match the native per-thread sum, then offsets 1, 2, 4, 8 and 16.
    // XOR distributes the same finite sum to every lane.
    #pragma unroll
    for (int step = 1; step <= 16; step *= 2)
        sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, step));
    const float inv = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / 48.f), epsilon));
    const float a = rounded(lo * inv * rounded(weight[lane]));
    const float b = lane < 16 ? rounded(hi * inv * rounded(weight[lane + 32])) : 0.f;
    // Rotate by 24 columns, with the last 16 columns held in a second register.
    const float l = __shfl_sync(mask, a, lane < 24 ? (lane + 24) & 31 : lane - 24);
    const float h = __shfl_sync(mask, b, (lane + 24) & 31);
    const float upper = __shfl_sync(mask, a, (lane + 8) & 31);
    const float lower = lane >= 8 && lane < 24 ? h : l;
    const bool prefix = time < 5;
    const int angle = (head * (tokens - 5) + time - 5) * 48 + lane;
    dst[lane] = rotate(a, lower, prefix ? 0.f : sn[angle],
                        prefix ? 1.f : cs[angle], lane < 24);
    dst[lane + 32] = lane < 16 ?
        rotate(b, upper, prefix ? 0.f : sn[angle + 32],
               prefix ? 1.f : cs[angle + 32], false) : zero;
}
}

extern "C" int run_wsm2(const BF* x, const float* s, const float* c,
                        const float* qw, const float* kw, BF* q, BF* k, BF* v,
                        int batch, int tokens, cudaStream_t stream) {
    const int rows = batch * tokens * 10;
    assemble<<<dim3((rows + warps - 1) / warps, 3), dim3(32, warps), 0, stream>>>(
        x, s, c, qw, kw, q, k, v, rows, tokens);
    return cudaGetLastError();
}
