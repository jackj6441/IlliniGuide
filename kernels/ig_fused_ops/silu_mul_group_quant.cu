// Fused SwiGLU activation and FP8 block quantization for NVIDIA Hopper.
//
//   gate, up = x[:d], x[d:]
//   y = silu(gate) * up              (BF16)
//   s = max(|y|) / 448               (one float32 per token and 128 columns)
//   q = fp8_e4m3(y / s)
//
// vLLM 0.19.1 runs this as two kernels on NVIDIA GPUs: the first writes y to
// GPU memory, the second reads it back. y is needed nowhere else, so here it
// only ever exists in registers.
//
// Layout: one warp per 128-element group, 4 elements per thread. A warp can
// reduce the maximum with shuffles alone: no shared memory and no barrier.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {

constexpr int kGroup = 128;
constexpr int kPerThread = 4;
constexpr int kWarp = kGroup / kPerThread;  // 32
constexpr int kGroupsPerBlock = 8;
constexpr float kMaxFp8 = 448.0f;
constexpr float kEps = 1e-10f;

__device__ __forceinline__ float bf16_to_float(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

// The FX graph rounds silu(gate) to BF16 and then y again, but the code that
// Inductor generates for it rounds only y. We round where Inductor does, so
// the results match the compiled engine bit for bit (eager PyTorch differs).
__device__ __forceinline__ float round_to_bf16(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

// Triton's sigmoid, instruction by instruction: exp(x) is ex2.approx of
// x * log2(e), and the division is div.full. expf() and "/" are more exact,
// but they differ in the last bit, which flips a rounding to BF16 or FP8 often
// enough to change what the model writes.
__device__ __forceinline__ float triton_sigmoid(float v) {
  const float power = -v * 1.4426950408889634f;
  float exponential, result;
  asm("ex2.approx.f32 %0, %1;" : "=f"(exponential) : "f"(power));
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(1.0f), "f"(1.0f + exponential));
  return result;
}

__global__ void silu_mul_group_quant_kernel(
    const uint16_t* __restrict__ x,  // [rows, 2 * d], BF16
    uint8_t* __restrict__ q,         // [rows, d], FP8 E4M3
    float* __restrict__ scale,       // [d / 128, rows]: column-major scales
    const int64_t rows, const int d) {
  const int groups_per_row = d / kGroup;
  const int64_t group =
      static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock + threadIdx.x / kWarp;
  if (group >= rows * groups_per_row) return;
  const int lane = threadIdx.x % kWarp;
  const int64_t row = group / groups_per_row;
  const int col = static_cast<int>(group % groups_per_row);

  const uint16_t* gate_row = x + row * 2 * d;
  const int offset = col * kGroup + lane * kPerThread;
  const ushort4 gate = *reinterpret_cast<const ushort4*>(gate_row + offset);
  const ushort4 up = *reinterpret_cast<const ushort4*>(gate_row + d + offset);

  const uint16_t g[4] = {gate.x, gate.y, gate.z, gate.w};
  const uint16_t u[4] = {up.x, up.y, up.z, up.w};
  float y[4];
  float peak = kEps;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = bf16_to_float(g[i]);
    y[i] = round_to_bf16(v * triton_sigmoid(v) * bf16_to_float(u[i]));
    peak = fmaxf(peak, fabsf(y[i]));
  }
#pragma unroll
  for (int step = kWarp / 2; step > 0; step /= 2) {
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
  }

  const float s = peak / kMaxFp8;
  uint8_t bytes[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float clamped = fminf(fmaxf(y[i] / s, -kMaxFp8), kMaxFp8);
    bytes[i] = __nv_fp8_e4m3(clamped).__x;
  }
  *reinterpret_cast<uchar4*>(q + row * d + offset) =
      make_uchar4(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (lane == 0) scale[col * rows + row] = s;
}

}  // namespace

// Plain C interface, so the library does not depend on PyTorch's C++ ABI.
extern "C" int ig_silu_mul_group_quant(const void* x, void* q, void* scale,
                                       int64_t rows, int d, void* stream) {
  if (rows <= 0) return 0;
  if (d <= 0 || d % kGroup != 0) return -1;
  const int64_t groups = rows * (d / kGroup);
  const int64_t blocks = (groups + kGroupsPerBlock - 1) / kGroupsPerBlock;
  silu_mul_group_quant_kernel<<<static_cast<unsigned>(blocks),
                                kGroupsPerBlock * kWarp, 0,
                                static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(x), static_cast<uint8_t*>(q),
      static_cast<float*>(scale), rows, d);
  return static_cast<int>(cudaGetLastError());
}
