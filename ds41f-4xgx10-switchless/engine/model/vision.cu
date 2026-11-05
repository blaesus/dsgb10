// The vision tower (vision.h): weights, the ViT and the aligner over one image, at TP=4. The arithmetic follows
// ref/inference/vision.py in bf16: every linear's output rounded to bf16 once (its bias added in fp32 first),
// RMSNorm and RoPE in fp32, the attention's softmax in fp32 with P rounded to bf16 for the PV product (as the
// reference's scaled_dot_product_attention in flash attention), the residual adds rounded to bf16. The row-split
// linears (wo, w2, the aligner's w2) sum their four partials in fp32 before that rounding: the one deviation.
#include "model/vision.h"

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <unordered_map>

#include "kernels/common.cuh"
#include "model/prefill.h"
#include "weights/safetensors.h"

namespace model::detail {

namespace {

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// One block per patch: rank 0's pixels (h rows of w RGB bytes, in rgb) as the ViT's input row, (x / 255 - 0.5) /
// 0.5 in fp32 rounded to bf16, laid out (channel, y, x) as PatchEmbed's flatten, zero past 588.
__global__ void k_patchify(const uint8_t* rgb, int w, int vw, bf16* pin) {
  const int n = blockIdx.x, ph = n / vw, pw = n % vw;
  for (int j = threadIdx.x; j < kVitPatchKPad; j += blockDim.x) {
    float v = 0.f;
    if (j < kVitPatchK) {
      const int c = j / (kVitPatch * kVitPatch), r = j % (kVitPatch * kVitPatch);
      const int y = ph * kVitPatch + r / kVitPatch, x = pw * kVitPatch + r % kVitPatch;
      const float p = __fdiv_rn((float)rgb[((size_t)y * w + x) * 3 + c], 255.f);
      v = __fdiv_rn(__fsub_rn(p, 0.5f), 0.5f);
    }
    pin[(size_t)n * kVitPatchKPad + j] = __float2bfloat16_rn(v);
  }
}

// out [M][D] = bf16(f + b)
__global__ void k_bias_round(const float* f, const bf16* b, size_t n, int D, bf16* out) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    out[i] = __float2bfloat16_rn(__fadd_rn(f[i], bf(b[i % D])));
}

// x = bf16(x + bf16(f + b)) (b may be null: bf16(f))
__global__ void k_residual(bf16* x, const float* f, const bf16* b, size_t n, int D) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float s = rbf(b ? __fadd_rn(f[i], bf(b[i % D])) : f[i]);
    x[i] = __float2bfloat16_rn(__fadd_rn(bf(x[i]), s));
  }
}

// One block (64 threads) per patch and head: the head's q, k, v from wqkv's fp32 output (f [N][768]: this rank's
// 4 heads of q, then of k, then of v) with their bias, rounded to bf16; q and k rotated by the patch's 2D RoPE
// (vision.py get_vision_cos_sin and apply_rotary: dims 0-15 of each half turn with the row, 16-31 with the
// column); out [3][4][N][64].
__global__ void k_qkv_rope(const float* f, const bf16* b, int N, int vw, bf16* qkv) {
  const int n = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;  // d < 64
  const int ph = n / vw, pw = n % vw;
  __shared__ float a[3][kVitHeadDim];
  for (int part = 0; part < 3; ++part) {
    const int col = part * kVitHeadsPart * kVitHeadDim + hh * kVitHeadDim + d;
    a[part][d] = rbf(__fadd_rn(f[(size_t)n * kVitQkvPart + col], bf(b[col])));
  }
  __syncthreads();
  const int half = kVitHeadDim / 2, i = d % half;  // rope dims 0..31: 16 frequencies for the row, 16 for the column
  const int fi = i % (half / 2);
  const float inv = __fdiv_rn(1.f, powf(kVitRopeTheta, __fdiv_rn((float)(2 * fi), (float)half)));
  const float ang = __fmul_rn((float)(i < half / 2 ? ph : pw), inv);
  const float c = cosf(ang), s = sinf(ang);
  for (int part = 0; part < 3; ++part) {
    float v = a[part][d];
    if (part < 2) {
      const float x1 = a[part][i], x2 = a[part][i + half];
      v = d < half ? __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)) : __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
    }
    qkv[(((size_t)part * kVitHeadsPart + hh) * N + n) * kVitHeadDim + d] = __float2bfloat16_rn(v);
  }
}

__device__ __forceinline__ uint32_t lds32(const bf16* p) { return *reinterpret_cast<const uint32_t*>(p); }

// Full attention of one head over N patches (flash attention, forward): q, k, v [H][N][64] bf16, o [N][H * 64] bf16.
// A block of 4 warps takes 64 queries, each warp 16, and walks the keys in tiles of 64: S = Q K^T on tensor cores,
// the online softmax in fp32 (scale 1/8), P rounded to bf16 for P V. grid (ceil(N / 64), H).
constexpr int kFaRows = 64, kFaLd = kVitHeadDim + 8;  // smem rows padded: conflict-free 32-bit fragment reads
__global__ void __launch_bounds__(128) k_vit_attn(const bf16* q, const bf16* k, const bf16* v, int N, int H, bf16* o) {
  __shared__ __align__(16) bf16 sq[kFaRows * kFaLd], sk[kFaRows * kFaLd], sv[kVitHeadDim * kFaLd];  // sv: [dim][key]
  const int h = blockIdx.y, q0 = blockIdx.x * kFaRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bf16 *qh = q + (size_t)h * N * kVitHeadDim, *kh = k + (size_t)h * N * kVitHeadDim,
             *vh = v + (size_t)h * N * kVitHeadDim;
  const uint4 zero = make_uint4(0, 0, 0, 0);
  for (int i = tid; i < kFaRows * 8; i += 128) {
    const int r = i >> 3, c = (i & 7) * 8;
    *reinterpret_cast<uint4*>(sq + r * kFaLd + c) =
        q0 + r < N ? *reinterpret_cast<const uint4*>(qh + (size_t)(q0 + r) * kVitHeadDim + c) : zero;
  }
  __syncthreads();
  const int r0 = warp * 16;
  uint32_t qa[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qa[kk][0] = lds32(sq + (r0 + g) * kFaLd + kk * 16 + 2 * t);
    qa[kk][1] = lds32(sq + (r0 + g + 8) * kFaLd + kk * 16 + 2 * t);
    qa[kk][2] = lds32(sq + (r0 + g) * kFaLd + kk * 16 + 8 + 2 * t);
    qa[kk][3] = lds32(sq + (r0 + g + 8) * kFaLd + kk * 16 + 8 + 2 * t);
  }
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;  // rows g and g + 8 of the warp's 16
  const float sl2 = 0.125f * 1.4426950408889634f;            // 1/sqrt(64), in log2 units
  for (int k0 = 0; k0 < N; k0 += kFaRows) {
    __syncthreads();  // the tiles before are consumed
    for (int i = tid; i < kFaRows * 8; i += 128) {
      const int r = i >> 3, c = (i & 7) * 8;
      const bool in = k0 + r < N;
      *reinterpret_cast<uint4*>(sk + r * kFaLd + c) =
          in ? *reinterpret_cast<const uint4*>(kh + (size_t)(k0 + r) * kVitHeadDim + c) : zero;
      const uint4 vv = in ? *reinterpret_cast<const uint4*>(vh + (size_t)(k0 + r) * kVitHeadDim + c) : zero;
      const bf16* e = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
      for (int j = 0; j < 8; ++j) sv[(c + j) * kFaLd + r] = e[j];
    }
    __syncthreads();
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t b0 = lds32(sk + (nt * 8 + g) * kFaLd + kk * 16 + 2 * t);
        const uint32_t b1 = lds32(sk + (nt * 8 + g) * kFaLd + kk * 16 + 8 + 2 * t);
        dsk::mma_bf16(s[nt], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
      }
    }
    if (k0 + kFaRows > N) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (k0 + nt * 8 + 2 * t + (e & 1) >= N) s[nt][e] = -INFINITY;
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
      mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    const float c0 = exp2f((m0 - mx0) * sl2), c1 = exp2f((m1 - mx1) * sl2);
    m0 = mx0, m1 = mx1;
    l0 *= c0, l1 *= c1;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] *= c0, acc[i][1] *= c0, acc[i][2] *= c1, acc[i][3] *= c1;
    uint32_t pa[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float p0 = exp2f((s[nt][0] - m0) * sl2), p1 = exp2f((s[nt][1] - m0) * sl2);
      const float p2 = exp2f((s[nt][2] - m1) * sl2), p3 = exp2f((s[nt][3] - m1) * sl2);
      l0 += p0 + p1, l1 += p2 + p3;
      pa[nt >> 1][(nt & 1) * 2] = dsk::pack_bf16x2(p0, p1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = dsk::pack_bf16x2(p2, p3);
    }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t b0 = lds32(sv + (dt * 8 + g) * kFaLd + kk * 16 + 2 * t);
        const uint32_t b1 = lds32(sv + (dt * 8 + g) * kFaLd + kk * 16 + 8 + 2 * t);
        dsk::mma_bf16(acc[dt], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], b0, b1);
      }
  }
#pragma unroll
  for (int x = 1; x <= 2; x <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, x);
    l1 += __shfl_xor_sync(0xffffffffu, l1, x);
  }
  const float i0 = 1.f / l0, i1 = 1.f / l1;
  const int ra = q0 + r0 + g, rb = ra + 8, ld = H * kVitHeadDim;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    const int c = h * kVitHeadDim + dt * 8 + 2 * t;
    if (ra < N) *reinterpret_cast<uint32_t*>(o + (size_t)ra * ld + c) = dsk::pack_bf16x2(acc[dt][0] * i0, acc[dt][1] * i0);
    if (rb < N) *reinterpret_cast<uint32_t*>(o + (size_t)rb * ld + c) = dsk::pack_bf16x2(acc[dt][2] * i1, acc[dt][3] * i1);
  }
}

// act [N][704] = bf16(bf16(silu(g)) * u), g and u the bf16 roundings of w1's gate and up halves (f [N][1408])
__global__ void k_swiglu(const float* f, size_t n, bf16* act) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / kVitInterPart, j = i % kVitInterPart;
    const float gv = rbf(f[r * 2 * kVitInterPart + j]), u = rbf(f[r * 2 * kVitInterPart + kVitInterPart + j]);
    const float sv = rbf(__fdiv_rn(gv, __fadd_rn(1.f, expf(-gv))));
    act[i] = __float2bfloat16_rn(__fmul_rn(sv, u));
  }
}

// The aligner's input (vision.py Aligner: view, pad to multiples of 3, unfold 3x3 stride 3): row l = oh * lw + ow,
// column c * 9 + kh * 3 + kw = channel c of patch (3 oh + kh, 3 ow + kw), zero past the grid. grid (L, 9).
__global__ void k_unfold(const bf16* y, int vh, int vw, int lw, bf16* ain) {
  const int l = blockIdx.x, kk = blockIdx.y, kh = kk / 3, kw = kk % 3;
  const int ph = (l / lw) * kVitDown + kh, pw = (l % lw) * kVitDown + kw;
  const bool in = ph < vh && pw < vw;
  for (int c = threadIdx.x; c < kVitDim; c += blockDim.x)
    ain[(size_t)l * kAlignK + c * 9 + kk] = in ? y[((size_t)ph * vw + pw) * kVitDim + c] : __float2bfloat16_rn(0.f);
}

// h1 = bf16(gelu(bf16(f + b))), the exact (erf) GELU in fp32
__global__ void k_bias_gelu(const float* f, const bf16* b, size_t n, int D, bf16* h1) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float x = rbf(__fadd_rn(f[i], bf(b[i % D])));
    h1[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x, 0.5f), __fadd_rn(1.f, erff(__fmul_rn(x, 0.70710678118654752f)))));
  }
}

// The span [lh * (lw + 1) + 2][5120]: image_start, per grid row its lw aligner rows (bf16(f + b)) and image_newline,
// image_end. One block per span row.
__global__ void k_span(const float* f, const bf16* b, const bf16* st, const bf16* en, const bf16* nl, int lh, int lw,
                       bf16* out) {
  const int r = blockIdx.x, span = lh * (lw + 1) + 2;
  bf16* o = out + (size_t)r * kDim;
  const bf16* fixed = r == 0 ? st : r == span - 1 ? en : (r - 1) % (lw + 1) == lw ? nl : nullptr;
  const int l = r == 0 || r == span - 1 ? 0 : (r - 1) / (lw + 1) * lw + (r - 1) % (lw + 1);
  for (int j = threadIdx.x; j < kDim; j += blockDim.x)
    o[j] = fixed ? fixed[j] : __float2bfloat16_rn(__fadd_rn(f[(size_t)l * kDim + j], bf(b[j])));
}

int grid_of(size_t n) { return (int)std::min<size_t>((n + 255) / 256, 4096); }

void gemm(const bf16* x, int M, int K, const bf16* W, int N, float* y, cudaStream_t st) {
  dsk::gemm_bf16_rows_p(x, M, K, U(W), nullptr, N, N, y, nullptr, false, st);
}

// A safetensors file's header: name -> (dtype, shape, absolute offset, bytes).
struct StFile {
  struct T {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;
  };
  int fd = -1;
  std::string path;
  std::unordered_map<std::string, T> t;
  explicit StFile(const std::string& p) : path(p) {
    fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) die("vision: cannot open %s", p.c_str());
    uint64_t n = 0;
    if (pread(fd, &n, 8, 0) != 8 || n > (64u << 20)) die("vision: %s is not a safetensors file", p.c_str());
    std::string h(n, '\0');
    if (pread(fd, h.data(), n, 8) != (ssize_t)n) die("vision: %s: short header", p.c_str());
    const dsw::Json j = dsw::Json::parse(h);
    for (const auto& [name, v] : j.obj) {
      if (name == "__metadata__") continue;
      T x;
      x.dtype = v.get("dtype")->s;
      for (const dsw::Json& d : v.get("shape")->arr) x.shape.push_back(d.i);
      const auto& o = v.get("data_offsets")->arr;
      x.off = 8 + n + (uint64_t)o[0].i, x.bytes = (uint64_t)(o[1].i - o[0].i);
      t.emplace(name, std::move(x));
    }
  }
  ~StFile() {
    if (fd >= 0) close(fd);
  }
  // the whole of a bf16 tensor of this shape, on the host
  std::vector<uint16_t> read(const std::string& name, std::vector<int64_t> shape) const {
    const auto it = t.find(name);
    if (it == t.end()) die("vision: %s has no %s", path.c_str(), name.c_str());
    if (it->second.dtype != "BF16" || it->second.shape != shape) die("vision: %s is not bf16 of the shape expected", name.c_str());
    std::vector<uint16_t> v(it->second.bytes / 2);
    size_t got = 0;
    while (got < it->second.bytes) {
      const ssize_t r = pread(fd, reinterpret_cast<char*>(v.data()) + got, it->second.bytes - got, it->second.off + got);
      if (r <= 0) die("vision: %s: read of %s failed", path.c_str(), name.c_str());
      got += (size_t)r;
    }
    return v;
  }
};

}  // namespace

void Vision::load(const std::string& path, int r, int rows, cudaStream_t st) {
  rank = r;
  const StFile f(path);
  auto up = [&](const std::vector<uint16_t>& h) {
    bf16* d = dalloc<bf16>(h.size());
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    weight_bytes += h.size() * 2;
    return d;
  };
  // rows [r0, r0 + n) of a [R][C] matrix, several ranges one after the other
  auto rows_of = [](const std::vector<uint16_t>& h, int64_t C, std::initializer_list<std::pair<int64_t, int64_t>> rs) {
    std::vector<uint16_t> o;
    for (const auto& [r0, n] : rs) o.insert(o.end(), h.begin() + r0 * C, h.begin() + (r0 + n) * C);
    return o;
  };
  // columns [c0, c0 + n) of a [R][C] matrix
  auto cols_of = [](const std::vector<uint16_t>& h, int64_t R, int64_t C, int64_t c0, int64_t n) {
    std::vector<uint16_t> o((size_t)(R * n));
    for (int64_t i = 0; i < R; ++i) std::memcpy(&o[i * n], &h[i * C + c0], n * 2);
    return o;
  };
  {
    const auto w = f.read("vision.patch_embed.proj.weight", {kVitDim, kVitPatchK});
    std::vector<uint16_t> p((size_t)kVitDim * kVitPatchKPad, 0);
    for (int i = 0; i < kVitDim; ++i) std::memcpy(&p[(size_t)i * kVitPatchKPad], &w[(size_t)i * kVitPatchK], kVitPatchK * 2);
    patch_w = up(p);
    patch_b = up(f.read("vision.patch_embed.proj.bias", {kVitDim}));
  }
  const int64_t hq = kVitHeadsPart * kVitHeadDim;  // 256: this rank's q (and k, v) columns
  for (int b = 0; b < kVitLayers; ++b) {
    const std::string p = "vision.blocks." + std::to_string(b) + ".";
    Block& k = blk[b];
    k.n1 = up(f.read(p + "norm1.weight", {kVitDim}));
    k.n2 = up(f.read(p + "norm2.weight", {kVitDim}));
    const auto wqkv = f.read(p + "attn.wqkv.weight", {3 * kVitDim, kVitDim});
    k.wqkv = up(rows_of(wqkv, kVitDim, {{hq * r, hq}, {kVitDim + hq * r, hq}, {2 * kVitDim + hq * r, hq}}));
    const auto bqkv = f.read(p + "attn.wqkv.bias", {3 * kVitDim});
    k.bqkv = up(rows_of(bqkv, 1, {{hq * r, hq}, {kVitDim + hq * r, hq}, {2 * kVitDim + hq * r, hq}}));
    k.wo = up(cols_of(f.read(p + "attn.wo.weight", {kVitDim, kVitDim}), kVitDim, kVitDim, hq * r, hq));
    k.bo = up(f.read(p + "attn.wo.bias", {kVitDim}));
    const auto w1 = f.read(p + "mlp.w1.weight", {2 * kVitInter, kVitDim});
    k.w1 = up(rows_of(w1, kVitDim, {{kVitInterPart * r, kVitInterPart}, {kVitInter + kVitInterPart * r, kVitInterPart}}));
    k.w2 = up(cols_of(f.read(p + "mlp.w2.weight", {kVitDim, kVitInter}), kVitDim, kVitInter, kVitInterPart * r, kVitInterPart));
  }
  norm = up(f.read("vision.norm.weight", {kVitDim}));
  a_w1 = up(rows_of(f.read("aligner.w1.weight", {kDim, kAlignK}), kAlignK, {{(int64_t)kAlignPart * r, kAlignPart}}));
  a_b1 = up(rows_of(f.read("aligner.w1.bias", {kDim}), 1, {{(int64_t)kAlignPart * r, kAlignPart}}));
  a_w2 = up(cols_of(f.read("aligner.w2.weight", {kDim, kDim}), kDim, kDim, (int64_t)kAlignPart * r, kAlignPart));
  a_b2 = up(f.read("aligner.w2.bias", {kDim}));
  img_start = up(f.read("image_start", {kDim}));
  img_end = up(f.read("image_end", {kDim}));
  img_nl = up(f.read("image_newline", {kDim}));

  const size_t P = kVitMaxPatches;
  // counted, not measured: on GB10's unified memory cudaMemGetInfo also moves with the page cache (the file just read)
  total_bytes = weight_bytes;
  auto buf = [&](auto*& p, size_t n) {
    p = dalloc<std::remove_reference_t<decltype(*p)>>(n);
    total_bytes += n * sizeof(*p);
  };
  buf(rgb, kRgbCap);
  buf(rgb_all, 4 * kRgbCap);
  buf(pin, P * kVitPatchKPad);
  buf(x, P * kVitDim);
  buf(y, P * kVitDim);
  buf(qkv, P * kVitQkvPart);
  buf(o, P * kVitHeadsPart * kVitHeadDim);
  buf(act, P * kVitInterPart);
  buf(ain, (size_t)kImageMaxTokens * kAlignK);
  buf(h1, (size_t)kImageMaxTokens * kAlignPart);
  buf(this->f, std::max(P * 2 * kVitInterPart, (size_t)kImageMaxTokens * kDim));
  pool_rows = rows;
  buf(pool, (size_t)rows * kDim);
  (void)st;
}

void Vision::encode(const ImgGeom& g, const uint8_t* rgb_host, bf16* out, const comm::DevChannel& ch, cudaStream_t st) {
  const int N = g.vh * g.vw, L = g.lh * g.lw;
  const size_t nb = ((size_t)g.w * g.h * 3 + 63) / 64 * 64;
  if (rank == 0) CUDA_CHECK(cudaMemcpyAsync(rgb, rgb_host, (size_t)g.w * g.h * 3, cudaMemcpyHostToDevice, st));
  comm::allgather(ch, rgb, rgb_all, nb, st);  // rank 0's block is the image
  k_patchify<<<N, 256, 0, st>>>(rgb_all, g.w, g.vw, pin);
  gemm(pin, N, kVitPatchKPad, patch_w, kVitDim, f, st);
  k_bias_round<<<grid_of((size_t)N * kVitDim), 256, 0, st>>>(f, patch_b, (size_t)N * kVitDim, kVitDim, x);
  const size_t nx = (size_t)N * kVitDim;
  const bf16 *q = qkv, *k = qkv + (size_t)kVitHeadsPart * N * kVitHeadDim, *v = qkv + 2 * (size_t)kVitHeadsPart * N * kVitHeadDim;
  for (int b = 0; b < kVitLayers; ++b) {
    const Block& w = blk[b];
    dsk::rmsnorm(x, w.n1, N, kVitDim, kVitEps, y, nullptr, nullptr, st);
    gemm(y, N, kVitDim, w.wqkv, kVitQkvPart, f, st);
    k_qkv_rope<<<dim3(N, kVitHeadsPart), kVitHeadDim, 0, st>>>(f, w.bqkv, N, g.vw, qkv);
    k_vit_attn<<<dim3((N + kFaRows - 1) / kFaRows, kVitHeadsPart), 128, 0, st>>>(q, k, v, N, kVitHeadsPart, o);
    gemm(o, N, kVitHeadsPart * kVitHeadDim, w.wo, kVitDim, f, st);
    comm::allreduce_bulk_f32(ch, f, f, nx, st);
    k_residual<<<grid_of(nx), 256, 0, st>>>(x, f, w.bo, nx, kVitDim);
    dsk::rmsnorm(x, w.n2, N, kVitDim, kVitEps, y, nullptr, nullptr, st);
    gemm(y, N, kVitDim, w.w1, 2 * kVitInterPart, f, st);
    k_swiglu<<<grid_of((size_t)N * kVitInterPart), 256, 0, st>>>(f, (size_t)N * kVitInterPart, act);
    gemm(act, N, kVitInterPart, w.w2, kVitDim, f, st);
    comm::allreduce_bulk_f32(ch, f, f, nx, st);
    k_residual<<<grid_of(nx), 256, 0, st>>>(x, f, nullptr, nx, kVitDim);
  }
  dsk::rmsnorm(x, norm, N, kVitDim, kVitEps, y, nullptr, nullptr, st);
  k_unfold<<<dim3(L, kVitDown * kVitDown), 256, 0, st>>>(y, g.vh, g.vw, g.lw, ain);
  gemm(ain, L, kAlignK, a_w1, kAlignPart, f, st);
  k_bias_gelu<<<grid_of((size_t)L * kAlignPart), 256, 0, st>>>(f, a_b1, (size_t)L * kAlignPart, kAlignPart, h1);
  gemm(h1, L, kAlignPart, a_w2, kDim, f, st);
  comm::allreduce_bulk_f32(ch, f, f, (size_t)L * kDim, st);
  k_span<<<g.span, 256, 0, st>>>(f, a_b2, img_start, img_end, img_nl, g.lh, g.lw, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace model::detail

namespace model {

using namespace detail;

void Model::bind_vision(const std::string& path) {
  Impl& d = *d_;
  if (d.vis) die("model: bind_vision twice");
  auto v = std::make_unique<Vision>();
  // the pool holds the spans a chunk touches: its positions, and the two spans it may cut at its ends
  v->load(path, d.rank, std::max(d.opt.prefill_rows, kReplay) + 2 * kImageMaxTokens, d.st);
  d.vis = std::move(v);
}

bool Model::vision() const { return d_->vis != nullptr; }

size_t Model::vision_bytes() const { return d_->vis ? d_->vis->total_bytes : 0; }

void Model::vision_span(int drop, int start, int w, int h, const uint8_t* rgb) {
  Impl& d = *d_;
  if (!d.vis) die("model: an image, and there is no vision tower (--vision)");
  Vision& v = *d.vis;
  // forget the spans that end by `drop`, and move the others to the pool's front, in order (row ranges that
  // only move down: a copy in pieces no longer than the move never overlaps itself)
  std::vector<Vision::Span> keep;
  for (const Vision::Span& s : v.spans)
    if (s.start + s.len > drop) keep.push_back(s);
  int row = 0;
  for (Vision::Span& s : keep) {
    const int step = s.row - row;
    for (int i = 0; step > 0 && i < s.len; i += step) {
      const int n = std::min(step, s.len - i);
      CUDA_CHECK(cudaMemcpyAsync(v.pool + (size_t)(row + i) * kDim, v.pool + (size_t)(s.row + i) * kDim,
                                 (size_t)n * kDim * 2, cudaMemcpyDeviceToDevice, d.st));
    }
    s.row = row;
    row += s.len;
  }
  v.spans = std::move(keep);
  if (w == 0) return;
  ImgGeom g;
  if (!ImgGeom::of(w, h, g)) die("model: an image of %d x %d pixels", w, h);
  for (const Vision::Span& s : v.spans)
    if (start < s.start + s.len && s.start < start + g.span) die("model: image spans at %d and %d overlap", s.start, start);
  if (row + g.span > v.pool_rows) die("model: the image spans overflow the pool (%d + %d rows of %d)", row, g.span, v.pool_rows);
  v.encode(g, rgb, v.pool + (size_t)row * kDim, d.ch, d.st);
  v.spans.push_back({start, g.span, row});
}

void Model::vision_read(int pos, int n, uint16_t* out) {
  Impl& d = *d_;
  for (int i = 0; i < n; ++i) {
    const int r = d.vis ? d.vis->row_of(pos + i) : -1;
    if (r < 0) die("model: no span holds position %d", pos + i);
    CUDA_CHECK(cudaMemcpyAsync(out + (size_t)i * kDim, d.vis->pool + (size_t)r * kDim, kDim * 2, cudaMemcpyDeviceToHost, d.st));
  }
  CUDA_CHECK(cudaStreamSynchronize(d.st));
}

void Model::bind_channel(comm::Ring& ring) { d_->ch = ring.dev(); }

}  // namespace model
