// The vision tower (docs/vision.md): DeepSeek's ViT (ref/inference/vision.py: 32 blocks 1024 wide, 16 heads of 64
// with 2D RoPE, full attention over one image) and the aligner (3x3 patches into one 5120-wide row through two
// linears and a GELU), tensor-parallel over the four ranks like the rest of the model: rank r holds heads 4r..4r+3
// of every block, a quarter of each MLP and of the aligner's first linear, and the partial sums of wo, w2 and the
// aligner's w2 are all-reduced in fp32 (rank order), so every rank ends with the same span, bit for bit.
//
// An image's span in the prompt (image_processor.py) is IMAGE_START, then per row of the aligner's grid its
// lw rows and an IMAGE_NEW_LINE, then IMAGE_END: the delimiters take learned embeddings (image_start, ...), the
// grid's positions the aligner's rows in reading order.
#pragma once
#include <string>
#include <vector>

#include "model/impl.h"

namespace model::detail {

constexpr int kVitDim = 1024, kVitHeads = 16, kVitHeadDim = 64, kVitInter = 2816, kVitLayers = 32;
constexpr int kVitPatch = 14, kVitDown = 3;
constexpr int kVitPatchK = 3 * kVitPatch * kVitPatch;           // 588 values per patch
constexpr int kVitPatchKPad = 640;                              // padded with zeros to the GEMM's K step
constexpr int kVitHeadsPart = kVitHeads / kRanks;               // 4 heads per rank
constexpr int kVitQkvPart = 3 * kVitHeadsPart * kVitHeadDim;    // 768: this rank's q, k, v columns
constexpr int kVitInterPart = kVitInter / kRanks;               // 704
constexpr int kAlignK = kVitDim * kVitDown * kVitDown;          // 9216
constexpr int kAlignPart = kDim / kRanks;                       // 1280
constexpr int kImageMaxTokens = 1024;                           // config's max_image_tokens: a span's positions
constexpr int kVitMaxPatches = 9 * kImageMaxTokens;             // more than any span's patch grid
constexpr float kVitEps = 1e-6f;
constexpr float kVitRopeTheta = 10000.f;

// An image the model takes: w x h pixels, multiples of 14 (the front-end resized and padded it, as
// image_processor.py's load_image does), the ViT's patch grid vh x vw, the aligner's token grid lh x lw (the
// patch grid in cells of 3x3, the last ones padded), and the positions of its span.
struct ImgGeom {
  int w = 0, h = 0, vh = 0, vw = 0, lh = 0, lw = 0, span = 0;
  // false: not an image the model takes (no pixels, a side not a multiple of 14, a span over kImageMaxTokens)
  static bool of(int w, int h, ImgGeom& g) {
    if (w <= 0 || h <= 0 || w % kVitPatch || h % kVitPatch) return false;
    g.w = w, g.h = h, g.vh = h / kVitPatch, g.vw = w / kVitPatch;
    g.lh = (g.vh + kVitDown - 1) / kVitDown, g.lw = (g.vw + kVitDown - 1) / kVitDown;
    if ((int64_t)g.vh * g.vw > kVitMaxPatches) return false;
    const int64_t span = (int64_t)g.lh * (g.lw + 1) + 2;
    if (span > kImageMaxTokens) return false;
    g.span = (int)span;
    return true;
  }
};

struct Vision {
  struct Block {
    bf16 *n1, *n2;      // [1024]
    bf16 *wqkv, *bqkv;  // [768][1024], [768]: this rank's heads' q, then k, then v rows
    bf16 *wo, *bo;      // [1024][256]: this rank's heads' columns; the bias whole
    bf16 *w1, *w2;      // [1408][1024]: this rank's 704 gate rows, then its 704 up rows; [1024][704]
  };
  int rank = 0;
  Block blk[kVitLayers];
  bf16 *patch_w = nullptr, *patch_b = nullptr, *norm = nullptr;  // [1024][640] (zero-padded), [1024], [1024]
  bf16 *a_w1 = nullptr, *a_b1 = nullptr, *a_w2 = nullptr, *a_b2 = nullptr;  // [1280][9216], [1280], [5120][1280], [5120]
  bf16 *img_start = nullptr, *img_end = nullptr, *img_nl = nullptr;     // [5120]
  size_t weight_bytes = 0, total_bytes = 0;  // this rank's share of the weights; with the buffers and the pool

  // workspace, for kVitMaxPatches patches
  uint8_t *rgb = nullptr, *rgb_all = nullptr;  // rank 0's pixels; every rank's after the all-gather [4][kRgbCap]
  bf16 *pin = nullptr, *x = nullptr, *y = nullptr, *qkv = nullptr, *o = nullptr, *act = nullptr;
  bf16 *ain = nullptr, *h1 = nullptr;
  float* f = nullptr;  // the GEMMs' fp32 outputs (and the all-reduces in place)
  static constexpr size_t kRgbCap = ((size_t)kVitMaxPatches * kVitPatch * kVitPatch * 3 + 63) / 64 * 64;

  // the spans of the prefill chunks to come: rows [row, row + len) of the pool hold positions [start, start + len)
  struct Span {
    int start = 0, len = 0, row = 0;
  };
  bf16* pool = nullptr;
  int pool_rows = 0;
  std::vector<Span> spans;

  // this rank's share of vision.*, aligner.* and image_* from a safetensors file; pool_rows: the span pool
  void load(const std::string& path, int rank, int pool_rows, cudaStream_t st);
  // The span of g's image into out [g.span][5120], on every rank alike (collective on ch); rgb: g.h rows of
  // g.w RGB bytes, on rank 0 (the others' is not read).
  void encode(const ImgGeom& g, const uint8_t* rgb, bf16* out, const comm::DevChannel& ch, cudaStream_t st);
  // The pool's row of position pos, -1 when no span holds it.
  int row_of(int pos) const {
    for (const Span& s : spans)
      if (pos >= s.start && pos < s.start + s.len) return s.row + pos - s.start;
    return -1;
  }
};

}  // namespace model::detail
