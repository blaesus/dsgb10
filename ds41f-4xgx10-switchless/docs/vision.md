# Images

DeepSeek-V4.1-Flash-1017 reads images: a ViT and an aligner turn an image into a span of prompt
positions whose embeddings take the place of token embeddings ([ref/inference](../ref/inference):
`vision.py`, `image_processor.py`, `model.py` `merge_image_embeddings`). dsgb10 runs that tower on the
ring, and dsfront takes OpenAI-style image parts. Since 2026-10-26.

## What a request does

A chat request with an image, `{"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}`
(also `image` blocks with base64 `data` or an Anthropic `source`, and the Responses API's
`input_image`), in a user message or in a tool result (the computer-use path: a `tool` message whose
content holds the screenshot):

1. **dsfront** renders the prompt with the weights' own encoding, which puts `<｜deepseek_image｜>`
   where each image was and lists the images in prompt order (`encoding.rs`, `process_image_messages`).
   It decodes each image (PNG, JPEG, WebP, GIF's first frame), converts it to RGB, and plans, resizes and
   pads it as `image_processor.py` `load_image` does: `plan_image_grid` (at least 544² pixels, at most
   1024 positions), then `ImageOps.pad` to multiples of 14 with bicubic resampling and grey 127
   ([`frontend/src/image.rs`](../frontend/src/image.rs)). The resampling is Pillow's, in its fixed point:
   on 14 test images (RGB, RGBA, L and P sources, up- and downscaled, padded either way) every byte equals
   Pillow 10.2's (`image::tests::pixels_like_pillow`). Decoders are another matter: PNG is lossless, but a
   JPEG decoded by the `image` crate may differ by a level here and there from libjpeg's.
2. Each placeholder becomes the image's **span**: `lh * (lw + 1) + 2` positions for a padded image of
   `lw x lh` cells of 42 pixels (IMAGE_START, a row of `lw` aligner rows and an IMAGE_NEW_LINE per cell
   row, IMAGE_END). The span's positions carry ids at or above `0x40000000`, made from the image's key (a
   keyed hash of its pixels): the engine's common prefixes then tell images apart, and a session's prefix
   reuse stops at the first image that is not the same. A 1920 x 1080 screenshot is 1708 x 966 pixels, 122 x
   69 patches, 968 positions; a small image 546 x 546, 184.
3. dsfront sends the pixels (`IMAGE`, once per connection) and the request with its spans (`ImageRef`s);
   [protocol.md § Images](protocol.md#images-version-2) has the frames, and how an engine that lacks an
   image's pixels asks for them again (`NEED_IMAGES`).
4. **Rank 0**, before each prefill chunk, has every rank compute the spans of the images the chunk reaches
   (`kCmdVision`, `Model::vision_span`): rank 0 all-gathers the pixels, then the ViT and the aligner run
   tensor-parallel and leave the span's rows, the same bits on every rank, in a pool. The chunk's image
   positions take their rows from it in place of the embedding (`ops::embed_images`). A run with an image
   position goes through prefill chunks only, never the short-remainder step.
5. In the layers, an image position differs in two ways, as in `model.py`: its routers choose experts with
   the gate's second bias, `bias_vl` (`dsk::router_topk`), and Engram leaves it out: an n-gram that holds an
   image position is not looked up (`engram/hash.cpp`), and the image position's own Engram gate is 0
   (`ops::engram_combine`). CED's replay keeps the encoder's rows and routes them the same way.

Decode is unchanged: generated tokens are text. A session holds its images' positions like any others, so
the next turn of a conversation with a screenshot reuses its KV, and only new images run through the tower.

## The tower on four ranks

[`engine/model/vision.cu`](../engine/model/vision.cu). 32 blocks of width 1024 (16 heads of 64, 2D RoPE on
the first 32 dimensions of each head: 16 by row, 16 by column), an MLP of 2816 (SwiGLU), RMSNorm, then the
aligner (3x3 cells unfolded into 9216, a linear to 5120 with GELU, a linear 5120 to 5120). Rank r holds heads
4r..4r+3 (its q, k and v rows and its quarter of wo's columns), a quarter of each MLP (704 gate rows and the
matching up rows, w2's columns), and a quarter of the aligner's first linear (1280 rows; the second's
columns). The partial sums of wo, w2 and the aligner's w2 are all-reduced in fp32
(`comm::allreduce_bulk_f32`), so every rank holds the same activations. GEMMs are `gemm_bf16_rows_p`
(the patch embedding's 588 inputs padded to 640); attention is a flash kernel on `mma_bf16`, full and
unmasked over the image's patches.

- **Weights**: vision.\*, aligner.\* and image_start / image_end / image_newline are not in the rank files.
  `engine/weights/vision_cut.py CHECKPOINT OUT` copies them into one safetensors file (970 MB, BF16); every
  rank reads it (`--vision FILE`, a path flag like `--weights`) and keeps its share.
- **Memory**: per rank, the share of the weights (244 MB), the buffers for the largest image (182 MB), and
  the span pool (prefill chunk + 2 x 1024 rows of 5120, 105 MB at 8192 rows): 531 MB, which rank 0 logs at
  the start ("the vision tower in … s: … MB of device memory", counted from the allocations).
- **Pixels**: rank 0 keeps the `IMAGE`s it is sent, least recently used out past `--image-cache-mib`
  (512 MiB; host memory).
- **Time**: 57 ms for a 546 x 546 image (1,521 patches), 223 ms for a 1288 x 812 one (5,336 patches), on
  all four ranks together, before the chunk that needs it.

### Checked

`dsgb10_rank --mode vision --vision FILE --golden DIR` computes the span of DIR's image on the ring and
compares it with the reference's (`tools/vision_golden.py`: `vision.py`'s ViT and Aligner in bf16 on the same
pixels, assembled as `merge_image_embeddings` does). On 2026-10-26:

| image | patches, span | against the reference in bf16 | the reference in bf16 against fp32 | the engine against fp32 | time |
|---|---|---|---|---|---|
| a red square (256², padded to 546²) | 39 x 39, 184 | cosine ≥ 0.99996, relative L2 0.009 | | | 57 ms |
| a gradient with a disc (700 x 500 → 700 x 504) | 36 x 50, 218 | cosine ≥ 0.987 (mean 0.9996), L2 0.027 | ≥ 0.985 (row 210), L2 0.048 | ≥ 0.978 (row 210), L2 0.049 | 68 ms |
| a screenshot (1280 x 800 → 1288 x 812) | 58 x 92, 642 | cosine ≥ 0.956 (mean 0.9997), L2 0.023 | ≥ 0.934 (row 283), L2 0.032 | ≥ 0.958 (row 283), L2 0.032 | 223 ms |

A uniform image cannot show a fault in the attention's positions (every value row is the same), so the
other two matter. Their weakest rows are the bf16 run's own: the reference in bf16 misses the same rows of
its fp32 run (`vision_golden.py --fp32`) by as much as the engine does, and no more. The 3 x 3 cells past
the patch grid's edge (58 and 92 are not multiples of 3) take the reference's zero padding.

Every run is bit-identical when repeated. The rest of the path (a prompt with images through dsfront and the
engine) is in [§ End to end](#end-to-end).

## End to end

On 2026-10-26, with DeepSeek-V4.1-Flash-1017 (dealignai's weights) on the ring and dsfront in front of it
(`--encoding 1017`), greedy:

- [`frontend/tools/vision_e2e.py`](../frontend/tools/vision_e2e.py), 9 of 9: a 64² red, blue and green square
  in a user message ("What colour is this image?": Red, Blue, Green; prompt 200 positions, 0.3 to 0.4 s); the
  test screenshot's window title ("Terminal - build log", prompt 662, 0.6 s); a follow-up about the same
  screenshot ("Green", 667 of 682 positions cached: the image is not run again); a computer-use turn, where
  the model asks for the `screenshot` tool and reads the screenshot in the tool result ("line 6: compiling
  module_6.rs… ok"); and text alone (391).
- The protocol's paths, against the engine: a request whose pixels the engine lacks gets `NEED_IMAGES`, the
  resend, then tokens; the next turn is cached to its end; an `ImageRef` with no `IMAGE`, one that is not
  where its span is, and an `IMAGE` of a size the plan cannot give are refused.
- [`frontend/tools/smoke_test.py`](../frontend/tools/smoke_test.py) against the mock engine (its
  `--forget-images` drops every image once, for the resend): images in user messages, tool results and
  `input_image` parts; prefix reuse across turns with images and its stop at a different image; 400 for
  remote URLs, audio, video, bad base64 and non-images.
- What text did before is unchanged: `serve_test.py --ced` 17 of 17, and the 8 reference hashes
  (`tools/refhash.sh`) all as expected.

## Limits

- Images only: audio and video parts are refused (400).
- Inline images only: an `http(s)` URL or a path is refused (400, "send the image inline, as a data: URL").
- At most 1024 positions an image (the model's `max_image_tokens`); larger images are scaled down, as the
  reference does.
- dsfront's session table does not keep sessions with images across its restart: image keys are a keyed
  hash whose key lives in the process. Such a conversation's next turn after a restart runs cold, once.
