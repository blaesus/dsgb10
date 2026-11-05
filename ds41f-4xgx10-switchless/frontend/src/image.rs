//! Images (docs/vision.md): a request's inline images decoded, resized and padded the way the
//! reference's preprocessing does (ref/inference/image_processor.py `load_image`: Pillow's RGB
//! conversion, `plan_image_grid`, then `ImageOps.pad` with bicubic resampling and grey 127), so the
//! engine gets the pixels the model was trained on, and each image's span of prompt positions.
//!
//! An image's span is `lh * (lw + 1) + 2` positions (lh, lw: its sides in patches of 14, divided by 3
//! and rounded up). They carry ids at or above IMAGE_ID_BASE derived from the image's key (a keyed hash
//! of its pixels): the engine's common prefixes tell images apart by them, and the last id of a span has
//! SPAN_END set, which is where the session table counts the placeholder's text.

use crate::protocol::IMAGE_ID_BASE;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::{Arc, Mutex, OnceLock};

pub const PATCH: u32 = 14;
pub const DOWNSAMPLE: u32 = 3;
/// config.json vision_config: max_image_tokens, min_pixels (max_wh_ratio is null)
pub const MAX_TOKENS: u32 = 1024;
pub const MIN_PIXELS: f64 = 295936.0;
/// the last id of a span
pub const SPAN_END: u32 = 0x2000_0000;
/// Larger sources are refused before decoding.
const MAX_SIDE: u32 = 16384;

/// An image as the engine takes it: `height` rows of `width` RGB bytes, multiples of 14.
pub struct Image {
    pub key: u64,
    pub width: u32,
    pub height: u32,
    pub rgb: Arc<Vec<u8>>,
}

impl Image {
    pub fn span(&self) -> usize {
        span(self.width, self.height)
    }

    /// The ids of its span's positions.
    pub fn ids(&self) -> Vec<u32> {
        let n = self.span();
        (0..n)
            .map(|i| {
                let mut z = self.key ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                IMAGE_ID_BASE | (z as u32 & (SPAN_END - 1)) | if i + 1 == n { SPAN_END } else { 0 }
            })
            .collect()
    }
}

pub fn is_image_id(id: u32) -> bool {
    id >= IMAGE_ID_BASE
}

pub fn is_span_end(id: u32) -> bool {
    is_image_id(id) && id & SPAN_END != 0
}

/// The span of a w x h image (multiples of 14): image_processor.py num_image_tokens of its llm_grid.
pub fn span(w: u32, h: u32) -> usize {
    let lh = (h / PATCH).div_ceil(DOWNSAMPLE) as usize;
    let lw = (w / PATCH).div_ceil(DOWNSAMPLE) as usize;
    lh * (lw + 1) + 2
}

fn llm_tokens(best_h: u32, best_w: u32) -> u32 {
    span(best_w, best_h) as u32
}

/// image_processor.py plan_image_grid for a source of `width` x `height`: the padded size (best_w, best_h).
pub fn plan_grid(width: u32, height: u32) -> Result<(u32, u32), String> {
    let p = PATCH as f64;
    let (mut w, mut h) = (width as f64, height as f64);
    let px = width as u64 * height as u64;
    if px > 0 && (px as f64) < MIN_PIXELS {
        let ratio = (MIN_PIXELS / px as f64).powf(0.5);
        w = (w * ratio).trunc();
        h = (h * ratio).trunc();
    }
    let mut best_w = (w / p).ceil() * p;
    let mut best_h = (h / p).ceil() * p;
    // safe_resize
    if llm_tokens(best_h as u32, best_w as u32) > MAX_TOKENS {
        // solve_resize_ratio
        let r = h / w;
        let max_w = ((MAX_TOKENS - 2) as f64 / r + 0.25).sqrt() - 0.5;
        let max_h = max_w * r;
        let cell = (PATCH * DOWNSAMPLE) as f64;
        (best_h, best_w) = if max_w < 1.0 {
            (((MAX_TOKENS - 2) / 2) as f64 * cell, cell)
        } else if max_h < 1.0 {
            (cell, (MAX_TOKENS - 3) as f64 * cell)
        } else {
            let beta = (max_w.floor() * cell / w).min(max_h.floor() * cell / h);
            ((h * beta / p).floor() * p, (w * beta / p).floor() * p)
        };
    }
    let (bw, bh) = (best_w as u32, best_h as u32);
    if bw == 0 || bh == 0 || llm_tokens(bh, bw) > MAX_TOKENS {
        return Err(format!("an image of {width} x {height} pixels is too elongated"));
    }
    Ok((bw, bh))
}

// ------------------------------------------------------------------ Pillow's bicubic resampling

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Resample.c precompute_coeffs and normalize_coeffs_8bpc: per output pixel its first input pixel,
/// how many it takes, and their fixed-point weights (ksize per pixel).
fn coeffs(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) - xmin;
        let mut ww = 0.0;
        k.iter_mut().for_each(|x| *x = 0.0);
        for x in 0..xmax.max(0) as usize {
            let w = bicubic(((x as i64 + xmin) as f64 - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for x in 0..xmax.max(0) as usize {
            if ww != 0.0 {
                k[x] /= ww;
            }
        }
        for (x, &v) in k.iter().enumerate() {
            let s = v * (1u32 << PRECISION_BITS) as f64;
            kk[xx * ksize + x] = if v < 0.0 { (-0.5 + s) as i32 } else { (0.5 + s) as i32 };
        }
        bounds.push((xmin as usize, xmax.max(0) as usize));
    }
    (ksize, bounds, kk)
}

fn clip8(v: i32) -> u8 {
    if v >= (1 << PRECISION_BITS << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION_BITS) as u8
    }
}

/// Image.resize((dw, dh), BICUBIC) of RGB pixels: the horizontal pass, then the vertical, each
/// rounded to 8 bits (Resample.c ImagingResampleInner).
pub fn resize(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if (sw, sh) == (dw, dh) {
        return src.to_vec();
    }
    let half = 1i32 << (PRECISION_BITS - 1);
    let (mut cur, mut cw) = (std::borrow::Cow::Borrowed(src), sw);
    if dw != sw {
        let (ks, bounds, kk) = coeffs(sw, dw);
        let mut out = vec![0u8; dw * sh * 3];
        for y in 0..sh {
            let row = &src[y * sw * 3..(y + 1) * sw * 3];
            for (xx, &(xmin, n)) in bounds.iter().enumerate() {
                let k = &kk[xx * ks..xx * ks + n];
                for c in 0..3 {
                    let mut ss = half;
                    for (x, &w) in k.iter().enumerate() {
                        ss += row[(xmin + x) * 3 + c] as i32 * w;
                    }
                    out[(y * dw + xx) * 3 + c] = clip8(ss);
                }
            }
        }
        cur = std::borrow::Cow::Owned(out);
        cw = dw;
    }
    if dh == sh {
        return cur.into_owned();
    }
    let (ks, bounds, kk) = coeffs(sh, dh);
    let stride = cw * 3;
    let mut out = vec![0u8; dh * stride];
    for (yy, &(ymin, n)) in bounds.iter().enumerate() {
        let k = &kk[yy * ks..yy * ks + n];
        for x in 0..stride {
            let mut ss = half;
            for (y, &w) in k.iter().enumerate() {
                ss += cur[(ymin + y) * stride + x] as i32 * w;
            }
            out[yy * stride + x] = clip8(ss);
        }
    }
    out
}

/// Python's round(): half to even.
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// ImageOps.pad(image, (bw, bh), color=(127, 127, 127)): contain (resized to fit, bicubic), centred.
pub fn pad(src: &[u8], w: usize, h: usize, bw: usize, bh: usize) -> Result<Vec<u8>, String> {
    let (im_ratio, dest_ratio) = (w as f64 / h as f64, bw as f64 / bh as f64);
    let (mut nw, mut nh) = (bw, bh);
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            nh = py_round(h as f64 / w as f64 * bw as f64) as usize;
        } else {
            nw = py_round(w as f64 / h as f64 * bh as f64) as usize;
        }
    }
    if nw == 0 || nh == 0 {
        return Err(format!("an image of {w} x {h} pixels is too elongated"));
    }
    let resized = resize(src, w, h, nw, nh);
    if (nw, nh) == (bw, bh) {
        return Ok(resized);
    }
    let mut out = vec![127u8; bw * bh * 3];
    let (x0, y0) = if nw != bw { (py_round((bw - nw) as f64 * 0.5) as usize, 0) } else { (0, py_round((bh - nh) as f64 * 0.5) as usize) };
    for y in 0..nh.min(bh - y0) {
        let n = nw.min(bw - x0) * 3;
        out[((y0 + y) * bw + x0) * 3..][..n].copy_from_slice(&resized[y * nw * 3..][..n]);
    }
    Ok(out)
}

// ------------------------------------------------------------------ sources

fn hasher() -> &'static RandomState {
    static H: OnceLock<RandomState> = OnceLock::new();
    H.get_or_init(RandomState::new)
}

/// A keyed hash (this process's): of an image's pixels, the key the engine holds them by.
fn key_of(w: u32, h: u32, rgb: &[u8]) -> u64 {
    let mut s = hasher().build_hasher();
    s.write_u32(w);
    s.write_u32(h);
    s.write(rgb);
    s.finish()
}

/// The bytes of an inline image record (encoding.rs extract_image: url, data or an Anthropic source):
/// a data: URL with base64, or base64 data. Remote URLs and paths are refused.
pub fn record_bytes(rec: &serde_json::Value) -> Result<Vec<u8>, String> {
    use base64::Engine;
    let b64 = |s: &str| -> Result<Vec<u8>, String> {
        let clean: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        let cfg = base64::engine::GeneralPurposeConfig::new().with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent);
        base64::engine::GeneralPurpose::new(&base64::alphabet::STANDARD, cfg)
            .decode(clean.as_bytes())
            .or_else(|_| base64::engine::GeneralPurpose::new(&base64::alphabet::URL_SAFE, cfg).decode(clean.as_bytes()))
            .map_err(|e| format!("an image's base64 data does not decode: {e}"))
    };
    if let Some(serde_json::Value::String(d)) = rec.get("data") {
        return b64(d);
    }
    if let Some(src) = rec.get("source").and_then(|s| s.as_object()) {
        if let Some(serde_json::Value::String(d)) = src.get("data") {
            return b64(d);
        }
        if let Some(serde_json::Value::String(u)) = src.get("url") {
            return record_bytes(&serde_json::json!({ "url": u }));
        }
    }
    match rec.get("url").and_then(|u| u.as_str()) {
        Some(u) if u.starts_with("data:") => {
            let (head, payload) = u.split_once(',').ok_or("a data: URL without a comma")?;
            if !head.contains(";base64") {
                return Err(format!("an image's data: URL is not base64 ({head})"));
            }
            b64(payload)
        }
        Some(u) if !u.is_empty() => Err(format!(
            "image URLs are not fetched ({}…): send the image inline, as a data: URL with base64",
            u.chars().take(32).collect::<String>()
        )),
        _ => Err("an image without data".into()),
    }
}

/// Whether an image record is inline (what record_bytes takes), without decoding it.
pub fn check_inline(rec: &serde_json::Value) -> Result<(), String> {
    if rec.get("data").is_some_and(|d| d.is_string()) || rec.get("source").and_then(|s| s.get("data")).is_some_and(|d| d.is_string()) {
        return Ok(());
    }
    let url = rec.get("url").and_then(|u| u.as_str()).or_else(|| rec.get("source").and_then(|s| s.get("url")).and_then(|u| u.as_str()));
    match url {
        Some(u) if u.starts_with("data:") => Ok(()),
        Some(u) if !u.is_empty() => Err(format!(
            "image URLs are not fetched ({}…): send the image inline, as a data: URL with base64",
            u.chars().take(32).collect::<String>()
        )),
        _ => Err("an image without data".into()),
    }
}

/// An image file's bytes as the engine takes them: decoded (PNG, JPEG, WebP or GIF's first frame), RGB,
/// planned, resized and padded.
pub fn load(bytes: &[u8]) -> Result<Image, String> {
    let mut r = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|e| e.to_string())?;
    let mut lim = image::Limits::default();
    lim.max_image_width = Some(MAX_SIDE);
    lim.max_image_height = Some(MAX_SIDE);
    lim.max_alloc = Some(1 << 30);
    r.limits(lim);
    let im = r.decode().map_err(|e| format!("cannot decode an image: {e}"))?.into_rgb8();
    let (w, h) = im.dimensions();
    let (bw, bh) = plan_grid(w, h)?;
    let rgb = pad(im.as_raw(), w as usize, h as usize, bw as usize, bh as usize)?;
    Ok(Image { key: key_of(bw, bh, &rgb), width: bw, height: bh, rgb: Arc::new(rgb) })
}

/// Decoded images by a hash of their record, least recently used out past `budget` bytes: a
/// conversation sends its images again with every turn.
pub struct ImageCache {
    map: Mutex<(HashMap<u64, (Arc<Image>, u64)>, usize, u64)>,
    budget: usize,
}

impl ImageCache {
    pub fn new(budget: usize) -> ImageCache {
        ImageCache { map: Mutex::new((HashMap::new(), 0, 0)), budget }
    }

    /// The images of these records, in order (decoded on a blocking thread when not cached).
    pub async fn load_all(self: &Arc<Self>, recs: &[serde_json::Value]) -> Result<Vec<Arc<Image>>, String> {
        let mut out = Vec::with_capacity(recs.len());
        for rec in recs {
            let h = {
                let mut s = hasher().build_hasher();
                s.write(rec.to_string().as_bytes());
                s.finish()
            };
            if let Some(im) = self.get(h) {
                out.push(im);
                continue;
            }
            let rec = rec.clone();
            let im = tokio::task::spawn_blocking(move || record_bytes(&rec).and_then(|b| load(&b)))
                .await
                .map_err(|e| e.to_string())??;
            let im = Arc::new(im);
            self.put(h, im.clone());
            out.push(im);
        }
        Ok(out)
    }

    fn get(&self, h: u64) -> Option<Arc<Image>> {
        let mut g = self.map.lock().unwrap();
        g.2 += 1;
        let clock = g.2;
        g.0.get_mut(&h).map(|e| {
            e.1 = clock;
            e.0.clone()
        })
    }

    fn put(&self, h: u64, im: Arc<Image>) {
        let mut g = self.map.lock().unwrap();
        g.2 += 1;
        let clock = g.2;
        g.1 += im.rgb.len();
        if let Some(old) = g.0.insert(h, (im, clock)) {
            g.1 -= old.0.rgb.len();
        }
        while g.1 > self.budget && g.0.len() > 1 {
            let k = *g.0.iter().min_by_key(|(_, e)| e.1).unwrap().0;
            let e = g.0.remove(&k).unwrap();
            g.1 -= e.0.rgb.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_like_the_reference() {
        // python3: plan_image_grid(w, h, args) from ref/inference/image_processor.py (best_w, best_h)
        for (w, h, want) in [
            (1920, 1080, (1708, 966)),
            (64, 64, (546, 546)),
            (1000, 10, (5446, 56)),
            (10, 1000, (56, 5446)),
            (100000, 3, (42882, 42)),
            (544, 544, (546, 546)),
            (1024, 768, (1036, 770)),
            (3000, 4000, (1134, 1512)),
            (1, 1, (546, 546)),
            (7, 300000, (42, 21462)),
        ] {
            let got = plan_grid(w, h).unwrap();
            assert_eq!(got, want, "{w} x {h}");
            assert!(span(got.0, got.1) <= MAX_TOKENS as usize);
        }
    }

    #[test]
    fn spans_and_ids() {
        assert_eq!(span(14, 14), 1 * 2 + 2);
        assert_eq!(span(42 * 3, 42), 1 * 4 + 2);
        let im = Image { key: 7, width: 28, height: 28, rgb: Arc::new(vec![0; 28 * 28 * 3]) };
        let ids = im.ids();
        assert_eq!(ids.len(), 4);
        assert!(ids.iter().all(|&i| is_image_id(i) && i <= i32::MAX as u32));
        assert_eq!(ids.iter().filter(|&&i| is_span_end(i)).count(), 1);
        assert!(is_span_end(*ids.last().unwrap()));
    }

    /// Against Pillow: DSFRONT_PIL_DIR holds N.png and N.<w>x<h>.rgb, the reference's preprocessing of it
    /// (Pillow's convert("RGB"), plan_image_grid, ImageOps.pad); every byte the same.
    #[test]
    fn pixels_like_pillow() {
        let Ok(dir) = std::env::var("DSFRONT_PIL_DIR") else { return };
        let mut n = 0;
        for e in std::fs::read_dir(&dir).unwrap() {
            let name = e.unwrap().file_name().into_string().unwrap();
            let Some(stem) = name.strip_suffix(".rgb") else { continue };
            let (i, wh) = stem.split_once('.').unwrap();
            let (w, h) = wh.split_once('x').unwrap();
            let want = std::fs::read(format!("{dir}/{name}")).unwrap();
            let im = load(&std::fs::read(format!("{dir}/{i}.png")).unwrap()).unwrap();
            assert_eq!((im.width.to_string(), im.height.to_string()), (w.to_string(), h.to_string()), "{name}");
            let bad = im.rgb.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(bad, 0, "{name}: {bad} of {} bytes differ", want.len());
            n += 1;
        }
        assert!(n > 0);
    }

    #[test]
    fn resize_is_identity_at_the_same_size_and_flat_on_flat() {
        let src: Vec<u8> = (0..5 * 4 * 3).map(|i| i as u8).collect();
        assert_eq!(resize(&src, 5, 4, 5, 4), src);
        let flat = vec![200u8; 37 * 23 * 3];
        assert!(resize(&flat, 37, 23, 14, 70).iter().all(|&v| v == 200));
    }
}
