#![forbid(unsafe_op_in_unsafe_fn)]
// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: Apache-2.0

use std::io::Cursor;
use std::sync::OnceLock;

use png::{BitDepth, ColorType, Compression, Encoder, Filter};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

const MEDIA_POOL_THREADS: usize = 4;
const MEDIA_POOL_MAX_THREADS: usize = 12;
const RGB_CHANNELS: usize = 3;
const PNG_INIT_BUF_DIV: usize = 2;
const PIXEL_U8_SCALE: f32 = 255.0;
const PNG_MAX_TEXT_CHUNKS: usize = 32;
const PNG_MAX_TEXT_KEYWORD_BYTES: usize = 79;
const PNG_MAX_TEXT_VALUE_BYTES: usize = 65536;

static POOL: OnceLock<Result<rayon::ThreadPool, String>> = OnceLock::new();

fn configured_media_threads() -> usize {
    std::env::var("H3_MEDIA_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .map(|n| n.min(MEDIA_POOL_MAX_THREADS))
        .unwrap_or(MEDIA_POOL_THREADS)
}

fn media_pool() -> Result<&'static rayon::ThreadPool, String> {
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(configured_media_threads())
            .thread_name(|i| format!("h3-media-{i}"))
            .build()
            .map_err(|e| format!("h3_fast_media rayon pool init failed: {e}"))
    })
    .as_ref()
    .map_err(Clone::clone)
}

#[inline(always)]
fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u32::from(u16::from_le_bytes([lo, hi])) << 16;
    f32::from_bits(bits)
}

fn validate_ptr_range(name: &str, ptr: usize, nbytes: usize, align: usize) -> Result<(), String> {
    if ptr == 0 {
        return Err(format!("{name} must be non-null"));
    }
    if align > 1 && !ptr.is_multiple_of(align) {
        return Err(format!("{name} must be {align}-byte aligned"));
    }
    if nbytes > (isize::MAX as usize) {
        return Err(format!("{name} size {nbytes} exceeds isize::MAX"));
    }
    if ptr.checked_add(nbytes).is_none() {
        return Err(format!("{name} + {nbytes} wraps address space"));
    }
    Ok(())
}

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let Some(a_end) = a_start.checked_add(a_len) else {
        return true;
    };
    let Some(b_end) = b_start.checked_add(b_len) else {
        return true;
    };
    a_start < b_end && b_start < a_end
}

fn validate_png_text_chunks(chunks: &[(String, String)]) -> Result<(), String> {
    if chunks.len() > PNG_MAX_TEXT_CHUNKS {
        return Err(format!(
            "too many PNG tEXt chunks: {} > max {}",
            chunks.len(),
            PNG_MAX_TEXT_CHUNKS
        ));
    }
    for (kw, val) in chunks {
        if kw.is_empty() || kw.len() > PNG_MAX_TEXT_KEYWORD_BYTES {
            return Err(format!(
                "invalid PNG tEXt keyword length {} (must be 1..={})",
                kw.len(),
                PNG_MAX_TEXT_KEYWORD_BYTES
            ));
        }
        if kw.starts_with(' ') || kw.ends_with(' ') || kw.contains("  ") {
            return Err(format!(
                "invalid PNG tEXt keyword whitespace in {:?}",
                kw
            ));
        }
        for ch in kw.chars() {
            let cp = ch as u32;
            let ok = (0x20..=0x7E).contains(&cp) || (0xA1..=0xFF).contains(&cp);
            if !ok {
                return Err(format!(
                    "invalid PNG tEXt keyword character U+{cp:04X} in {:?}",
                    kw
                ));
            }
        }
        if val.len() > PNG_MAX_TEXT_VALUE_BYTES {
            return Err(format!(
                "PNG tEXt value for {:?} exceeds {} bytes",
                kw, PNG_MAX_TEXT_VALUE_BYTES
            ));
        }
        if val.contains('\0') {
            return Err(format!("PNG tEXt value for {:?} contains NUL byte", kw));
        }
        if val.chars().any(|c| (c as u32) > 0xFF) {
            return Err(format!(
                "PNG tEXt value for {:?} contains non-Latin-1 character",
                kw
            ));
        }
    }
    Ok(())
}

fn encode_png_rgb_impl(
    rgb: &[u8],
    width: u32,
    height: u32,
    fast: bool,
    text_chunks: Option<&[(String, String)]>,
) -> Result<Vec<u8>, String> {
    let n_px = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(RGB_CHANNELS))
        .ok_or_else(|| "image dimensions overflow".to_string())?;
    if rgb.len() != n_px {
        return Err(format!(
            "rgb buffer length {} != expected {} ({}x{}x3)",
            rgb.len(),
            n_px,
            width,
            height
        ));
    }
    if width == 0 || height == 0 {
        return Err("width and height must be non-zero".to_string());
    }
    if let Some(chunks) = text_chunks {
        validate_png_text_chunks(chunks)?;
    }
    let mut out = Vec::with_capacity((n_px / PNG_INIT_BUF_DIV).max(4096));
    {
        let mut enc = Encoder::new(Cursor::new(&mut out), width, height);
        enc.set_color(ColorType::Rgb);
        enc.set_depth(BitDepth::Eight);
        if fast {
            enc.set_compression(Compression::Fast);
            enc.set_filter(Filter::Sub);
        } else {
            enc.set_compression(Compression::Balanced);
            enc.set_filter(Filter::Adaptive);
        }
        if let Some(chunks) = text_chunks {
            for (kw, val) in chunks {
                enc.add_text_chunk(kw.clone(), val.clone())
                    .map_err(|e| format!("png tEXt chunk error: {e}"))?;
            }
        }
        let mut writer = enc
            .write_header()
            .map_err(|e| format!("png header error: {e}"))?;
        writer
            .write_image_data(rgb)
            .map_err(|e| format!("png write error: {e}"))?;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn unpack_tile_plane_typed<const IS_BF16: bool>(
    raw: &[u8],
    tile_idx: usize,
    n_tokens: usize,
    patch_dim: usize,
    lh: usize,
    lw: usize,
    pt: usize,
    ph: usize,
    pw: usize,
    c: usize,
    t_idx: usize,
    t_rem: usize,
    dst_tile: &mut [f32],
) {
    let tw = lw * pw;
    let tile_base_elem = tile_idx * n_tokens * patch_dim;
    let inner_ct_off = (c * pt + t_rem) * (ph * pw);
    let patch_t_base = t_idx * (lh * lw);
    let elem_bytes = if IS_BF16 { 2 } else { 4 };
    let row_bytes = pw * elem_bytes;
    for hy in 0..lh {
        let patch_row_base = patch_t_base + hy * lw;
        let y_base = hy * ph;
        for wx in 0..lw {
            let p_idx = patch_row_base + wx;
            let src_base = tile_base_elem + p_idx * patch_dim + inner_ct_off;
            let x_base = wx * pw;
            for py in 0..ph {
                let row_dst = (y_base + py) * tw + x_base;
                let row_src_byte = (src_base + py * pw) * elem_bytes;
                let dst_row = &mut dst_tile[row_dst..row_dst + pw];
                let src_row = &raw[row_src_byte..row_src_byte + row_bytes];
                if IS_BF16 {
                    for (d, b) in dst_row.iter_mut().zip(src_row.as_chunks::<2>().0) {
                        *d = bf16_le_to_f32(b[0], b[1]);
                    }
                } else {
                    for (d, b) in dst_row.iter_mut().zip(src_row.as_chunks::<4>().0) {
                        *d = f32::from_le_bytes(*b);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_tile_plane(
    raw: &[u8],
    is_bf16: bool,
    tile_idx: usize,
    n_tokens: usize,
    patch_dim: usize,
    lh: usize,
    lw: usize,
    pt: usize,
    ph: usize,
    pw: usize,
    c: usize,
    t_idx: usize,
    t_rem: usize,
    dst_tile: &mut [f32],
) {
    if is_bf16 {
        unpack_tile_plane_typed::<true>(
            raw, tile_idx, n_tokens, patch_dim, lh, lw, pt, ph, pw, c, t_idx, t_rem, dst_tile,
        );
    } else {
        unpack_tile_plane_typed::<false>(
            raw, tile_idx, n_tokens, patch_dim, lh, lw, pt, ph, pw, c, t_idx, t_rem, dst_tile,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn unpatchify_and_stitch_impl(
    raw: &[u8],
    canvas: &mut [f32],
    is_bf16: bool,
    n_tiles: usize,
    n_tokens: usize,
    lt: usize,
    lh: usize,
    lw: usize,
    c_out: usize,
    pt: usize,
    ph: usize,
    pw: usize,
    y_idx: &[usize],
    y_overlap: &[usize],
    x_idx: &[usize],
    x_overlap: &[usize],
    height: usize,
    width: usize,
) -> Result<(), String> {
    let n_rows = y_idx.len();
    let n_cols = x_idx.len();
    let grid_tiles = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| "tile grid overflow".to_string())?;
    if n_rows == 0 || n_cols == 0 || grid_tiles != n_tiles {
        return Err(format!(
            "tile grid {}x{} != n_tiles {}",
            n_rows, n_cols, n_tiles
        ));
    }
    if c_out == 0 || lt == 0 || lh == 0 || lw == 0 || pt == 0 || ph == 0 || pw == 0 || height == 0 || width == 0 {
        return Err("dimensions must be non-zero".to_string());
    }
    if y_overlap.len() + 1 < n_rows || x_overlap.len() + 1 < n_cols {
        return Err("overlap length mismatch".to_string());
    }
    let patch_dim = c_out
        .checked_mul(pt)
        .and_then(|v| v.checked_mul(ph))
        .and_then(|v| v.checked_mul(pw))
        .ok_or_else(|| "patch_dim overflow".to_string())?;
    let n_patch = lt
        .checked_mul(lh)
        .and_then(|v| v.checked_mul(lw))
        .ok_or_else(|| "n_patch overflow".to_string())?;
    if n_tokens < n_patch {
        return Err(format!("n_tokens {} < n_patch {}", n_tokens, n_patch));
    }
    let elem_bytes = if is_bf16 { 2 } else { 4 };
    let need_raw = n_tiles
        .checked_mul(n_tokens)
        .and_then(|v| v.checked_mul(patch_dim))
        .and_then(|v| v.checked_mul(elem_bytes))
        .ok_or_else(|| "raw buffer size overflow".to_string())?;
    if raw.len() < need_raw {
        return Err(format!("raw buffer len {} < need {}", raw.len(), need_raw));
    }
    let t_frames = lt
        .checked_mul(pt)
        .ok_or_else(|| "t_frames overflow".to_string())?;
    let plane_len = height
        .checked_mul(width)
        .ok_or_else(|| "canvas plane size overflow".to_string())?;
    let need_canvas = c_out
        .checked_mul(t_frames)
        .and_then(|v| v.checked_mul(plane_len))
        .ok_or_else(|| "canvas size overflow".to_string())?;
    if canvas.len() != need_canvas {
        return Err(format!(
            "canvas len {} != expected {}",
            canvas.len(),
            need_canvas
        ));
    }
    let th = lh
        .checked_mul(ph)
        .ok_or_else(|| "tile height overflow".to_string())?;
    let tw = lw
        .checked_mul(pw)
        .ok_or_else(|| "tile width overflow".to_string())?;
    let tile_px = th
        .checked_mul(tw)
        .ok_or_else(|| "tile pixel count overflow".to_string())?;
    let strip_px = th
        .checked_mul(width)
        .ok_or_else(|| "row strip pixel count overflow".to_string())?;

    // Validate tile placements fit within canvas bounds and match y_idx/x_idx before parallel write.
    let mut row_specs = Vec::with_capacity(n_rows);
    let mut out_y = 0usize;
    for i in 0..n_rows {
        if y_idx[i] != out_y {
            return Err(format!("y_idx[{i}]={} != expected {out_y}", y_idx[i]));
        }
        let y_trim = if i + 1 < n_rows {
            y_overlap.get(i).copied().unwrap_or(0)
        } else {
            0
        };
        if y_trim > th {
            return Err("y_overlap exceeds tile height".to_string());
        }
        let eff_h = th - y_trim;
        if i > 0 && y_overlap[i - 1] > eff_h {
            return Err(format!(
                "y_overlap[{}]={} exceeds effective row height {}",
                i - 1,
                y_overlap[i - 1],
                eff_h
            ));
        }
        if out_y + eff_h > height {
            return Err("stitched tiles exceed canvas height".to_string());
        }
        row_specs.push((out_y, eff_h));
        out_y += eff_h;
    }
    let mut col_specs = Vec::with_capacity(n_cols);
    let mut out_x = 0usize;
    for j in 0..n_cols {
        if x_idx[j] != out_x {
            return Err(format!("x_idx[{j}]={} != expected {out_x}", x_idx[j]));
        }
        let x_trim = if j + 1 < n_cols {
            x_overlap.get(j).copied().unwrap_or(0)
        } else {
            0
        };
        if x_trim > tw {
            return Err("x_overlap exceeds tile width".to_string());
        }
        let eff_w = tw - x_trim;
        if j > 0 && x_overlap[j - 1] > eff_w {
            return Err(format!(
                "x_overlap[{}]={} exceeds effective col width {}",
                j - 1,
                x_overlap[j - 1],
                eff_w
            ));
        }
        if out_x + eff_w > width {
            return Err("stitched tiles exceed canvas width".to_string());
        }
        col_specs.push((out_x, eff_w));
        out_x += eff_w;
    }
    if out_y != height || out_x != width {
        return Err(format!(
            "stitched tiles cover {out_y}x{out_x} != canvas {height}x{width}"
        ));
    }

    let direct_single_col = n_cols == 1 && col_specs[0].1 == width && tw == width;
    let direct_single_row = n_rows == 1 && row_specs[0].1 == height && th == height;
    let tile_scratch_len = if direct_single_col { 0 } else { tile_px };
    let prev_strip_len = if n_rows > 1 { strip_px } else { 0 };
    let cur_strip_len = if direct_single_row { 0 } else { strip_px };
    let x_weights: Vec<Vec<(f32, f32)>> = (0..n_cols)
        .map(|j| {
            let (_ox, eff_w) = col_specs[j];
            let ov_x = if j > 0 && x_overlap[j - 1] > 0 {
                x_overlap[j - 1].min(eff_w).min(tw)
            } else {
                0
            };
            if ov_x == 0 {
                return Vec::new();
            }
            let inv_ov = 1.0f32 / (ov_x as f32);
            (0..ov_x)
                .map(|col| {
                    let wx = (col as f32) * inv_ov;
                    (wx, 1.0f32 - wx)
                })
                .collect()
        })
        .collect();

    // Parallelize across (c, t) planes on bounded 4-thread pool; separable 2D bilinear stitch
    // (horizontal blend across full 0..th into cur_strip, then vertical blend with prev_strip)
    // eliminates (i>0, j>0) corner discontinuities while reusing one scratch set per rayon worker.
    // For single-row layouts (e.g. 1280x704 n_rows=1, n_cols=2), Pass 1 writes directly into `plane`
    // eliminating the per-frame full-plane Pass 2 memcpy (~2.63 GB per 243f clip, bit-exact).
    media_pool()?.install(|| {
        canvas
            .par_chunks_exact_mut(plane_len)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0f32; tile_scratch_len],
                        vec![0.0f32; tile_scratch_len],
                        vec![0.0f32; prev_strip_len],
                        vec![0.0f32; cur_strip_len],
                    )
                },
                |(cur_tile, prev_x_tile, prev_strip, cur_strip), (plane_idx, plane)| {
                    let c = plane_idx / t_frames;
                    let t = plane_idx % t_frames;
                    let t_idx = t / pt;
                    let t_rem = t % pt;

                    for i in 0..n_rows {
                        let (oy, eff_h) = row_specs[i];
                        let strip_dst: &mut [f32] = if direct_single_row {
                            plane
                        } else {
                            cur_strip.as_mut_slice()
                        };
                        // Pass 1: Horizontal stitch across full tile height (0..th) into strip_dst
                        for j in 0..n_cols {
                            let (ox, eff_w) = col_specs[j];
                            let tile_idx = i * n_cols + j;
                            if direct_single_col {
                                unpack_tile_plane(
                                    raw, is_bf16, tile_idx, n_tokens, patch_dim, lh, lw, pt, ph, pw,
                                    c, t_idx, t_rem, strip_dst,
                                );
                                continue;
                            }
                            unpack_tile_plane(
                                raw,
                                is_bf16,
                                tile_idx,
                                n_tokens,
                                patch_dim,
                                lh,
                                lw,
                                pt,
                                ph,
                                pw,
                                c,
                                t_idx,
                                t_rem,
                                cur_tile,
                            );
                            let xw = &x_weights[j];
                            let ov_x = xw.len();
                            if ov_x > 0 {
                                let x0 = tw - x_overlap[j - 1];
                                for r in 0..th {
                                    let d_off = r * width + ox;
                                    let s_off = r * tw;
                                    let p_off = s_off + x0;
                                    let dst_ov = &mut strip_dst[d_off..d_off + ov_x];
                                    let cur_ov = &cur_tile[s_off..s_off + ov_x];
                                    let prev_ov = &prev_x_tile[p_off..p_off + ov_x];
                                    for col in 0..ov_x {
                                        let (wx, omw) = xw[col];
                                        dst_ov[col] = cur_ov[col] * wx + prev_ov[col] * omw;
                                    }
                                    if eff_w > ov_x {
                                        strip_dst[d_off + ov_x..d_off + eff_w]
                                            .copy_from_slice(&cur_tile[s_off + ov_x..s_off + eff_w]);
                                    }
                                }
                            } else {
                                for r in 0..th {
                                    let d_off = r * width + ox;
                                    let s_off = r * tw;
                                    strip_dst[d_off..d_off + eff_w]
                                        .copy_from_slice(&cur_tile[s_off..s_off + eff_w]);
                                }
                            }
                            std::mem::swap(prev_x_tile, cur_tile);
                        }

                        if direct_single_row {
                            continue;
                        }

                        // Pass 2: Vertical blend of horizontally-stitched cur_strip with prev_strip into plane
                        if i > 0 && y_overlap[i - 1] > 0 {
                            let ov_raw = y_overlap[i - 1];
                            let ov_y = ov_raw.min(eff_h).min(th);
                            let y0 = th - ov_raw;
                            let inv_ov = 1.0f32 / (ov_y as f32);
                            for r in 0..ov_y {
                                let wy = (r as f32) * inv_ov;
                                let omw = 1.0f32 - wy;
                                let dst_row = &mut plane[(oy + r) * width..(oy + r + 1) * width];
                                let cur_row = &cur_strip[r * width..(r + 1) * width];
                                let prev_row = &prev_strip[(y0 + r) * width..(y0 + r + 1) * width];
                                for col in 0..width {
                                    dst_row[col] = cur_row[col] * wy + prev_row[col] * omw;
                                }
                            }
                            if eff_h > ov_y {
                                let rem_start = (oy + ov_y) * width;
                                let rem_end = (oy + eff_h) * width;
                                plane[rem_start..rem_end]
                                    .copy_from_slice(&cur_strip[ov_y * width..eff_h * width]);
                            }
                        } else if eff_h > 0 {
                            plane[oy * width..(oy + eff_h) * width]
                                .copy_from_slice(&cur_strip[0..eff_h * width]);
                        }
                        if i + 1 < n_rows {
                            std::mem::swap(prev_strip, cur_strip);
                        }
                    }
                },
            );
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn unpatchify_stitch_image_rgb_u8_impl(
    raw: &[u8],
    rgb_out: &mut [u8],
    is_bf16: bool,
    n_tiles: usize,
    n_tokens: usize,
    lh: usize,
    lw: usize,
    ph: usize,
    pw: usize,
    y_idx: &[usize],
    y_overlap: &[usize],
    x_idx: &[usize],
    x_overlap: &[usize],
    height: usize,
    width: usize,
    pixel_mean: [f32; RGB_CHANNELS],
    pixel_std: [f32; RGB_CHANNELS],
) -> Result<(), String> {
    let n_rows = y_idx.len();
    let n_cols = x_idx.len();
    let grid_tiles = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| "tile grid overflow".to_string())?;
    if n_rows == 0 || n_cols == 0 || grid_tiles != n_tiles {
        return Err(format!(
            "tile grid {}x{} != n_tiles {}",
            n_rows, n_cols, n_tiles
        ));
    }
    if lh == 0 || lw == 0 || ph == 0 || pw == 0 || height == 0 || width == 0 {
        return Err("dimensions must be non-zero".to_string());
    }
    if y_overlap.len() + 1 < n_rows || x_overlap.len() + 1 < n_cols {
        return Err("overlap length mismatch".to_string());
    }
    let patch_dim = RGB_CHANNELS
        .checked_mul(ph)
        .and_then(|v| v.checked_mul(pw))
        .ok_or_else(|| "patch_dim overflow".to_string())?;
    let n_patch = lh
        .checked_mul(lw)
        .ok_or_else(|| "n_patch overflow".to_string())?;
    if n_tokens < n_patch {
        return Err(format!("n_tokens {} < n_patch {}", n_tokens, n_patch));
    }
    let elem_bytes = if is_bf16 { 2 } else { 4 };
    let need_raw = n_tiles
        .checked_mul(n_tokens)
        .and_then(|v| v.checked_mul(patch_dim))
        .and_then(|v| v.checked_mul(elem_bytes))
        .ok_or_else(|| "raw buffer size overflow".to_string())?;
    if raw.len() < need_raw {
        return Err(format!("raw buffer len {} < need {}", raw.len(), need_raw));
    }
    let plane_len = height
        .checked_mul(width)
        .ok_or_else(|| "image plane size overflow".to_string())?;
    let need_rgb = plane_len
        .checked_mul(RGB_CHANNELS)
        .ok_or_else(|| "rgb output size overflow".to_string())?;
    if rgb_out.len() != need_rgb {
        return Err(format!("rgb_out len {} != expected {}", rgb_out.len(), need_rgb));
    }
    let th = lh.checked_mul(ph).ok_or_else(|| "tile height overflow".to_string())?;
    let tw = lw.checked_mul(pw).ok_or_else(|| "tile width overflow".to_string())?;
    let tile_px = th.checked_mul(tw).ok_or_else(|| "tile pixel count overflow".to_string())?;
    let strip_px = th.checked_mul(width).ok_or_else(|| "row strip pixel count overflow".to_string())?;
    let row_rgb_bytes = width
        .checked_mul(RGB_CHANNELS)
        .ok_or_else(|| "row byte size overflow".to_string())?;

    let mut row_specs = Vec::with_capacity(n_rows);
    let mut out_y = 0usize;
    for i in 0..n_rows {
        if y_idx[i] != out_y {
            return Err(format!("y_idx[{i}]={} != expected {out_y}", y_idx[i]));
        }
        let y_trim = if i + 1 < n_rows { y_overlap.get(i).copied().unwrap_or(0) } else { 0 };
        if y_trim > th {
            return Err("y_overlap exceeds tile height".to_string());
        }
        let eff_h = th - y_trim;
        if i > 0 && y_overlap[i - 1] > eff_h {
            return Err(format!(
                "y_overlap[{}]={} exceeds effective row height {}",
                i - 1,
                y_overlap[i - 1],
                eff_h
            ));
        }
        if out_y + eff_h > height {
            return Err("stitched tiles exceed canvas height".to_string());
        }
        row_specs.push((out_y, eff_h));
        out_y += eff_h;
    }
    let mut col_specs = Vec::with_capacity(n_cols);
    let mut out_x = 0usize;
    for j in 0..n_cols {
        if x_idx[j] != out_x {
            return Err(format!("x_idx[{j}]={} != expected {out_x}", x_idx[j]));
        }
        let x_trim = if j + 1 < n_cols { x_overlap.get(j).copied().unwrap_or(0) } else { 0 };
        if x_trim > tw {
            return Err("x_overlap exceeds tile width".to_string());
        }
        let eff_w = tw - x_trim;
        if j > 0 && x_overlap[j - 1] > eff_w {
            return Err(format!(
                "x_overlap[{}]={} exceeds effective col width {}",
                j - 1,
                x_overlap[j - 1],
                eff_w
            ));
        }
        if out_x + eff_w > width {
            return Err("stitched tiles exceed canvas width".to_string());
        }
        col_specs.push((out_x, eff_w));
        out_x += eff_w;
    }
    if out_y != height || out_x != width {
        return Err(format!(
            "stitched tiles cover {out_y}x{out_x} != canvas {height}x{width}"
        ));
    }

    // Stream one tile-row strip at a time across R/G/B (avoids 201 MB full-image FP32 canvas at 16MP!).
    let prev_strip_len = if n_rows > 1 { strip_px } else { 0 };
    let mut cur_strips: [Vec<f32>; RGB_CHANNELS] = [
        vec![0.0f32; strip_px],
        vec![0.0f32; strip_px],
        vec![0.0f32; strip_px],
    ];
    let mut prev_strips: [Vec<f32>; RGB_CHANNELS] = [
        vec![0.0f32; prev_strip_len],
        vec![0.0f32; prev_strip_len],
        vec![0.0f32; prev_strip_len],
    ];
    let (mr, mg, mb) = (pixel_mean[0], pixel_mean[1], pixel_mean[2]);
    let (sr, sg, sb) = (pixel_std[0], pixel_std[1], pixel_std[2]);

    let direct_single_col = n_cols == 1 && col_specs[0].1 == width && tw == width;
    let scratch_len = if direct_single_col { 0 } else { tile_px };
    let x_weights: Vec<Vec<(f32, f32)>> = (0..n_cols)
        .map(|j| {
            let (_ox, eff_w) = col_specs[j];
            let ov_x = if j > 0 && x_overlap[j - 1] > 0 {
                x_overlap[j - 1].min(eff_w).min(tw)
            } else {
                0
            };
            if ov_x == 0 {
                return Vec::new();
            }
            let inv_ov = 1.0f32 / (ov_x as f32);
            (0..ov_x)
                .map(|col| {
                    let wx = (col as f32) * inv_ov;
                    (wx, 1.0f32 - wx)
                })
                .collect()
        })
        .collect();
    let mut cur_tiles: [Vec<f32>; RGB_CHANNELS] = [
        vec![0.0f32; scratch_len],
        vec![0.0f32; scratch_len],
        vec![0.0f32; scratch_len],
    ];
    let mut prev_x_tiles: [Vec<f32>; RGB_CHANNELS] = [
        vec![0.0f32; scratch_len],
        vec![0.0f32; scratch_len],
        vec![0.0f32; scratch_len],
    ];

    media_pool()?.install(|| {
        for i in 0..n_rows {
            let (oy, eff_h) = row_specs[i];
            // Pass 1: Horizontally stitch R, G, B strips for tile-row i in parallel across 3 channels.
            cur_strips
                .par_iter_mut()
                .zip(cur_tiles.par_iter_mut())
                .zip(prev_x_tiles.par_iter_mut())
                .enumerate()
                .for_each(|(c, ((cur_strip, cur_tile), prev_x_tile))| {
                    for j in 0..n_cols {
                        let (ox, eff_w) = col_specs[j];
                        let tile_idx = i * n_cols + j;
                        if direct_single_col {
                            unpack_tile_plane(
                                raw, is_bf16, tile_idx, n_tokens, patch_dim, lh, lw, 1, ph, pw, c, 0, 0,
                                cur_strip,
                            );
                            continue;
                        }
                        unpack_tile_plane(
                            raw, is_bf16, tile_idx, n_tokens, patch_dim, lh, lw, 1, ph, pw, c, 0, 0,
                            cur_tile,
                        );
                        let xw = &x_weights[j];
                        let ov_x = xw.len();
                        if ov_x > 0 {
                            let x0 = tw - x_overlap[j - 1];
                            for r in 0..th {
                                let d_off = r * width + ox;
                                let s_off = r * tw;
                                let p_off = s_off + x0;
                                let dst_ov = &mut cur_strip[d_off..d_off + ov_x];
                                let cur_ov = &cur_tile[s_off..s_off + ov_x];
                                let prev_ov = &prev_x_tile[p_off..p_off + ov_x];
                                for col in 0..ov_x {
                                    let (wx, omw) = xw[col];
                                    dst_ov[col] = cur_ov[col] * wx + prev_ov[col] * omw;
                                }
                                if eff_w > ov_x {
                                    cur_strip[d_off + ov_x..d_off + eff_w]
                                        .copy_from_slice(&cur_tile[s_off + ov_x..s_off + eff_w]);
                                }
                            }
                        } else {
                            for r in 0..th {
                                let d_off = r * width + ox;
                                let s_off = r * tw;
                                cur_strip[d_off..d_off + eff_w]
                                    .copy_from_slice(&cur_tile[s_off..s_off + eff_w]);
                            }
                        }
                        std::mem::swap(prev_x_tile, cur_tile);
                    }
                });

            // Pass 2: Vertically blend strip i directly into rgb_out[oy..oy+eff_h] with denorm + u8 pack.
            let ov_y = if i > 0 && y_overlap[i - 1] > 0 {
                y_overlap[i - 1].min(eff_h).min(th)
            } else {
                0
            };
            let y0 = if ov_y > 0 { th - y_overlap[i - 1] } else { 0 };
            let inv_ov_y = if ov_y > 0 { 1.0f32 / (ov_y as f32) } else { 0.0f32 };
            let out_slice = &mut rgb_out[oy * row_rgb_bytes..(oy + eff_h) * row_rgb_bytes];
            let [cr, cg, cb] = &cur_strips;
            let [pr, pg, pb] = &prev_strips;
            out_slice
                .par_chunks_exact_mut(row_rgb_bytes)
                .enumerate()
                .for_each(|(r, dst_row)| {
                    let c_off = r * width;
                    if r < ov_y {
                        let wy = (r as f32) * inv_ov_y;
                        let omw = 1.0f32 - wy;
                        let p_off = (y0 + r) * width;
                        for x in 0..width {
                            let rv = cr[c_off + x] * wy + pr[p_off + x] * omw;
                            let gv = cg[c_off + x] * wy + pg[p_off + x] * omw;
                            let bv = cb[c_off + x] * wy + pb[p_off + x] * omw;
                            let d = x * RGB_CHANNELS;
                            dst_row[d] = clamp_u8((rv * sr + mr).clamp(0.0, 1.0) * PIXEL_U8_SCALE);
                            dst_row[d + 1] = clamp_u8((gv * sg + mg).clamp(0.0, 1.0) * PIXEL_U8_SCALE);
                            dst_row[d + 2] = clamp_u8((bv * sb + mb).clamp(0.0, 1.0) * PIXEL_U8_SCALE);
                        }
                    } else {
                        for x in 0..width {
                            let d = x * RGB_CHANNELS;
                            dst_row[d] = clamp_u8((cr[c_off + x] * sr + mr).clamp(0.0, 1.0) * PIXEL_U8_SCALE);
                            dst_row[d + 1] = clamp_u8((cg[c_off + x] * sg + mg).clamp(0.0, 1.0) * PIXEL_U8_SCALE);
                            dst_row[d + 2] = clamp_u8((cb[c_off + x] * sb + mb).clamp(0.0, 1.0) * PIXEL_U8_SCALE);
                        }
                    }
                });
            if i + 1 < n_rows {
                std::mem::swap(&mut prev_strips, &mut cur_strips);
            }
        }
    });
    Ok(())
}

#[inline(always)]
fn clamp_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0).round_ties_even() as u8
}

const LAYOUT_CTHW: u8 = 0;
const LAYOUT_NCHW: u8 = 1;
const LAYOUT_NHWC: u8 = 2;

fn yuv420p_expected_bytes(t: usize, h: usize, w: usize) -> Result<(usize, usize, usize), String> {
    if h == 0 || w == 0 || !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        return Err(format!("YUV420P requires even non-zero H,W, got {h}x{w}"));
    }
    let hw = h
        .checked_mul(w)
        .ok_or_else(|| "YUV frame pixel count overflow".to_string())?;
    let uv_size = (w / 2)
        .checked_mul(h / 2)
        .ok_or_else(|| "YUV uv size overflow".to_string())?;
    let frame_bytes = hw
        .checked_add(uv_size.checked_mul(2).ok_or_else(|| "YUV uv size overflow".to_string())?)
        .ok_or_else(|| "YUV frame bytes overflow".to_string())?;
    let total_out = t
        .checked_mul(frame_bytes)
        .ok_or_else(|| "YUV output buffer overflow".to_string())?;
    Ok((hw, frame_bytes, total_out))
}

fn frames_f32_to_yuv420p_into_slice(
    src: &[f32],
    out: &mut [u8],
    t: usize,
    h: usize,
    w: usize,
    layout: u8,
    bt709: bool,
) -> Result<(), String> {
    if layout > LAYOUT_NHWC {
        return Err(format!("invalid layout {layout} (expected 0=CTHW, 1=NCHW, 2=NHWC)"));
    }
    let (hw, frame_bytes, total_out) = yuv420p_expected_bytes(t, h, w)?;
    let need_f32 = t
        .checked_mul(RGB_CHANNELS)
        .and_then(|v| v.checked_mul(hw))
        .ok_or_else(|| "YUV input length overflow".to_string())?;
    if src.len() != need_f32 {
        return Err(format!(
            "src len {} != expected {} (T={t}, H={h}, W={w})",
            src.len(),
            need_f32
        ));
    }
    if out.len() != total_out {
        return Err(format!("dst len {} != expected {}", out.len(), total_out));
    }
    if t == 0 {
        return Ok(());
    }

    let (kr, kg, kb) = if bt709 {
        (0.2126f32, 0.7152f32, 0.0722f32)
    } else {
        (0.299f32, 0.587f32, 0.114f32)
    };
    let u_scale = 0.5f32 / (1.0f32 - kb);
    let v_scale = 0.5f32 / (1.0f32 - kr);

    let y_size = hw;
    let uv_w = w / 2;
    let uv_h = h / 2;
    let uv_size = uv_w * uv_h;
    let plane_stride_c = t * hw;
    let frame_stride = RGB_CHANNELS * hw;

    // Single-pass fused 2-row Y + 2x2 UV kernel: halves FP32 DRAM read traffic vs separate Y/UV passes.
    media_pool()?.install(|| {
        out.par_chunks_exact_mut(frame_bytes)
            .enumerate()
            .for_each(|(ti, fbuf)| {
                let (y_dst, uv_dst) = fbuf.split_at_mut(y_size);
                let (u_dst, v_dst) = uv_dst.split_at_mut(uv_size);

                if layout == LAYOUT_NHWC {
                    let base = ti * frame_stride;
                    let row_stride = w * RGB_CHANNELS;
                    for uy in 0..uv_h {
                        let y0 = (2 * uy) * w;
                        let urow = uy * uv_w;
                        let s0 = &src[base + (2 * uy) * row_stride..base + (2 * uy + 1) * row_stride];
                        let s1 = &src[base + (2 * uy + 1) * row_stride..base + (2 * uy + 2) * row_stride];
                        let (y0_dst, y1_dst) = y_dst[y0..y0 + 2 * w].split_at_mut(w);
                        let u_row = &mut u_dst[urow..urow + uv_w];
                        let v_row = &mut v_dst[urow..urow + uv_w];
                        for ((((p0, p1), (yp0, yp1)), u_out), v_out) in s0
                            .as_chunks::<6>()
                            .0
                            .iter()
                            .zip(s1.as_chunks::<6>().0.iter())
                            .zip(
                                y0_dst
                                    .as_chunks_mut::<2>()
                                    .0
                                    .iter_mut()
                                    .zip(y1_dst.as_chunks_mut::<2>().0.iter_mut()),
                            )
                            .zip(u_row.iter_mut())
                            .zip(v_row.iter_mut())
                        {
                            let r00 = p0[0].clamp(0.0, 1.0);
                            let g00 = p0[1].clamp(0.0, 1.0);
                            let b00 = p0[2].clamp(0.0, 1.0);
                            let r01 = p0[3].clamp(0.0, 1.0);
                            let g01 = p0[4].clamp(0.0, 1.0);
                            let b01 = p0[5].clamp(0.0, 1.0);
                            let r10 = p1[0].clamp(0.0, 1.0);
                            let g10 = p1[1].clamp(0.0, 1.0);
                            let b10 = p1[2].clamp(0.0, 1.0);
                            let r11 = p1[3].clamp(0.0, 1.0);
                            let g11 = p1[4].clamp(0.0, 1.0);
                            let b11 = p1[5].clamp(0.0, 1.0);
                            yp0[0] = clamp_u8(16.0 + 219.0 * (kr * r00 + kg * g00 + kb * b00));
                            yp0[1] = clamp_u8(16.0 + 219.0 * (kr * r01 + kg * g01 + kb * b01));
                            yp1[0] = clamp_u8(16.0 + 219.0 * (kr * r10 + kg * g10 + kb * b10));
                            yp1[1] = clamp_u8(16.0 + 219.0 * (kr * r11 + kg * g11 + kb * b11));
                            let r = 0.25 * (r00 + r01 + r10 + r11);
                            let g = 0.25 * (g00 + g01 + g10 + g11);
                            let b = 0.25 * (b00 + b01 + b10 + b11);
                            let y = kr * r + kg * g + kb * b;
                            *u_out = clamp_u8(128.0 + 224.0 * ((b - y) * u_scale));
                            *v_out = clamp_u8(128.0 + 224.0 * ((r - y) * v_scale));
                        }
                    }
                    return;
                }

                let (r_off, g_off, b_off) = if layout == LAYOUT_CTHW {
                    (
                        ti * hw,
                        plane_stride_c + ti * hw,
                        2 * plane_stride_c + ti * hw,
                    )
                } else {
                    (
                        ti * frame_stride,
                        ti * frame_stride + hw,
                        ti * frame_stride + 2 * hw,
                    )
                };

                for uy in 0..uv_h {
                    let y0 = (2 * uy) * w;
                    let y1 = y0 + w;
                    let urow = uy * uv_w;
                    let r0 = &src[r_off + y0..r_off + y0 + w];
                    let r1 = &src[r_off + y1..r_off + y1 + w];
                    let g0 = &src[g_off + y0..g_off + y0 + w];
                    let g1 = &src[g_off + y1..g_off + y1 + w];
                    let b0 = &src[b_off + y0..b_off + y0 + w];
                    let b1 = &src[b_off + y1..b_off + y1 + w];
                    let (y0_dst, y1_dst) = y_dst[y0..y0 + 2 * w].split_at_mut(w);
                    let u_row = &mut u_dst[urow..urow + uv_w];
                    let v_row = &mut v_dst[urow..urow + uv_w];
                    for ((((((((rp0, rp1), gp0), gp1), bp0), bp1), (yp0, yp1)), u_out), v_out) in r0
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(r1.as_chunks::<2>().0.iter())
                        .zip(g0.as_chunks::<2>().0.iter())
                        .zip(g1.as_chunks::<2>().0.iter())
                        .zip(b0.as_chunks::<2>().0.iter())
                        .zip(b1.as_chunks::<2>().0.iter())
                        .zip(
                            y0_dst
                                .as_chunks_mut::<2>()
                                .0
                                .iter_mut()
                                .zip(y1_dst.as_chunks_mut::<2>().0.iter_mut()),
                        )
                        .zip(u_row.iter_mut())
                        .zip(v_row.iter_mut())
                    {
                        let r00 = rp0[0].clamp(0.0, 1.0);
                        let r01 = rp0[1].clamp(0.0, 1.0);
                        let r10 = rp1[0].clamp(0.0, 1.0);
                        let r11 = rp1[1].clamp(0.0, 1.0);
                        let g00 = gp0[0].clamp(0.0, 1.0);
                        let g01 = gp0[1].clamp(0.0, 1.0);
                        let g10 = gp1[0].clamp(0.0, 1.0);
                        let g11 = gp1[1].clamp(0.0, 1.0);
                        let b00 = bp0[0].clamp(0.0, 1.0);
                        let b01 = bp0[1].clamp(0.0, 1.0);
                        let b10 = bp1[0].clamp(0.0, 1.0);
                        let b11 = bp1[1].clamp(0.0, 1.0);
                        yp0[0] = clamp_u8(16.0 + 219.0 * (kr * r00 + kg * g00 + kb * b00));
                        yp0[1] = clamp_u8(16.0 + 219.0 * (kr * r01 + kg * g01 + kb * b01));
                        yp1[0] = clamp_u8(16.0 + 219.0 * (kr * r10 + kg * g10 + kb * b10));
                        yp1[1] = clamp_u8(16.0 + 219.0 * (kr * r11 + kg * g11 + kb * b11));
                        let r = 0.25 * (r00 + r01 + r10 + r11);
                        let g = 0.25 * (g00 + g01 + g10 + g11);
                        let b = 0.25 * (b00 + b01 + b10 + b11);
                        let y = kr * r + kg * g + kb * b;
                        *u_out = clamp_u8(128.0 + 224.0 * ((b - y) * u_scale));
                        *v_out = clamp_u8(128.0 + 224.0 * ((r - y) * v_scale));
                    }
                }
            });
    });
    Ok(())
}

#[cfg(test)]
fn frames_f32_to_yuv420p_impl(
    src: &[f32],
    t: usize,
    h: usize,
    w: usize,
    layout: u8,
    bt709: bool,
) -> Result<Vec<u8>, String> {
    let (_hw, _fb, total_out) = yuv420p_expected_bytes(t, h, w)?;
    let mut out = vec![0u8; total_out];
    frames_f32_to_yuv420p_into_slice(src, &mut out, t, h, w, layout, bt709)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (rgb, width, height, fast=true, text_chunks=None))]
fn encode_png_rgb<'py>(
    py: Python<'py>,
    rgb: &[u8],
    width: u32,
    height: u32,
    fast: bool,
    text_chunks: Option<Vec<(String, String)>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let encoded = py
        .allow_threads(|| encode_png_rgb_impl(rgb, width, height, fast, text_chunks.as_deref()))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &encoded))
}

#[pyfunction]
#[pyo3(signature = (rgb_ptr, rgb_nbytes, width, height, fast=true, text_chunks=None))]
fn encode_png_rgb_ptr<'py>(
    py: Python<'py>,
    rgb_ptr: usize,
    rgb_nbytes: usize,
    width: u32,
    height: u32,
    fast: bool,
    text_chunks: Option<Vec<(String, String)>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(RGB_CHANNELS))
        .ok_or_else(|| PyValueError::new_err("image dimensions overflow"))?;
    if rgb_nbytes != expected {
        return Err(PyValueError::new_err(format!(
            "rgb_nbytes {rgb_nbytes} != expected {expected}"
        )));
    }
    validate_ptr_range("rgb_ptr", rgb_ptr, rgb_nbytes, 1).map_err(PyValueError::new_err)?;
    let encoded = py
        .allow_threads(|| {
            // SAFETY: Caller passes a live C-contiguous uint8 numpy/torch buffer pinned on the calling thread.
            let rgb = unsafe { std::slice::from_raw_parts(rgb_ptr as *const u8, rgb_nbytes) };
            encode_png_rgb_impl(rgb, width, height, fast, text_chunks.as_deref())
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &encoded))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn unpatchify_and_stitch_ptr(
    py: Python<'_>,
    outs_ptr: usize,
    outs_nbytes: usize,
    canvas_ptr: usize,
    canvas_elems: usize,
    is_bf16: bool,
    n_tiles: usize,
    n_tokens: usize,
    lt: usize,
    lh: usize,
    lw: usize,
    c_out: usize,
    pt: usize,
    ph: usize,
    pw: usize,
    y_idx: Vec<usize>,
    y_overlap: Vec<usize>,
    x_idx: Vec<usize>,
    x_overlap: Vec<usize>,
    height: usize,
    width: usize,
) -> PyResult<()> {
    let canvas_bytes = canvas_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| PyValueError::new_err("canvas_elems byte-size overflow"))?;
    validate_ptr_range("outs_ptr", outs_ptr, outs_nbytes, 1).map_err(PyValueError::new_err)?;
    validate_ptr_range("canvas_ptr", canvas_ptr, canvas_bytes, std::mem::align_of::<f32>())
        .map_err(PyValueError::new_err)?;
    if ranges_overlap(outs_ptr, outs_nbytes, canvas_ptr, canvas_bytes) {
        return Err(PyValueError::new_err("outs_ptr and canvas_ptr memory ranges must not overlap"));
    }
    let res = py.allow_threads(|| {
        // SAFETY: Caller passes live contiguous tensors pinned on the calling thread; lengths validated inside impl.
        let raw = unsafe { std::slice::from_raw_parts(outs_ptr as *const u8, outs_nbytes) };
        let canvas = unsafe { std::slice::from_raw_parts_mut(canvas_ptr as *mut f32, canvas_elems) };
        unpatchify_and_stitch_impl(
            raw,
            canvas,
            is_bf16,
            n_tiles,
            n_tokens,
            lt,
            lh,
            lw,
            c_out,
            pt,
            ph,
            pw,
            &y_idx,
            &y_overlap,
            &x_idx,
            &x_overlap,
            height,
            width,
        )
    });
    res.map_err(|e| {
        if e.contains("rayon pool init failed") {
            PyRuntimeError::new_err(e)
        } else {
            PyValueError::new_err(e)
        }
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn unpatchify_stitch_image_rgb_u8_ptr(
    py: Python<'_>,
    outs_ptr: usize,
    outs_nbytes: usize,
    rgb_ptr: usize,
    rgb_nbytes: usize,
    is_bf16: bool,
    n_tiles: usize,
    n_tokens: usize,
    lh: usize,
    lw: usize,
    ph: usize,
    pw: usize,
    y_idx: Vec<usize>,
    y_overlap: Vec<usize>,
    x_idx: Vec<usize>,
    x_overlap: Vec<usize>,
    height: usize,
    width: usize,
    pixel_mean: [f32; RGB_CHANNELS],
    pixel_std: [f32; RGB_CHANNELS],
) -> PyResult<()> {
    validate_ptr_range("outs_ptr", outs_ptr, outs_nbytes, 1).map_err(PyValueError::new_err)?;
    validate_ptr_range("rgb_ptr", rgb_ptr, rgb_nbytes, 1).map_err(PyValueError::new_err)?;
    if ranges_overlap(outs_ptr, outs_nbytes, rgb_ptr, rgb_nbytes) {
        return Err(PyValueError::new_err("outs_ptr and rgb_ptr memory ranges must not overlap"));
    }
    let res = py.allow_threads(|| {
        // SAFETY: Caller passes live contiguous buffers pinned on the calling thread; lengths validated inside impl.
        let raw = unsafe { std::slice::from_raw_parts(outs_ptr as *const u8, outs_nbytes) };
        let rgb_out = unsafe { std::slice::from_raw_parts_mut(rgb_ptr as *mut u8, rgb_nbytes) };
        unpatchify_stitch_image_rgb_u8_impl(
            raw,
            rgb_out,
            is_bf16,
            n_tiles,
            n_tokens,
            lh,
            lw,
            ph,
            pw,
            &y_idx,
            &y_overlap,
            &x_idx,
            &x_overlap,
            height,
            width,
            pixel_mean,
            pixel_std,
        )
    });
    res.map_err(|e| {
        if e.contains("rayon pool init failed") {
            PyRuntimeError::new_err(e)
        } else {
            PyValueError::new_err(e)
        }
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (src_ptr, src_elems, t, h, w, layout=0, bt709=true))]
fn frames_f32_to_yuv420p_ptr<'py>(
    py: Python<'py>,
    src_ptr: usize,
    src_elems: usize,
    t: usize,
    h: usize,
    w: usize,
    layout: u8,
    bt709: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if layout > LAYOUT_NHWC {
        return Err(PyValueError::new_err(format!("unsupported layout {layout}")));
    }
    let (hw, _fb, total_out) = yuv420p_expected_bytes(t, h, w).map_err(PyValueError::new_err)?;
    let expected_elems = t
        .checked_mul(RGB_CHANNELS)
        .and_then(|v| v.checked_mul(hw))
        .ok_or_else(|| PyValueError::new_err("src expected_elems overflow"))?;
    if src_elems != expected_elems {
        return Err(PyValueError::new_err(format!(
            "src_elems={src_elems} != expected {expected_elems}"
        )));
    }
    if t == 0 {
        return Ok(PyBytes::new(py, &[]));
    }
    let src_bytes = src_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| PyValueError::new_err("src_elems byte-size overflow"))?;
    validate_ptr_range("src_ptr", src_ptr, src_bytes, std::mem::align_of::<f32>())
        .map_err(PyValueError::new_err)?;
    PyBytes::new_with(py, total_out, |dst| {
        py.allow_threads(|| {
            // SAFETY: Caller passes a live C-contiguous float32 tensor pinned on the calling thread.
            let src = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, src_elems) };
            frames_f32_to_yuv420p_into_slice(src, dst, t, h, w, layout, bt709)
        })
        .map_err(|e| {
            if e.contains("rayon pool init failed") {
                PyRuntimeError::new_err(e)
            } else {
                PyValueError::new_err(e)
            }
        })
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (src_ptr, src_elems, dst_ptr, dst_nbytes, t, h, w, layout=0, bt709=true))]
fn frames_f32_to_yuv420p_into_ptr(
    py: Python<'_>,
    src_ptr: usize,
    src_elems: usize,
    dst_ptr: usize,
    dst_nbytes: usize,
    t: usize,
    h: usize,
    w: usize,
    layout: u8,
    bt709: bool,
) -> PyResult<()> {
    if layout > LAYOUT_NHWC {
        return Err(PyValueError::new_err(format!("unsupported layout {layout}")));
    }
    let (hw, _fb, total_out) = yuv420p_expected_bytes(t, h, w).map_err(PyValueError::new_err)?;
    let expected_elems = t
        .checked_mul(RGB_CHANNELS)
        .and_then(|v| v.checked_mul(hw))
        .ok_or_else(|| PyValueError::new_err("src expected_elems overflow"))?;
    if src_elems != expected_elems {
        return Err(PyValueError::new_err(format!(
            "src_elems={src_elems} != expected {expected_elems}"
        )));
    }
    if dst_nbytes != total_out {
        return Err(PyValueError::new_err(format!(
            "dst_nbytes={dst_nbytes} != expected {total_out}"
        )));
    }
    if t == 0 {
        return Ok(());
    }
    let src_bytes = src_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| PyValueError::new_err("src_elems byte-size overflow"))?;
    validate_ptr_range("src_ptr", src_ptr, src_bytes, std::mem::align_of::<f32>())
        .map_err(PyValueError::new_err)?;
    validate_ptr_range("dst_ptr", dst_ptr, dst_nbytes, 1).map_err(PyValueError::new_err)?;
    if ranges_overlap(src_ptr, src_bytes, dst_ptr, dst_nbytes) {
        return Err(PyValueError::new_err("src_ptr and dst_ptr memory ranges must not overlap"));
    }
    py.allow_threads(|| {
        // SAFETY: Caller passes live non-overlapping contiguous buffers pinned on the calling thread.
        let src = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, src_elems) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_nbytes) };
        frames_f32_to_yuv420p_into_slice(src, dst, t, h, w, layout, bt709)
    })
    .map_err(|e| {
        if e.contains("rayon pool init failed") {
            PyRuntimeError::new_err(e)
        } else {
            PyValueError::new_err(e)
        }
    })
}

#[pymodule]
fn h3_fast_media(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_png_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(encode_png_rgb_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(unpatchify_and_stitch_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(unpatchify_stitch_image_rgb_u8_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(frames_f32_to_yuv420p_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(frames_f32_to_yuv420p_into_ptr, m)?)?;
    m.add("MEDIA_POOL_THREADS", MEDIA_POOL_THREADS)?;
    m.add("LAYOUT_CTHW", LAYOUT_CTHW)?;
    m.add("LAYOUT_NCHW", LAYOUT_NCHW)?;
    m.add("LAYOUT_NHWC", LAYOUT_NHWC)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_png_rgb_roundtrip() {
        let w = 16u32;
        let h = 8u32;
        let rgb: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| ((i * 37) % 256) as u8)
            .collect();
        let encoded = encode_png_rgb_impl(&rgb, w, h, true, None).expect("encode png");
        assert_eq!(&encoded[..8], b"\x89PNG\r\n\x1a\n");
        let dec = png::Decoder::new(Cursor::new(&encoded));
        let mut reader = dec.read_info().expect("read png info");
        let mut decoded = vec![0u8; reader.output_buffer_size().expect("buf size")];
        let info = reader.next_frame(&mut decoded).expect("decode frame");
        assert_eq!(info.width, w);
        assert_eq!(info.height, h);
        assert_eq!(&decoded[..rgb.len()], rgb.as_slice());

        // Lossless tEXt provenance metadata round-trip (exact pixel parity + exact chunks)
        let chunks = vec![
            ("model".to_string(), "MiniMax-H3-Image".to_string()),
            ("seed".to_string(), "7919".to_string()),
            ("prompt".to_string(), "Golden sunset".to_string()),
        ];
        let encoded_meta = encode_png_rgb_impl(&rgb, w, h, true, Some(&chunks)).expect("encode png meta");
        let dec2 = png::Decoder::new(Cursor::new(&encoded_meta));
        let mut reader2 = dec2.read_info().expect("read png info meta");
        let got_text: Vec<(String, String)> = reader2
            .info()
            .uncompressed_latin1_text
            .iter()
            .map(|c| (c.keyword.clone(), c.text.clone()))
            .collect();
        assert_eq!(got_text, chunks);
        let mut decoded2 = vec![0u8; reader2.output_buffer_size().expect("buf size")];
        reader2.next_frame(&mut decoded2).expect("decode frame meta");
        assert_eq!(&decoded2[..rgb.len()], rgb.as_slice());

        // Validation guards against invalid tEXt keywords/values
        assert!(encode_png_rgb_impl(&rgb, w, h, true, Some(&[("".into(), "x".into())])).is_err());
        assert!(encode_png_rgb_impl(&rgb, w, h, true, Some(&[("bad key  space".into(), "x".into())])).is_err());
        assert!(encode_png_rgb_impl(&rgb, w, h, true, Some(&[("ok".into(), "nul\0byte".into())])).is_err());
        let too_many: Vec<(String, String)> = (0..40).map(|i| (format!("k{i}"), "v".into())).collect();
        assert!(encode_png_rgb_impl(&rgb, w, h, true, Some(&too_many)).is_err());
    }

    #[test]
    fn test_unpatchify_and_stitch_2x2_blend_exact() {
        // 2x2 grid of 4x4 tiles (lh=2, lw=2, ph=2, pw=2), overlap=2 -> 6x6 canvas, c_out=1, lt=1, pt=1
        let (lt, lh, lw, c_out, pt, ph, pw) = (1, 2, 2, 1, 1, 2, 2);
        let patch_dim = c_out * pt * ph * pw;
        let n_tokens = lt * lh * lw;
        let tile_vals = [1.0f32, 3.0f32, 5.0f32, 7.0f32];
        let mut raw = Vec::new();
        for &v in &tile_vals {
            for _ in 0..(n_tokens * patch_dim) {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut canvas = vec![0.0f32; 6 * 6];
        unpatchify_and_stitch_impl(
            &raw,
            &mut canvas,
            false,
            4,
            n_tokens,
            lt,
            lh,
            lw,
            c_out,
            pt,
            ph,
            pw,
            &[0, 2],
            &[2],
            &[0, 2],
            &[2],
            6,
            6,
        )
        .expect("stitch");
        // Top-left (0,0) = tile0 = 1.0
        assert!((canvas[0] - 1.0).abs() < 1e-6);
        // Horizontal blend at row 0, col 2 (wx=0 -> tile0=1.0), col 3 (wx=0.5 -> 2.0), col 4 (tile1=3.0)
        assert!((canvas[2] - 1.0).abs() < 1e-6);
        assert!((canvas[3] - 2.0).abs() < 1e-6);
        assert!((canvas[4] - 3.0).abs() < 1e-6);
        // Vertical blend at row 3, col 0 (wy=0.5 -> 0.5*1 + 0.5*5 = 3.0)
        assert!((canvas[3 * 6] - 3.0).abs() < 1e-6);
        // Corner blend at row 3, col 3: separable bilinear (0.25*(1+3+5+7) = 4.0)
        assert!((canvas[3 * 6 + 3] - 4.0).abs() < 1e-6);
        // Corner top-left (row 2, col 2: wy=0, wx=0): must match row 0 strip (t0=1.0), NOT raw t2=5.0!
        assert!((canvas[2 * 6 + 2] - 1.0).abs() < 1e-6);
        // Corner top-right (row 2, col 3: wy=0, wx=0.5): must match row 0 horizontal blend (0.5*(1+3)=2.0)
        assert!((canvas[2 * 6 + 3] - 2.0).abs() < 1e-6);
        // Corner bottom-left (row 3, col 2: wy=0.5, wx=0): must match col 0 vertical blend (0.5*(1+5)=3.0)
        assert!((canvas[3 * 6 + 2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_unpatchify_and_stitch_2x2_corner_bilinear_nonlinear_values() {
        // Non-linear tile values [1, 2, 10, 40] expose non-separable corner tears at every overlap point.
        let (lt, lh, lw, c_out, pt, ph, pw) = (1, 2, 2, 1, 1, 2, 2);
        let patch_dim = c_out * pt * ph * pw;
        let n_tokens = lt * lh * lw;
        let tile_vals = [1.0f32, 2.0f32, 10.0f32, 40.0f32];
        let mut raw = Vec::new();
        for &v in &tile_vals {
            for _ in 0..(n_tokens * patch_dim) {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut canvas = vec![0.0f32; 6 * 6];
        unpatchify_and_stitch_impl(
            &raw,
            &mut canvas,
            false,
            4,
            n_tokens,
            lt,
            lh,
            lw,
            c_out,
            pt,
            ph,
            pw,
            &[0, 2],
            &[2],
            &[0, 2],
            &[2],
            6,
            6,
        )
        .expect("stitch");
        // Separable 2D bilinear weights at (oy+r, ox+c) for r,c in {0,1}, ov=2:
        //   (2,2): wy=0.0, wx=0.0 -> t0 = 1.0
        //   (2,3): wy=0.0, wx=0.5 -> 0.5*t0 + 0.5*t1 = 1.5
        //   (3,2): wy=0.5, wx=0.0 -> 0.5*t0 + 0.5*t2 = 5.5
        //   (3,3): wy=0.5, wx=0.5 -> 0.25*(1 + 2 + 10 + 40) = 13.25
        assert!((canvas[2 * 6 + 2] - 1.0).abs() < 1e-6, "got {}", canvas[2 * 6 + 2]);
        assert!((canvas[2 * 6 + 3] - 1.5).abs() < 1e-6, "got {}", canvas[2 * 6 + 3]);
        assert!((canvas[3 * 6 + 2] - 5.5).abs() < 1e-6, "got {}", canvas[3 * 6 + 2]);
        assert!((canvas[3 * 6 + 3] - 13.25).abs() < 1e-6, "got {}", canvas[3 * 6 + 3]);
    }

    #[test]
    fn test_yuv420p_bt709_white_and_black() {
        let mut src = Vec::new();
        // 2 frames, 2x2 pixels, CTHW: frame 0 black (0.0), frame 1 white (1.0)
        for _c in 0..3 {
            src.extend_from_slice(&[0.0f32; 4]);
            src.extend_from_slice(&[1.0f32; 4]);
        }
        let yuv = frames_f32_to_yuv420p_impl(&src, 2, 2, 2, LAYOUT_CTHW, true).expect("yuv");
        assert_eq!(yuv.len(), 2 * 6);
        // Black: Y=16, U=128, V=128
        assert_eq!(&yuv[0..6], &[16, 16, 16, 16, 128, 128]);
        // White: Y=235, U=128, V=128
        assert_eq!(&yuv[6..12], &[235, 235, 235, 235, 128, 128]);

        // NHWC identical check
        let mut nhwc = vec![0.0f32; 2 * 4 * 3];
        for v in &mut nhwc[12..] {
            *v = 1.0;
        }
        let yuv2 = frames_f32_to_yuv420p_impl(&nhwc, 2, 2, 2, LAYOUT_NHWC, true).expect("yuv nhwc");
        assert_eq!(yuv, yuv2);
    }

    #[test]
    fn test_saudit_overflow_zero_dims_and_aliasing_rejected() {
        // Zero height/width must return Err instead of panicking in chunks_exact_mut(0)
        let mut empty_canvas = Vec::<f32>::new();
        let err = unpatchify_and_stitch_impl(
            &[],
            &mut empty_canvas,
            false,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            &[0],
            &[],
            &[0],
            &[],
            0,
            0,
        );
        assert!(err.is_err(), "zero canvas dims must return Err, not panic");

        // Overflowing height * width in release mode must return Err instead of wrapping
        let err_ovf = unpatchify_and_stitch_impl(
            &[0u8; 4],
            &mut empty_canvas,
            false,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            &[0],
            &[],
            &[0],
            &[],
            usize::MAX,
            2,
        );
        assert!(err_ovf.is_err(), "overflowing height*width must return Err");

        // Overflowing YUV dimensions must return Err instead of wrapping
        let err_yuv = frames_f32_to_yuv420p_impl(&[], usize::MAX, 2, 2, LAYOUT_NHWC, true);
        assert!(err_yuv.is_err(), "overflowing T*3*H*W must return Err");

        // Overlapping raw/canvas pointer ranges must be rejected
        assert!(ranges_overlap(0x1000, 64, 0x1020, 64));
        assert!(!ranges_overlap(0x1000, 64, 0x1040, 64));
        assert!(!ranges_overlap(0x1000, 0, 0x1000, 64));

        // Fused Image VAE stitch -> RGB u8 exact denorm + clamp check
        let mut raw_rgb = Vec::new();
        // 1 tile: lh=1, lw=1, ph=2, pw=2, c_out=3 -> patch_dim=12: R=0.0, G=1.0, B=-1.0
        for &v in &[0.0f32, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0] {
            raw_rgb.extend_from_slice(&v.to_le_bytes());
        }
        let mut rgb_out = vec![0u8; 2 * 2 * 3];
        unpatchify_stitch_image_rgb_u8_impl(
            &raw_rgb,
            &mut rgb_out,
            false,
            1,
            1,
            1,
            1,
            2,
            2,
            &[0],
            &[],
            &[0],
            &[],
            2,
            2,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        )
        .expect("image rgb stitch");
        // R: 0.0*0.5+0.5=0.5 -> 128, G: 1.0 -> 255, B: 0.0 -> 0
        assert_eq!(&rgb_out[0..3], &[128, 255, 0]);
        assert_eq!(&rgb_out[9..12], &[128, 255, 0]);

        // Floor 14 #7: partial canvas coverage (out_y < height or out_x < width) must return Err, never leave zero strips
        let mut short_canvas = vec![0.0f32; 4 * 4];
        let err_short = unpatchify_and_stitch_impl(
            &[0u8; 4 * 4],
            &mut short_canvas,
            false,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            2,
            2,
            &[0],
            &[],
            &[0],
            &[],
            4,
            4,
        );
        assert!(err_short.is_err(), "partial tile coverage (2x2 on 4x4 canvas) must return Err");
    }

    #[test]
    fn test_floor15_streaming_rgb_stitch_parity_and_validation() {
        // 2x2 overlapping tiles (tile 4x4, ov=2 -> 6x6 RGB canvas): streaming strip stitch must match full 2D float stitch + denorm
        let vals: [f32; 4] = [0.0, 0.25, 0.5, 1.0];
        let mut raw = Vec::new();
        for &v in &vals {
            // c_out=3, lh=2, lw=2, ph=2, pw=2 -> patch_dim = 12 per spatial cell (R=v, G=v*0.5, B=1-v)
            for _cell in 0..4 {
                for &ch_v in &[v, v * 0.5, 1.0 - v] {
                    for _p in 0..4 {
                        raw.extend_from_slice(&ch_v.to_le_bytes());
                    }
                }
            }
        }
        let mut rgb_stream = vec![0u8; 6 * 6 * 3];
        unpatchify_stitch_image_rgb_u8_impl(
            &raw,
            &mut rgb_stream,
            false,
            4,
            4,
            2,
            2,
            2,
            2,
            &[0, 2],
            &[2],
            &[0, 2],
            &[2],
            6,
            6,
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        )
        .expect("streaming rgb stitch");
        // Compare against full 3-channel float32 stitch
        let mut f32_canvas = vec![0.0f32; 3 * 6 * 6];
        unpatchify_and_stitch_impl(
            &raw,
            &mut f32_canvas,
            false,
            4,
            4,
            1,
            2,
            2,
            3,
            1,
            2,
            2,
            &[0, 2],
            &[2],
            &[0, 2],
            &[2],
            6,
            6,
        )
        .expect("f32 stitch");
        for y in 0..6 {
            for x in 0..6 {
                for c in 0..3 {
                    let expect = clamp_u8(f32_canvas[c * 36 + y * 6 + x].clamp(0.0, 1.0) * 255.0);
                    assert_eq!(rgb_stream[(y * 6 + x) * 3 + c], expect, "mismatch at ({y},{x},{c})");
                }
            }
        }
        // Negative / mismatched overlap (ov > tile_h) and non-monotonic y_idx must fail on their specific checks
        let err_ov_big = unpatchify_stitch_image_rgb_u8_impl(
            &raw, &mut rgb_stream, false, 4, 4, 2, 2, 2, 2,
            &[0, 2], &[8], &[0, 2], &[2], 6, 6, [0.0; 3], [1.0; 3],
        );
        assert!(err_ov_big.is_err(), "oversized overlap must fail");
        let err_bad_y = unpatchify_stitch_image_rgb_u8_impl(
            &raw, &mut rgb_stream, false, 4, 4, 2, 2, 2, 2,
            &[2, 0], &[2], &[0, 2], &[2], 6, 6, [0.0; 3], [1.0; 3],
        );
        let msg_bad_y = err_bad_y.expect_err("non-monotonic y_idx must fail");
        assert!(msg_bad_y.contains("y_idx"), "unexpected error: {msg_bad_y}");
    }

    #[test]
    fn test_floor15_yuv420p_fused_slice_all_layouts_and_ties_even() {
        // Verify clamp_u8 uses round_ties_even (0.5->0, 1.5->2, 2.5->2)
        assert_eq!(clamp_u8(0.5), 0);
        assert_eq!(clamp_u8(1.5), 2);
        assert_eq!(clamp_u8(2.5), 2);
        // Gradient 2x4x4 across CTHW, NCHW, NHWC must match bit-identically
        let (t, h, w) = (2usize, 4usize, 4usize);
        let mut nhwc = vec![0.0f32; t * h * w * 3];
        let mut nchw = vec![0.0f32; t * 3 * h * w];
        let mut cthw = vec![0.0f32; 3 * t * h * w];
        for ti in 0..t {
            for y in 0..h {
                for x in 0..w {
                    let r = ((ti * 17 + y * 5 + x * 3) % 29) as f32 / 28.0;
                    let g = ((ti * 11 + y * 7 + x * 2) % 23) as f32 / 22.0;
                    let b = ((ti * 13 + y * 3 + x * 9) % 31) as f32 / 30.0;
                    let pix = [r, g, b];
                    for c in 0..3 {
                        nhwc[((ti * h + y) * w + x) * 3 + c] = pix[c];
                        nchw[((ti * 3 + c) * h + y) * w + x] = pix[c];
                        cthw[((c * t + ti) * h + y) * w + x] = pix[c];
                    }
                }
            }
        }
        let mut out_nhwc = vec![0u8; t * (h * w * 3 / 2)];
        let mut out_nchw = vec![0u8; t * (h * w * 3 / 2)];
        let mut out_cthw = vec![0u8; t * (h * w * 3 / 2)];
        frames_f32_to_yuv420p_into_slice(&nhwc, &mut out_nhwc, t, h, w, LAYOUT_NHWC, true).unwrap();
        frames_f32_to_yuv420p_into_slice(&nchw, &mut out_nchw, t, h, w, LAYOUT_NCHW, true).unwrap();
        frames_f32_to_yuv420p_into_slice(&cthw, &mut out_cthw, t, h, w, LAYOUT_CTHW, true).unwrap();
        assert_eq!(out_nhwc, out_nchw);
        assert_eq!(out_nhwc, out_cthw);
        // Empty t == 0 must succeed cleanly without touching slices
        let mut empty_out: Vec<u8> = Vec::new();
        frames_f32_to_yuv420p_into_slice(&[], &mut empty_out, 0, h, w, LAYOUT_CTHW, true).unwrap();
    }

    #[test]
    fn test_floor19_direct_single_row_stitch_bit_exact() {
        // 1x2 horizontal overlap stitch (1280x704 shape class: n_rows=1, n_cols=2, th==height)
        // Verify direct_single_row path produces exact horizontal linear blend values bit-for-bit.
        let (lt, lh, lw, c_out, pt, ph, pw) = (1usize, 2usize, 2usize, 3usize, 1usize, 2usize, 2usize);
        let th = lh * ph; // 4
        let n_tokens = lt * lh * lw;
        let patch_dim = c_out * pt * ph * pw;
        let tile0 = vec![0.25f32; n_tokens * patch_dim];
        let tile1 = vec![0.75f32; n_tokens * patch_dim];
        let mut raw = Vec::with_capacity(2 * n_tokens * patch_dim * 4);
        for v in tile0.iter().chain(tile1.iter()) {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        // height=4, width=6, x_idx=[0, 2], x_overlap=[2] -> cols 0..2 from tile0 (0.25),
        // cols 2..4 blended (wx=0 -> 0.25, wx=0.5 -> 0.50), cols 4..6 from tile1 (0.75)
        let mut canvas = vec![0.0f32; c_out * th * 6];
        unpatchify_and_stitch_impl(
            &raw,
            &mut canvas,
            false,
            2,
            n_tokens,
            lt,
            lh,
            lw,
            c_out,
            pt,
            ph,
            pw,
            &[0],
            &[],
            &[0, 2],
            &[2],
            th,
            6,
        )
        .expect("single-row stitch");
        for c in 0..c_out {
            for r in 0..th {
                let row = &canvas[c * th * 6 + r * 6..c * th * 6 + (r + 1) * 6];
                assert_eq!(row, &[0.25, 0.25, 0.25, 0.50, 0.75, 0.75]);
            }
        }
    }

    #[test]
    fn test_floor17_validate_ptr_range_and_single_row_col_stitch() {
        assert!(validate_ptr_range("p", 0, 0, 1).is_err());
        assert!(validate_ptr_range("p", 0, 16, 4).is_err());
        assert!(validate_ptr_range("p", 6, 16, 4).is_err());
        assert!(validate_ptr_range("p", 16, (isize::MAX as usize) + 1, 4).is_err());
        assert!(validate_ptr_range("p", usize::MAX - 3, 8, 1).is_err());
        assert!(validate_ptr_range("p", 16, 0, 4).is_ok());
        assert!(validate_ptr_range("p", 16, 64, 4).is_ok());

        // Single-row single-col stitch exercises tile_scratch_len==0 and prev_strip_len==0 fast paths
        let raw_f32: Vec<f32> = (0..(4 * 12)).map(|i| (i as f32) / 48.0).collect();
        let mut raw = Vec::with_capacity(raw_f32.len() * 4);
        for v in &raw_f32 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut canvas = vec![0.0f32; 3 * 4 * 4];
        unpatchify_and_stitch_impl(
            &raw, &mut canvas, false, 1, 4, 1, 2, 2, 3, 1, 2, 2, &[0], &[], &[0], &[], 4, 4,
        )
        .expect("single-tile f32 stitch");
        let mut rgb = vec![0u8; 4 * 4 * 3];
        unpatchify_stitch_image_rgb_u8_impl(
            &raw, &mut rgb, false, 1, 4, 2, 2, 2, 2, &[0], &[], &[0], &[], 4, 4, [0.0; 3], [1.0; 3],
        )
        .expect("single-tile rgb stitch");
        for y in 0..4 {
            for x in 0..4 {
                for c in 0..3 {
                    let expect = clamp_u8(canvas[c * 16 + y * 4 + x].clamp(0.0, 1.0) * 255.0);
                    assert_eq!(rgb[(y * 4 + x) * 3 + c], expect);
                }
            }
        }
    }
}
