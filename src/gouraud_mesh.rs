//! Streaming ISO 32000-1 §8.7.4.5.6 Shading Type 5 (Lattice-Form Gouraud-Shaded
//! Triangle Mesh) rasteriser with full `/ExtGState` `/SMask` & `/BM` compositing.
//!
//! Large Gouraud meshes (tens of millions of triangles) exhaust memory when
//! expanded into an intermediate triangle list. This module streams vertex rows
//! directly from the Flate stream in small row chunks (~6 MiB peak), rasterises
//! exact barycentric-interpolated triangles in parallel across disjoint horizontal
//! bands (preserving exact PDF painter's order with zero locks), and composites
//! `/SMask` (Luminosity / Alpha), `ca` opacity, and ISO 32000-1 §11.3.5 blend
//! modes (including non-separable `Hue`, `Saturation`, `Color`, `Luminosity`).

use std::collections::HashMap;
use std::io::{BufReader, Read};

use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Array, Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::Page;
use hayro::vello_cpu::kurbo::Affine;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::error::Result;
use crate::pdf_fast::affine_from_pdf_array;
use crate::raster::Raster;

/// Minimum `VerticesPerRow` to activate the streaming Gouraud mesh rasteriser
/// (ordinary small meshes can use `hayro`).
const STREAMING_MESH_MIN_VPR: usize = 32;

/// Number of vertex rows decoded per streaming chunk.
const CHUNK_ROWS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MeshColorSpace {
    DeviceGray,
    DeviceRgb,
    DeviceCmyk,
}

impl MeshColorSpace {
    fn components(self) -> usize {
        match self {
            Self::DeviceGray => 1,
            Self::DeviceRgb => 3,
            Self::DeviceCmyk => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MeshBlendMode {
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl MeshBlendMode {
    /// `None` for a blend mode this compositor does not have.
    fn from_name(n: &[u8]) -> Option<Self> {
        Some(match n {
            b"Normal" | b"Compatible" => Self::Normal,
            b"Multiply" => Self::Multiply,
            b"Screen" => Self::Screen,
            b"Overlay" => Self::Overlay,
            b"Darken" => Self::Darken,
            b"Lighten" => Self::Lighten,
            b"Hue" => Self::Hue,
            b"Saturation" => Self::Saturation,
            b"Color" => Self::Color,
            b"Luminosity" => Self::Luminosity,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SMaskKind {
    Alpha,
    Luminosity,
}

#[derive(Clone)]
struct MeshExtGState {
    ca: f32,
    bm: MeshBlendMode,
    smask: Option<(SMaskKind, Vec<u8>, Affine)>,
}

impl Default for MeshExtGState {
    fn default() -> Self {
        Self {
            ca: 1.0,
            bm: MeshBlendMode::Normal,
            smask: None,
        }
    }
}

#[derive(Clone, Copy)]
struct Vertex {
    x: f32,
    y: f32,
    r: f32,
    g: f32,
    b: f32,
}

struct Type5Spec {
    vpr: usize,
    bpc_coord: u8,
    bpc_comp: u8,
    cs: MeshColorSpace,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    comp_decode: [(f64, f64); 4],
    is_flate: bool,
}

fn parse_type5_spec(dict: &Dict<'_>) -> Option<Type5Spec> {
    if dict.get::<i32>(b"ShadingType") != Some(5) {
        return None;
    }
    if dict.get::<Object<'_>>(b"Function").is_some() {
        // Indexed/function-mapped Type 5 shadings fall back to hayro.
        return None;
    }
    let vpr = dict.get::<i32>(b"VerticesPerRow")? as usize;
    if vpr < 2 {
        return None;
    }
    let bpc_coord = dict.get::<i32>(b"BitsPerCoordinate")? as u8;
    let bpc_comp = dict.get::<i32>(b"BitsPerComponent")? as u8;
    if !matches!(bpc_coord, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32)
        || !matches!(bpc_comp, 1 | 2 | 4 | 8 | 12 | 16)
    {
        return None;
    }

    let cs_name = dict
        .get::<Name<'_>>(keys::COLORSPACE)
        .or_else(|| dict.get::<Name<'_>>(keys::CS))?;
    let cs = match cs_name.as_ref() {
        b"DeviceRGB" | b"RGB" => MeshColorSpace::DeviceRgb,
        b"DeviceGray" | b"G" => MeshColorSpace::DeviceGray,
        b"DeviceCMYK" | b"CMYK" => MeshColorSpace::DeviceCmyk,
        _ => return None,
    };

    let decode_arr = dict.get::<Array<'_>>(keys::DECODE)?;
    let decode: Vec<f64> = decode_arr.iter::<f64>().collect();
    let n_comp = cs.components();
    if decode.len() < 4 + 2 * n_comp {
        return None;
    }
    let mut comp_decode = [(0.0, 1.0); 4];
    for i in 0..n_comp {
        comp_decode[i] = (decode[4 + 2 * i], decode[4 + 2 * i + 1]);
    }

    let is_flate = if let Some(f) = dict.get::<Name<'_>>(keys::FILTER) {
        f.as_ref() == b"FlateDecode" || f.as_ref() == b"Fl"
    } else if let Some(arr) = dict.get::<Array<'_>>(keys::FILTER) {
        let names: Vec<Vec<u8>> = arr.iter::<Name<'_>>().map(|n| n.as_ref().to_vec()).collect();
        if names.is_empty() {
            false
        } else if names.len() == 1 && (names[0] == b"FlateDecode" || names[0] == b"Fl") {
            true
        } else {
            return None;
        }
    } else {
        false
    };

    Some(Type5Spec {
        vpr,
        bpc_coord,
        bpc_comp,
        cs,
        xmin: decode[0],
        xmax: decode[1],
        ymin: decode[2],
        ymax: decode[3],
        comp_decode,
        is_flate,
    })
}

/// Bitstream reader over any `Read` source for general PDF Type 5 vertex streams.
struct BitStream<R: Read> {
    reader: BufReader<R>,
    buf: u64,
    bits: u32,
    eof: bool,
}

impl<R: Read> BitStream<R> {
    fn new(reader: R) -> Self {
        Self {
            reader: BufReader::with_capacity(64 * 1024, reader),
            buf: 0,
            bits: 0,
            eof: false,
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<u32> {
        let n = n as u32;
        while self.bits < n {
            let mut byte = [0u8; 1];
            match self.reader.read(&mut byte) {
                Ok(1) => {
                    self.buf = (self.buf << 8) | u64::from(byte[0]);
                    self.bits += 8;
                }
                _ => {
                    self.eof = true;
                    return None;
                }
            }
        }
        self.bits -= n;
        let mask = if n == 32 { u64::from(u32::MAX) } else { (1u64 << n) - 1 };
        Some(((self.buf >> self.bits) & mask) as u32)
    }
}

/// Decode one vertex row from a reader into `out` (appending `spec.vpr` vertices).
/// Returns `false` on EOF before a complete row.
fn decode_vertex_row_fast_16_8_rgb<R: Read + ?Sized>(
    reader: &mut R,
    raw_row: &mut [u8],
    spec: &Type5Spec,
    ctm: Affine,
    out: &mut Vec<Vertex>,
) -> bool {
    let mut filled = 0usize;
    while filled < raw_row.len() {
        match reader.read(&mut raw_row[filled..]) {
            Ok(0) => return false,
            Ok(n) => filled += n,
            Err(_) => return false,
        }
    }

    let [a, b, c, d, e, f] = ctm.as_coeffs();
    let x_scale = (spec.xmax - spec.xmin) / 65535.0;
    let y_scale = (spec.ymax - spec.ymin) / 65535.0;
    let r_min = spec.comp_decode[0].0;
    let r_scale = (spec.comp_decode[0].1 - r_min) / 255.0;
    let g_min = spec.comp_decode[1].0;
    let g_scale = (spec.comp_decode[1].1 - g_min) / 255.0;
    let b_min = spec.comp_decode[2].0;
    let b_scale = (spec.comp_decode[2].1 - b_min) / 255.0;

    for chunk in raw_row.chunks_exact(7) {
        let qx = u16::from_be_bytes([chunk[0], chunk[1]]) as f64;
        let qy = u16::from_be_bytes([chunk[2], chunk[3]]) as f64;
        let ux = spec.xmin + qx * x_scale;
        let uy = spec.ymin + qy * y_scale;
        let dx = (a * ux + c * uy + e) as f32;
        let dy = (b * ux + d * uy + f) as f32;
        let r = (r_min + f64::from(chunk[4]) * r_scale) as f32;
        let g = (g_min + f64::from(chunk[5]) * g_scale) as f32;
        let bl = (b_min + f64::from(chunk[6]) * b_scale) as f32;
        out.push(Vertex {
            x: dx,
            y: dy,
            r: r.clamp(0.0, 1.0),
            g: g.clamp(0.0, 1.0),
            b: bl.clamp(0.0, 1.0),
        });
    }
    true
}

fn decode_vertex_row_general<R: Read>(
    bs: &mut BitStream<R>,
    spec: &Type5Spec,
    ctm: Affine,
    out: &mut Vec<Vertex>,
) -> bool {
    let [a, b, c, d, e, f] = ctm.as_coeffs();
    let coord_max = ((1u64 << spec.bpc_coord) - 1) as f64;
    let comp_max = ((1u64 << spec.bpc_comp) - 1) as f64;
    let x_scale = (spec.xmax - spec.xmin) / coord_max;
    let y_scale = (spec.ymax - spec.ymin) / coord_max;
    let n_comp = spec.cs.components();

    let start_len = out.len();
    for _ in 0..spec.vpr {
        let (Some(qx), Some(qy)) = (bs.read_bits(spec.bpc_coord), bs.read_bits(spec.bpc_coord))
        else {
            out.truncate(start_len);
            return false;
        };
        let mut comps = [0.0f64; 4];
        for i in 0..n_comp {
            let Some(qc) = bs.read_bits(spec.bpc_comp) else {
                out.truncate(start_len);
                return false;
            };
            let (cmin, cmax) = spec.comp_decode[i];
            comps[i] = cmin + (f64::from(qc) / comp_max) * (cmax - cmin);
        }
        let ux = spec.xmin + f64::from(qx) * x_scale;
        let uy = spec.ymin + f64::from(qy) * y_scale;
        let dx = (a * ux + c * uy + e) as f32;
        let dy = (b * ux + d * uy + f) as f32;
        let (r, g, bl) = match spec.cs {
            MeshColorSpace::DeviceGray => (comps[0], comps[0], comps[0]),
            MeshColorSpace::DeviceRgb => (comps[0], comps[1], comps[2]),
            MeshColorSpace::DeviceCmyk => {
                let (cc, mm, yy, kk) = (comps[0], comps[1], comps[2], comps[3]);
                (
                    (1.0 - cc) * (1.0 - kk),
                    (1.0 - mm) * (1.0 - kk),
                    (1.0 - yy) * (1.0 - kk),
                )
            }
        };
        out.push(Vertex {
            x: dx,
            y: dy,
            r: (r as f32).clamp(0.0, 1.0),
            g: (g as f32).clamp(0.0, 1.0),
            b: (bl as f32).clamp(0.0, 1.0),
        });
    }
    true
}

/// Rasterise a single Gouraud-shaded triangle into a horizontal band
/// `[band_y0, band_y1)` of an RGBA8 buffer (in-place painter's order).
#[inline(always)]
fn rasterise_tri_in_band(
    v0: Vertex,
    v1: Vertex,
    v2: Vertex,
    width: usize,
    band_y0: usize,
    band_y1: usize,
    band_rgba: &mut [u8],
) {
    let min_yf = v0.y.min(v1.y).min(v2.y);
    let max_yf = v0.y.max(v1.y).max(v2.y);
    if max_yf < band_y0 as f32 || min_yf >= band_y1 as f32 {
        return;
    }
    let min_xf = v0.x.min(v1.x).min(v2.x);
    let max_xf = v0.x.max(v1.x).max(v2.x);
    if max_xf < 0.0 || min_xf >= width as f32 {
        return;
    }

    let area = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
    if area.abs() < 1e-9 {
        return;
    }

    let (a, b, c, area_pos) = if area > 0.0 {
        (v0, v1, v2, area)
    } else {
        (v0, v2, v1, -area)
    };
    let inv_area = 1.0 / area_pos;

    let y0 = ((min_yf - 0.5).ceil() as isize).max(band_y0 as isize) as usize;
    let y1 = ((max_yf - 0.5).floor() as isize).min(band_y1 as isize - 1);
    if y1 < y0 as isize {
        return;
    }
    let y1 = y1 as usize;

    let x0 = ((min_xf - 0.5).ceil() as isize).max(0) as usize;
    let x1 = ((max_xf - 0.5).floor() as isize).min(width as isize - 1);
    if x1 < x0 as isize {
        return;
    }
    let x1 = x1 as usize;

    // Edge equation increments:
    // E_ab(x, y) = (b.x - a.x)*(y - a.y) - (b.y - a.y)*(x - a.x)
    let e0_dx = -(c.y - b.y);
    let e0_dy = c.x - b.x;
    let e1_dx = -(a.y - c.y);
    let e1_dy = a.x - c.x;
    let e2_dx = -(b.y - a.y);
    let e2_dy = b.x - a.x;

    let px0 = x0 as f32 + 0.5;
    let py0 = y0 as f32 + 0.5;
    let mut row_e0 = (c.x - b.x) * (py0 - b.y) - (c.y - b.y) * (px0 - b.x);
    let mut row_e1 = (a.x - c.x) * (py0 - c.y) - (a.y - c.y) * (px0 - c.x);
    let mut row_e2 = (b.x - a.x) * (py0 - a.y) - (b.y - a.y) * (px0 - a.x);

    for py in y0..=y1 {
        let mut e0 = row_e0;
        let mut e1 = row_e1;
        let mut e2 = row_e2;
        let row_off = (py - band_y0) * width * 4;
        for px in x0..=x1 {
            if e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0 {
                let w0 = e0 * inv_area;
                let w1 = e1 * inv_area;
                let w2 = e2 * inv_area;
                let r = (w0 * a.r + w1 * b.r + w2 * c.r).clamp(0.0, 1.0);
                let g = (w0 * a.g + w1 * b.g + w2 * c.g).clamp(0.0, 1.0);
                let bl = (w0 * a.b + w1 * b.b + w2 * c.b).clamp(0.0, 1.0);
                let off = row_off + px * 4;
                band_rgba[off] = (r * 255.0 + 0.5) as u8;
                band_rgba[off + 1] = (g * 255.0 + 0.5) as u8;
                band_rgba[off + 2] = (bl * 255.0 + 0.5) as u8;
                band_rgba[off + 3] = 255;
            }
            e0 += e0_dx;
            e1 += e1_dx;
            e2 += e2_dx;
        }
        row_e0 += e0_dy;
        row_e1 += e1_dy;
        row_e2 += e2_dy;
    }
}

/// Rasterise a chunk of `n_rows` vertex rows (each of length `vpr`) into `rgba`
/// in parallel across disjoint horizontal screen bands.
fn rasterise_chunk(
    verts: &[Vertex],
    n_rows: usize,
    vpr: usize,
    width: usize,
    height: usize,
    rgba: &mut [u8],
) {
    if n_rows < 2 || vpr < 2 {
        return;
    }
    // Precompute vertical bounds for each vertex row so bands can skip whole rows.
    let mut row_bounds = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let slice = &verts[r * vpr..(r + 1) * vpr];
        let mut rmin = f32::INFINITY;
        let mut rmax = f32::NEG_INFINITY;
        for v in slice {
            if v.y < rmin {
                rmin = v.y;
            }
            if v.y > rmax {
                rmax = v.y;
            }
        }
        row_bounds.push((rmin, rmax));
    }

    let band_h = 64usize;
    let band_bytes = band_h * width * 4;

    let process_band = |band_idx: usize, band_rgba: &mut [u8]| {
        let band_y0 = band_idx * band_h;
        let band_y1 = (band_y0 + band_rgba.len() / (width * 4)).min(height);
        let by0_f = band_y0 as f32;
        let by1_f = band_y1 as f32;

        for r in 0..(n_rows - 1) {
            let strip_min = row_bounds[r].0.min(row_bounds[r + 1].0);
            let strip_max = row_bounds[r].1.max(row_bounds[r + 1].1);
            if strip_max < by0_f || strip_min >= by1_f {
                continue;
            }
            let top = &verts[r * vpr..(r + 1) * vpr];
            let bot = &verts[(r + 1) * vpr..(r + 2) * vpr];
            for c in 0..(vpr - 1) {
                let v00 = top[c];
                let v01 = top[c + 1];
                let v10 = bot[c];
                let v11 = bot[c + 1];
                rasterise_tri_in_band(v00, v01, v10, width, band_y0, band_y1, band_rgba);
                rasterise_tri_in_band(v01, v11, v10, width, band_y0, band_y1, band_rgba);
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    rgba.par_chunks_mut(band_bytes)
        .enumerate()
        .for_each(|(i, b)| process_band(i, b));

    #[cfg(target_arch = "wasm32")]
    for (i, b) in rgba.chunks_mut(band_bytes).enumerate() {
        process_band(i, b);
    }
}

/// Stream-decode and rasterise a Type 5 Gouraud mesh shading into a transparent
/// RGBA8 buffer `(width × height)`.
fn rasterise_type5_shading(
    stream: &Stream<'_>,
    spec: &Type5Spec,
    ctm: Affine,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut rgba = vec![0u8; width * height * 4];
    let raw = stream.raw_data();
    let fast_16_8_rgb =
        spec.bpc_coord == 16 && spec.bpc_comp == 8 && spec.cs == MeshColorSpace::DeviceRgb;

    let mut verts: Vec<Vertex> = Vec::with_capacity((CHUNK_ROWS + 1) * spec.vpr);
    let mut prev_row: Vec<Vertex> = Vec::new();

    if fast_16_8_rgb {
        let mut raw_row = vec![0u8; spec.vpr * 7];
        let mut run_fast = |reader: &mut dyn Read| loop {
            verts.clear();
            if !prev_row.is_empty() {
                verts.extend_from_slice(&prev_row);
            }
            let target_rows = if prev_row.is_empty() {
                CHUNK_ROWS
            } else {
                CHUNK_ROWS + 1
            };
            let mut n_rows = if prev_row.is_empty() { 0 } else { 1 };
            let mut hit_eof = false;
            while n_rows < target_rows {
                if !decode_vertex_row_fast_16_8_rgb(reader, &mut raw_row, spec, ctm, &mut verts) {
                    hit_eof = true;
                    break;
                }
                n_rows += 1;
            }
            if n_rows >= 2 {
                rasterise_chunk(&verts, n_rows, spec.vpr, width, height, &mut rgba);
                prev_row.clear();
                prev_row.extend_from_slice(&verts[(n_rows - 1) * spec.vpr..n_rows * spec.vpr]);
            }
            if hit_eof {
                break;
            }
        };

        if spec.is_flate {
            let mut dec = BufReader::with_capacity(256 * 1024, flate2::read::ZlibDecoder::new(raw.as_ref()));
            run_fast(&mut dec);
        } else {
            let mut slice = raw.as_ref();
            run_fast(&mut slice);
        }
    } else {
        let mut run_general = |reader: &mut dyn Read| {
            let mut bs = BitStream::new(reader);
            loop {
                verts.clear();
                if !prev_row.is_empty() {
                    verts.extend_from_slice(&prev_row);
                }
                let target_rows = if prev_row.is_empty() {
                    CHUNK_ROWS
                } else {
                    CHUNK_ROWS + 1
                };
                let mut n_rows = if prev_row.is_empty() { 0 } else { 1 };
                let mut hit_eof = false;
                while n_rows < target_rows {
                    if !decode_vertex_row_general(&mut bs, spec, ctm, &mut verts) {
                        hit_eof = true;
                        break;
                    }
                    n_rows += 1;
                }
                if n_rows >= 2 {
                    rasterise_chunk(&verts, n_rows, spec.vpr, width, height, &mut rgba);
                    prev_row.clear();
                    prev_row.extend_from_slice(&verts[(n_rows - 1) * spec.vpr..n_rows * spec.vpr]);
                }
                if hit_eof {
                    break;
                }
            }
        };

        if spec.is_flate {
            let mut dec = flate2::read::ZlibDecoder::new(raw.as_ref());
            run_general(&mut dec);
        } else {
            let mut slice = raw.as_ref();
            run_general(&mut slice);
        }
    }

    rgba
}

// ---------------------------------------------------------------------------
// ISO 32000-1 §11.3.5 Blend modes (separable + non-separable HSL)
// ---------------------------------------------------------------------------

#[inline]
fn lum(c: [f32; 3]) -> f32 {
    0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 && (l - n) > 1e-6 {
        let s = l / (l - n);
        for v in &mut c {
            *v = l + (*v - l) * s;
        }
    }
    if x > 1.0 && (x - l) > 1e-6 {
        let s = (1.0 - l) / (x - l);
        for v in &mut c {
            *v = l + (*v - l) * s;
        }
    }
    c
}

#[inline]
fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    if c[idx[1]] > c[idx[2]] {
        idx.swap(1, 2);
    }
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    let mut out = [0.0f32; 3];
    let cmin = c[idx[0]];
    let cmid = c[idx[1]];
    let cmax = c[idx[2]];
    if cmax > cmin {
        out[idx[1]] = ((cmid - cmin) * s) / (cmax - cmin);
        out[idx[2]] = s;
    }
    out
}

#[inline]
fn blend_rgb(bm: MeshBlendMode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
    match bm {
        MeshBlendMode::Normal => cs,
        MeshBlendMode::Multiply => [cb[0] * cs[0], cb[1] * cs[1], cb[2] * cs[2]],
        MeshBlendMode::Screen => [
            cb[0] + cs[0] - cb[0] * cs[0],
            cb[1] + cs[1] - cb[1] * cs[1],
            cb[2] + cs[2] - cb[2] * cs[2],
        ],
        MeshBlendMode::Darken => [cb[0].min(cs[0]), cb[1].min(cs[1]), cb[2].min(cs[2])],
        MeshBlendMode::Lighten => [cb[0].max(cs[0]), cb[1].max(cs[1]), cb[2].max(cs[2])],
        MeshBlendMode::Overlay => {
            let ov = |b: f32, s: f32| {
                if b <= 0.5 {
                    2.0 * b * s
                } else {
                    1.0 - 2.0 * (1.0 - b) * (1.0 - s)
                }
            };
            [ov(cb[0], cs[0]), ov(cb[1], cs[1]), ov(cb[2], cs[2])]
        }
        MeshBlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        MeshBlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        MeshBlendMode::Color => set_lum(cs, lum(cb)),
        MeshBlendMode::Luminosity => set_lum(cb, lum(cs)),
    }
}

fn composite_layer(
    dst: &mut [u8],
    src: &[u8],
    ca: f32,
    bm: MeshBlendMode,
    smask: Option<(SMaskKind, &[u8])>,
) {
    let n_px = dst.len() / 4;
    for i in 0..n_px {
        let o = i * 4;
        let sa0 = src[o + 3] as f32 / 255.0;
        if sa0 == 0.0 {
            continue;
        }
        let mask_a = match smask {
            None => 1.0,
            Some((SMaskKind::Alpha, m)) => m[o + 3] as f32 / 255.0,
            Some((SMaskKind::Luminosity, m)) => {
                let ma = m[o + 3] as f32 / 255.0;
                if ma == 0.0 {
                    0.0
                } else {
                    let mr = m[o] as f32 / 255.0;
                    let mg = m[o + 1] as f32 / 255.0;
                    let mb = m[o + 2] as f32 / 255.0;
                    (0.30 * mr + 0.59 * mg + 0.11 * mb) * ma
                }
            }
        };
        let alpha = (sa0 * ca * mask_a).clamp(0.0, 1.0);
        if alpha <= 0.0 {
            continue;
        }
        let cb = [
            dst[o] as f32 / 255.0,
            dst[o + 1] as f32 / 255.0,
            dst[o + 2] as f32 / 255.0,
        ];
        let cs = [
            src[o] as f32 / 255.0,
            src[o + 1] as f32 / 255.0,
            src[o + 2] as f32 / 255.0,
        ];
        let blended = blend_rgb(bm, cb, cs);
        let inv = 1.0 - alpha;
        dst[o] = ((inv * cb[0] + alpha * blended[0]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        dst[o + 1] = ((inv * cb[1] + alpha * blended[1]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        dst[o + 2] = ((inv * cb[2] + alpha * blended[2]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        dst[o + 3] = 255;
    }
}

/// Inspect a `/SMask` Form XObject to see if it paints a single shading with a
/// transform (returns `(shading_name, form_ctm)`).
fn parse_smask_form_shading(form: &Stream<'_>) -> Option<(Vec<u8>, Affine)> {
    let decoded = form.decoded().ok()?;
    let mut ctm = Affine::IDENTITY;
    let mut stack = Vec::new();
    let mut found: Option<(Vec<u8>, Affine)> = None;
    let mut iter = hayro::hayro_syntax::content::TypedIter::new(&decoded);
    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::SaveState(_) => stack.push(ctm),
            TypedInstruction::RestoreState(_) => {
                if let Some(m) = stack.pop() {
                    ctm = m;
                }
            }
            TypedInstruction::Transform(t) => {
                ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::Shading(s) => {
                if found.is_some() {
                    return None;
                }
                found = Some((s.0.as_ref().to_vec(), ctm));
            }
            _ => {}
        }
    }
    found
}

/// Fast-path renderer for pages whose content paints large Type 5 Gouraud
/// lattice triangle meshes (optionally with `/ExtGState` `/SMask` & `/BM`).
pub(crate) fn try_render_gouraud_mesh_page(
    page: &Page<'_>,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    let Some(res_dict) = page.raw().get::<Dict<'_>>(keys::RESOURCES) else {
        return Ok(None);
    };
    let Some(shadings_dict) = res_dict.get::<Dict<'_>>(keys::SHADING) else {
        return Ok(None);
    };

    // Check whether the page has at least one large Type 5 Gouraud mesh.
    let mut has_large_type5 = false;
    for key in shadings_dict.keys() {
        if let Some(Object::Stream(s)) = shadings_dict.get::<Object<'_>>(key.as_ref()) {
            if let Some(spec) = parse_type5_spec(s.dict()) {
                if spec.vpr >= STREAMING_MESH_MIN_VPR {
                    has_large_type5 = true;
                    break;
                }
            }
        }
    }
    if !has_large_type5 {
        return Ok(None);
    }

    let gs_dict = res_dict.get::<Dict<'_>>(keys::EXT_G_STATE);

    // Walk page content operations; bail cleanly if unsupported draw ops appear.
    #[derive(Clone)]
    struct DrawOp {
        shading_name: Vec<u8>,
        ctm: Affine,
        gs: MeshExtGState,
        smask_form_ptr: Option<(Vec<u8>, Vec<u8>)>, // (gs_name, shading_name_in_form)
    }

    let mut ctm = base_transform;
    let mut gs = MeshExtGState::default();
    let mut cur_gs_name: Option<Vec<u8>> = None;
    let mut stack: Vec<(Affine, MeshExtGState, Option<Vec<u8>>)> = Vec::new();
    let mut draws: Vec<DrawOp> = Vec::new();

    let mut iter = page.typed_operations();
    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::SaveState(_) => stack.push((ctm, gs.clone(), cur_gs_name.clone())),
            TypedInstruction::RestoreState(_) => {
                if let Some((m, g, gn)) = stack.pop() {
                    ctm = m;
                    gs = g;
                    cur_gs_name = gn;
                }
            }
            TypedInstruction::Transform(t) => {
                ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::SetGraphicsState(name) => {
                let gname = name.0.as_ref().to_vec();
                cur_gs_name = Some(gname.clone());
                if let Some(gdict) = gs_dict
                    .as_ref()
                    .and_then(|d| d.get::<Dict<'_>>(gname.as_slice()))
                {
                    if let Some(ca) = gdict.get::<f32>(keys::CA_NS) {
                        gs.ca = ca;
                    }
                    match gdict.get::<Object<'_>>(keys::BM) {
                        None => {}
                        Some(Object::Name(bm)) => match MeshBlendMode::from_name(bm.as_ref()) {
                            Some(mode) => gs.bm = mode,
                            None => return Ok(None),
                        },
                        Some(_) => return Ok(None),
                    }
                    if let Some(sm) = gdict.get::<Dict<'_>>(keys::SMASK) {
                        // A transfer function reshapes the mask; none is applied here.
                        if !matches!(sm.get::<Object<'_>>(b"TR"), None | Some(Object::Name(_))) {
                            return Ok(None);
                        }
                        let kind = match sm.get::<Name<'_>>(keys::S).as_ref().map(|n| n.as_ref()) {
                            Some(b"Alpha") => SMaskKind::Alpha,
                            _ => SMaskKind::Luminosity,
                        };
                        // The mask is whatever its group draws; without the
                        // group there is no mask to apply.
                        let Some(Object::Stream(form)) = sm.get::<Object<'_>>(keys::G) else {
                            return Ok(None);
                        };
                        {
                            let form_mat = form
                                .dict()
                                .get::<Array<'_>>(keys::MATRIX)
                                .and_then(|a| affine_from_pdf_array(&a))
                                .unwrap_or(Affine::IDENTITY);
                            if let Some((sh_name, sh_ctm)) = parse_smask_form_shading(&form) {
                                gs.smask = Some((kind, sh_name, base_transform * form_mat * sh_ctm));
                            } else {
                                return Ok(None);
                            }
                        }
                    } else if gdict.get::<Name<'_>>(keys::SMASK).is_some() {
                        gs.smask = None;
                    }
                }
            }
            TypedInstruction::Shading(s) => {
                let sname = s.0.as_ref().to_vec();
                let Some(Object::Stream(st)) = shadings_dict.get::<Object<'_>>(sname.as_slice())
                else {
                    return Ok(None);
                };
                if parse_type5_spec(st.dict()).is_none() {
                    return Ok(None);
                }
                let sm_ref = gs
                    .smask
                    .as_ref()
                    .and_then(|(_, sn, _)| cur_gs_name.clone().map(|gn| (gn, sn.clone())));
                draws.push(DrawOp {
                    shading_name: sname,
                    ctm,
                    gs: gs.clone(),
                    smask_form_ptr: sm_ref,
                });
            }
            // Each mesh is composited over the whole page, so a page that
            // clips one, or paints anything else, is not a page of meshes.
            TypedInstruction::ShowText(_)
            | TypedInstruction::ShowTexts(_)
            | TypedInstruction::NextLineAndShowText(_)
            | TypedInstruction::ShowTextWithParameters(_)
            | TypedInstruction::XObject(_)
            | TypedInstruction::InlineImage(_)
            | TypedInstruction::ClipNonZero(_)
            | TypedInstruction::ClipEvenOdd(_)
            | TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_)
            | TypedInstruction::StrokePath(_)
            | TypedInstruction::CloseAndStrokePath(_)
            | TypedInstruction::FillAndStrokeNonZero(_)
            | TypedInstruction::FillAndStrokeEvenOdd(_)
            | TypedInstruction::CloseFillAndStrokeNonZero(_)
            | TypedInstruction::CloseFillAndStrokeEvenOdd(_) => {
                return Ok(None);
            }
            _ => {}
        }
    }

    if draws.is_empty() {
        return Ok(None);
    }

    let w = width as usize;
    let h = height as usize;
    let mut canvas = vec![255u8; w * h * 4];

    // Cache rendered shading layers by `(stream_ptr, ctm_bits)` so when a mesh
    // is reused as an `/SMask` with the exact same transform (common in
    // self-masked Gouraud compositions), it is only decoded & rasterised ONCE!
    let mut layer_cache: HashMap<(usize, [u64; 6]), Vec<u8>> = HashMap::new();

    for draw in &draws {
        let Some(Object::Stream(stream)) =
            shadings_dict.get::<Object<'_>>(draw.shading_name.as_slice())
        else {
            return Ok(None);
        };
        let Some(spec) = parse_type5_spec(stream.dict()) else {
            return Ok(None);
        };
        let key = (
            stream.raw_data().as_ptr() as usize,
            draw.ctm.as_coeffs().map(f64::to_bits),
        );
        let layer = layer_cache
            .entry(key)
            .or_insert_with(|| rasterise_type5_shading(&stream, &spec, draw.ctm, w, h))
            .clone();

        let smask_buf: Option<(SMaskKind, Vec<u8>)> =
            if let (Some((kind, sh_name, sm_ctm)), Some((gname, _))) =
                (&draw.gs.smask, &draw.smask_form_ptr)
            {
                let form_stream = gs_dict
                    .as_ref()
                    .and_then(|d| d.get::<Dict<'_>>(gname.as_slice()))
                    .and_then(|gd| gd.get::<Dict<'_>>(keys::SMASK))
                    .and_then(|sm| sm.get::<Object<'_>>(keys::G));
                let sh_obj = if let Some(Object::Stream(form)) = form_stream {
                    form.dict()
                        .get::<Dict<'_>>(keys::RESOURCES)
                        .and_then(|r| r.get::<Dict<'_>>(keys::SHADING))
                        .and_then(|sd| sd.get::<Object<'_>>(sh_name.as_slice()))
                } else {
                    None
                };
                // A mask that is not itself an eligible mesh is still a
                // mask: the page goes to a renderer that can draw one.
                let Some(Object::Stream(mstream)) = sh_obj else {
                    return Ok(None);
                };
                {
                    let Some(mspec) = parse_type5_spec(mstream.dict()) else {
                        return Ok(None);
                    };
                    let mkey = (
                        mstream.raw_data().as_ptr() as usize,
                        sm_ctm.as_coeffs().map(f64::to_bits),
                    );
                    let mbuf = layer_cache
                        .entry(mkey)
                        .or_insert_with(|| rasterise_type5_shading(&mstream, &mspec, *sm_ctm, w, h))
                        .clone();
                    Some((*kind, mbuf))
                }
            } else {
                None
            };

        composite_layer(
            &mut canvas,
            &layer,
            draw.gs.ca,
            draw.gs.bm,
            smask_buf.as_ref().map(|(k, b)| (*k, b.as_slice())),
        );
    }

    Ok(Some(Raster::from_rgba(width, height, canvas)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gouraud_triangle_barycentric_interpolation() {
        let mut buf = vec![0u8; 10 * 10 * 4];
        let v0 = Vertex { x: 0.0, y: 0.0, r: 1.0, g: 0.0, b: 0.0 };
        let v1 = Vertex { x: 10.0, y: 0.0, r: 0.0, g: 1.0, b: 0.0 };
        let v2 = Vertex { x: 0.0, y: 10.0, r: 0.0, g: 0.0, b: 1.0 };
        rasterise_tri_in_band(v0, v1, v2, 10, 0, 10, &mut buf);
        // Pixel (1, 1) is inside the triangle near v0 (mostly red).
        let o = (1 * 10 + 1) * 4;
        assert_eq!(buf[o + 3], 255);
        assert!(buf[o] > 150 && buf[o + 1] < 80 && buf[o + 2] < 80);
        // Pixel (9, 9) is outside the triangle.
        let out = (9 * 10 + 9) * 4;
        assert_eq!(buf[out + 3], 0);
    }

    #[test]
    fn composite_luminosity_smask_and_hue_blend() {
        let mut dst = vec![100, 100, 200, 255];
        let src = vec![240, 60, 60, 255];
        let mask_black = vec![0, 0, 0, 255];
        // Black luminosity mask -> alpha = 0 -> dst unchanged.
        composite_layer(
            &mut dst,
            &src,
            0.8,
            MeshBlendMode::Hue,
            Some((SMaskKind::Luminosity, &mask_black)),
        );
        assert_eq!(dst, vec![100, 100, 200, 255]);

        // White luminosity mask -> Hue blend applied at ca=0.8.
        let mask_white = vec![255, 255, 255, 255];
        composite_layer(
            &mut dst,
            &src,
            0.8,
            MeshBlendMode::Hue,
            Some((SMaskKind::Luminosity, &mask_white)),
        );
        // Hue changed from blue toward red while keeping similar luminosity.
        assert!(dst[0] > dst[2]);
    }
}
