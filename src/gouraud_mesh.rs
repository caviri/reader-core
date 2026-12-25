//! Streaming ISO 32000-1 §8.7.4.5.6 Shading Type 5 (Lattice-Form Gouraud-Shaded
//! Triangle Mesh) rasteriser with opacity, a mesh soft mask and blend modes.
//!
//! Large Gouraud meshes (tens of millions of triangles) exhaust memory when
//! expanded into an intermediate triangle list. This module streams vertex rows
//! directly from the Flate stream in bounded row chunks, rasterises
//! exact barycentric-interpolated triangles in parallel across disjoint horizontal
//! bands (preserving exact PDF painter's order with zero locks), and composites
//! `/SMask` (Luminosity / Alpha), `ca` opacity, and ISO 32000-1 §11.3.5 blend
//! modes (including non-separable `Hue`, `Saturation`, `Color`, `Luminosity`).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::rc::Rc;

use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Array, Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::vello_cpu::kurbo::{Affine, Rect};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::error::{ReaderError, Result};
use crate::pdf_fast::{affine_from_pdf_array, cmyk_to_rgb, is_plain_marked_content, limited_bytes};
use crate::raster::Raster;

/// Minimum `VerticesPerRow` to activate the streaming Gouraud mesh rasteriser
/// (ordinary small meshes can use `hayro`).
const STREAMING_MESH_MIN_VPR: usize = 32;

/// Bound both dimensions. A row count alone lets an arbitrary
/// `VerticesPerRow` allocate an entire mesh before reading any data.
const MAX_ROW_VERTICES: usize = 1 << 18;
const MAX_CHUNK_VERTICES: usize = 1 << 19;
const MAX_CHUNK_ROWS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MeshColorSpace {
    Gray,
    Rgb,
    Cmyk,
}

impl MeshColorSpace {
    fn components(self) -> usize {
        match self {
            Self::Gray => 1,
            Self::Rgb => 3,
            Self::Cmyk => 4,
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
struct MeshExtGState<'a> {
    ca: f32,
    bm: MeshBlendMode,
    smask: Option<MeshMask<'a>>,
}

#[derive(Clone)]
struct MeshMask<'a> {
    kind: SMaskKind,
    stream: Stream<'a>,
    ctm: Affine,
    bounds: Rect,
}

impl Default for MeshExtGState<'_> {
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
    if [keys::BBOX, keys::DECODE_PARMS, keys::F]
        .iter()
        .any(|&k| dict.contains_key(k))
    {
        return None;
    }
    let vpr = dict.get::<usize>(b"VerticesPerRow")?;
    if !(2..=MAX_ROW_VERTICES).contains(&vpr) {
        return None;
    }
    let bpc_coord = dict.get::<u8>(b"BitsPerCoordinate")?;
    let bpc_comp = dict.get::<u8>(b"BitsPerComponent")?;
    if !matches!(bpc_coord, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32)
        || !matches!(bpc_comp, 1 | 2 | 4 | 8 | 12 | 16)
    {
        return None;
    }

    let cs_name = dict
        .get::<Name<'_>>(keys::COLORSPACE)
        .or_else(|| dict.get::<Name<'_>>(keys::CS))?;
    let cs = match cs_name.as_ref() {
        b"DeviceRGB" | b"RGB" => MeshColorSpace::Rgb,
        b"DeviceGray" | b"G" => MeshColorSpace::Gray,
        b"DeviceCMYK" | b"CMYK" => MeshColorSpace::Cmyk,
        _ => return None,
    };

    let decode_arr = dict.get::<Array<'_>>(keys::DECODE)?;
    let n_comp = cs.components();
    let decode = crate::pdf_fast::pdf_numbers(&decode_arr, 4 + 2 * n_comp)?;
    let mut comp_decode = [(0.0, 1.0); 4];
    for i in 0..n_comp {
        comp_decode[i] = (decode[4 + 2 * i], decode[4 + 2 * i + 1]);
    }

    let is_flate = match dict.get::<Object<'_>>(keys::FILTER) {
        None => false,
        Some(Object::Name(n)) if matches!(n.as_ref(), b"FlateDecode" | b"Fl") => true,
        Some(Object::Array(a)) if a.raw_iter().nth(1).is_none() => {
            let n = a.flex_iter().next::<Name<'_>>()?;
            if !matches!(n.as_ref(), b"FlateDecode" | b"Fl") {
                return None;
            }
            true
        }
        _ => return None,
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

/// A common seven-byte vertex has no bit fields crossing a byte.
fn decode_vertex_row_fast_16_8_rgb(
    raw_row: &[u8],
    spec: &Type5Spec,
    ctm: Affine,
    out: &mut Vec<Vertex>,
) {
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
}

/// Extract up to 32 big-endian bits, including unaligned eight-bit
/// colours following a pair of one- or two-bit coordinates.
fn component(bytes: &[u8], offset: &mut usize, bits: u8) -> u32 {
    let start = *offset / 8;
    *offset += usize::from(bits);
    let end = (*offset).div_ceil(8);
    let mut value = 0u64;
    for &b in &bytes[start..end] {
        value = (value << 8) | u64::from(b);
    }
    ((value >> (8 * end - *offset)) & ((1u64 << bits) - 1)) as u32
}

fn decode_vertex_row_general(row: &[u8], spec: &Type5Spec, ctm: Affine, out: &mut Vec<Vertex>) {
    let [a, b, c, d, e, f] = ctm.as_coeffs();
    let coord_max = ((1u64 << spec.bpc_coord) - 1) as f64;
    let comp_max = ((1u64 << spec.bpc_comp) - 1) as f64;
    let x_scale = (spec.xmax - spec.xmin) / coord_max;
    let y_scale = (spec.ymax - spec.ymin) / coord_max;
    // §§8.7.4.5.5–6: each vertex has its own trailing padding.
    for bytes in row.chunks_exact(spec.vertex_bytes()) {
        let mut offset = 0;
        let ux = spec.xmin + f64::from(component(bytes, &mut offset, spec.bpc_coord)) * x_scale;
        let uy = spec.ymin + f64::from(component(bytes, &mut offset, spec.bpc_coord)) * y_scale;
        let mut comps = [0.; 4];
        for (v, (lo, hi)) in comps
            .iter_mut()
            .zip(spec.comp_decode)
            .take(spec.cs.components())
        {
            let code = component(bytes, &mut offset, spec.bpc_comp);
            *v = lo + (f64::from(code) / comp_max) * (hi - lo);
        }
        let [r, g, bl] = match spec.cs {
            MeshColorSpace::Gray => [comps[0]; 3],
            MeshColorSpace::Rgb => [comps[0], comps[1], comps[2]],
            MeshColorSpace::Cmyk => cmyk_to_rgb(comps[0], comps[1], comps[2], comps[3]),
        };
        out.push(Vertex {
            x: (a * ux + c * uy + e) as f32,
            y: (b * ux + d * uy + f) as f32,
            r: (r as f32).clamp(0., 1.),
            g: (g as f32).clamp(0., 1.),
            b: (bl as f32).clamp(0., 1.),
        });
    }
}

impl Type5Spec {
    fn vertex_bytes(&self) -> usize {
        (2 * usize::from(self.bpc_coord) + self.cs.components() * usize::from(self.bpc_comp))
            .div_ceil(8)
    }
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

/// Cache only complete layers, with shared ownership for a mesh also used
/// as a soft mask. The cache cannot grow with the number of transforms.
struct Layers {
    width: usize,
    height: usize,
    decoded_left: usize,
    capacity: usize,
    cache: HashMap<(usize, [u64; 6]), Rc<Vec<u8>>>,
}

impl Layers {
    fn new(width: usize, height: usize) -> Self {
        let cache_bytes = if cfg!(target_arch = "wasm32") {
            64
        } else {
            192
        } << 20;
        Self {
            width,
            height,
            decoded_left: if cfg!(target_arch = "wasm32") {
                256
            } else {
                1024
            } << 20,
            capacity: cache_bytes / (width * height * 4).max(1),
            cache: HashMap::new(),
        }
    }

    fn get(&mut self, stream: &Stream<'_>, spec: &Type5Spec, ctm: Affine) -> Result<Rc<Vec<u8>>> {
        let raw = stream.raw_data();
        let key = (
            stream.dict().data().as_ptr() as usize,
            ctm.as_coeffs().map(f64::to_bits),
        );
        if let Some(cached) = self.cache.get(&key) {
            return Ok(cached.clone());
        }
        let pixels = if spec.is_flate {
            self.render(flate2::read::ZlibDecoder::new(raw.as_ref()), spec, ctm)?
        } else {
            self.render(raw.as_ref(), spec, ctm)?
        };
        let layer = Rc::new(pixels);
        if self.cache.len() < self.capacity {
            self.cache.insert(key, layer.clone());
        }
        Ok(layer)
    }

    fn render(&mut self, input: impl Read, spec: &Type5Spec, ctm: Affine) -> Result<Vec<u8>> {
        let mut input = BufReader::with_capacity(256 << 10, input);
        let mut rgba = vec![0; self.width * self.height * 4];
        let decode = if spec.bpc_coord == 16 && spec.bpc_comp == 8 && spec.cs == MeshColorSpace::Rgb
        {
            decode_vertex_row_fast_16_8_rgb
        } else {
            decode_vertex_row_general
        };
        let mut row = vec![0; spec.vpr * spec.vertex_bytes()];
        let chunk = (MAX_CHUNK_VERTICES / spec.vpr).clamp(2, MAX_CHUNK_ROWS);
        let mut vertices = Vec::with_capacity(chunk * spec.vpr);
        let mut rows = 0;
        let invalid = |_| ReaderError::Pdf("truncated mesh stream".into());
        loop {
            let eof = input.fill_buf().map_err(invalid)?.is_empty();
            if eof || vertices.len() == chunk * spec.vpr {
                if vertices.len() >= 2 * spec.vpr {
                    rasterise_chunk(
                        &vertices,
                        vertices.len() / spec.vpr,
                        spec.vpr,
                        self.width,
                        self.height,
                        &mut rgba,
                    );
                }
                if eof {
                    if rows < 2 {
                        return Err(ReaderError::Pdf("mesh needs at least two rows".into()));
                    }
                    return Ok(rgba);
                }
                // The next strip shares its first row with this one.
                let last = vertices.len() - spec.vpr;
                vertices.copy_within(last.., 0);
                vertices.truncate(spec.vpr);
            }
            self.decoded_left = self
                .decoded_left
                .checked_sub(row.len())
                .ok_or_else(|| ReaderError::Pdf("mesh page exceeds the decoding budget".into()))?;
            input.read_exact(&mut row).map_err(invalid)?;
            decode(&row, spec, ctm, &mut vertices);
            rows += 1;
        }
    }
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

struct Coverage<'a> {
    kind: SMaskKind,
    pixels: &'a [u8],
    clip: Option<Rect>,
    width: usize,
}

impl Coverage<'_> {
    fn at(&self, i: usize) -> f32 {
        let offset = i * 4;
        let p = &self.pixels[offset..offset + 4];
        let mut alpha = f32::from(p[3]) / 255.;
        if self.kind == SMaskKind::Luminosity {
            alpha *= lum([p[0], p[1], p[2]].map(|v| f32::from(v) / 255.));
        }
        if let Some(clip) = self.clip {
            let x = (i % self.width) as f64;
            let y = (i / self.width) as f64;
            alpha *= clip.intersect(Rect::new(x, y, x + 1., y + 1.)).area() as f32;
        }
        alpha
    }
}

fn composite_layer(
    dst: &mut [u8],
    src: &[u8],
    ca: f32,
    bm: MeshBlendMode,
    smask: Option<Coverage<'_>>,
) {
    let n_px = dst.len() / 4;
    for i in 0..n_px {
        let o = i * 4;
        let sa0 = src[o + 3] as f32 / 255.0;
        if sa0 == 0.0 {
            continue;
        }
        let mask_a = smask.as_ref().map_or(1., |mask| mask.at(i));
        let alpha = (sa0 * ca * mask_a).clamp(0.0, 1.0);
        if alpha <= 0.0 {
            continue;
        }
        // §11.3.3. The canvas is premultiplied. Only the fraction of
        // the source overlapping an existing backdrop uses the blend mode.
        let a = f32::from(dst[o + 3]);
        let mut color = [src[o], src[o + 1], src[o + 2]].map(f32::from);
        if a > 0. && bm != MeshBlendMode::Normal {
            let cb = [dst[o], dst[o + 1], dst[o + 2]].map(|v| f32::from(v) / a);
            let blended = blend_rgb(bm, cb, color.map(|v| v / 255.));
            for (c, b) in color.iter_mut().zip(blended) {
                *c = (1. - a / 255.) * *c + a * b;
            }
        }
        for (v, c) in dst[o..o + 3].iter_mut().zip(color) {
            *v = ((1. - alpha) * f32::from(*v) + alpha * c + 0.5) as u8;
        }
        dst[o + 3] = ((1. - alpha) * a + alpha * 255. + 0.5) as u8;
    }
}

/// Inspect a `/SMask` Form XObject to see if it paints a single shading with a
/// transform (returns `(shading_name, form_ctm)`).
fn parse_smask_form_shading(form: &Stream<'_>) -> Option<(Vec<u8>, Affine)> {
    let decoded = limited_bytes(form.clone(), 1 << 20)?;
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
            TypedInstruction::BeginMarkedContentWithProperties(bdc)
                if is_plain_marked_content(bdc.0, bdc.1) => {}
            TypedInstruction::BeginMarkedContent(_) | TypedInstruction::EndMarkedContent(_) => {}
            _ => return None,
        }
    }
    found
}

fn has_defaults(spaces: &Dict<'_>) -> bool {
    [b"DefaultGray".as_slice(), b"DefaultRGB", b"DefaultCMYK"]
        .iter()
        .any(|name| spaces.contains_key(name))
}

impl<'a> MeshMask<'a> {
    fn new(mask: &Dict<'a>, ctm: Affine) -> Option<Self> {
        // §11.6.2. The transform in effect when gs installs the mask is
        // independent of the transform of any subsequent paint operation.
        let kind = match mask.get::<Name<'_>>(keys::S)?.as_ref() {
            b"Alpha" => SMaskKind::Alpha,
            b"Luminosity" => SMaskKind::Luminosity,
            _ => return None,
        };
        if mask.contains_key(b"BC")
            || (mask.contains_key(b"TR") && mask.get::<Name<'_>>(b"TR")?.as_ref() != b"Identity")
        {
            return None;
        }
        let form = mask.get::<Stream<'_>>(keys::G)?;
        let dict = form.dict();
        let group = dict.get::<Dict<'_>>(keys::GROUP)?;
        if dict.contains_key(keys::OC)
            || group.get::<Name<'_>>(keys::S)?.as_ref() != b"Transparency"
            || (kind == SMaskKind::Luminosity
                && !matches!(
                    group.get::<Name<'_>>(keys::CS)?.as_ref(),
                    b"DeviceRGB" | b"DeviceGray"
                ))
        {
            return None;
        }
        let matrix = if dict.contains_key(keys::MATRIX) {
            affine_from_pdf_array(&dict.get::<Array<'_>>(keys::MATRIX)?)?
        } else {
            Affine::IDENTITY
        };
        let base = ctm * matrix;
        let [a, b, c, d, _, _] = base.as_coeffs();
        if !(b == 0. && c == 0. || a == 0. && d == 0.) {
            return None; // An axis-aligned bounding box would expose the corners.
        }
        let [x0, y0, x1, y1] = dict.get::<[f64; 4]>(keys::BBOX)?;
        let bounds = base.transform_rect_bbox(Rect::new(x0, y0, x1, y1).abs());
        let resources = dict.get::<Dict<'_>>(keys::RESOURCES)?;
        if !bounds.is_finite()
            || resources
                .get::<Dict<'_>>(keys::COLORSPACE)
                .is_some_and(|spaces| has_defaults(&spaces))
        {
            return None;
        }
        let (name, inner) = parse_smask_form_shading(&form)?;
        let stream = resources
            .get::<Dict<'_>>(keys::SHADING)?
            .get::<Stream<'_>>(&name)?;
        parse_type5_spec(stream.dict())?;
        Some(Self {
            kind,
            stream,
            ctm: base * inner,
            bounds,
        })
    }
}

impl<'a> MeshExtGState<'a> {
    fn apply(&mut self, dict: &Dict<'a>, ctm: Affine) -> Option<()> {
        if let Some(ca) = dict.get::<f32>(keys::CA_NS) {
            self.ca = ca.clamp(0., 1.);
        }
        if dict.contains_key(keys::BM) {
            self.bm = MeshBlendMode::from_name(&dict.get::<Name<'_>>(keys::BM)?)?;
        }
        let tr = dict.get::<Object<'_>>(b"TR2").or_else(|| dict.get(b"TR"));
        if tr.is_some_and(
            |o| !matches!(o, Object::Name(n) if matches!(n.as_ref(), b"Identity" | b"Default")),
        ) {
            return None;
        }
        match dict.get::<Object<'_>>(keys::SMASK) {
            Some(Object::Dict(mask)) => self.smask = Some(MeshMask::new(&mask, ctm)?),
            Some(Object::Name(n)) if n.as_ref() == b"None" => self.smask = None,
            None => {}
            _ => return None,
        }
        Some(())
    }
}

/// Fast-path renderer for pages whose content paints large Type 5 Gouraud
/// lattice triangle meshes (optionally with `/ExtGState` `/SMask` & `/BM`).
pub(crate) fn try_render_gouraud_mesh_page(
    page: &Page<'_>,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    render_content(
        page.typed_operations(),
        page.resources(),
        base_transform,
        (width, height),
        None,
    )
}

/// Whether a shading is a lattice that the interpreter would expand at
/// length, or whose colours it would convert differently (§10.3.5).
pub(crate) fn is_streamed(dict: &Dict<'_>) -> bool {
    parse_type5_spec(dict)
        .is_some_and(|spec| spec.vpr >= STREAMING_MESH_MIN_VPR || spec.cs == MeshColorSpace::Cmyk)
}

/// The same for any content, over an opaque RGBA backdrop if there is one.
pub(crate) fn render_content(
    mut iter: TypedIter<'_>,
    resources: &Resources<'_>,
    base_transform: Affine,
    (width, height): (u32, u32),
    backdrop: Option<&[u8]>,
) -> Result<Option<Raster>> {
    let shadings_dict = &resources.shadings;
    if has_defaults(&resources.color_spaces)
        || !shadings_dict.keys().any(|key| {
            shadings_dict
                .get::<Stream<'_>>(key.as_ref())
                .is_some_and(|s| is_streamed(s.dict()))
        })
    {
        return Ok(None);
    }

    // Keep the source of a mask with its graphics state. Later gs
    // operators need not mention that mask again.
    struct DrawOp<'a> {
        stream: Stream<'a>,
        spec: Type5Spec,
        ctm: Affine,
        gs: MeshExtGState<'a>,
    }

    let mut ctm = base_transform;
    let mut gs = MeshExtGState::default();
    let mut stack = Vec::new();
    let mut draws = Vec::new();

    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::SaveState(_) => stack.push((ctm, gs.clone())),
            TypedInstruction::RestoreState(_) => {
                if let Some(state) = stack.pop() {
                    (ctm, gs) = state;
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
                let Some(dict) = resources.get_ext_g_state(name.0) else {
                    return Ok(None);
                };
                if gs.apply(&dict, ctm).is_none() {
                    return Ok(None);
                }
            }
            TypedInstruction::BeginMarkedContentWithProperties(bdc)
                if !is_plain_marked_content(bdc.0, bdc.1) =>
            {
                return Ok(None)
            }
            TypedInstruction::Shading(s) => {
                let Some(stream) = shadings_dict.get::<Stream<'_>>(s.0.as_ref()) else {
                    return Ok(None);
                };
                let Some(spec) = parse_type5_spec(stream.dict()) else {
                    return Ok(None);
                };
                if draws.len() > 4096 {
                    return Err(ReaderError::Pdf(
                        "mesh page exceeds the layer budget".into(),
                    ));
                }
                draws.push(DrawOp {
                    stream,
                    spec,
                    ctm,
                    gs: gs.clone(),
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
    // §11.4.7. Composite the isolated page group onto paper last.
    // For Normal alone, source-over is associative and paper can be
    // included directly without storing intermediate alpha.
    // Over a backdrop, that is what the first mesh blends with.
    let isolated = backdrop.is_none() && draws.iter().any(|d| d.gs.bm != MeshBlendMode::Normal);
    let mut canvas = match backdrop {
        Some(rgba) => rgba.to_vec(),
        None => vec![if isolated { 0 } else { 255 }; w * h * 4],
    };

    let mut layers = Layers::new(w, h);
    let view = Rect::new(0., 0., f64::from(width), f64::from(height));
    for draw in draws {
        let layer = layers.get(&draw.stream, &draw.spec, draw.ctm)?;
        let mask_pixels;
        let mask = if let Some(mask) = &draw.gs.smask {
            let Some(spec) = parse_type5_spec(mask.stream.dict()) else {
                return Ok(None);
            };
            mask_pixels = layers.get(&mask.stream, &spec, mask.ctm)?;
            let bounds = mask.bounds.intersect(view);
            Some(Coverage {
                kind: mask.kind,
                pixels: &mask_pixels,
                clip: (bounds != view).then_some(bounds),
                width: w,
            })
        } else {
            None
        };
        composite_layer(&mut canvas, &layer, draw.gs.ca, draw.gs.bm, mask);
    }

    if isolated {
        canvas = crate::pdf::finish_page(canvas);
    }
    Ok(Some(Raster::from_rgba(width, height, canvas)))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn gouraud_triangle_barycentric_interpolation() {
        let mut buf = vec![0u8; 10 * 10 * 4];
        let v0 = Vertex {
            x: 0.0,
            y: 0.0,
            r: 1.0,
            g: 0.0,
            b: 0.0,
        };
        let v1 = Vertex {
            x: 10.0,
            y: 0.0,
            r: 0.0,
            g: 1.0,
            b: 0.0,
        };
        let v2 = Vertex {
            x: 0.0,
            y: 10.0,
            r: 0.0,
            g: 0.0,
            b: 1.0,
        };
        rasterise_tri_in_band(v0, v1, v2, 10, 0, 10, &mut buf);
        // Pixel (1, 1) is inside the triangle near v0 (mostly red).
        let o = (10 + 1) * 4;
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
            Some(Coverage {
                kind: SMaskKind::Luminosity,
                pixels: &mask_black,
                clip: None,
                width: 1,
            }),
        );
        assert_eq!(dst, vec![100, 100, 200, 255]);

        // White luminosity mask -> Hue blend applied at ca=0.8.
        let mask_white = vec![255, 255, 255, 255];
        composite_layer(
            &mut dst,
            &src,
            0.8,
            MeshBlendMode::Hue,
            Some(Coverage {
                kind: SMaskKind::Luminosity,
                pixels: &mask_white,
                clip: None,
                width: 1,
            }),
        );
        // Hue changed from blue toward red while keeping similar luminosity.
        assert!(dst[0] > dst[2]);
    }
}
