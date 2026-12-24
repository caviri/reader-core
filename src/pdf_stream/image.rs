//! Downsample an 8-bit Flate image without allocating its decoded bitmap.
//! Prediction resets per scan line, but the PNG filters can depend on the
//! *decoded* previous line, even across inflate buffers.

use std::collections::HashMap;
use std::io::{BufReader, Read, SeekFrom};

use flate2::bufread::ZlibDecoder;
use hayro::hayro_syntax::object::Name;
use hayro::kurbo::Affine;
use moxcms::{ColorProfile, DataColorSpace, Layout, ParsingOptions};

use super::{
    extract_dict_name, extract_dict_ref, find_top_level_dict_entry, parse_plain_int,
    parse_single_ref, skip_pdf_value, strip_dict_key, RawObj, StreamingPdf,
};
use crate::{ReaderError, Result};

mod alpha;
pub(super) mod embedded;

// Independent of the file's declared /Length or the page magnification.
// One scan line must fit the predictor, and summing it in u32 must be safe.
const WASM32: bool = cfg!(target_arch = "wasm32");
const MAX_ROW_BYTES: usize = if WASM32 { 4 << 20 } else { 16 << 20 };
// Decoded bytes are cumulative work, not an allocation. Keep this in u64
// even on wasm32. The sampled page must coexist with the document and RGBA
// output in linear memory. 128 MiB covers a 32 MP image with four channels.
const MAX_DECODED_BYTES: u64 = if WASM32 { 4 << 30 } else { 32 << 30 };
pub(super) const MAX_SAMPLED_BYTES: usize = if WASM32 { 128 << 20 } else { 256 << 20 };

/// Validate a shared profile once per materialized page. The original
/// profile stream and its Alternate stay in the page for the interpreter.
#[derive(Default)]
pub(super) struct Profiles {
    checked: HashMap<u32, Option<usize>>,
    decoded: usize,
}

/// Match the image interpreter's precedence for abbreviated names.
fn key<'a>(body: &[u8], short: &'a [u8], long: &'a [u8]) -> &'a [u8] {
    if find_top_level_dict_entry(body, short).is_some() {
        short
    } else {
        long
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Predictor {
    None,
    Horizontal,
    Png,
}

/// Filter parameters describe the encoded byte stream independently of
/// the image dictionary (ISO 32000-2:2020, Table 8, corrected).
#[derive(Clone, Copy, Debug)]
struct FilterRows {
    kind: Predictor,
    colors: u32,
    columns: u32,
    bits: u8,
}

/// EXTN-BROTLI-1 uses the same predictors as Flate for every stream,
/// including xref tables and object streams. Compact PNG rows in place.
pub(super) fn undo_prediction(
    data: &mut Vec<u8>,
    [predictor, colors, columns, bits]: [i64; 4],
) -> Result<()> {
    let invalid = || ReaderError::Pdf("invalid filter prediction parameters".into());
    let rows = FilterRows {
        kind: match predictor {
            2 => Predictor::Horizontal,
            10..=15 => Predictor::Png,
            _ => return Err(invalid()),
        },
        colors: colors.try_into().map_err(|_| invalid())?,
        columns: columns.try_into().map_err(|_| invalid())?,
        bits: bits.try_into().map_err(|_| invalid())?,
    };
    let width = rows.row_bytes().ok_or_else(invalid)?;
    let tag = usize::from(rows.kind == Predictor::Png);
    let stride = width + tag;
    if data.is_empty() {
        return Ok(());
    }
    if !data.len().is_multiple_of(stride) {
        return Err(invalid());
    }
    let mut up = vec![0; width];
    for row in data.chunks_exact_mut(stride) {
        let pixels = rows.reconstruct::<1>(row, &up)?;
        up.copy_from_slice(pixels);
    }
    if tag != 0 {
        let count = data.len() / stride;
        for i in 0..count {
            data.copy_within(i * stride + 1..(i + 1) * stride, i * width);
        }
        data.truncate(count * width);
    }
    Ok(())
}

impl FilterRows {
    fn row_bytes(self) -> Option<usize> {
        if self.colors == 0 || self.columns == 0 || !matches!(self.bits, 1 | 2 | 4 | 8 | 16) {
            return None;
        }
        let components = u64::from(self.columns) * u64::from(self.colors);
        let n = components.checked_mul(u64::from(self.bits))?.div_ceil(8);
        (n <= MAX_ROW_BYTES as u64).then_some(n as usize)
    }

    fn reconstruct<'a, const C: usize>(self, encoded: &'a mut [u8], up: &[u8]) -> Result<&'a [u8]> {
        let (kind, row) = match self.kind {
            Predictor::None => return Ok(encoded),
            Predictor::Png => (encoded[0], &mut encoded[1..]),
            Predictor::Horizontal => (1, encoded),
        };
        let colors = self.colors as usize;
        let bits = usize::from(self.bits);
        let step = (colors * bits).div_ceil(8);
        if self.kind == Predictor::Horizontal && bits != 8 {
            // TIFF 2 differences are between components, including across
            // bytes at 16 bits. Do not interpret packed row padding as data.
            for i in colors..self.columns as usize * colors {
                if bits == 16 {
                    let value = |i: usize| u16::from_be_bytes([row[2 * i], row[2 * i + 1]]);
                    let v = value(i).wrapping_add(value(i - colors));
                    row[2 * i..2 * i + 2].copy_from_slice(&v.to_be_bytes());
                } else {
                    let mask = (1u8 << bits) - 1;
                    let shift = |i: usize| 8 - bits - (i * bits % 8);
                    let value = |i: usize| (row[i * bits / 8] >> shift(i)) & mask;
                    let v = (value(i) + value(i - colors)) & mask;
                    let byte = &mut row[i * bits / 8];
                    *byte = (*byte & !(mask << shift(i))) | (v << shift(i));
                }
            }
        } else if step == C && row.len().is_multiple_of(C) {
            unfilter_row::<C>(kind, row, up)?;
        } else {
            // PNG filters operate on bytes even for packed or 16-bit
            // samples. Every row may select a different algorithm.
            for i in 0..row.len() {
                let left = i.checked_sub(step).map_or(0, |j| row[j]);
                let above = up[i];
                let predicted = match kind {
                    0 => break,
                    1 => left,
                    2 => above,
                    3 => ((u16::from(left) + u16::from(above)) / 2) as u8,
                    4 => paeth(left, above, i.checked_sub(step).map_or(0, |j| up[j])),
                    _ => return Err(ReaderError::Pdf("invalid PNG row filter".into())),
                };
                row[i] = row[i].wrapping_add(predicted);
            }
        }
        Ok(row)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct HugeFlateImageSpec {
    pub(super) img_w: u32,
    pub(super) img_h: u32,
    pub(super) comps: usize,
    predictor: FilterRows,
    stream_offset: u64,
    stream_len: u64,
}

/// A regular grid in image space or a grid whose edges coincide with
/// device pixels. The first and last boxes may be clipped by the image.
#[derive(Clone, Copy)]
pub(super) struct SampleAxis {
    pub(super) count: u32,
    offset: f64,
    extent: f64,
    duplicate: Option<usize>,
}

impl SampleAxis {
    pub(super) fn uniform(count: u32) -> Self {
        Self {
            count,
            offset: 0.,
            extent: f64::from(count),
            duplicate: None,
        }
    }

    fn edges(self, input: u64) -> (u64, Vec<u64>) {
        if self.offset == 0. && self.extent == f64::from(self.count) {
            return (
                u64::from(self.count),
                (0..=self.count).map(|i| u64::from(i) * input).collect(),
            );
        }
        // Ten fractional bits per axis keep even MAX_DECODED_BYTES
        // samples of value 255 in a single u64 accumulator.
        const UNIT: u64 = 1024;
        let full = (input * UNIT) as f64;
        let pixels = self.count - u32::from(self.duplicate.is_some());
        let edges = (0..=pixels)
            .map(|i| {
                ((self.offset + f64::from(i)) * full / self.extent)
                    .round()
                    .clamp(0., full) as u64
            })
            .collect();
        (UNIT, edges)
    }
}

impl HugeFlateImageSpec {
    pub(super) fn device_grid(self, ctm: Affine, limit: u32) -> Option<[SampleAxis; 2]> {
        let axis = |origin: f64, step: f64, pixels: u32| {
            let extent = step.abs();
            if !(2.0..=f64::from(limit.min(pixels / 2))).contains(&extent)
                || !origin.is_finite()
                || origin.abs() > 2. * f64::from(limit)
            {
                return None;
            }
            // Store ceil(extent) samples so neither renderer resizes the
            // image again. Each covered pixel centre addresses one texel.
            // There can be one unused texel, filled from a neighbour.
            let start = origin * step.signum();
            let first = (start - 0.5).ceil();
            let offset = first - start;
            let count = extent.ceil() as u32;
            let covered = if extent == f64::from(count) {
                count
            } else {
                ((start + extent - 0.5).ceil() - first) as u32
            };
            if covered == 0 || covered > count || count - covered > 1 {
                return None;
            }
            let duplicate = (count > covered).then(|| {
                // The pixel nearest a texel boundary should occupy both
                // adjacent texels, so tie-breaking in the sampler is harmless.
                // Solve (k + offset + 1/2) * count / extent = k + 1.
                let n = f64::from(count);
                let k = (extent - (offset + 0.5) * n) / (n - extent);
                (k.round() as usize).min(covered as usize - 1)
            });
            Some(SampleAxis {
                count,
                offset,
                extent,
                duplicate,
            })
        };
        // PDF's unit square starts at the bottom, scan lines at the top.
        let [a, b, c, d, e, f] = (ctm * Affine::new([1., 0., 0., -1., 0., 1.])).as_coeffs();
        if b == 0. && c == 0. {
            Some([axis(e, a, self.img_w)?, axis(f, d, self.img_h)?])
        } else if a == 0. && d == 0. {
            Some([axis(f, b, self.img_w)?, axis(e, c, self.img_h)?])
        } else {
            None
        }
    }
}

impl StreamingPdf {
    /// A null entry (§7.3.9) or SMaskInData 0 leaves the current graphics
    /// state soft mask in effect (§11.6.4.3). The image interpreter checks
    /// for the key itself. Elide inactive keys in this private copy only.
    fn normalize_image(&mut self, body: &mut Vec<u8>) -> Option<usize> {
        let kind = self.resolved_entry(body, b"Subtype")?;
        if Name::new(kind.trim_ascii().strip_prefix(b"/")?)?.as_ref() != b"Image" {
            return None;
        }
        let mut decode = false;
        let mut embedded = false;
        let mut remove = Vec::new();
        // One each of Mask, SMask and SMaskInData. Bound lookups even in
        // malformed dictionaries that repeat an indirect entry.
        let mut left = 3usize;
        for (name, key, start, end) in super::raw_dictionary_entries(body) {
            match name.as_ref() {
                b"Decode" | b"D" => {
                    decode = true;
                    continue;
                }
                b"Mask" | b"SMask" | b"SMaskInData" => {}
                _ => continue,
            }
            left = left.checked_sub(1)?;
            let raw = &body[start..end];
            let indirect = parse_single_ref(raw).and_then(|id| self.read_object(id).ok());
            let value = indirect.as_ref().map_or(raw, |obj| obj.body.trim_ascii());
            let mode = name.as_ref() == b"SMaskInData";
            if value == b"null" || (mode && parse_plain_int(value) == Some(0)) {
                remove.push(key..end);
            } else {
                embedded |= mode;
            }
        }
        for range in remove.into_iter().rev() {
            body.drain(range);
        }
        if !decode && !embedded {
            return None;
        }
        let prefix = self.jpx_prefix_len(body);
        if embedded && prefix.is_none() {
            *body = strip_dict_key(body, b"SMaskInData");
        }
        let prefix = prefix?;
        // §7.4.9 and Table 89 ignore Decode for JPX, except stencils.
        if self
            .resolved_entry(body, key(body, b"IM", b"ImageMask"))
            .is_some_and(|v| v.trim_ascii() == b"true")
        {
            return None;
        }
        for key in [b"Decode".as_slice(), b"D"] {
            if let Some((start, _, end)) = find_top_level_dict_entry(body, key) {
                body.drain(start..end);
            }
        }
        Some(prefix)
    }

    /// The final filter determines whether /Decode applies, independently
    /// of whether we can decode any preceding wrappers or their parameters.
    fn jpx_prefix_len(&mut self, body: &[u8]) -> Option<usize> {
        let filters = self.resolved_entry(body, key(body, b"F", b"Filter"))?;
        let names = super::filter_entries(&filters)?;
        let (last, prefix) = names.split_last()?;
        let reference;
        let name = if let Some(id) = parse_single_ref(last) {
            reference = self.read_object(id).ok()?;
            &reference.body[..]
        } else {
            last
        };
        (Name::new(name.trim_ascii().strip_prefix(b"/")?)?.as_ref() == b"JPXDecode")
            .then_some(prefix.len())
    }

    /// Accept a single value or a one-element array, including indirect
    /// forms. Never pick the first entry of a longer filter or colour array.
    pub(super) fn single_value(&mut self, dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
        let value = self.resolved_entry(dict, key)?;
        let trimmed = value.trim_ascii();
        if !trimmed.starts_with(b"[") {
            return Some(value);
        }
        let inside = trimmed.strip_prefix(b"[")?.strip_suffix(b"]")?.trim_ascii();
        if inside.is_empty() || skip_pdf_value(inside, 0) != inside.len() {
            return None;
        }
        match parse_single_ref(inside) {
            Some(id) => Some(self.read_object(id).ok()?.body),
            None => Some(inside.to_vec()),
        }
    }

    fn image_integer(&mut self, dict: &[u8], key: &[u8], default: i64) -> Option<i64> {
        if find_top_level_dict_entry(dict, key).is_none() {
            return Some(default);
        }
        let n = self.resolved_entry(dict, key)?;
        if n.trim_ascii() == b"null" {
            Some(default)
        } else {
            parse_plain_int(&n)
        }
    }

    fn component_pairs(&mut self, value: &[u8], comps: usize) -> Option<Vec<f64>> {
        match comps {
            1 => Some(self.number_array::<2>(value)?.to_vec()),
            3 => Some(self.number_array::<6>(value)?.to_vec()),
            4 => Some(self.number_array::<8>(value)?.to_vec()),
            _ => None,
        }
    }

    fn profile_components(&mut self, id: u32, decoded: &mut usize) -> Option<usize> {
        let object = self.read_object(id).ok()?;
        let n = usize::try_from(self.image_integer(&object.body, b"N", 0)?).ok()?;
        if !matches!(n, 1 | 3 | 4) {
            return None;
        }
        if find_top_level_dict_entry(&object.body, b"Range").is_some() {
            let values = self.resolved_entry(&object.body, b"Range")?;
            if self
                .component_pairs(&values, n)?
                .chunks_exact(2)
                .any(|pair| pair != [0., 1.])
            {
                return None;
            }
        }
        const PAGE_PROFILE_BYTES: usize = 64 * 1024 * 1024;
        let mut limit = ParsingOptions::default()
            .max_profile_size
            .min(PAGE_PROFILE_BYTES.checked_sub(*decoded)?);
        let budget = limit;
        let bytes = self.read_decoded_stream_bounded(&object, &mut limit);
        *decoded += bytes.as_ref().map_or(budget, Vec::len);
        let profile = ColorProfile::new_from_slice(&bytes?).ok()?;
        // Check N against the profile, not its Alternate, and verify the
        // conversion the renderer will use (ISO 32000-1 §8.6.5.5).
        let layout = match (n, profile.color_space) {
            (1, DataColorSpace::Gray) => Layout::Gray,
            (3, DataColorSpace::Rgb) => Layout::Rgb,
            (4, DataColorSpace::Cmyk) => Layout::Rgba,
            _ => return None,
        };
        profile
            .create_transform_8bit(
                layout,
                &ColorProfile::new_srgb(),
                Layout::Rgb,
                Default::default(),
            )
            .ok()?;
        Some(n)
    }

    fn image_components(&mut self, body: &[u8], profiles: &mut Profiles) -> Option<usize> {
        let cs = key(body, b"CS", b"ColorSpace");
        // A parameterless family can be a name or a one-element array
        // (ISO 32000-1 §8.6.3).
        if let Some(value) = self.single_value(body, cs) {
            return match Name::new(value.trim_ascii().strip_prefix(b"/")?)?.as_ref() {
                b"DeviceRGB" | b"RGB" => Some(3),
                b"DeviceGray" | b"G" => Some(1),
                b"DeviceCMYK" | b"CMYK" => Some(4),
                _ => None,
            };
        }
        let value = self.resolved_entry(body, cs)?;
        let array = value
            .trim_ascii()
            .strip_prefix(b"[")?
            .strip_suffix(b"]")?
            .trim_ascii();
        let (name, stream) = array.split_at_checked(skip_pdf_value(array, 0))?;
        if Name::new(name.strip_prefix(b"/")?)?.as_ref() != b"ICCBased" {
            return None;
        }
        let id = parse_single_ref(stream.trim_ascii())?;
        *profiles
            .checked
            .entry(id)
            .or_insert_with(|| self.profile_components(id, &mut profiles.decoded))
    }

    fn image_predictor(&mut self, body: &[u8], width: u32, comps: usize) -> Option<FilterRows> {
        let raw = FilterRows {
            kind: Predictor::None,
            colors: comps as u32,
            columns: width,
            bits: 8,
        };
        let params_key = key(body, b"DP", b"DecodeParms");
        if find_top_level_dict_entry(body, params_key).is_none() {
            return Some(raw);
        }
        let params = self.single_value(body, params_key)?;
        let params = params.trim_ascii();
        if params == b"null" {
            return Some(raw);
        }
        if !params.starts_with(b"<<") || !params.ends_with(b">>") {
            return None;
        }
        let predictor = match self.image_integer(params, b"Predictor", 1)? {
            1 => return Some(raw),
            2 => Predictor::Horizontal,
            10..=15 => Predictor::Png,
            _ => return None,
        };
        Some(FilterRows {
            kind: predictor,
            colors: self.image_integer(params, b"Colors", 1)?.try_into().ok()?,
            columns: self.image_integer(params, b"Columns", 1)?.try_into().ok()?,
            bits: self
                .image_integer(params, b"BitsPerComponent", 8)?
                .try_into()
                .ok()?,
        })
    }

    pub(super) fn inspect_huge_flate_image(
        &mut self,
        obj: &RawObj,
        threshold_bytes: u64,
        profiles: &mut Profiles,
    ) -> Option<HugeFlateImageSpec> {
        let body = &obj.body;
        if extract_dict_name(body, b"Subtype").as_deref() != Some(b"Image") {
            return None;
        }
        let img_w = u32::try_from(self.image_integer(body, key(body, b"W", b"Width"), 0)?).ok()?;
        let img_h = u32::try_from(self.image_integer(body, key(body, b"H", b"Height"), 0)?).ok()?;
        let bpc = key(body, b"BPC", b"BitsPerComponent");
        if img_w == 0 || img_h == 0 || self.image_integer(body, bpc, 0)? != 8 {
            return None;
        }
        let pixels = u64::from(img_w) * u64::from(img_h);
        let ordinary = pixels <= crate::pdf_fast::MAX_SAFE_IMAGE_PIXELS;
        if ordinary && pixels * 4 < threshold_bytes {
            return None;
        }
        let filter = self.single_value(body, key(body, b"F", b"Filter"))?;
        if !matches!(
            Name::new(filter.trim_ascii().strip_prefix(b"/")?)?.as_ref(),
            b"FlateDecode" | b"Fl"
        ) {
            return None;
        }
        let comps = self.image_components(body, profiles)?;
        let raw_bytes = pixels.checked_mul(comps as u64)?;
        if ordinary && raw_bytes < threshold_bytes {
            return None;
        }
        // A colour key compares the original samples. Only a real soft
        // mask overrides that test (ISO 32000-2, Tables 87 and 143).
        if find_top_level_dict_entry(body, b"Mask").is_some()
            && self
                .resolved_entry(body, b"Mask")?
                .trim_ascii()
                .starts_with(b"[")
        {
            let soft = self.read_object(extract_dict_ref(body, b"SMask")?).ok()?;
            if soft.stream_offset.is_none()
                || soft.stream_offset == obj.stream_offset
                || extract_dict_name(&soft.body, b"Subtype").as_deref() != Some(b"Image")
            {
                return None;
            }
        }
        let mut predictor = self.image_predictor(body, img_w, comps)?;
        if !raw_bytes.is_multiple_of(predictor.row_bytes()? as u64) {
            return None;
        }
        // The first TIFF sample of a row is always absolute.
        if predictor.kind == Predictor::Horizontal && predictor.columns == 1 {
            predictor = FilterRows {
                kind: Predictor::None,
                colors: comps as u32,
                columns: img_w,
                bits: 8,
            };
        }
        Some(HugeFlateImageSpec {
            img_w,
            img_h,
            comps,
            predictor,
            stream_offset: obj.stream_offset?,
            stream_len: obj.stream_len?,
        })
    }

    /// For the unit-range colour spaces accepted here, in-range linear Decode
    /// can remain in the replacement dictionary. Clamping, however, must
    /// precede averaging the original samples (ISO 32000-1 §8.9.5.2).
    fn clipped_decode(&mut self, body: &mut Vec<u8>, comps: usize) -> Option<Vec<[u8; 256]>> {
        let decode = self.resolved_entry(body, key(body, b"D", b"Decode"))?;
        let pairs = self.component_pairs(&decode, comps)?;
        if !pairs.iter().all(|v| v.is_finite()) || pairs.iter().all(|v| (0.0..=1.0).contains(v)) {
            return None;
        }
        let tables = pairs
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[lo, hi]| {
                std::array::from_fn(|i| (lo * (255 - i) as f64 + hi * i as f64).round() as u8)
            })
            .collect();
        *body = strip_dict_key(&strip_dict_key(body, b"D"), b"Decode");
        Some(tables)
    }

    pub(super) fn stream_downscale_flate_image(
        &mut self,
        spec: HugeFlateImageSpec,
        dst_w: SampleAxis,
        dst_h: SampleAxis,
        body: &mut Vec<u8>,
    ) -> Result<Vec<u8>> {
        let decode = self.clipped_decode(body, spec.comps).unwrap_or_default();
        self.file
            .seek(SeekFrom::Start(spec.stream_offset))
            .map_err(|e| ReaderError::Pdf(format!("seek image stream: {e}")))?;
        let source = self.file.by_ref().take(spec.stream_len);
        let decoder = ZlibDecoder::new(BufReader::with_capacity(1 << 20, source));
        match spec.comps {
            1 => downscale::<1>(decoder, spec, dst_w, dst_h, &decode),
            3 => downscale::<3>(decoder, spec, dst_w, dst_h, &decode),
            4 => downscale::<4>(decoder, spec, dst_w, dst_h, &decode),
            _ => Err(ReaderError::Pdf("unsupported image components".into())),
        }
    }
}

/// Read whole predictor rows. Only the buffer handoff differs by target.
fn for_each_chunk(
    mut decoder: impl Read + Send,
    rows: u64,
    stride: usize,
    mut consume: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<()> {
    let mut remaining = rows * stride as u64;
    let capacity = ((1 << 20) / stride).max(1) * stride;
    let capacity = remaining.min(capacity as u64) as usize;
    let mut fill = move |chunk: &mut Vec<u8>| -> Result<bool> {
        if remaining == 0 {
            return Ok(false);
        }
        chunk.truncate(remaining.min(capacity as u64) as usize);
        decoder
            .read_exact(chunk)
            .map_err(|e| ReaderError::Pdf(format!("inflate image data: {e}")))?;
        remaining -= chunk.len() as u64;
        Ok(true)
    };
    #[cfg(target_arch = "wasm32")]
    {
        let mut chunk = vec![0; capacity];
        while fill(&mut chunk)? {
            consume(&mut chunk)?;
        }
        Ok(())
    }
    // Overlap native inflation and filtering using just two buffers.
    // Dropping either receiver releases its peer on an early error.
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|scope| {
        use std::sync::mpsc;
        let (ready, work) = mpsc::channel();
        let (recycle, pool) = mpsc::channel();
        for _ in 0..2 {
            recycle.send(vec![0; capacity]).unwrap();
        }
        let producer = std::thread::Builder::new()
            .spawn_scoped(scope, move || -> Result<()> {
                while let Ok(mut chunk) = pool.recv() {
                    if !fill(&mut chunk)? || ready.send(chunk).is_err() {
                        break;
                    }
                }
                Ok(())
            })
            .map_err(|e| ReaderError::Pdf(format!("start image decoder: {e}")))?;
        let result = work.iter().try_for_each(|mut chunk| -> Result<()> {
            consume(&mut chunk)?;
            let _ = recycle.send(chunk);
            Ok(())
        });
        drop(recycle);
        drop(work);
        let decoded = producer
            .join()
            .map_err(|_| ReaderError::Pdf("image decoder failed".into()))?;
        result?;
        decoded
    })
}

fn downscale<const C: usize>(
    decoder: impl Read + Send,
    spec: HugeFlateImageSpec,
    dst_w: SampleAxis,
    dst_h: SampleAxis,
    decode: &[[u8; 256]],
) -> Result<Vec<u8>> {
    let (iw, ih) = (u64::from(spec.img_w), u64::from(spec.img_h));
    let (ow, oh) = (u64::from(dst_w.count), u64::from(dst_h.count));
    let row_bytes = spec
        .predictor
        .row_bytes()
        .ok_or_else(|| ReaderError::Pdf("invalid predictor layout".into()))?;
    let tag = usize::from(spec.predictor.kind == Predictor::Png);
    let stride = row_bytes + tag;
    let image_row = iw * C as u64;
    let bytes = image_row
        .checked_mul(ih)
        .ok_or_else(|| ReaderError::Pdf("image size overflow".into()))?;
    let rows = bytes / row_bytes as u64;
    if ow == 0
        || oh == 0
        || ow > iw
        || oh > ih
        || ow > u64::from(u16::MAX)
        || oh > u64::from(u16::MAX)
        || stride > MAX_ROW_BYTES
        || image_row > MAX_ROW_BYTES as u64
        || !bytes.is_multiple_of(row_bytes as u64)
        || bytes > MAX_DECODED_BYTES
        || stride as u64 * rows > MAX_DECODED_BYTES
        || ow * oh * C as u64 > MAX_SAMPLED_BYTES as u64
    {
        return Err(ReaderError::Pdf(
            "image dimensions exceed streaming budget".into(),
        ));
    }
    let image_row = image_row as usize;
    let mut filter = BoxFilter::<C>::new(iw, ih, dst_w, dst_h);
    let mut previous = vec![0; row_bytes];
    let mut packed = Vec::new();
    for_each_chunk(decoder, rows, stride, |chunk| {
        let mut last: Option<&[u8]> = None;
        for encoded in chunk.chunks_exact_mut(stride) {
            let row = spec
                .predictor
                .reconstruct::<C>(encoded, last.unwrap_or(&previous))?;
            last = Some(row);
            if row.len() == image_row && decode.is_empty() {
                filter.add_row(row);
                continue;
            }
            // Reassemble image rows while keeping the predictor's
            // previous row in its original, undecoded colour values.
            let mut rest = row;
            while !rest.is_empty() {
                let (bytes, tail) = rest.split_at(rest.len().min(image_row - packed.len()));
                packed.extend_from_slice(bytes);
                rest = tail;
                if packed.len() == image_row {
                    if !decode.is_empty() {
                        for pixel in packed.as_chunks_mut::<C>().0 {
                            for (channel, table) in pixel.iter_mut().zip(decode) {
                                *channel = table[usize::from(*channel)];
                            }
                        }
                    }
                    filter.add_row(&packed);
                    packed.clear();
                }
            }
        }
        if let Some(row) = last {
            previous.copy_from_slice(row);
        }
        Ok(())
    })?;
    Ok(filter.out)
}

/// Restore predictor differences modulo 256. Left and upper left are a
/// whole pixel away, including for interleaved RGB and CMYK.
pub(super) fn unfilter_row<const C: usize>(kind: u8, row: &mut [u8], up: &[u8]) -> Result<()> {
    match kind {
        0 => {}
        1 => {
            let mut left = [0u8; C];
            for px in row.as_chunks_mut::<C>().0 {
                for c in 0..C {
                    px[c] = px[c].wrapping_add(left[c]);
                }
                left = *px;
            }
        }
        2 => {
            for (sample, &above) in row.iter_mut().zip(up) {
                *sample = sample.wrapping_add(above);
            }
        }
        3 | 4 => {
            let mut left = [0u8; C];
            let mut corner = [0u8; C];
            for (px, above) in row
                .as_chunks_mut::<C>()
                .0
                .iter_mut()
                .zip(up.as_chunks::<C>().0)
            {
                for c in 0..C {
                    let estimate = if kind == 3 {
                        ((u16::from(left[c]) + u16::from(above[c])) / 2) as u8
                    } else {
                        paeth(left[c], above[c], corner[c])
                    };
                    px[c] = px[c].wrapping_add(estimate);
                }
                left = *px;
                corner = *above;
            }
        }
        _ => return Err(ReaderError::Pdf("invalid PNG row filter".into())),
    }
    Ok(())
}

#[inline]
fn paeth(left: u8, above: u8, corner: u8) -> u8 {
    let dl = i16::from(above) - i16::from(corner);
    let da = i16::from(left) - i16::from(corner);
    let dc = (dl + da).abs();
    if dl.abs() <= da.abs() && dl.abs() <= dc {
        left
    } else if da.abs() <= dc {
        above
    } else {
        corner
    }
}

/// Sum complete samples and subtract the uncovered fractions at
/// either edge. Each source row contributes to at most two output rows.
#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    trim_left: u64,
    trim_right: u64,
    width: u64,
}

struct BoxFilter<const C: usize> {
    spans: Vec<Span>,
    band: Vec<[u64; C]>,
    x_unit: u64,
    y_unit: u64,
    rows: Vec<u64>,
    duplicate: Option<usize>,
    source: u64,
    dest: usize,
    out: Vec<u8>,
}

impl Span {
    fn columns(iw: u64, x: SampleAxis) -> (u64, Vec<Self>) {
        let (x_unit, columns) = x.edges(iw);
        let mut spans: Vec<_> = columns
            .windows(2)
            .map(|edges| {
                let (left, right) = (edges[0], edges[1]);
                let end = right.div_ceil(x_unit);
                Span {
                    start: (left / x_unit) as usize,
                    end: end as usize,
                    trim_left: left % x_unit,
                    trim_right: end * x_unit - right,
                    width: right - left,
                }
            })
            .collect();
        if let Some(i) = x.duplicate {
            spans.insert(i, spans[i]);
        }
        (x_unit, spans)
    }
}

impl<const C: usize> BoxFilter<C> {
    fn new(iw: u64, ih: u64, x: SampleAxis, y: SampleAxis) -> Self {
        let (x_unit, spans) = Span::columns(iw, x);
        let (y_unit, rows) = y.edges(ih);
        Self {
            spans,
            band: vec![[0; C]; x.count as usize],
            x_unit,
            y_unit,
            rows,
            duplicate: y.duplicate,
            source: 0,
            dest: 0,
            out: Vec::with_capacity(x.count as usize * y.count as usize * C),
        }
    }

    fn add_row(&mut self, row: &[u8]) {
        let pixels = row.as_chunks::<C>().0;
        let Some(&bottom) = self.rows.get(self.dest + 1) else {
            return;
        };
        let top = self.rows[self.dest];
        let start = self.source;
        self.source += self.y_unit;
        if self.source <= top {
            return;
        }
        let weight = bottom.min(self.source) - top.max(start);
        let last = self.source >= bottom;
        for (span, band) in self.spans.iter().zip(&mut self.band) {
            let mut sum = [0u32; C];
            for px in &pixels[span.start..span.end] {
                for c in 0..C {
                    sum[c] += u32::from(px[c]);
                }
            }
            for c in 0..C {
                let value = u64::from(sum[c]) * self.x_unit
                    - u64::from(pixels[span.start][c]) * span.trim_left
                    - u64::from(pixels[span.end - 1][c]) * span.trim_right;
                band[c] += value * weight;
                if last {
                    let area = span.width * (bottom - top);
                    self.out.push(((band[c] + area / 2) / area) as u8);
                    band[c] = value * (self.source - bottom);
                }
            }
        }
        if last {
            if self.duplicate == Some(self.dest) {
                self.out
                    .extend_from_within(self.out.len() - self.spans.len() * C..);
            }
            self.dest += 1;
        }
    }
}

#[cfg(test)]
mod tests;
