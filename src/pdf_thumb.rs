//! ISO 32000-1 §12.3.4 PDF `/Thumb` (page thumbnail) fast-path decoder.
//!
//! Uses `hayro-syntax`'s built-in `DCTDecode` (`zune-jpeg`) and `FlateDecode`
//! decoders so `arena-engine` stays dependency-free while decoding embedded
//! page thumbnails in sub-millisecond time.

use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::stream::{ImageColorSpace, ImageDecodeParams};
use hayro::hayro_syntax::object::{Array, Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::Page;

use crate::raster::Raster;

const MAX_THUMB_DIM: u32 = 4096;
const MAX_THUMB_PIXELS: u64 = 16_000_000;
const MAX_THUMB_RAW_BYTES: usize = 8 * 1024 * 1024;
const MAX_ASPECT_RATIO_DIFF: f64 = 1.04;
const SIZE_SLACK_PX: u32 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThumbFilter {
    None,
    Dct,
    Flate,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThumbColorSpace {
    Rgb,
    Gray,
    Unspecified,
}

struct ThumbSpec<'a> {
    stream: Stream<'a>,
    width: u32,
    height: u32,
    filter: ThumbFilter,
    color_space: ThumbColorSpace,
}

fn parse_filter_name(name: &Name<'_>) -> Option<ThumbFilter> {
    match name.as_ref() {
        b"DCTDecode" | b"DCT" => Some(ThumbFilter::Dct),
        b"FlateDecode" | b"Fl" => Some(ThumbFilter::Flate),
        _ => None,
    }
}

fn parse_thumb_filter(dict: &Dict<'_>) -> Option<ThumbFilter> {
    let filter_obj = dict
        .get::<Object<'_>>(keys::FILTER)
        .or_else(|| dict.get::<Object<'_>>(keys::F));
    match filter_obj {
        None => Some(ThumbFilter::None),
        Some(Object::Name(name)) => parse_filter_name(&name),
        Some(Object::Array(arr)) => {
            let items: Vec<Object<'_>> = arr.iter::<Object<'_>>().collect();
            match items.as_slice() {
                [] => Some(ThumbFilter::None),
                [Object::Name(name)] => parse_filter_name(name),
                _ => None,
            }
        }
        Some(_) => None,
    }
}

fn parse_cs_name(name: &Name<'_>) -> Option<ThumbColorSpace> {
    match name.as_ref() {
        b"DeviceRGB" | b"RGB" => Some(ThumbColorSpace::Rgb),
        b"DeviceGray" | b"G" => Some(ThumbColorSpace::Gray),
        _ => None,
    }
}

fn parse_thumb_colorspace(dict: &Dict<'_>) -> Option<ThumbColorSpace> {
    let cs_obj = dict
        .get::<Object<'_>>(keys::COLORSPACE)
        .or_else(|| dict.get::<Object<'_>>(keys::CS));
    match cs_obj {
        None => Some(ThumbColorSpace::Unspecified),
        Some(Object::Name(name)) => parse_cs_name(&name),
        Some(Object::Array(arr)) => {
            let items: Vec<Object<'_>> = arr.iter::<Object<'_>>().collect();
            match items.as_slice() {
                [Object::Name(name)] => parse_cs_name(name),
                _ => None,
            }
        }
        Some(_) => None,
    }
}

fn has_unsupported_dct_color_transform(dict: &Dict<'_>) -> bool {
    let params = dict
        .get::<Dict<'_>>(keys::DECODE_PARMS)
        .or_else(|| dict.get::<Dict<'_>>(keys::DP))
        .or_else(|| {
            dict.get::<Array<'_>>(keys::DECODE_PARMS)
                .or_else(|| dict.get::<Array<'_>>(keys::DP))
                .and_then(|arr| arr.iter::<Object<'_>>().next())
                .and_then(|obj| obj.into_dict())
        });
    if let Some(p) = params {
        if let Some(ct) = p.get::<i64>(keys::COLOR_TRANSFORM) {
            return ct != 1;
        }
    }
    false
}

fn inspect_page_thumb<'a>(page: &'a Page<'a>, req_w: u32, req_h: u32) -> Option<ThumbSpec<'a>> {
    if req_w == 0 || req_h == 0 {
        return None;
    }

    let stream = page.raw().get::<Stream<'a>>(keys::THUMB)?;
    let dict = stream.dict();

    if dict.contains_key(keys::DECODE)
        || dict.contains_key(keys::MASK)
        || dict.contains_key(keys::SMASK)
        || dict.get::<bool>(keys::IMAGE_MASK) == Some(true)
        || dict.get::<bool>(keys::IM) == Some(true)
    {
        return None;
    }

    let tw_i = dict
        .get::<i64>(keys::WIDTH)
        .or_else(|| dict.get::<i64>(keys::W))?;
    let th_i = dict
        .get::<i64>(keys::HEIGHT)
        .or_else(|| dict.get::<i64>(keys::H))?;
    if tw_i <= 0 || th_i <= 0 {
        return None;
    }
    let width = u32::try_from(tw_i).ok()?;
    let height = u32::try_from(th_i).ok()?;
    if width > MAX_THUMB_DIM
        || height > MAX_THUMB_DIM
        || u64::from(width) * u64::from(height) > MAX_THUMB_PIXELS
    {
        return None;
    }

    if req_w > width.saturating_add(SIZE_SLACK_PX) || req_h > height.saturating_add(SIZE_SLACK_PX) {
        return None;
    }

    let (wpt, hpt) = page.render_dimensions();
    if !wpt.is_finite() || !hpt.is_finite() || wpt <= 0.0 || hpt <= 0.0 {
        return None;
    }
    let page_aspect = f64::from(wpt) / f64::from(hpt);
    let thumb_aspect = f64::from(width) / f64::from(height);
    let aspect_ratio = (thumb_aspect / page_aspect).max(page_aspect / thumb_aspect);
    if !aspect_ratio.is_finite() || aspect_ratio > MAX_ASPECT_RATIO_DIFF {
        return None;
    }

    let filter = parse_thumb_filter(dict)?;
    let color_space = parse_thumb_colorspace(dict)?;
    let bpc = dict
        .get::<i64>(keys::BITS_PER_COMPONENT)
        .or_else(|| dict.get::<i64>(keys::BPC));

    match filter {
        ThumbFilter::Dct => {
            if !matches!(bpc, None | Some(8)) {
                return None;
            }
            if has_unsupported_dct_color_transform(dict) {
                return None;
            }
        }
        ThumbFilter::None | ThumbFilter::Flate => {
            if bpc != Some(8) {
                return None;
            }
            if color_space == ThumbColorSpace::Unspecified {
                return None;
            }
        }
    }

    Some(ThumbSpec {
        stream,
        width,
        height,
        filter,
        color_space,
    })
}

fn check_flate_within_limit(raw: &[u8], limit: u64) -> bool {
    if (raw.len() as u64).saturating_mul(1033) <= limit {
        return true;
    }
    use std::io::Read;
    let mut dec = flate2::read::ZlibDecoder::new(raw);
    let mut buf = [0u8; 32 * 1024];
    let mut total = 0u64;
    loop {
        match dec.read(&mut buf) {
            Ok(0) => return true,
            Ok(n) => {
                total = total.saturating_add(n as u64);
                if total > limit {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
}

/// Extract raw JPEG bytes from a page's `/Thumb` stream when eligible.
pub(crate) fn extract_thumb_jpeg_bytes(page: &Page<'_>, req_w: u32, req_h: u32) -> Option<Vec<u8>> {
    let spec = inspect_page_thumb(page, req_w, req_h)?;
    if spec.filter != ThumbFilter::Dct {
        return None;
    }
    let raw = spec.stream.raw_data();
    if raw.len() < 4 || raw.len() > MAX_THUMB_RAW_BYTES {
        return None;
    }
    if raw[0] != 0xFF || raw[1] != 0xD8 {
        return None;
    }
    Some(raw.into_owned())
}

/// Decode and resample a page's `/Thumb` stream to exact `(out_w, out_h)`.
pub(crate) fn try_render_page_thumb(page: &Page<'_>, out_w: u32, out_h: u32) -> Option<Raster> {
    let spec = inspect_page_thumb(page, out_w, out_h)?;
    let pixel_count = (spec.width as usize).checked_mul(spec.height as usize)?;

    let (decoded, bpp) = match spec.filter {
        ThumbFilter::Dct => {
            let raw = spec.stream.raw_data();
            if raw.len() < 4 || raw.len() > MAX_THUMB_RAW_BYTES {
                return None;
            }
            if raw[0] != 0xFF || raw[1] != 0xD8 {
                return None;
            }
            let num_components = match spec.color_space {
                ThumbColorSpace::Rgb => Some(3),
                ThumbColorSpace::Gray => Some(1),
                ThumbColorSpace::Unspecified => None,
            };
            let params = ImageDecodeParams {
                is_indexed: false,
                bpc: Some(8),
                num_components,
                target_dimension: None,
                width: spec.width,
                height: spec.height,
            };
            let res = spec.stream.decoded_image(&params).ok()?;
            let img_data = res.image_data?;
            if img_data.width != spec.width || img_data.height != spec.height {
                return None;
            }
            let bpp = match img_data.color_space? {
                ImageColorSpace::Rgb => 3usize,
                ImageColorSpace::Gray => 1usize,
                _ => return None,
            };
            (res.data, bpp)
        }
        ThumbFilter::None | ThumbFilter::Flate => {
            let bpp: usize = match spec.color_space {
                ThumbColorSpace::Rgb => 3,
                ThumbColorSpace::Gray => 1,
                ThumbColorSpace::Unspecified => return None,
            };
            let expected = pixel_count.checked_mul(bpp)?;
            if spec.filter == ThumbFilter::Flate {
                let raw = spec.stream.raw_data();
                if raw.len() > MAX_THUMB_RAW_BYTES {
                    return None;
                }
                let limit = (expected as u64).saturating_add(1024 * 1024);
                if !check_flate_within_limit(&raw, limit) {
                    return None;
                }
            }
            let decoded = spec.stream.decoded().ok()?;
            (decoded, bpp)
        }
    };

    let expected = pixel_count.checked_mul(bpp)?;
    if decoded.len() < expected {
        return None;
    }

    let mut rgba = Vec::with_capacity(pixel_count.checked_mul(4)?);
    if bpp == 3 {
        for px in decoded[..expected].chunks_exact(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    } else {
        for &g in &decoded[..expected] {
            rgba.extend_from_slice(&[g, g, g, 255]);
        }
    }

    let thumb_raster = Raster::from_rgba(spec.width, spec.height, rgba);
    if spec.width == out_w && spec.height == out_h {
        Some(thumb_raster)
    } else {
        thumb_raster
            .resample_region(
                0.0,
                0.0,
                spec.width as f32,
                spec.height as f32,
                out_w,
                out_h,
            )
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::FastPdf;
    use crate::raster::Raster;

    fn pdf_object(num: usize, body: &[u8]) -> Vec<u8> {
        let mut out = format!("{num} 0 obj\n").into_bytes();
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
        out
    }

    fn pdf_stream(dict_entries: &str, data: &[u8]) -> Vec<u8> {
        let mut out = format!("<< {dict_entries} /Length {} >>\nstream\n", data.len()).into_bytes();
        out.extend_from_slice(data);
        out.extend_from_slice(b"\nendstream");
        out
    }

    fn assemble_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::with_capacity(objects.len());
        for (idx, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(&pdf_object(idx + 1, body));
        }
        let start_xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for off in &offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start_xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    fn center_rgb(raster: &Raster) -> [u8; 3] {
        let cx = (raster.width / 2) as usize;
        let cy = (raster.height / 2) as usize;
        let i = (cy * raster.width as usize + cx) * 4;
        [raster.rgba[i], raster.rgba[i + 1], raster.rgba[i + 2]]
    }

    #[test]
    fn fast_pdf_hits_thumb_when_small_and_bypasses_when_large() {
        let mut rgb_raw = Vec::with_capacity(40 * 60 * 3);
        for _ in 0..(40 * 60) {
            rgb_raw.extend_from_slice(&[220, 30, 30]);
        }
        let objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 600] /Contents 4 0 R /Thumb 5 0 R >>"
                .to_vec(),
            pdf_stream("", b"0.078 0.235 0.863 rg 0 0 400 600 re f\n"),
            pdf_stream(
                "/Width 40 /Height 60 /ColorSpace /DeviceRGB /BitsPerComponent 8",
                &rgb_raw,
            ),
        ];
        let pdf = FastPdf::open(assemble_pdf(&objects)).expect("open pdf");

        let small = pdf.render_fit(0, 60).expect("render small");
        assert_eq!((small.width, small.height), (40, 60));
        assert_eq!(center_rgb(&small), [220, 30, 30]);

        let large = pdf.render_fit(0, 200).expect("render large");
        assert_eq!((large.width, large.height), (133, 200));
        let px = center_rgb(&large);
        assert!(
            px[2] > 180 && px[0] < 80,
            "expected blue full page, got {px:?}"
        );
    }
}
