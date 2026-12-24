//! ISO 32000-1 §12.3.4 optional page thumbnails. Unsupported, stale or
//! inconsistent previews fall through to the ordinary page renderer.

use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::stream::{ImageColorSpace, ImageDecodeParams};
use hayro::hayro_syntax::object::{Array, Dict, Name, Null, Object, Stream};
use hayro::hayro_syntax::page::{Page, Rotation};
use std::borrow::Cow;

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

#[derive(PartialEq)]
enum ThumbColorSpace {
    Rgb,
    Gray,
    Indexed(Vec<[u8; 3]>),
}

struct ThumbSpec<'a> {
    stream: Stream<'a>,
    width: u32,
    height: u32,
    filter: ThumbFilter,
    color_space: ThumbColorSpace,
    bits: usize,
}

// No filter chains. Read at most two entries, even on malformed input.
fn single(obj: Object<'_>) -> Option<Object<'_>> {
    if let Object::Array(array) = obj {
        let mut iter = array.iter::<Object<'_>>();
        let only = iter.next()?;
        iter.next().is_none().then_some(only)
    } else {
        Some(obj)
    }
}

// Do not let preflight and the decoder choose different aliases.
fn entry<'a>(dict: &Dict<'a>, key: &[u8], short: &[u8]) -> Option<Object<'a>> {
    match (dict.contains_key(key), dict.contains_key(short)) {
        (true, false) => dict.get(key),
        (false, true) => dict.get(short),
        (false, false) => Some(Object::Null(Null)),
        (true, true) => None,
    }
}

fn filter<'a>(dict: &Dict<'a>) -> Option<(ThumbFilter, Dict<'a>)> {
    let obj = entry(dict, keys::FILTER, keys::F)?;
    let parms = entry(dict, keys::DECODE_PARMS, keys::DP)?;
    if !matches!(parms, Object::Null(_))
        && matches!(parms, Object::Array(_)) != matches!(obj, Object::Array(_))
    {
        return None;
    }
    let params = match single(parms)? {
        Object::Null(_) => Dict::empty(),
        Object::Dict(d) => d,
        _ => return None,
    };
    let kind = match single(obj)? {
        Object::Null(_) => ThumbFilter::None,
        Object::Name(n) => match n.as_ref() {
            b"DCTDecode" | b"DCT" => ThumbFilter::Dct,
            b"FlateDecode" | b"Fl" => ThumbFilter::Flate,
            _ => return None,
        },
        _ => return None,
    };
    Some((kind, params))
}

// Cap decompression at the exact packed row size, including a predictor
// byte per PNG row. Never feed a partially inflated preview to the viewer.
fn samples<'a>(
    stream: &Stream<'a>,
    width: usize,
    height: usize,
    components: usize,
    bits: usize,
) -> Option<Cow<'a, [u8]>> {
    use flate2::{Decompress, FlushDecompress, Status};

    let row = (width * components * bits).div_ceil(8);
    let expected = row * height;
    let raw = stream.raw_data();
    let (kind, p) = filter(stream.dict())?;
    match kind {
        ThumbFilter::None => return (raw.len() == expected).then_some(raw),
        ThumbFilter::Dct => return None,
        ThumbFilter::Flate if raw.len() > MAX_THUMB_RAW_BYTES => return None,
        ThumbFilter::Flate => {}
    }
    let number = |key: &[u8], default| {
        if p.contains_key(key) {
            p.get::<usize>(key)
        } else {
            Some(default)
        }
    };
    let predictor = number(keys::PREDICTOR, 1)?;
    if predictor != 1
        && (!matches!(predictor, 2 | 10..=15)
            || number(keys::COLUMNS, 1)? != width
            || number(keys::COLORS, 1)? != components
            || number(keys::BITS_PER_COMPONENT, 8)? != bits)
    {
        return None;
    }
    let len = expected + if predictor >= 10 { height } else { 0 };
    let mut data = vec![0; len + 1];
    let mut z = Decompress::new(true);
    if z.decompress(&raw, &mut data, FlushDecompress::Finish)
        .ok()?
        != Status::StreamEnd
        || z.total_out() != len as u64
        || z.total_in() != raw.len() as u64
    {
        return None;
    }
    data.truncate(len);
    if predictor == 1 {
        return Some(Cow::Owned(data));
    }
    if predictor >= 10 && data.chunks_exact(row + 1).any(|r| r[0] > 4) {
        return None;
    }
    // Hayro handles TIFF and PNG prediction once the encoded shape is known.
    drop(data);
    let decoded = stream.decoded().ok()?;
    (decoded.len() == expected).then_some(decoded)
}

fn device_space(name: &Name<'_>) -> Option<ThumbColorSpace> {
    match name.as_ref() {
        b"DeviceRGB" | b"RGB" => Some(ThumbColorSpace::Rgb),
        b"DeviceGray" | b"G" => Some(ThumbColorSpace::Gray),
        _ => None,
    }
}

fn color_space(obj: Object<'_>) -> Option<ThumbColorSpace> {
    let Object::Array(a) = obj else {
        return device_space(&obj.into_name()?);
    };
    let mut items = a.iter::<Object<'_>>();
    let name = items.next()?.into_name()?;
    if name.as_ref() != b"Indexed" {
        return items.next().is_none().then(|| device_space(&name))?;
    }
    let base = device_space(&single(items.next()?)?.into_name()?)?;
    let components = if matches!(base, ThumbColorSpace::Rgb) {
        3
    } else {
        1
    };
    let count = usize::from(items.next()?.into_u8()?) + 1;
    let lookup = items.next()?;
    if items.next().is_some() {
        return None;
    }
    let bytes = match &lookup {
        Object::String(s) if s.as_bytes().len() == count * components => {
            Cow::Borrowed(s.as_bytes())
        }
        Object::Stream(s) => samples(s, count, 1, components, 8)?,
        _ => return None,
    };
    let palette = bytes
        .chunks_exact(components)
        .map(|p| {
            if components == 3 {
                [p[0], p[1], p[2]]
            } else {
                [p[0]; 3]
            }
        })
        .collect();
    Some(ThumbColorSpace::Indexed(palette))
}

// A browser uses the JPEG frame size, not the PDF dictionary. Check it
// before either returning compressed bytes or asking Hayro to allocate.
fn jpeg_components(raw: &[u8], w: u32, h: u32) -> Option<usize> {
    if raw.len() > MAX_THUMB_RAW_BYTES {
        return None;
    }
    let mut data = raw
        .strip_prefix(&[0xff, 0xd8])?
        .strip_suffix(&[0xff, 0xd9])?;
    let mut components = None;
    loop {
        data = data.strip_prefix(&[0xff])?;
        while data.first() == Some(&0xff) {
            data = &data[1..];
        }
        let (&marker, rest) = data.split_first()?;
        let len = usize::from(u16::from_be_bytes(rest.get(..2)?.try_into().ok()?));
        let (segment, tail) = rest.split_at_checked(len)?;
        let body = segment.get(2..)?;
        match marker {
            0xc0..=0xc2 if components.is_none() => {
                let &[8, h1, h2, w1, w2, n @ (1 | 3), ..] = body else {
                    return None;
                };
                if u32::from(u16::from_be_bytes([w1, w2])) != w
                    || u32::from(u16::from_be_bytes([h1, h2])) != h
                    || body.len() != 6 + usize::from(n) * 3
                {
                    return None;
                }
                components = Some(usize::from(n));
            }
            0xda => {
                let n = usize::from(*body.first()?);
                return (n > 0 && n <= components? && body.len() == 4 + 2 * n && !tail.is_empty())
                    .then_some(components?);
            }
            // Browser orientation and colour management can override PDF semantics.
            0xe1 if body.starts_with(b"Exif") => return None,
            0xe2 if body.starts_with(b"ICC_PROFILE") => return None,
            0xee if body.starts_with(b"Adobe") && body.get(11) != Some(&1) => return None,
            0xc4 | 0xdb | 0xdd | 0xe0..=0xef | 0xfe => {}
            _ => return None,
        }
        data = tail;
    }
}

fn inspect_page_thumb<'a>(page: &'a Page<'a>, req_w: u32, req_h: u32) -> Option<ThumbSpec<'a>> {
    if req_w == 0 || req_h == 0 || !matches!(page.rotation(), Rotation::None) {
        return None;
    }

    let stream = page.raw().get::<Stream<'a>>(keys::THUMB)?;
    // An older preview may already contain a highlight, or predate
    // changes to the paper beneath it. This also covers raw JPEG previews
    // that the browser would display without passing through the renderer.
    // An embedded preview stores just one optional-content configuration.
    if page.xref().has_optional_content_groups()
        || crate::pdf::normal_appearances(page).next().is_some()
        || crate::pdf::markup::has_markup(page)
    {
        return None;
    }
    let dict = stream.dict();

    if (dict.contains_key(keys::SUBTYPE)
        && dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Image"))
        || dict.contains_key(keys::MASK)
        || dict.contains_key(keys::SMASK)
        || dict.get::<bool>(keys::IMAGE_MASK) == Some(true)
        || dict.get::<bool>(keys::IM) == Some(true)
    {
        return None;
    }

    let width = u32::try_from(entry(dict, keys::WIDTH, keys::W)?.into_i32()?).ok()?;
    let height = u32::try_from(entry(dict, keys::HEIGHT, keys::H)?.into_i32()?).ok()?;
    if !(1..=MAX_THUMB_DIM).contains(&width)
        || !(1..=MAX_THUMB_DIM).contains(&height)
        || u64::from(width) * u64::from(height) > MAX_THUMB_PIXELS
    {
        return None;
    }

    if req_w > width.saturating_add(SIZE_SLACK_PX) || req_h > height.saturating_add(SIZE_SLACK_PX) {
        return None;
    }

    let (wpt, hpt) = crate::pdf::page_dimensions(page);
    if !wpt.is_finite() || !hpt.is_finite() || wpt <= 0.0 || hpt <= 0.0 {
        return None;
    }
    let page_aspect = wpt / hpt;
    let thumb_aspect = f64::from(width) / f64::from(height);
    let aspect_ratio = (thumb_aspect / page_aspect).max(page_aspect / thumb_aspect);
    if !aspect_ratio.is_finite() || aspect_ratio > MAX_ASPECT_RATIO_DIFF {
        return None;
    }

    let (filter, p) = filter(dict)?;
    let cs = entry(dict, keys::COLORSPACE, keys::CS)?;
    let bits = match entry(dict, keys::BITS_PER_COMPONENT, keys::BPC)? {
        Object::Null(_) if filter == ThumbFilter::Dct => 8,
        obj => usize::from(obj.into_u8()?),
    };
    if !matches!(bits, 1 | 2 | 4 | 8) {
        return None;
    }
    let color_space = if filter == ThumbFilter::Dct {
        if bits != 8
            || (p.contains_key(keys::COLOR_TRANSFORM)
                && p.get::<i64>(keys::COLOR_TRANSFORM) != Some(1))
        {
            return None;
        }
        let inferred = match jpeg_components(&stream.raw_data(), width, height)? {
            1 => ThumbColorSpace::Gray,
            _ => ThumbColorSpace::Rgb,
        };
        if !matches!(cs, Object::Null(_)) && device_space(&single(cs)?.into_name()?)? != inferred {
            return None;
        }
        inferred
    } else {
        color_space(cs)?
    };
    Some(ThumbSpec {
        stream,
        width,
        height,
        filter,
        color_space,
        bits,
    })
}

// ISO 32000-1 Table 90. Indexed samples default to their full numeric
// range, not a linear ramp ending at hival. Clip only after decoding.
fn sample_table(spec: &ThumbSpec<'_>, components: usize) -> Option<[[u8; 3]; 256]> {
    let max = (1usize << spec.bits) - 1;
    let end = if matches!(spec.color_space, ThumbColorSpace::Indexed(_)) {
        max as f64
    } else {
        1.
    };
    let mut ranges = [[0., end]; 3];
    let dict = spec.stream.dict();
    if dict.contains_key(keys::DECODE) {
        let arr = dict.get::<Array<'_>>(keys::DECODE)?;
        let mut entries = arr.iter::<Object<'_>>();
        for value in ranges[..components].iter_mut().flatten() {
            *value = entries.next()?.into_number()?.as_f64();
            if !value.is_finite() {
                return None;
            }
        }
        if entries.next().is_some() {
            return None;
        }
    }
    let mut table = [[0; 3]; 256];
    for (i, entry) in table[..=max].iter_mut().enumerate() {
        let decoded = ranges.map(|[lo, hi]| ((max - i) as f64 * lo + i as f64 * hi) / max as f64);
        *entry = match &spec.color_space {
            ThumbColorSpace::Indexed(palette) => {
                palette[(decoded[0].round() as usize).min(palette.len() - 1)]
            }
            ThumbColorSpace::Gray => [crate::pdf_fast::f64_to_u8(decoded[0]); 3],
            ThumbColorSpace::Rgb => decoded.map(crate::pdf_fast::f64_to_u8),
        };
    }
    Some(table)
}

/// Extract raw JPEG bytes from a page's `/Thumb` stream when eligible.
pub(crate) fn extract_thumb_jpeg_bytes(page: &Page<'_>, req_w: u32, req_h: u32) -> Option<Vec<u8>> {
    let spec = inspect_page_thumb(page, req_w, req_h)?;
    if spec.filter != ThumbFilter::Dct || spec.stream.dict().contains_key(keys::DECODE) {
        return None;
    }
    Some(spec.stream.raw_data().into_owned())
}

/// Decode and resample a page's `/Thumb` stream to exact `(out_w, out_h)`.
pub(crate) fn try_render_page_thumb(page: &Page<'_>, out_w: u32, out_h: u32) -> Option<Raster> {
    let spec = inspect_page_thumb(page, out_w, out_h)?;
    let pixel_count = (spec.width as usize).checked_mul(spec.height as usize)?;

    let components = if matches!(spec.color_space, ThumbColorSpace::Rgb) {
        3
    } else {
        1
    };
    let table = sample_table(&spec, components)?;
    let width = spec.width as usize;
    let bits = spec.bits;
    let row_size = (width * components * bits).div_ceil(8);
    let decoded = if spec.filter == ThumbFilter::Dct {
        let params = ImageDecodeParams {
            is_indexed: false,
            bpc: Some(8),
            num_components: Some(components as u8),
            target_dimension: None,
            width: spec.width,
            height: spec.height,
        };
        let res = spec.stream.decoded_image(&params).ok()?;
        let img = res.image_data?;
        if (img.width, img.height, img.bits_per_component) != (spec.width, spec.height, 8)
            || !matches!(
                (img.color_space?, components),
                (ImageColorSpace::Rgb, 3) | (ImageColorSpace::Gray, 1)
            )
            || res.data.len() != pixel_count * components
        {
            return None;
        }
        res.data
    } else {
        samples(&spec.stream, width, spec.height as usize, components, bits)?
    };

    // §8.9.3 packs the high bits first and pads each row individually.
    let mut rgba = Vec::with_capacity(pixel_count.checked_mul(4)?);
    for row in decoded.chunks_exact(row_size) {
        let sample = |index: usize| {
            let bit = index * bits;
            let value = (row[bit / 8] >> (8 - bits - bit % 8)) & (255 >> (8 - bits));
            table[usize::from(value)]
        };
        for x in 0..width {
            let [r, g, b] = if components == 3 {
                [sample(x * 3)[0], sample(x * 3 + 1)[1], sample(x * 3 + 2)[2]]
            } else {
                sample(x)
            };
            rgba.extend_from_slice(&[r, g, b, 255]);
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

    fn with_thumb(
        w: u32,
        h: u32,
        page: &str,
        entries: &str,
        data: &[u8],
        extra: Vec<u8>,
    ) -> FastPdf {
        FastPdf::open(assemble_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Resources << >> /Contents 4 0 R /Thumb 5 0 R {page} >>").into_bytes(),
            pdf_stream("", b"0 0 1 rg 0 0 10 10 re f"),
            pdf_stream(&format!("/Width {w} /Height {h} {entries}"), data),
            extra,
        ])).unwrap()
    }

    fn flate(raw: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        z.write_all(raw).unwrap();
        z.finish().unwrap()
    }

    #[test]
    fn packed_grays_restart_each_row_and_ignore_nonzero_padding() {
        for (bits, raw, expected) in [
            (1, &[0x5f, 0xbf][..], [255, 0, 255, 0, 255, 0]),
            (2, &[0x1b, 0xe4], [255, 170, 85, 0, 85, 170]),
            (4, &[0x05, 0xaf, 0xfa, 0x50], [255, 170, 85, 0, 85, 170]),
        ] {
            for (filter, data) in [("", raw.to_vec()), ("/Filter /FlateDecode", flate(raw))] {
                let doc = with_thumb(
                    3,
                    2,
                    "",
                    &format!(
                        "{filter} /BitsPerComponent {bits} /ColorSpace /DeviceGray /Decode [1 0]"
                    ),
                    &data,
                    b"null".to_vec(),
                );
                let img = doc.render_fit(0, 3).unwrap();
                for (pixel, g) in img.rgba.chunks_exact(4).zip(expected) {
                    assert_eq!(pixel, [g, g, g, 255], "{bits} bits {filter}");
                }
            }
        }
    }

    #[test]
    fn palette_indices_use_decode_before_rounding_and_clipping() {
        let doc = with_thumb(
            4,
            1,
            "",
            "/BitsPerComponent 2 /ColorSpace [/Indexed /DeviceRGB 2 <ff000000ff000000ff>]",
            &[0x1b],
            b"null".to_vec(),
        );
        let rgba = doc.render_fit(0, 4).unwrap().rgba;
        assert_eq!(
            rgba,
            [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255]
        );

        let doc = with_thumb(4, 1, "", "/Filter [/FlateDecode] /BitsPerComponent 2 /ColorSpace [/Indexed /DeviceGray 2 6 0 R] /Decode [2 0]", &flate(&[0x1b]), pdf_stream("/Filter /FlateDecode", &flate(&[10, 100, 220])));
        let rgba = doc.render_fit(0, 4).unwrap().rgba;
        assert_eq!(
            rgba,
            [220, 220, 220, 255, 100, 100, 100, 255, 100, 100, 100, 255, 10, 10, 10, 255]
        );
    }

    #[test]
    fn rgb_decode_maps_each_component_independently() {
        let doc = with_thumb(
            1,
            1,
            "",
            "/Subtype /Image /BitsPerComponent 8 /ColorSpace /DeviceRGB /Decode [1 0 0 .5 .25 1]",
            &[10, 80, 0],
            b"null".to_vec(),
        );
        assert_eq!(center_rgb(&doc.render_fit(0, 1).unwrap()), [245, 40, 64]);
    }

    #[test]
    fn flate_prediction_is_applied_before_unpacking() {
        let entries = "/BitsPerComponent 2 /ColorSpace /DeviceGray /Filter [/FlateDecode] \
            /DecodeParms [<< /Columns 3 /BitsPerComponent 2 /Predictor 15 >>]";
        // PNG Up stores the difference from the previous packed row.
        let doc = with_thumb(
            3,
            2,
            "",
            entries,
            &flate(&[0, 0x1b, 2, 0xc9]),
            b"null".to_vec(),
        );
        let img = doc.render_fit(0, 3).unwrap();
        assert_eq!(
            img.rgba.chunks_exact(4).map(|p| p[0]).collect::<Vec<_>>(),
            [0, 85, 170, 255, 170, 85]
        );
    }

    #[test]
    fn ambiguous_previews_fall_back_to_the_page() {
        for (page, entries, data) in [
            ("", "/Subtype /Form /ColorSpace /DeviceGray", vec![128]),
            ("/Rotate 180", "/ColorSpace /DeviceGray", vec![128]),
            ("", "/ColorSpace /DeviceGray /Decode [0 1 .2]", vec![128]),
            ("", "/ColorSpace /DeviceGray /Decode [0 /White]", vec![128]),
            ("", "/ColorSpace /DeviceRGB", vec![128]),
            ("", "/ColorSpace [/Indexed /DeviceRGB 2 <000102>]", vec![0]),
            (
                "",
                "/ColorSpace /DeviceGray /Filter /FlateDecode /DecodeParms << /Predictor /Bad >>",
                flate(&[128]),
            ),
            (
                "",
                "/ColorSpace /DeviceGray /Filter /FlateDecode /DecodeParms [<< /Predictor 2 >>]",
                flate(&[128]),
            ),
            (
                "",
                "/ColorSpace /DeviceGray /Filter /FlateDecode /F /LZWDecode",
                flate(&[128]),
            ),
            (
                "",
                "/ColorSpace /DeviceGray /Filter /FlateDecode",
                flate(&[128, 10]),
            ),
            (
                "",
                "/ColorSpace /DeviceGray /Filter /FlateDecode",
                flate(&[128])[..6].to_vec(),
            ),
        ] {
            let doc = with_thumb(
                1,
                1,
                page,
                &format!("{entries} /BitsPerComponent 8"),
                &data,
                b"null".to_vec(),
            );
            assert!(
                super::try_render_page_thumb(doc.page(0).unwrap(), 1, 1).is_none(),
                "{page} {entries}"
            );
            assert_eq!(center_rgb(&doc.render_fit(0, 1).unwrap()), [0, 0, 255]);
        }
    }

    #[test]
    fn browser_jpegs_need_matching_samples_geometry_and_presentation() {
        // Single grey sample. Unit quantisation, one code each for DC=0 and end of block.
        let mut jpeg = vec![255, 216, 255, 219, 0, 67, 0];
        jpeg.extend([1; 64]);
        jpeg.extend([255, 192, 0, 11, 8, 0, 1, 0, 1, 1, 1, 17, 0]);
        for table in [0, 16] {
            jpeg.extend([255, 196, 0, 20, table, 1]);
            jpeg.extend([0; 16]);
        }
        jpeg.extend([255, 218, 0, 8, 1, 1, 0, 0, 63, 0, 63, 255, 217]);
        let thumb = |w, page, props: &str, data: &[u8]| {
            with_thumb(
                w,
                w,
                page,
                &format!("/BitsPerComponent 8 /Filter /DCTDecode /ColorSpace /DeviceGray {props}"),
                data,
                b"<< /Subtype /Highlight /Rect [0 0 1 1] /QuadPoints [0 1 1 1 0 0 1 0] >>".to_vec(),
            )
        };
        let doc = thumb(1, "", "", &jpeg);
        assert_eq!(
            doc.thumb_jpeg_bytes(0, 1, 1).as_deref(),
            Some(jpeg.as_slice())
        );
        assert_eq!(center_rgb(&doc.render_fit(0, 1).unwrap()), [128; 3]);
        let inverse = thumb(1, "", "/Decode [1 0]", &jpeg);
        assert_eq!(center_rgb(&inverse.render_fit(0, 1).unwrap()), [127; 3]);
        let mut oriented = jpeg.clone();
        oriented.splice(2..2, [255, 225, 0, 8, b'E', b'x', b'i', b'f', 0, 0]);
        for doc in [
            thumb(1, "", "", &oriented),
            with_thumb(
                1,
                1,
                "",
                "/BitsPerComponent 8 /Filter /DCTDecode /ColorSpace /DeviceRGB",
                &jpeg,
                b"null".to_vec(),
            ),
            thumb(2, "", "", &jpeg),
            thumb(1, "/Rotate 90", "", &jpeg),
            thumb(1, "/Annots [6 0 R]", "", &jpeg),
            thumb(1, "", "/Decode [1 0]", &jpeg),
            thumb(1, "", "/DecodeParms << /ColorTransform 0 >>", &jpeg),
            thumb(1, "", "/DecodeParms << /ColorTransform /Invalid >>", &jpeg),
            thumb(1, "", "", &jpeg[..jpeg.len() - 2]),
            thumb(1, "", "", &[255, 216, 255, 217]),
        ] {
            assert!(doc.thumb_jpeg_bytes(0, 1, 1).is_none());
        }
    }

    #[test]
    fn embedded_preview_cannot_hide_a_new_stamp() {
        let objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 80] /Resources << >> \
               /Contents 4 0 R /Thumb 5 0 R /Annots [6 0 R] >>"
                .to_vec(),
            pdf_stream("", b"1 g 0 0 80 80 re f"),
            pdf_stream(
                "/Width 40 /Height 40 /ColorSpace /DeviceGray /BitsPerComponent 8",
                &[255; 1600],
            ),
            b"<< /Subtype /Stamp /Rect [10 10 70 70] /AP << /N 7 0 R >> >>".to_vec(),
            pdf_stream("/Subtype /Form /BBox [0 0 1 1]", b"1 0 0 rg 0 0 1 1 re f"),
        ];
        let doc = FastPdf::open(assemble_pdf(&objects)).unwrap();
        assert_eq!(center_rgb(&doc.render_fit(0, 40).unwrap()), [255, 0, 0]);
    }

    #[test]
    fn use_current_ink_and_paper_instead_of_an_old_preview() {
        let doc = FastPdf::open(assemble_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 80] /Resources << >> \
              /Contents 4 0 R /Thumb 5 0 R /Annots [6 0 R] >>"
                .to_vec(),
            pdf_stream("", b"0 1 1 rg 0 0 80 80 re f"),
            pdf_stream(
                "/Width 40 /Height 40 /ColorSpace /DeviceGray /BitsPerComponent 8",
                &[255; 1600],
            ),
            b"<< /Subtype /Highlight /Rect [5 5 75 75] /C [1 1 0] \
              /QuadPoints [5 75 75 75 5 5 75 5] >>"
                .to_vec(),
        ]))
        .unwrap();
        assert_eq!(center_rgb(&doc.render_fit(0, 40).unwrap()), [0, 255, 0]);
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
