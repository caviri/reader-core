//! ISO 32000-1 §12.3.4 optional page thumbnails, for a panel of small
//! previews. A thumbnail is never the page: whatever wrote it may have been
//! wrong, or the content may have changed since. Rendering always draws the
//! content, at any size.

use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Dict, Name, Null, Object, Stream};
use hayro::hayro_syntax::page::{Page, Rotation};

const MAX_THUMB_DIM: u32 = 4096;
const MAX_THUMB_PIXELS: u64 = 16_000_000;
const MAX_THUMB_RAW_BYTES: usize = 8 * 1024 * 1024;
const MAX_ASPECT_RATIO_DIFF: f64 = 1.04;
const SIZE_SLACK_PX: u32 = 2;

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

/// The parameters of a stream compressed with DCT and nothing else.
fn jpeg_params<'a>(dict: &Dict<'a>) -> Option<Dict<'a>> {
    let obj = entry(dict, keys::FILTER, keys::F)?;
    let parms = entry(dict, keys::DECODE_PARMS, keys::DP)?;
    if !matches!(parms, Object::Null(_))
        && matches!(parms, Object::Array(_)) != matches!(obj, Object::Array(_))
    {
        return None;
    }
    let name = single(obj)?.into_name()?;
    if !matches!(name.as_ref(), b"DCTDecode" | b"DCT") {
        return None;
    }
    match single(parms)? {
        Object::Null(_) => Some(Dict::empty()),
        Object::Dict(d) => Some(d),
        _ => None,
    }
}

fn components(name: &Name<'_>) -> Option<usize> {
    match name.as_ref() {
        b"DeviceRGB" | b"RGB" => Some(3),
        b"DeviceGray" | b"G" => Some(1),
        _ => None,
    }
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

/// Raw JPEG bytes of a page's `/Thumb` stream when a browser can show them
/// as they are at `(req_w, req_h)`.
pub(crate) fn extract_thumb_jpeg_bytes(page: &Page<'_>, req_w: u32, req_h: u32) -> Option<Vec<u8>> {
    if req_w == 0 || req_h == 0 || !matches!(page.rotation(), Rotation::None) {
        return None;
    }

    let stream = page.raw().get::<Stream<'_>>(keys::THUMB)?;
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
        || dict.contains_key(keys::DECODE)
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

    let p = jpeg_params(dict)?;
    if !matches!(
        entry(dict, keys::BITS_PER_COMPONENT, keys::BPC)?.into_u8(),
        None | Some(8)
    ) || (p.contains_key(keys::COLOR_TRANSFORM)
        && p.get::<i64>(keys::COLOR_TRANSFORM) != Some(1))
    {
        return None;
    }
    let raw = stream.raw_data();
    let inferred = jpeg_components(&raw, width, height)?;
    let space = entry(dict, keys::COLORSPACE, keys::CS)?;
    if !matches!(space, Object::Null(_))
        && components(&single(space)?.into_name()?) != Some(inferred)
    {
        return None;
    }
    Some(raw.into_owned())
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
        // The page itself is what its content says, whatever the preview shows.
        assert_eq!(center_rgb(&doc.render_fit(0, 1).unwrap()), [0, 0, 255]);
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
    fn a_preview_never_stands_in_for_the_page_at_any_size() {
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

        for side in [30, 60, 200] {
            let raster = pdf.render_fit(0, side).unwrap();
            assert_eq!(center_rgb(&raster), [20, 60, 220], "{side}");
        }
    }
}
