//! ISO 32000-1 §7.4.9. If there is no supported colour specification,
//! use the device colour space implied by the number of colour channels.
//! Retain the normal decoder for profiles, palettes, masks and JPX layers.

use hayro::hayro_interpret::{ImageData, LumaData, RgbData};
use hayro::hayro_syntax::object::{Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::Page;
use hayro_jpeg2000::{DecodeError, DecodeSettings, DecoderContext, FormatError, Image};

mod opacity;
pub(crate) use opacity::{split_opacity, JpxSpace};

// Bound both a single fallback and repeated paints on a device. The codec
// uses floating-point planes in addition to the final interleaved samples.
pub(in crate::pdf_fast) const BUDGET: usize = 128 << 20;
const MAX_SAMPLES: usize = 32 << 20;

/// Also try the session device below its usual size threshold when a
/// simple JP2 needs the colour fallback. Bound speculative resource reads.
pub(in crate::pdf_fast) fn needs_fallback(page: &Page<'_>) -> bool {
    fn scan(objects: &Dict<'_>, depth: u8, remaining: &mut usize) -> bool {
        for name in objects.keys() {
            if *remaining == 0 {
                break;
            }
            *remaining -= 1;
            let Some(stream) = objects.get::<Stream<'_>>(name.as_ref()) else {
                continue;
            };
            let dict = stream.dict();
            if is_jpx(dict) && candidate(dict, &stream.raw_data()).is_some() {
                return true;
            }
            if depth > 0 {
                if let Some(child) = dict
                    .get::<Dict<'_>>(b"Resources")
                    .and_then(|r| r.get::<Dict<'_>>(b"XObject"))
                {
                    if scan(&child, depth - 1, remaining) {
                        return true;
                    }
                }
            }
        }
        false
    }
    scan(&page.resources().x_objects, 4, &mut 64)
}

fn is_jpx(dict: &Dict<'_>) -> bool {
    let filter = match dict.get::<Object<'_>>(b"Filter") {
        Some(Object::Name(name)) => Some(name),
        Some(Object::Array(a)) if a.raw_iter().nth(1).is_none() => a.iter::<Name<'_>>().next(),
        _ => None,
    };
    filter.as_deref() == Some(b"JPXDecode") && !dict.contains_key(b"F")
}

fn read_box<'a>(bytes: &mut &'a [u8], strict: bool) -> Option<([u8; 4], &'a [u8])> {
    let len = u32::from_be_bytes(bytes.get(..4)?.try_into().ok()?);
    let kind = bytes.get(4..8)?.try_into().ok()?;
    let (start, end) = match len {
        0 => (8, bytes.len()),
        1 => (
            16,
            usize::try_from(u64::from_be_bytes(bytes.get(8..16)?.try_into().ok()?)).ok()?,
        ),
        n => (8, n as usize),
    };
    // For safety inspection match the ordinary decoder's recovery of a
    // truncated last box. Colour recovery still requires a complete box.
    let end = if strict { end } else { end.min(bytes.len()) };
    let payload = bytes.get(start..end)?;
    *bytes = &bytes[end..];
    Some((kind, payload))
}

struct Grid {
    width: u32,
    height: u32,
    components: u16,
    tiles: u64,
}

/// A filter chain can hide the SIZ marker. Keep the decoder's normal
/// sampling choice unless the dimensions can be established up front.
pub(super) fn can_decode_full(stream: &Stream<'_>, size: (u32, u32)) -> bool {
    allocation_grid(&stream.raw_data()).is_some_and(|grid| {
        (grid.width, grid.height) == size && grid.components <= 4 && grid.tiles <= 4096
    })
}

/// ISO/IEC 15444-1 §§A.5.1, B.2–3. The codec allocates planes from SIZ,
/// independently of the PDF dictionary and the JP2 image header. Match
/// its offsets and uniform subsampling before checking the full grid.
fn allocation_grid(mut data: &[u8]) -> Option<Grid> {
    if data.starts_with(b"\0\0\0\x0cjP  ") {
        // Match the decoder's last contiguous codestream, ignoring metadata.
        let mut boxes = data;
        while let Some((kind, payload)) = read_box(&mut boxes, false) {
            if &kind == b"jp2c" {
                data = payload;
            }
        }
    }
    if !data.starts_with(b"\xff\x4f\xff\x51") {
        return None;
    }
    let fields = data.get(8..40)?.as_chunks::<4>().0;
    let [x, y, x0, y0, tw, th, tx, ty] = std::array::from_fn(|i| u32::from_be_bytes(fields[i]));
    let n = u16::from_be_bytes(data.get(40..42)?.try_into().ok()?);
    let planes = data.get(42..42 + 3 * usize::from(n))?.as_chunks::<3>().0;
    let &[_, dx, dy] = planes.first()?;
    if dx == 0 || dy == 0 || tw == 0 || th == 0 {
        return None;
    }
    // With mixed sampling factors the decoder expands chroma to the
    // reference grid. With uniform factors it produces component samples.
    let (dx, dy) = if planes.iter().all(|p| p[1] == dx && p[2] == dy) {
        (u32::from(dx), u32::from(dy))
    } else {
        (1, 1)
    };
    let w = x.div_ceil(dx).checked_sub(x0.div_ceil(dx))?;
    let h = y.div_ceil(dy).checked_sub(y0.div_ceil(dy))?;
    let cols = x.checked_sub(tx)?.div_ceil(tw);
    let rows = y.checked_sub(ty)?.div_ceil(th);
    Some(Grid {
        width: w,
        height: h,
        components: n,
        tiles: u64::from(cols) * u64::from(rows),
    })
}

pub(super) fn has_jpx(dict: &Dict<'_>) -> bool {
    [b"F".as_slice(), b"Filter"]
        .iter()
        .any(|key| match dict.get::<Object<'_>>(key) {
            Some(Object::Name(name)) => name.as_ref() == b"JPXDecode",
            Some(Object::Array(a)) => a.iter::<Name<'_>>().any(|n| n.as_ref() == b"JPXDecode"),
            _ => false,
        })
}

pub(in crate::pdf_fast) fn needs_projection(dict: &Dict<'_>) -> bool {
    (dict.contains_key(b"Decode") || dict.contains_key(b"D"))
        && !dict
            .get::<bool>(b"IM")
            .or_else(|| dict.get::<bool>(b"ImageMask"))
            .unwrap_or(false)
        && has_jpx(dict)
}

pub(in crate::pdf_fast) fn preflight(stream: &Stream<'_>) -> crate::Result<()> {
    use crate::pdf_fast::MAX_SAFE_IMAGE_PIXELS;
    if !has_jpx(stream.dict()) {
        return Ok(());
    }
    if let Some(grid) = allocation_grid(&stream.raw_data()) {
        let pixels = u64::from(grid.width) * u64::from(grid.height);
        // The tile index is 0..=65534 (ISO/IEC 15444-1 §A.4.2). Limit
        // aggregate storage to the equivalent of the largest CMYK image.
        if pixels > MAX_SAFE_IMAGE_PIXELS
            || pixels.saturating_mul(u64::from(grid.components)) > 4 * MAX_SAFE_IMAGE_PIXELS
            || grid.tiles > u64::from(u16::MAX)
        {
            return Err(crate::ReaderError::Pdf(
                "JPEG 2000 image grid exceeds safe limit".into(),
            ));
        }
    }
    Ok(())
}

/// A single contiguous codestream, leaving the channel definitions and
/// colour specifications for the caller to check before using its samples.
struct Container<'a> {
    info: &'a [u8],
    children: &'a [u8],
    stream: &'a [u8],
}

fn container(data: &[u8]) -> Option<Container<'_>> {
    let mut bytes = data.strip_prefix(b"\0\0\0\x0cjP  \r\n\x87\n")?;
    let (kind, file_type) = read_box(&mut bytes, true)?;
    if &kind != b"ftyp" || file_type.len() < 12 || !file_type.len().is_multiple_of(4) {
        return None;
    }
    let mut boxes_left = 256_u16;
    let (mut header, mut stream) = (None, None);
    while !bytes.is_empty() {
        boxes_left = boxes_left.checked_sub(1)?;
        let (kind, payload) = read_box(&mut bytes, true)?;
        match &kind {
            b"jp2h" if header.is_none() => header = Some(payload),
            b"jp2c" if stream.is_none() => stream = Some(payload),
            b"xml " | b"uuid" | b"uinf" | b"free" | b"jp2i" => {}
            _ => return None,
        }
    }
    let mut children = header?;
    let (kind, info) = read_box(&mut children, true)?;
    if &kind != b"ihdr" || info.len() != 14 {
        return None;
    }
    Some(Container {
        info,
        children,
        stream: stream?,
    })
}

/// Accept no channel remapping, opacity or alternative colour specification
/// that would be lost by extracting the codestream for colour recovery.
fn plain_jp2(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let Container {
        info,
        mut children,
        stream,
    } = container(data)?;
    let mut boxes_left = 256_u16;
    let mut enumerated = false;
    while !children.is_empty() {
        boxes_left = boxes_left.checked_sub(1)?;
        let (kind, payload) = read_box(&mut children, true)?;
        match &kind {
            b"colr" if !enumerated && payload.first() == Some(&1) => enumerated = true,
            b"res " => {}
            _ => return None,
        }
    }
    enumerated.then_some((info, stream))
}

fn candidate<'a>(dict: &Dict<'_>, data: &'a [u8]) -> Option<(Image<'a>, u8)> {
    if data.len() > MAX_SAMPLES
        || dict.contains_key(b"Mask")
        || dict.contains_key(b"SMask")
        || (dict.contains_key(b"SMaskInData") && dict.get::<i32>(b"SMaskInData")? != 0)
        || [b"ImageMask".as_slice(), b"IM"]
            .iter()
            .any(|key| dict.contains_key(key) && dict.get::<bool>(key) != Some(false))
    {
        return None;
    }
    let (info, stream) = plain_jp2(data)?;
    let width = dict
        .get::<u32>(b"W")
        .or_else(|| dict.get::<u32>(b"Width"))?;
    let height = dict
        .get::<u32>(b"H")
        .or_else(|| dict.get::<u32>(b"Height"))?;
    let channels = u8::try_from(u16::from_be_bytes(info[8..10].try_into().ok()?)).ok()?;
    let device = match channels {
        1 => b"DeviceGray".as_slice(),
        3 => b"DeviceRGB",
        4 => b"DeviceCMYK",
        _ => return None,
    };
    // A PDF colour space wins over the JP2 specification. Leave any
    // named or calibrated space to the interpreter.
    for key in [b"CS".as_slice(), b"ColorSpace"] {
        if dict.contains_key(key) && dict.get::<Name<'_>>(key)?.as_ref() != device {
            return None;
        }
    }
    // Check both the JP2 image header and the codestream SIZ marker.
    // Require uniform, unsigned, full-resolution components.
    let count = usize::from(channels);
    let siz = stream.get(..42 + 3 * count)?;
    if !siz.starts_with(b"\xff\x4f\xff\x51")
        || siz[4..6] != ((siz.len() - 4) as u16).to_be_bytes()
        || width == 0
        || height == 0
        || width.max(height) > 16384
        || u64::from(width) * u64::from(height) * u64::from(channels) > MAX_SAMPLES as u64
        || info[..4] != height.to_be_bytes()
        || info[4..8] != width.to_be_bytes()
        || info[10] > 15
        || info[11] != 7
        || siz[8..12] != width.to_be_bytes()
        || siz[12..16] != height.to_be_bytes()
        || siz[16..24] != [0; 8]
        || siz[32..40] != [0; 8]
        || siz[40..42] != info[8..10]
        || siz[42..].chunks_exact(3).any(|c| c != [info[10], 1, 1])
    {
        return None;
    }
    let tw = u32::from_be_bytes(siz[24..28].try_into().ok()?);
    let th = u32::from_be_bytes(siz[28..32].try_into().ok()?);
    if tw == 0 || th == 0 || width.div_ceil(tw) * height.div_ceil(th) > 4096 {
        return None;
    }
    let settings = DecodeSettings {
        strict: true,
        ..Default::default()
    };
    // Reject structural and decoding errors. Only the codec's explicit
    // rejection of the sole enumerated colour is grounds for recovery.
    if !matches!(
        Image::new(data, &settings),
        Err(DecodeError::Format(FormatError::Unsupported))
    ) {
        return None;
    }
    let image = Image::from_codestream(stream, channels, &settings).ok()?;
    (image.width() == width
        && image.height() == height
        && !image.has_alpha()
        && image.original_bit_depth() == info[10] + 1)
        .then_some((image, channels))
}

pub(super) fn fallback(stream: &Stream<'_>, budget: &mut usize) -> Option<ImageData> {
    let dict = stream.dict();
    if !is_jpx(dict) {
        return None;
    }
    let raw = stream.raw_data();
    let (image, channels) = candidate(dict, &raw)?;
    let (width, height) = (image.width(), image.height());
    let samples = width as usize * height as usize * usize::from(channels);
    *budget = budget.checked_sub(samples + raw.len())?;
    let mut context = DecoderContext::default();
    let decoded = image.decode(&mut context).ok()?;
    let data = decoded.data_u8().ok()?;
    if data.len() != samples {
        return None;
    }
    let interpolate = dict
        .get::<bool>(b"I")
        .or_else(|| dict.get::<bool>(b"Interpolate"))
        .unwrap_or(false);
    let scale_factors = (1., 1.);
    if channels == 1 {
        Some(ImageData::Luma(LumaData {
            data,
            width,
            height,
            interpolate,
            scale_factors,
        }))
    } else {
        let data = if channels == 4 {
            data.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|&[c, m, y, k]| [c, m, y].map(|v| 255 - v.saturating_add(k)))
                .collect()
        } else {
            data
        };
        Some(ImageData::Rgb(RgbData {
            data,
            width,
            height,
            interpolate,
            scale_factors,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf_fast::FastPdf;

    // Two flat RGB swatches drawn for this test. Encoded with OpenJPEG
    // 2.5.0 through Pillow, lossless, mct=1, num_resolutions=2, 16x12.
    const JP2: &[u8] = &[
        0, 0, 0, 12, 106, 80, 32, 32, 13, 10, 135, 10, 0, 0, 0, 20, 102, 116, 121, 112, 106, 112,
        50, 32, 0, 0, 0, 0, 106, 112, 50, 32, 0, 0, 0, 45, 106, 112, 50, 104, 0, 0, 0, 22, 105,
        104, 100, 114, 0, 0, 0, 12, 0, 0, 0, 16, 0, 3, 7, 7, 0, 0, 0, 0, 0, 15, 99, 111, 108, 114,
        1, 0, 0, 0, 0, 0, 16, 0, 0, 1, 19, 106, 112, 50, 99, 255, 79, 255, 81, 0, 47, 0, 0, 0, 0,
        0, 16, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 3, 7, 1, 1, 7, 1, 1, 7, 1, 1, 255, 82, 0, 12, 0, 0, 0, 1, 1, 1, 4, 4, 0, 1, 255, 92,
        0, 7, 64, 64, 72, 72, 80, 255, 100, 0, 37, 0, 1, 67, 114, 101, 97, 116, 101, 100, 32, 98,
        121, 32, 79, 112, 101, 110, 74, 80, 69, 71, 32, 118, 101, 114, 115, 105, 111, 110, 32, 50,
        46, 53, 46, 48, 255, 144, 0, 10, 0, 0, 0, 0, 0, 152, 0, 1, 255, 147, 195, 231, 54, 17, 80,
        65, 213, 38, 146, 127, 226, 0, 86, 211, 174, 41, 244, 108, 210, 204, 65, 40, 249, 62, 42,
        52, 213, 121, 209, 143, 199, 212, 62, 17, 80, 71, 9, 53, 213, 161, 153, 227, 174, 5, 235,
        156, 91, 160, 108, 1, 91, 84, 41, 248, 13, 174, 108, 63, 54, 5, 174, 180, 132, 127, 223,
        129, 56, 20, 0, 74, 110, 65, 33, 179, 161, 144, 128, 25, 22, 36, 134, 145, 4, 160, 6, 7,
        149, 6, 146, 226, 146, 26, 219, 1, 141, 20, 100, 136, 11, 113, 148, 235, 1, 56, 92, 215,
        193, 243, 135, 0, 33, 109, 202, 117, 130, 255, 127, 195, 234, 6, 0, 33, 109, 219, 19, 167,
        172, 207, 192, 32, 34, 25, 205, 249, 78, 179, 160, 105, 255, 217,
    ];

    fn page(data: &[u8], extra: &str) -> FastPdf {
        let ops = "q 16 0 0 12 4 3 cm /Stamp Do Q 0 0 0 rg 10 7 4 4 re f";
        let mut pdf = format!(
            "%PDF-1.7
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 24 18] /Contents 4 0 R
    /Resources << /XObject << /Stamp 5 0 R >> >> >> endobj
4 0 obj << /Length {} >> stream\n{ops}\nendstream endobj
5 0 obj << /Subtype /Image /Width 16 /Height 12 /Filter [/JPXDecode] /Length {} {extra} >> stream\n",
            ops.len(), data.len()
        ).into_bytes();
        pdf.extend_from_slice(data);
        pdf.extend_from_slice(b"\nendstream endobj\ntrailer << /Root 1 0 R >>\n%%EOF");
        FastPdf::open(pdf).unwrap()
    }

    #[test]
    fn unavailable_jpx_colour_uses_the_decoded_components_at_both_scales() {
        let mut data = JP2.to_vec();
        let space = data.windows(4).position(|b| b == b"colr").unwrap() + 10;
        for enumerated in [19, 25] {
            data[space] = enumerated;
            for side in [240, 600] {
                let raster = page(&data, "").render_fit(0, side).unwrap();
                let scale = side as usize / 24;
                for (x, rgb) in [
                    (2, [255; 3]),
                    (6, [224, 76, 33]),
                    (12, [0; 3]),
                    (17, [35, 162, 219]),
                ] {
                    let at = (9 * scale * side as usize + x * scale) * 4;
                    assert_eq!(&raster.rgba[at..at + 3], rgb, "{enumerated} at {side}");
                }
            }
        }
    }

    #[test]
    fn jpx_recovery_is_only_for_a_sole_unsupported_colour() {
        let eligible = |data: &[u8], extra: &str| {
            let doc = page(data, extra);
            needs_fallback(&doc.pdf().pages()[0])
        };
        assert!(!eligible(JP2, ""));
        let mut data = JP2.to_vec();
        let colr = data.windows(4).position(|b| b == b"colr").unwrap();
        data[colr + 10] = 25;
        assert!(eligible(
            &data,
            "/ImageMask false /SMaskInData 0 /ColorSpace /DeviceRGB"
        ));
        for entry in [
            "/ColorSpace /DeviceGray",
            "/ColorSpace [/ICCBased 6 0 R]",
            "/SMaskInData 1",
            "/Mask [0 0 0 0 0 0]",
            "/SMask 6 0 R",
        ] {
            assert!(!eligible(&data, entry), "{entry}");
        }
        // A second, supported specification precludes a device fallback.
        let mut alternate = data.clone();
        let head = data.windows(4).position(|b| b == b"jp2h").unwrap();
        alternate[head - 1] += 15;
        alternate.splice(
            colr + 11..colr + 11,
            JP2[colr - 4..colr + 11].iter().copied(),
        );
        assert!(!eligible(&alternate, ""));
        data[colr + 4] = 2; // An ICC profile must never be treated as an enumeration.
        assert!(!eligible(&data, ""));
    }

    #[test]
    fn jpx_recovery_checks_boxes_grid_and_budget_before_decoding() {
        let mut data = JP2.to_vec();
        let colr = data.windows(4).position(|b| b == b"colr").unwrap();
        data[colr + 10] = 25;
        let doc = page(&data, "");
        let stream = doc.pdf().pages()[0]
            .resources()
            .x_objects
            .get::<Stream<'_>>(b"Stamp")
            .unwrap();
        let mut budget = JP2.len() + 16 * 12 * 3;
        assert!(fallback(&stream, &mut budget).is_some());
        assert_eq!(budget, 0);
        assert!(fallback(&stream, &mut budget).is_none());
        for end in 0..data.len() {
            assert!(candidate(stream.dict(), &data[..end]).is_none());
        }
        let start = data.windows(4).position(|b| b == b"jp2c").unwrap() + 4;
        for (offset, value) in [(8, u32::MAX), (12, 40000), (24, 0)] {
            let mut bad = data.clone();
            bad[start + offset..start + offset + 4].copy_from_slice(&value.to_be_bytes());
            assert!(candidate(stream.dict(), &bad).is_none());
        }
        data[colr - 4..colr].copy_from_slice(&1u32.to_be_bytes());
        assert!(candidate(stream.dict(), &data).is_none());
    }

    #[test]
    fn jpx_preflight_charges_the_decoded_grid_not_the_reference_grid() {
        fn check(data: &[u8], extra: &str) -> crate::Result<()> {
            let doc = page(data, extra);
            crate::pdf_fast::preflight_page_safety(&doc.pdf().pages()[0], doc.pdf().xref())
        }
        let mut data = JP2.to_vec();
        let start = data.windows(4).position(|b| b == b"jp2c").unwrap() + 4;
        let set = |bytes: &mut [u8], field: usize, n: u32| {
            bytes[start + field..start + field + 4].copy_from_slice(&n.to_be_bytes())
        };
        for (field, n) in [(8, 40016), (12, 30012), (24, 40016), (28, 30012)] {
            set(&mut data, field, n);
        }
        for (data, extra) in [(&data[..], ""), (&data[start..], "/F /JPXDecode")] {
            assert!(check(data, extra)
                .unwrap_err()
                .to_string()
                .contains("JPEG 2000"));
        }
        // A final box can run through EOF. The ordinary codec also accepts
        // a final box that declares more data than remain in the file.
        for length in [0u32, u32::MAX] {
            let mut boxed = data.clone();
            boxed[start - 8..start - 4].copy_from_slice(&length.to_be_bytes());
            assert!(check(&boxed, "").is_err());
        }
        // The ordinary decoder sees only 16 by 12 samples after removing
        // the offset. Uniform subsampling can also shrink the decoded grid.
        set(&mut data, 16, 40000);
        set(&mut data, 20, 30000);
        check(&data, "").unwrap();
        set(&mut data, 16, 0);
        set(&mut data, 20, 0);
        for c in 0..3 {
            data[start + 43 + c * 3..start + 45 + c * 3].copy_from_slice(&[4, 4]);
        }
        check(&data, "").unwrap();
        data[start + 43] = 1;
        assert!(check(&data, "").is_err());
        // The decoder builds a tile table independently of the samples.
        set(&mut data, 8, 4096);
        set(&mut data, 12, 4096);
        set(&mut data, 24, 1);
        set(&mut data, 28, 1);
        assert!(check(&data, "").is_err());
    }
}
