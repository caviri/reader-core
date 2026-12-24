//! Independent lossless OpenJPEG samples. The same color bytes mean
//! different things with no alpha, straight alpha and premultiplied alpha.
use crate::pdf_fast::{
    test_pdf::{page, stream},
    FastPdf,
};
use crate::pdf_stream::StreamingPdf;

// 2 × 1, RGB [96,32,8] / gray [64], then black. Opacities 128 and 0.
// Generated with OpenJPEG 2.5, one resolution and no color transform.
const RGBA: &[u8] = &[
    255, 79, 255, 81, 0, 50, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 7, 1, 1, 7, 1, 1, 7, 1, 1, 7, 1, 1, 255, 82, 0, 12, 0,
    0, 0, 1, 0, 0, 4, 4, 0, 1, 255, 92, 0, 4, 64, 64, 255, 100, 0, 37, 0, 1, 67, 114, 101, 97, 116,
    101, 100, 32, 98, 121, 32, 79, 112, 101, 110, 74, 80, 69, 71, 32, 118, 101, 114, 115, 105, 111,
    110, 32, 50, 46, 53, 46, 48, 255, 144, 0, 10, 0, 0, 0, 0, 0, 35, 0, 1, 255, 147, 223, 128, 16,
    12, 47, 223, 128, 16, 11, 224, 223, 128, 24, 11, 221, 159, 223, 128, 16, 12, 95, 255, 217,
];
const GRAY_ALPHA: &[u8] = &[
    255, 79, 255, 81, 0, 44, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 7, 1, 1, 7, 1, 1, 255, 82, 0, 12, 0, 0, 0, 1, 0, 0, 4,
    4, 0, 1, 255, 92, 0, 4, 64, 64, 255, 100, 0, 37, 0, 1, 67, 114, 101, 97, 116, 101, 100, 32, 98,
    121, 32, 79, 112, 101, 110, 74, 80, 69, 71, 32, 118, 101, 114, 115, 105, 111, 110, 32, 50, 46,
    53, 46, 48, 255, 144, 0, 10, 0, 0, 0, 0, 0, 24, 0, 1, 255, 147, 223, 128, 16, 11, 234, 223,
    128, 16, 12, 95, 255, 217,
];

fn jp2(code: &[u8], kind: u16) -> Vec<u8> {
    let count = u16::from(code[41]);
    let emit = |tag: &[u8; 4], data: &[u8]| {
        [&((data.len() + 8) as u32).to_be_bytes()[..], tag, data].concat()
    };
    let header = [0, 0, 0, 1, 0, 0, 0, 2, 0, count as u8, 7, 7, 0, 0];
    let mut channels = count.to_be_bytes().to_vec();
    for i in 0..count {
        let (typ, association) = if i + 1 == count {
            (kind, 0)
        } else {
            (0, i + 1)
        };
        for field in [i, typ, association] {
            channels.extend(field.to_be_bytes());
        }
    }
    let boxes = [
        emit(b"ihdr", &header),
        emit(
            b"colr",
            &[1, 0, 0, 0, 0, 0, if count == 2 { 17 } else { 16 }],
        ),
        emit(b"cdef", &channels),
    ]
    .concat();
    [
        emit(b"jP  ", b"\r\n\x87\n"),
        emit(b"ftyp", b"jp2 \0\0\0\0jp2 "),
        emit(b"jp2h", &boxes),
        emit(b"jp2c", code),
    ]
    .concat()
}

fn fixture(bytes: &[u8], entries: &str, prefix: &str) -> Vec<u8> {
    with_resources(bytes, entries, prefix, "")
}

fn with_resources(bytes: &[u8], entries: &str, prefix: &str, resources: &str) -> Vec<u8> {
    let image = stream(
        &format!("/Type /XObject /Subtype /Image /Width 2 /Height 1 /Filter 6 0 R {entries}"),
        &"~".repeat(bytes.len()),
    );
    let mut pdf = page(
        &format!("/XObject << /Pic 5 0 R >> {resources}"),
        "q 100 0 0 100 0 0 cm /Pic Do Q",
        &[
            image,
            format!("[{prefix} 7 0 R]"),
            "/JPXDecode".into(),
            "2".into(),
        ],
    );
    let start = pdf.iter().position(|&b| b == b'~').unwrap();
    pdf[start..start + bytes.len()].copy_from_slice(bytes);
    pdf
}

fn check(bytes: &[u8], entries: &str, expected: [[u8; 3]; 2]) {
    check_pdf(fixture(bytes, entries, ""), entries, expected);
}

fn check_pdf(data: Vec<u8>, entries: &str, expected: [[u8; 3]; 2]) {
    let doc = FastPdf::open(data.clone()).unwrap();
    let mut stream = StreamingPdf::from_bytes(data).unwrap();
    for side in [10, 100, 1] {
        for raster in [
            doc.render_fit(0, side).unwrap(),
            stream.render_fit(0, side).unwrap(),
        ] {
            for (i, color) in expected.iter().enumerate() {
                let x = side as usize * (2 * i + 1) / 4;
                let pixel = &raster.rgba[4 * x..4 * x + 4];
                let want = if side == 1 {
                    std::array::from_fn(|j| {
                        ((u16::from(expected[0][j]) + u16::from(expected[1][j])) / 2) as u8
                    })
                } else {
                    *color
                };
                assert!(
                    pixel.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1) && pixel[3] == 255,
                    "{entries} at {side}, swatch {i}: {pixel:?} expected {want:?}"
                );
            }
        }
    }
}

#[test]
fn opacity_modes_are_distinct_and_do_not_multiply_color_twice() {
    let ordinary = jp2(RGBA, 1);
    check(&ordinary, "/SMaskInData 0", [[96, 32, 8], [0; 3]]);
    check(&ordinary, "/SMaskInData 1", [[175, 143, 131], [255; 3]]);
    for data in [ordinary, jp2(RGBA, 2), RGBA.to_vec()] {
        check(
            &data,
            "/ColorSpace /DeviceRGB /SMaskInData 8 0 R /BitsPerComponent 4 /Decode [1 0 1 0 1 0]",
            [[223, 159, 135], [255; 3]],
        );
    }
}

#[test]
fn a_gray_premultiplied_channel_uses_the_embedded_color_specification() {
    check(&jp2(GRAY_ALPHA, 2), "/SMaskInData 2", [[191; 3], [255; 3]]);
}

#[test]
fn transport_filters_do_not_change_embedded_opacity() {
    use std::io::Write;
    let original = jp2(RGBA, 2);
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
    z.write_all(&original).unwrap();
    for (suffix, bytes) in [("", original), (" /FlateDecode", z.finish().unwrap())] {
        let hex: String = bytes.iter().map(|b| format!("{b:02X}")).collect();
        let prefix = format!("/ASCIIHexDecode{suffix}");
        check_pdf(
            fixture((hex + ">").as_bytes(), "/SMaskInData 2", &prefix),
            &prefix,
            [[223, 159, 135], [255; 3]],
        );
    }
}

#[test]
fn packet_encoding_and_predicted_lossless_wrappers_preserve_opacity() {
    use std::io::Write;
    let original = jp2(RGBA, 2);
    let mut packets = Vec::new();
    for chunk in original.chunks(128) {
        packets.push(chunk.len() as u8 - 1);
        packets.extend_from_slice(chunk);
    }
    packets.push(128);
    let mut differences = original.clone();
    for i in (1..original.len()).rev() {
        differences[i] = original[i].wrapping_sub(original[i - 1]);
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
    z.write_all(&differences).unwrap();
    let params = format!(
        "/DecodeParms [<< /Predictor 2 /Columns {} >> null]",
        original.len()
    );
    for (filter, payload, dp) in [
        ("/RunLengthDecode", packets, ""),
        ("/FlateDecode", z.finish().unwrap(), params.as_str()),
    ] {
        check_pdf(
            fixture(&payload, &format!("{dp} /SMaskInData 2"), filter),
            filter,
            [[223, 159, 135], [255; 3]],
        );
    }
}

#[test]
fn embedded_planes_require_consistent_geometry_and_a_decoding_budget() {
    let jp2 = jp2(RGBA, 2);
    let split = |size, count, budget: &mut usize| {
        crate::pdf_fast::split_opacity(
            &jp2,
            size,
            crate::pdf_fast::JpxSpace::Components(count),
            true,
            budget,
        )
    };
    let mut budget = 8;
    assert!(split((1, 2), 3, &mut budget).is_none());
    assert!(split((2, 1), 1, &mut budget).is_none());
    assert_eq!(budget, 8);
    let planes = split((2, 1), 3, &mut budget).unwrap();
    assert_eq!(planes.color, [191, 64, 16, 0, 0, 0]);
    assert_eq!(planes.alpha, [128, 0]);
    assert!(planes.profile.is_none());
    assert_eq!(budget, 0);
    assert!(split((2, 1), 3, &mut budget).is_none());
}

#[test]
fn opacity_is_found_inside_pattern_glyph_and_graphics_state_resources() {
    let bytes = jp2(RGBA, 2);
    let image = stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 1 /Filter /JPXDecode /SMaskInData 2",
        &"~".repeat(bytes.len()),
    );
    let paint = "q 100 0 0 100 0 0 cm /Pic Do Q";
    let nested = "/Resources << /XObject << /Pic 5 0 R >> >>";
    for (resources, content, scope, expected) in [
        (
            "/Pattern << /P 6 0 R >>",
            "/Pattern cs /P scn 0 0 100 100 re f",
            stream(
                &format!(
                    "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                /XStep 100 /YStep 100 /BBox [0 0 100 100] {nested}"
                ),
                paint,
            ),
            [223, 159, 135],
        ),
        (
            "/Font << /F 6 0 R >>",
            "BT /F 100 Tf 0 0 Td (A) Tj ET",
            format!(
                "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
                /FontMatrix [.01 0 0 .01 0 0] /FirstChar 65 /LastChar 65 /Widths [100] \
                /Encoding << /Type /Encoding /Differences [65 /A] >> \
                /CharProcs << /A 7 0 R >> {nested} >>"
            ),
            [223, 159, 135],
        ),
        (
            "/ExtGState << /M << /SMask << /S /Alpha /G 6 0 R >> >> >>",
            "q /M gs 1 0 0 rg 0 0 100 100 re f Q",
            stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                /Group << /S /Transparency /I true /CS /DeviceRGB >> {nested}"
                ),
                paint,
            ),
            [255, 127, 127],
        ),
    ] {
        let mut pdf = page(
            resources,
            content,
            &[
                image.clone(),
                scope,
                stream("", &format!("100 0 d0 {paint}")),
            ],
        );
        let start = pdf.iter().position(|&b| b == b'~').unwrap();
        pdf[start..start + bytes.len()].copy_from_slice(&bytes);
        for pix in [
            FastPdf::open(pdf.clone())
                .unwrap()
                .render_fit(0, 100)
                .unwrap(),
            StreamingPdf::from_bytes(pdf)
                .unwrap()
                .render_fit(0, 100)
                .unwrap(),
        ] {
            for (x, want) in [(25, expected), (75, [255; 3])] {
                let i = (50 * 100 + x) * 4;
                let actual = &pix.rgba[i..i + 3];
                assert!(
                    actual.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 1),
                    "{content}: {actual:?} vs {want:?}"
                );
            }
        }
    }
}

#[test]
fn opacity_is_removed_before_palette_or_spot_conversion() {
    let bytes = jp2(GRAY_ALPHA, 2);
    let palette = (0..=255)
        .map(|v| format!("00{v:02x}00"))
        .collect::<String>();
    let indexed = format!("/ColorSpace [/Indexed /DeviceRGB 255 <{palette}>] /SMaskInData 2");
    check(&bytes, &indexed, [[127, 191, 127], [255; 3]]);
    for space in ["Separation /Varnish", "DeviceN [/Varnish]"] {
        check(
            &bytes,
            &format!(
                "/ColorSpace [/{space} /DeviceRGB << /FunctionType 2 /Domain [0 1] \
                /C0 [0 0 0] /C1 [1 0 0] /N 1 >>] /SMaskInData 2"
            ),
            [[191, 127, 127], [255; 3]],
        );
    }
}

fn profile_box(code: &[u8], icc: &[u8]) -> Vec<u8> {
    let mut data = jp2(code, 2);
    let offset = |name: &[u8]| data.windows(4).position(|s| s == name).unwrap() - 4;
    let header = offset(b"jp2h");
    let space = offset(b"colr");
    let length = u32::from_be_bytes(data[header..header + 4].try_into().unwrap());
    let size = icc.len() as u32 + 11;
    data[header..header + 4].copy_from_slice(&(length + size - 15).to_be_bytes());
    data.splice(
        space..space + 15,
        [&size.to_be_bytes()[..], b"colr\x02\0\0", icc].concat(),
    );
    data
}

#[test]
fn embedded_color_is_independent_of_device_defaults_unless_pdf_overrides_it() {
    let page_space = "/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [.95047 1 1.08883] \
        /Gamma 1 >>] /DefaultRGB [/CalRGB << /WhitePoint [.95047 1 1.08883] >>] >>";
    for (code, expected) in [(GRAY_ALPHA, [191; 3]), (RGBA, [223, 159, 135])] {
        let pdf = with_resources(&jp2(code, 2), "/SMaskInData 2", "", page_space);
        check_pdf(pdf, "enumerated JP2 color", [expected, [255; 3]]);
    }
    let override_device = with_resources(
        &jp2(GRAY_ALPHA, 2),
        "/ColorSpace /DeviceGray /SMaskInData 2",
        "",
        page_space,
    );
    check_pdf(override_device, "explicit DeviceGray", [[221; 3], [255; 3]]);
}

#[test]
fn jp2_profile_applies_to_straight_color_and_yields_to_pdf_color_space() {
    let icc = moxcms::ColorProfile::new_gray_with_gamma(1.)
        .encode()
        .unwrap();
    let bytes = profile_box(GRAY_ALPHA, &icc);
    check(&bytes, "/SMaskInData 2", [[221; 3], [255; 3]]);
    check(
        &bytes,
        "/ColorSpace /DeviceGray /SMaskInData 2",
        [[191; 3], [255; 3]],
    );
}

#[test]
fn unusable_jpx_specification_keeps_opacity_and_uses_next_color_space() {
    // In the absence of a usable specification, 1 colour channel
    // selects DeviceGray, with the resource substitution if present.
    let mut bytes = profile_box(GRAY_ALPHA, b"not a color profile");
    check(&bytes, "/SMaskInData 2", [[191; 3], [255; 3]]);
    let defaults = "/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [.95047 1 1.08883] \
        /Gamma 1 >>] >>";
    check_pdf(
        with_resources(&bytes, "/SMaskInData 2", "", defaults),
        "default after invalid profile",
        [[221; 3], [255; 3]],
    );
    let header = bytes.windows(4).position(|s| s == b"jp2h").unwrap() - 4;
    let length = u32::from_be_bytes(bytes[header..header + 4].try_into().unwrap());
    let end = header + length as usize;
    bytes[header..header + 4].copy_from_slice(&(length + 15).to_be_bytes());
    bytes.splice(end..end, *b"\0\0\0\x0fcolr\x01\xff\x01\0\0\0\x11");
    check_pdf(
        with_resources(&bytes, "/SMaskInData 2", "", defaults),
        "grayscale alternative after invalid profile",
        [[191; 3], [255; 3]],
    );
}

#[test]
fn sycc_uses_a_neutral_chroma_offset_after_removing_opacity() {
    for (kind, expected) in [(1, [127, 235, 127]), (2, [144, 255, 166])] {
        let mut bytes = jp2(RGBA, kind);
        let at = bytes.windows(4).position(|s| s == b"colr").unwrap();
        bytes[at + 10] = 18;
        check(
            &bytes,
            &format!("/SMaskInData {kind}"),
            [expected, [255; 3]],
        );
    }
}

#[test]
fn only_effective_image_masks_override_the_current_graphics_state_mask() {
    // The graphics state paints only the lower half with 50% opacity.
    // Image masks override the mask but preserve the opacity (§11.6.4.3).
    let bytes = jp2(RGBA, 1);
    for jpx in [true, false] {
        let draw = |entries: &str| {
            let payload = if jpx {
                "~".repeat(bytes.len())
            } else {
                "@".repeat(6)
            };
            let filter = if jpx {
                "/Filter /JPXDecode"
            } else {
                "/BitsPerComponent 8"
            };
            let mut pdf = page(
                "/XObject << /Pic 5 0 R >> /ExtGState << /Half << /ca .5 /SMask << /S /Luminosity /G 6 0 R >> >> >>",
                "q 100 0 0 100 0 0 cm /Half gs /Pic Do Q",
                &[
                    stream(&format!("/Subtype /Image /Width 2 /Height 1 /ColorSpace /DeviceRGB {filter} {entries}"), &payload),
                    stream("/Subtype /Form /BBox [0 0 1 1] /Resources << >> /Group << /S /Transparency /CS /DeviceRGB /I true >>",
                        "1 g 0 0 1 .5 re f"),
                    "null".into(),
                    "0".into(),
                    stream("/Subtype /Image /Width 2 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8", "@@"),
                ],
            );
            if jpx {
                let offset = pdf.iter().position(|&b| b == b'~').unwrap();
                pdf[offset..offset + bytes.len()].copy_from_slice(&bytes);
            }
            let direct = FastPdf::open(pdf.clone()).unwrap();
            let mut sparse = StreamingPdf::from_bytes(pdf).unwrap();
            let a = direct.render_fit(0, 80).unwrap();
            let b = sparse.render_fit(0, 80).unwrap();
            assert!(a.rgba == b.rgba, "projection {jpx} {entries}");
            let pixel = |y: usize| a.rgba[4 * (80 * y + 20)];
            [pixel(20), pixel(60)]
        };
        let normal = draw("");
        assert_eq!(normal[0], 255);
        assert!(normal[1] < 200);
        for absent in [
            "/SMaskInData 0",
            "/SMaskInData 8 0 R",
            "/SMaskInData null",
            "/SMaskInData 7 0 R",
            "/Mask null",
            "/SMask null",
            "/Mask 7 0 R",
            "/SMask 7 0 R",
        ] {
            assert_eq!(draw(absent), normal, "{jpx} {absent}");
        }
        // A real color key is an image mask, unlike an inactive entry.
        assert_eq!(draw("/Mask [0 0 0 0 0 0]"), [normal[1]; 2]);
        if !jpx {
            assert_eq!(draw("/SMaskInData 1"), normal);
        }
        let independent = draw("/SMask 9 0 R");
        assert_eq!(independent[0], independent[1]);
        assert!(independent[0] > normal[1] && independent[0] < 255);
        assert_eq!(draw("/SMaskInData 0 /SMask 9 0 R"), independent);
        if jpx {
            let embedded = draw("/SMaskInData 1");
            assert_eq!(embedded[0], embedded[1]);
            assert!(embedded[0] > normal[1] && embedded[0] < independent[0]);
        }
    }
}
