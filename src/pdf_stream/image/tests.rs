mod embedded;

use super::super::test_pdf as pdf;
use super::*;
use crate::pdf::PageTarget;
use crate::pdf_fast::FastPdf;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::{Cursor, Write};

fn uniform(n: u32) -> SampleAxis {
    SampleAxis::uniform(n)
}

fn spec(width: u32, height: u32, comps: usize, predictor: Predictor) -> HugeFlateImageSpec {
    HugeFlateImageSpec {
        img_w: width,
        img_h: height,
        comps,
        predictor: FilterRows {
            kind: predictor,
            colors: comps as u32,
            columns: width,
            bits: 8,
        },
        stream_offset: 0,
        stream_len: 0,
    }
}

// The reference here works in the opposite direction from the decoder. It
// predicts from the original bytes and computes Paeth as nearest to a+b-c.
fn predict(row: &[u8], up: &[u8], colors: usize, kind: u8) -> Vec<u8> {
    row.iter()
        .enumerate()
        .map(|(i, sample)| {
            let a = i.checked_sub(colors).map_or(0, |j| row[j]) as i32;
            let b = i32::from(up[i]);
            let c = i.checked_sub(colors).map_or(0, |j| up[j]) as i32;
            let p = match kind {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => [a, b, c]
                    .into_iter()
                    .min_by_key(|x| (a + b - c - x).abs())
                    .unwrap(),
                _ => unreachable!(),
            };
            sample.wrapping_sub(p as u8)
        })
        .collect()
}

#[test]
fn png_reconstruction_is_component_wise_and_crosses_inflate_buffers() {
    fn exercise<const C: usize>() {
        let width = 239;
        let height = 1_581;
        let mut samples = Vec::new();
        let mut encoded = Vec::new();
        let mut up = vec![0; width * C];
        for y in 0..height {
            let row: Vec<_> = (0..width * C)
                .map(|x| (y * 67 + x * 13 + y * x) as u8)
                .collect();
            let kind = [4, 3, 0, 2, 1, 2, 4][y % 7];
            encoded.push(kind);
            encoded.extend(predict(&row, &up, C, kind));
            samples.extend_from_slice(&row);
            up = row;
        }
        let image = spec(width as u32, height as u32, C, Predictor::Png);
        let output = downscale::<C>(
            &encoded[..],
            image,
            uniform(image.img_w),
            uniform(image.img_h),
            &[],
        )
        .unwrap();
        assert_eq!(output.len(), samples.len());
        assert!(output == samples);
    }
    exercise::<1>();
    exercise::<3>();
    exercise::<4>();
}

#[test]
fn area_weights_include_both_partial_pixels_in_each_axis() {
    for (w, h) in [(11usize, 7usize), (3, 13), (6, 4)] {
        let data: Vec<_> = (0..w * h).map(|i| (i * 149 + 5) as u8).collect();
        for ow in 1..=w {
            for oh in 1..=h {
                let mut filter =
                    BoxFilter::<1>::new(w as u64, h as u64, uniform(ow as u32), uniform(oh as u32));
                for row in data.chunks_exact(w) {
                    filter.add_row(row);
                }
                let mut reference = Vec::new();
                for y in 0..oh {
                    for x in 0..ow {
                        // Brute force: cover every destination pixel with
                        // w × h equal-area subpixels, then average.
                        let mut total = 0usize;
                        for dy in 0..h {
                            for dx in 0..w {
                                let iy = (y * h + dy) / oh;
                                let ix = (x * w + dx) / ow;
                                total += usize::from(data[iy * w + ix]);
                            }
                        }
                        reference.push(((total + w * h / 2) / (w * h)) as u8);
                    }
                }
                assert_eq!(filter.out, reference, "{w}x{h} -> {ow}x{oh}");
            }
        }
    }
}

#[test]
fn unfinished_rows_invalid_filters_and_impossible_layouts_fail_cleanly() {
    let image = spec(3, 2, 3, Predictor::Png);
    assert!(downscale::<3>(&[0; 19][..], image, uniform(1), uniform(1), &[]).is_err());
    let mut invalid = [0; 20];
    invalid[10] = 7;
    assert!(downscale::<3>(&invalid[..], image, uniform(1), uniform(1), &[]).is_err());
    for (w, h) in [(u32::MAX, u32::MAX), (1_000_000, 1_000_000), (0, 10)] {
        let huge = spec(w, h, 3, Predictor::Horizontal);
        assert!(downscale::<3>(&[][..], huge, uniform(1), uniform(1), &[]).is_err());
    }
}

#[test]
fn chunk_reader_preserves_whole_rows_and_stops_on_consumer_error() {
    // One predictor row is wider than the standard inflate buffer.
    let stride = (1 << 20) + 1;
    let mut rows = 0;
    for_each_chunk(std::io::repeat(42), 3, stride, |chunk| {
        assert_eq!(chunk.len() % stride, 0);
        rows += chunk.len() / stride;
        Ok(())
    })
    .unwrap();
    assert_eq!(rows, 3);

    // Four GiB of cumulative work must not be cast to a buffer length.
    // The native producer may already be waiting for a recycled buffer.
    let err = for_each_chunk(std::io::repeat(0), 1 << 20, 4096, |chunk| {
        assert!(!chunk.is_empty());
        Err(ReaderError::Pdf("stop after first row group".into()))
    })
    .unwrap_err();
    assert!(err.to_string().contains("stop after first row group"));
}

fn stream(dict: &str, bytes: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict} /Length {} >>\nstream\n", bytes.len()).into_bytes();
    out.extend_from_slice(bytes);
    out.extend_from_slice(b"\nendstream");
    out
}

fn deflate(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

/// A cropped, labelled scan inside a translated Form. Its two halves have
/// different colours, so broken scan-line prediction or orientation is visible.
fn scan_objects() -> Vec<Vec<u8>> {
    let mut predicted = Vec::new();
    let mut up = vec![0; 39 * 3];
    for y in 0..19 {
        let row = if y < 9 { [210, 42, 15] } else { [19, 78, 233] }.repeat(39);
        let kind = [4, 0, 3, 1, 2][y % 5];
        predicted.push(kind);
        predicted.extend(predict(&row, &up, 3, kind));
        up = row;
    }
    vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 36] /Contents 4 0 R /Resources << /XObject << /Panel 5 0 R >> >> >>".to_vec(),
        stream("", b"q 14 6 24 18 re W n /Panel Do Q 0 0 0 rg 19 8 3 15 re f"),
        stream("/Subtype /Form /Matrix [1 0 0 1 10 6] /BBox [0 0 30 18] /Resources << /XObject << /S#63an 6 0 R >> >>", b"30 0 0 18 0 0 cm /Scan Do"),
        stream("/Type /XObject /Subtype /Image /Width 39 /Height 19 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/FlateDecode] /DecodeParms [7 0 R]", &deflate(&predicted)),
        b"<< /Predictor 15 /Colors 3 /Columns 39 >>".to_vec(),
    ]
}

fn sampled_page(objects: &[Vec<u8>]) -> Result<FastPdf> {
    let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(objects))))?;
    let (id, page, props) = doc.locate_page(0)?;
    let compact =
        doc.materialize_single_page_pdf_with_threshold(id, &page, &props, PageTarget::Fit(60), 1)?;
    FastPdf::open_materialized(compact)
}

fn preflight(objects: &[Vec<u8>]) -> Result<()> {
    let doc = FastPdf::open(pdf(objects))?;
    crate::pdf_fast::preflight_page_safety(&doc.pdf().pages()[0], doc.pdf().xref())
}

#[test]
fn fax_checks_use_decoder_columns_even_when_width_is_small() {
    for (height, filter) in [
        (
            10000,
            "/Filter /CCITTFaxDecode /DecodeParms << /Columns 30000 >>",
        ),
        (10000, "/F /CCF /DP << /Columns 30000 /Rows 2 >>"),
        (1, "/F /CCF /DP << /Columns 30000 /Rows 10000 >>"),
        (
            10000,
            "/Filter [/ASCIIHexDecode /CCITTFaxDecode] /DecodeParms [null 8 0 R]",
        ),
        (10000, "/F [/CCF] /DP [8 0 R]"),
        (200000, "/Filter /CCITTFaxDecode"),
    ] {
        let mut objects = scan_objects();
        objects[5] = stream(
            &format!("/Subtype /Image /W 8 /H {height} /CS /G /BPC 1 {filter}"),
            &[],
        );
        objects.push(b"<< /Columns 30000 >>".to_vec());
        let error = preflight(&objects).unwrap_err().to_string();
        assert!(error.contains("CCITT"), "{filter}: {error}");
    }
}

#[test]
fn a_small_fax_in_a_form_renders_with_abbreviated_parameters() {
    let mut objects = scan_objects();
    // Group 3 1D. The first row has white run 0, black run 8. The
    // second row has white run 8. Pack 00110101 000101 10011 MSB-first.
    objects[5] = stream(
        "/Subtype /Image /Width 8 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 1 /F [/CCF] /DP [<< /Columns 8 /K 0 /Rows 2 /EndOfBlock false >>]",
        &[0x35, 0x16, 0x60],
    );
    preflight(&objects).unwrap();
    let image = FastPdf::open(pdf(&objects))
        .unwrap()
        .render_fit(0, 60)
        .unwrap();
    assert_eq!(&image.rgba[(15 * 60 + 26) * 4..][..3], [0; 3]);
    assert_eq!(&image.rgba[(26 * 60 + 26) * 4..][..3], [255; 3]);
}

#[test]
fn image_mask_safety_includes_inherited_resources_and_fax_parameters() {
    let mut objects = scan_objects();
    objects[1] =
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources << /XObject << /Panel 5 0 R >> >> >>"
            .to_vec();
    objects[2] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 36] /Contents 4 0 R >>".to_vec();
    for key in ["Mask", "SMask"] {
        objects[5] = stream(
            &format!("/Subtype /Image /Width 4 /Height 3 /ColorSpace /DeviceGray /BitsPerComponent 8 /{key} 8 0 R"),
            &[72; 12],
        );
        for mask in [
            "/Subtype /Image /W 18000 /H 18000 /ImageMask true",
            "/Width 4 /Height 10000 /Filter /CCITTFaxDecode /DecodeParms << /Columns 30000 >>",
        ] {
            objects.push(stream(mask, &[]));
            assert!(preflight(&objects).is_err(), "{key}: {mask}");
            objects.pop();
        }
    }
}

#[test]
fn mask_cycles_are_bounded_and_unused_masks_do_not_hide_valid_content() {
    let mut objects = scan_objects();
    objects.push(stream("/Width 30000 /Height 10000 /ImageMask true", &[]));
    objects.push(stream(
        "/Subtype /Image /Width 4 /Height 3 /ColorSpace /DeviceGray /BitsPerComponent 8 /SMask 6 0 R",
        &[255; 12],
    ));
    for entry in [
        "/Mask [0 0]",
        "/SMask 6 0 R",
        "/SMask 9 0 R /Mask 8 0 R",
        "/W 0 /SMask 8 0 R",
    ] {
        objects[5] = stream(
            &format!("/Subtype /Image /Width 4 /Height 3 /ColorSpace /DeviceGray /BitsPerComponent 8 {entry}"),
            &[128; 12],
        );
        preflight(&objects).unwrap_or_else(|e| panic!("{entry}: {e}"));
    }
    // The resolver discards a direct self-reference, so the explicit
    // mask in this case is used and must still be checked.
    objects[5] = stream(
        "/Subtype /Image /Width 4 /Height 3 /ColorSpace /DeviceGray /BitsPerComponent 8 /SMask 6 0 R /Mask 8 0 R",
        &[128; 12],
    );
    assert!(preflight(&objects).is_err());
}

#[test]
fn shared_form_resources_are_filtered_in_the_callers_scope() {
    let mut objects = scan_objects();
    let aliases: String = (0..32).map(|i| format!("/Unused{i} 6 0 R ")).collect();
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 36] /Contents 4 0 R \
        /Resources << /XObject << /Panel 5 0 R /Scan 6 0 R {aliases} >> >> >>"
    )
    .into_bytes();
    objects[4] = stream("/Subtype /Form /BBox [0 0 1 1]", b"/Panel Do");
    objects[5] = stream("/Subtype /Image /Width 20000 /Height 14000", &[]);
    preflight(&objects).unwrap();
    objects[4] = stream("/Subtype /Form /BBox [0 0 1 1]", b"/Panel Do /Scan Do");
    assert!(preflight(&objects).is_err());
}

#[test]
fn a_deep_chain_of_forms_cannot_hide_a_large_image() {
    let mut objects = scan_objects();
    objects.truncate(4);
    for i in 0..35 {
        let resources = format!(
            "/Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /Next {} 0 R >> >>",
            i + 6
        );
        objects.push(stream(&resources, b"/Next Do"));
    }
    objects.push(stream("/Subtype /Image /Width 20000 /Height 14000", &[]));
    assert!(preflight(&objects).is_err());
    *objects.last_mut().unwrap() = stream(
        "/Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /Loop 5 0 R >> >>",
        b"/Loop Do",
    );
    preflight(&objects).unwrap();
}

#[test]
fn only_visible_selected_annotation_appearances_need_image_checks() {
    let mut objects = scan_objects();
    objects[2] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 36] /Annots [8 0 R] >>".to_vec();
    objects[4] = stream(
        "/BBox [0 0 1 1] /Resources << /XObject << /Scan 6 0 R >> >>",
        b"/Scan Do",
    );
    objects[5] = stream("/Subtype /Image /Width 20000 /Height 14000", &[]);
    objects.push(Vec::new());
    objects.push(stream("/BBox [0 0 1 1]", b"0 0 1 1 re f"));
    for (appearance, should_pass) in [
        ("/AP << /N 5 0 R >>", false),
        ("/F 2 /AP << /N 5 0 R >>", true),
        ("/F 32 /AP << /N 5 0 R >>", true),
        ("/AS /On /AP << /N << /Off 5 0 R /On 9 0 R >> >>", true),
        ("/AP << /N << /Off 5 0 R /On 9 0 R >> >>", false),
    ] {
        objects[7] = format!("<< /Subtype /Widget /Rect [0 0 10 10] {appearance} >>").into_bytes();
        assert_eq!(preflight(&objects).is_ok(), should_pass, "{appearance}");
    }
}

#[test]
fn filtered_scan_in_a_form_keeps_placement_clipping_and_overlay() {
    let sampled = sampled_page(&scan_objects()).unwrap();
    let image = sampled.render_fit(0, 60).unwrap();
    let pixel = |x: usize, y: usize| &image.rgba[(y * 60 + x) * 4..][..3];
    assert_eq!(pixel(12, 20), [255, 255, 255]);
    assert_eq!(pixel(26, 16), [210, 42, 15]);
    assert_eq!(pixel(26, 26), [19, 78, 233]);
    assert_eq!(pixel(20, 20), [0, 0, 0]);
}

#[test]
fn placed_scans_average_the_source_footprint_of_each_device_pixel() {
    use hayro::kurbo::{Affine, Rect};
    let (w, h) = (123, 93);
    let samples: Vec<u8> = (0..w * h)
        .map(|i| {
            if (i % w / 5 + i / w / 6) % 2 == 0 {
                7
            } else {
                244
            }
        })
        .collect();
    for (rotation, page, paint) in [
        (
            0,
            [1., 0., 0., -1., -8., 47.],
            [24.77, 0., 0., 17.73, 12.31, 19.18],
        ),
        (
            90,
            [0., 1., 1., 0., -11., -8.],
            [-24.31, 0., 0., 17.49, 37.57, 19.18],
        ),
        (
            180,
            [-1., 0., 0., 1., 68., -11.],
            [0., -17.73, 24.77, 0., 12.47, 36.19],
        ),
        (
            270,
            [0., -1., -1., 0., 47., 68.],
            [24.75, 0., 0., -17.37, 12.73, 36.87],
        ),
    ] {
        let [a, b, c, d, e, f] = paint;
        let interpolate = if rotation == 90 {
            "/I true"
        } else if rotation == 270 {
            "/Interpolate true"
        } else {
            ""
        };
        let objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 60] /CropBox [8 11 68 47] /Rotate {rotation} /Contents 4 0 R /Resources << /XObject << /Photo 5 0 R >> >> >>").into_bytes(),
            stream("", format!("{a} {b} {c} {d} {e} {f} cm /Photo Do").as_bytes()),
            stream(&format!("/Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode {interpolate}"), &deflate(&samples)),
        ];
        let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(&objects)))).unwrap();
        let (id, dict, props) = doc.locate_page(0).unwrap();
        let (pw, ph, _) = doc.page_geometry(&props);
        for side in [60, 77] {
            let (out_w, out_h, _) = PageTarget::Fit(side).resolve(pw, ph).unwrap();
            let bytes = doc
                .materialize_single_page_pdf_with_threshold(
                    id,
                    &dict,
                    &props,
                    PageTarget::Fit(side),
                    1,
                )
                .unwrap();
            let output = FastPdf::open_materialized(bytes)
                .unwrap()
                .render_fit(0, side)
                .unwrap();
            // Independently integrate the inverse-mapped unit square
            // over its source pixels, omitting partial image edges.
            let inverse = (Affine::scale(f64::from(side) / 60.)
                * Affine::new(page)
                * Affine::new(paint)
                * Affine::new([1. / w as f64, 0., 0., -1. / h as f64, 0., 1.]))
            .inverse();
            let mut checked = 0;
            for y in 0..out_h {
                for x in 0..out_w {
                    let bounds = inverse.transform_rect_bbox(Rect::new(
                        x.into(),
                        y.into(),
                        (x + 1).into(),
                        (y + 1).into(),
                    ));
                    if bounds.x0 < 0.
                        || bounds.y0 < 0.
                        || bounds.x1 > w as f64
                        || bounds.y1 > h as f64
                    {
                        continue;
                    }
                    let mut sum = 0.;
                    for j in bounds.y0.floor() as usize..bounds.y1.ceil() as usize {
                        for i in bounds.x0.floor() as usize..bounds.x1.ceil() as usize {
                            let pixel =
                                Rect::new(i as f64, j as f64, (i + 1) as f64, (j + 1) as f64);
                            let part = pixel.intersect(bounds);
                            sum += f64::from(samples[j * w + i]) * part.width() * part.height();
                        }
                    }
                    let expected = (sum / (bounds.width() * bounds.height())).round() as u8;
                    let got = output.rgba[((y * out_w + x) * 4) as usize];
                    assert!(
                        got.abs_diff(expected) <= 1,
                        "rotation {rotation}, side {side} at {x},{y}: {got} vs {expected}"
                    );
                    checked += 1;
                }
            }
            assert!(checked > 300);
        }
    }
}

#[test]
fn reusable_or_unaligned_images_keep_their_interpolation() {
    for (program, mask, matrix) in [
        (
            "q 12 0 0 6 0.2 0.3 cm /Scan Do Q q 14 0 0 8 6 4 cm /Scan Do Q",
            "",
            "",
        ),
        ("12 1 0 6 4 5 cm /Scan Do", "", ""),
        ("1 0 0 6 4 5 cm /Scan Do", "", ""),
        ("12 0 0 6 4 5 cm /Scan Do", "/SMask 7 0 R", ""),
        ("12 0 0 6 4 5 cm /Scan Do", "", "/Matrix [1 8 0 R 0 1 0 0]"),
    ] {
        let mut objects = scan_objects();
        objects[4] = stream(
            &format!("/Subtype /Form /BBox [0 0 30 18] /Resources << /XObject << /Scan 6 0 R >> >> {matrix}"),
            program.as_bytes(),
        );
        objects[5] = stream(&format!("/Subtype /Image /Width 39 /Height 19 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Interpolate true {mask}"), &deflate(&[100;39*19]));
        objects[6] = stream(
            "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8",
            &[255],
        );
        objects.push(b"0.11".to_vec());
        let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(&objects)))).unwrap();
        let (id, dict, props) = doc.locate_page(0).unwrap();
        let bytes = doc
            .materialize_single_page_pdf_with_threshold(id, &dict, &props, PageTarget::Fit(60), 1)
            .unwrap();
        let option = b"/Interpolate true";
        assert!(
            bytes.windows(option.len()).any(|s| s == option),
            "{program} {mask} {matrix}"
        );
    }
}

#[test]
fn indirect_content_array_and_a_separate_soft_mask_stay_visible() {
    let mut objects = scan_objects();
    objects[3] = b"[9 0 R 10 0 R]".to_vec();
    objects[5] = stream(
        "/Subtype /Image /Width 39 /Height 19 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /SMask 8 0 R",
        &deflate(&[0, 0, 255].repeat(39 * 19)),
    );
    let mut mask = [0; 39];
    mask[20..].fill(255);
    objects.extend([
        stream("/Subtype /Image /Width 39 /Height 19 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode", &deflate(&mask.repeat(19))),
        stream("", b"q 1 0 0 1 2 0 cm"),
        stream("", b"/Panel Do Q"),
    ]);
    let image = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    assert_eq!(&image.rgba[(19 * 60 + 18) * 4..][..3], [255, 255, 255]);
    assert_eq!(&image.rgba[(19 * 60 + 34) * 4..][..3], [0, 0, 255]);
}

fn soft_masked_scan(
    rgb: &[u8],
    mask: &[u8],
    color_options: &str,
    mask_options: &str,
) -> Vec<Vec<u8>> {
    let mut objects = scan_objects();
    objects[3] = stream("", b"0 0 1 rg 0 0 60 36 re f /Panel Do");
    objects[5] = stream(
        &format!("/Subtype /Image /Width 60 /Height 36 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /SMask 7 0 R {color_options}"),
        &deflate(rgb),
    );
    objects[6] = stream(
        &format!("/Subtype /Image /Width 60 /Height 36 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode {mask_options}"),
        &deflate(mask),
    );
    objects
}

#[test]
fn transparent_samples_cannot_tint_visible_neighbours() {
    // A 2x2 source cell has opaque green at two corners and fully
    // transparent magenta at the other two. Over blue the result is teal.
    let mut color = Vec::new();
    let mut mask = Vec::new();
    let mut up = vec![0; 60];
    for y in 0..36 {
        let row = (0..60)
            .map(|x| if (x + y) % 2 == 0 { 0 } else { 255 })
            .collect::<Vec<_>>();
        for &a in &row {
            color.extend_from_slice(&[255 - a; 3]);
        }
        mask.push(4);
        mask.extend(predict(&row, &up, 1, 4));
        up = row;
    }
    let objects = soft_masked_scan(
        &color,
        &mask,
        "/Decode [1 0 0 1 1 0]",
        "/Decode [1 0] /DecodeParms << /Predictor 15 /Columns 60 >>",
    );
    let page = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    let px = &page.rgba[(20 * 60 + 25) * 4..][..3];
    assert!(
        px[0] == 0 && px[1].abs_diff(128) <= 1 && px[2].abs_diff(128) <= 1,
        "{px:?}"
    );
}

#[test]
fn matte_is_removed_per_sample_in_decoded_component_space() {
    // Samples at 1/3 and 2/3 opacity preblended against green. The first
    // preblended red exceeds the legal range after unblending and must
    // be clipped before averaging. Blue is the actual page backdrop.
    let objects = soft_masked_scan(
        &[128, 170, 50, 255, 85, 0].repeat(30 * 36),
        &[85, 170].repeat(30 * 36),
        "/Decode [1 0 0 1 0 1]",
        "/Matte [0 1 0]",
    );
    let page = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    let px = &page.rgba[(20 * 60 + 25) * 4..][..3];
    assert!(
        px[0].abs_diff(43) <= 1 && px[1] <= 1 && px[2].abs_diff(153) <= 1,
        "{px:?}"
    );
}

#[test]
fn uneven_soft_mask_footprints_agree_with_compositing_each_source_pixel() {
    let (width, height) = (47, 29);
    let color: Vec<u8> = (0..width * height).map(|i| (i * 73 + 11) as u8).collect();
    let mask: Vec<u8> = (0..width * height).map(|i| (i * 191 + 37) as u8).collect();
    let mut objects = scan_objects();
    objects[3] = stream("", b"0 0 1 rg 0 0 60 36 re f /Panel Do");
    let dict = "/Subtype /Image /Width 47 /Height 29 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode";
    objects[5] = stream(
        &format!("{dict} /SMask 7 0 R /Decode [-.5 1.5]"),
        &deflate(&color),
    );
    objects[6] = stream(&format!("{dict} /Decode 8 0 R"), &deflate(&mask));
    objects.push(b"[.8 .1]".to_vec());
    let page = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    for y in 0..18 {
        for x in 0..30 {
            // Subdivide every source pixel into 30x18 parts, paint
            // over blue, then average those parts by destination pixel.
            let mut expected = [0.; 3];
            for dy in 0..height {
                for dx in 0..width {
                    let i = (y * height + dy) / 18 * width + (x * width + dx) / 30;
                    let c = (2. * f64::from(color[i]) - 127.5).clamp(0., 255.);
                    let a = 0.8 - 0.7 * f64::from(mask[i]) / 255.;
                    expected[0] += c * a;
                    expected[1] += c * a;
                    expected[2] += c * a + 255. * (1. - a);
                }
            }
            let start = ((12 + y) * 60 + 10 + x) * 4;
            let actual = &page.rgba[start..start + 3];
            for c in 0..3 {
                let value = expected[c] / (width * height) as f64;
                assert!(
                    (f64::from(actual[c]) - value).abs() < 2.,
                    "{x} {y} {actual:?} channel {c} expected {value}"
                );
            }
        }
    }
}

#[test]
fn shared_soft_mask_and_ambiguous_matte_keep_their_dictionaries() {
    let mut objects = soft_masked_scan(
        &[128; 60 * 36 * 3],
        &[255; 60 * 36],
        "/Decode [1 0 1 0 1 0]",
        "/Matte [0 0 0]",
    );
    let compact = |objects: &[Vec<u8>]| {
        let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(objects)))).unwrap();
        let (id, dict, props) = doc.locate_page(0).unwrap();
        doc.materialize_single_page_pdf_with_threshold(id, &dict, &props, PageTarget::Fit(60), 1)
            .unwrap()
    };
    let kept_matte = |objects: &[Vec<u8>]| compact(objects).windows(6).any(|b| b == b"/Matte");
    assert!(!kept_matte(&objects));
    // A second image outside the scanned Do operations uses the mask.
    objects[2] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 36] /Contents 4 0 R /Resources << /XObject << /Panel 5 0 R /Other 8 0 R >> >> >>".to_vec();
    objects.push(objects[5].clone());
    assert!(kept_matte(&objects));
    objects[2] = scan_objects()[2].clone();
    objects[6] = stream(
        "/Subtype /Image /Width 60 /Height 36 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Matte [0 0]",
        &deflate(&[255; 60 * 36]),
    );
    assert!(kept_matte(&objects));
}

#[test]
fn paired_streams_share_the_page_budgets_before_inflating() {
    // Each output alone fits in 256 MiB. Together they do not. Empty
    // streams would cause an inflate error if we read them prematurely.
    for (side, message) in [
        (16384, "page image budget"),
        (160000, "page image decode budget"),
    ] {
        let mut objects = scan_objects();
        objects[2] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 8193 8193] /Contents 4 0 R /Resources << /XObject << /Scan 6 0 R >> >> >>".to_vec();
        objects[3] = stream("", b"8193 0 0 8193 0 0 cm /Scan Do");
        let dict = format!(
            "/Subtype /Image /Width {side} /Height {side} /BitsPerComponent 8 /Filter /FlateDecode"
        );
        objects[5] = stream(&format!("{dict} /ColorSpace /DeviceRGB /SMask 7 0 R"), &[]);
        objects[6] = stream(&format!("{dict} /ColorSpace /DeviceGray"), &[]);
        let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(&objects)))).unwrap();
        let (id, dict, props) = doc.locate_page(0).unwrap();
        let error = doc
            .materialize_single_page_pdf_with_threshold(id, &dict, &props, PageTarget::Fit(8193), 1)
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
fn unfamiliar_content_encoding_does_not_make_the_scan_disappear() {
    let mut objects = scan_objects();
    objects[3] = stream("/Filter /ASCIIHexDecode", b"2F50616E656C20446F>");
    let image = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    assert_eq!(&image.rgba[(25 * 60 + 20) * 4..][..3], [19, 78, 233]);
}

#[test]
fn oversized_or_truncated_scans_never_recurse_or_succeed_as_black() {
    for filter in ["/DCTDecode", "/FlateDecode"] {
        let mut objects = scan_objects();
        objects[5] = stream(&format!("/Subtype /Image /Width 32000 /Height 18000 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter {filter}"), &deflate(&[32, 144, 28]));
        let doc = FastPdf::open(pdf(&objects)).unwrap();
        assert!(doc.render_fit(0, 60).is_err());
    }
}

#[test]
fn tiff_horizontal_prediction_resets_at_the_start_of_every_row() {
    let mut objects = scan_objects();
    let mut row = [154; 39];
    row[16..].fill(63);
    let bytes = predict(&row, &[0; 39], 1, 1).repeat(19);
    objects[5] = stream("/Subtype /Image /Width 39 /Height 19 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /DecodeParms << /Predictor 2 /Columns 39 >>", &deflate(&bytes));
    let image = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    for y in [14, 21, 28] {
        assert_eq!(image.rgba[(y * 60 + 16) * 4], 154);
        assert_eq!(image.rgba[(y * 60 + 33) * 4], 63);
    }
}

#[test]
fn only_an_entire_supported_filter_chain_is_decoded() {
    let objects = scan_objects();
    let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(&objects)))).unwrap();
    let mut image = doc.read_object(6).unwrap();
    assert!(doc
        .inspect_huge_flate_image(&image, 1, &mut Profiles::default())
        .is_some());
    for (filter, params) in [
        ("[/FlateDecode /DCTDecode]", "[null null]"),
        ("/FlateDecode", "<< /Predictor 15 /Columns 39 /Colors 4 >>"),
        ("/FlateDecode", "<< /Predictor 2 /Columns 0 /Colors 3 >>"),
        ("/FlateDecode", "<< /Predictor 6 >>"),
        (
            "/FlateDecode",
            "<< /Predictor 2 /Colors 3 /Columns 39 /BitsPerComponent 16 >>",
        ),
    ] {
        image.body = format!("<< /Subtype /Image /Width 39 /Height 19 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter {filter} /DecodeParms {params} >>").into_bytes();
        assert!(doc
            .inspect_huge_flate_image(&image, 1, &mut Profiles::default())
            .is_none());
    }
}

#[test]
fn iso_decode_clamps_individual_samples_after_predictor_reconstruction() {
    // Alternating extremes have a raw mean of 127.5. A decoded negative
    // value must not cancel the positive contribution of its neighbour.
    let mut objects = scan_objects();
    let row = [0u8, 0, 0, 255, 255, 255].repeat(30);
    let mut data = Vec::new();
    for y in 0..36 {
        data.push(2);
        if y == 0 {
            data.extend_from_slice(&row);
        } else {
            data.extend_from_slice(&[0; 180]);
        }
    }
    objects[5]=stream("/Subtype /Image /Width 60 /Height 36 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Decode 8 0 R /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 60 /Colors 3 >>", &deflate(&data));
    objects.push(b"[-0.5 0.5 1 0 0 9 0 R]".to_vec());
    objects.push(b"2".to_vec());
    let output = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    for y in 12..30 {
        let rgb = &output.rgba[(y * 60 + 25) * 4..][..3];
        assert_eq!(rgb, [64, 128, 128], "row {y}");
    }
}

#[test]
fn iso_device_colour_spaces_accept_family_name_arrays() {
    for (name, components) in [("DeviceGray", 1), ("DeviceRGB", 3), ("DeviceCMYK", 4)] {
        let mut objects = scan_objects();
        let data = [72].repeat(39 * 19 * components);
        objects[5]=stream("/Subtype /Image /Width 39 /Height 19 /ColorSpace 8 0 R /BitsPerComponent 8 /Filter /FlateDecode", &deflate(&data));
        objects.push(b"[9 0 R]".to_vec());
        objects.push(format!("/{name}").into_bytes());
        let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(&objects)))).unwrap();
        let image = doc.read_object(6).unwrap();
        let spec = doc
            .inspect_huge_flate_image(&image, 1, &mut Profiles::default())
            .expect("colour family array");
        assert_eq!(spec.comps, components);
        let output = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
        assert!(output.rgba[(20 * 60 + 25) * 4] < 240);
    }
}

#[test]
fn iso_sampled_images_keep_the_embedded_profile_and_alternate() {
    let bytes = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let mut objects = scan_objects();
    let colour = [180, 72, 116];
    objects[5]=stream("/Subtype /Image /Width 60 /Height 36 /ColorSpace 8 0 R /BitsPerComponent 8 /Filter /FlateDecode",&deflate(&colour.repeat(60*36)));
    objects.push(b"[/ICCBased 9 0 R]".to_vec());
    objects.push(stream(
        "/N 3 /Alternate /DeviceRGB /Range [0 1 0 1 0 1] /Filter /FlateDecode",
        &deflate(&bytes),
    ));
    let inspect = |objects: &[Vec<u8>]| {
        let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(objects)))).unwrap();
        let image = doc.read_object(6).unwrap();
        doc.inspect_huge_flate_image(&image, 1, &mut Profiles::default())
    };
    let original = FastPdf::open(pdf(&objects))
        .unwrap()
        .render_fit(0, 60)
        .unwrap();
    let p = (20 * 60 + 25) * 4;
    assert_ne!(original.rgba[p..p + 3], colour);
    assert_eq!(inspect(&objects).expect("usable embedded profile").comps, 3);
    let sampled = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    assert_eq!(sampled.rgba[p..p + 3], original.rgba[p..p + 3]);
    for (dict, profile) in [
        ("/N 4 /Alternate /DeviceCMYK", bytes.as_slice()),
        ("/N 3 /Alternate /DeviceRGB", b"broken".as_slice()),
        ("/N 3 /Range [0 100 -128 127 -128 127]", bytes.as_slice()),
    ] {
        objects[8] = stream(dict, profile);
        assert!(inspect(&objects).is_none(), "{dict}");
    }
}

#[test]
fn iso_soft_mask_takes_precedence_over_colour_key() {
    let mut objects = scan_objects();
    objects[5]=stream("/Subtype /Image /Width 60 /Height 36 /ColorSpace /DeviceGray /BitsPerComponent 8 /Mask [0 255] /SMask 8 0 R /Filter /FlateDecode",&deflate(&[35;60*36]));
    objects.push(stream("/Subtype /Image /Width 2 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",&deflate(&[255,0])));
    let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(&objects)))).unwrap();
    let image = doc.read_object(6).unwrap();
    assert!(doc
        .inspect_huge_flate_image(&image, 1, &mut Profiles::default())
        .is_some());
    let output = sampled_page(&objects).unwrap().render_fit(0, 60).unwrap();
    assert_eq!(output.rgba[(20 * 60 + 16) * 4], 35);
    assert_eq!(output.rgba[(20 * 60 + 33) * 4], 255);
    objects[5]=stream("/Subtype /Image /Width 60 /Height 36 /ColorSpace /DeviceGray /BitsPerComponent 8 /Mask [0 255] /Filter /FlateDecode",&deflate(&[35;60*36]));
    let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(&objects)))).unwrap();
    let image = doc.read_object(6).unwrap();
    assert!(doc
        .inspect_huge_flate_image(&image, 1, &mut Profiles::default())
        .is_none());
}

#[test]
fn iso_predictor_rows_are_independent_of_rgb_image_rows() {
    let source: Vec<u8> = (0..40 * 24 * 3)
        .map(|i| (i * 71 + i / 3 * 19 + 1) as u8)
        .collect();
    for (predictor, bits, colors, columns) in [
        (12, 4usize, 3usize, 3usize),
        (15, 16, 2, 5),
        (2, 8, 3, 1),
        (2, 4, 2, 5),
        (2, 16, 2, 5),
    ] {
        let stride = (bits * colors * columns).div_ceil(8);
        let mut encoded = Vec::new();
        let mut up = vec![0; stride];
        for (i, row) in source.chunks_exact(stride).enumerate() {
            if predictor >= 10 {
                let tag = (i % 5) as u8;
                encoded.push(tag);
                encoded.extend(predict(row, &up, (bits * colors).div_ceil(8), tag));
                up.copy_from_slice(row);
            } else if bits == 16 {
                for (i, pair) in row.chunks_exact(2).enumerate() {
                    let left = i
                        .checked_sub(colors)
                        .map_or(0, |k| u16::from_be_bytes([row[k * 2], row[k * 2 + 1]]));
                    encoded.extend(
                        u16::from_be_bytes([pair[0], pair[1]])
                            .wrapping_sub(left)
                            .to_be_bytes(),
                    );
                }
            } else if bits == 4 {
                for (i, &p) in row.iter().enumerate() {
                    let left = i.checked_sub(1).map_or(0, |k| row[k]);
                    encoded
                        .push((p & 0xf0).wrapping_sub(left & 0xf0) | (p.wrapping_sub(left) & 15));
                }
            } else {
                encoded.extend(predict(row, &up, colors, 1));
            }
        }
        let mut objects = scan_objects();
        objects[5]=stream("/Subtype /Image /Width 40 /Height 24 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/FlateDecode] /DecodeParms [7 0 R]",&deflate(&encoded));
        objects[6]=format!("<< /Predictor {predictor} /Colors {colors} /Columns {columns} /BitsPerComponent {bits} >>").into_bytes();
        let mut doc = StreamingPdf::from_source(Box::new(Cursor::new(pdf(&objects)))).unwrap();
        let mut image = doc.read_object(6).unwrap();
        let spec = doc
            .inspect_huge_flate_image(&image, 1, &mut Profiles::default())
            .expect("independent filter layout");
        let result = doc
            .stream_downscale_flate_image(spec, uniform(40), uniform(24), &mut image.body)
            .unwrap();
        assert!(
            result == source,
            "{predictor}, {bits} bpc, {colors} × {columns}"
        );
    }
}

#[test]
fn packed_tiff_differences_wrap_each_component_and_preserve_row_padding() {
    for (bits, colors, columns, encoded, original) in [
        (1, 1, 6, &[0x5f][..], &[0x6b][..]),
        (2, 1, 4, &[0x1b], &[0x1e]),
        (
            4,
            3,
            3,
            &[0x14, 0xc7, 0x64, 0x1b, 0xf3],
            &[0x14, 0xc8, 0xa0, 0x95, 0xf3],
        ),
    ] {
        let layout = FilterRows {
            kind: Predictor::Horizontal,
            colors,
            columns,
            bits,
        };
        let mut row = encoded.to_vec();
        assert_eq!(layout.reconstruct::<1>(&mut row, &[]).unwrap(), original);
    }
}

#[test]
fn jpx_keeps_stencil_polarity_and_does_not_edit_another_images_decode() {
    let mut doc = StreamingPdf::from_bytes(pdf(&scan_objects())).unwrap();
    for (image, remove) in [
        ("/Subtype /Image /ImageMask true /Filter /JPXDecode", false),
        ("/Subtype /Image /ImageMask false /Filter /JPXDecode", true),
        ("/Subtype /Image /Filter [/ASCII85Decode /JPXDecode]", true),
        ("/Subtype /Image /Filter [/FlateDecode]", false),
        ("/Subtype /Form /Filter /JPXDecode", false),
    ] {
        let mut body =
            format!("<< {image} /#44ecode 8 0 R /Metadata << /Decode [0 1] >> >>").into_bytes();
        let _ = doc.normalize_image(&mut body);
        assert_eq!(
            find_top_level_dict_entry(&body, b"Decode").is_none(),
            remove,
            "{image}"
        );
        assert!(body.ends_with(b"/Metadata << /Decode [0 1] >> >>"));
    }
}
