use crate::pdf_fast::{
    test_pdf::{page, stream},
    FastSessionCache,
};
use crate::{FastPdf, Raster, RenderPath};

fn paint(resource: &str, content: &str, functions: &[String]) -> (Raster, Option<RenderPath>) {
    let data = page(&format!("/Shading << {resource} >>"), content, functions);
    let doc = FastPdf::open(data).unwrap();
    let mut session = FastSessionCache::new();
    let raster = doc.render_fit_with_session(0, 100, &mut session).unwrap();
    (raster, session.last_path())
}

fn pixel(r: &Raster, x: usize, y: usize) -> [u8; 3] {
    let i = (100 * (99 - y) + x) * 4;
    r.rgba[i..i + 3].try_into().unwrap()
}

fn near(got: [u8; 3], want: [u8; 3]) {
    assert!(
        got.into_iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1),
        "{got:?} vs {want:?}"
    );
}

#[test]
fn a_sampled_cmyk_shading_interpolates_before_adding_black() {
    // First input varies fastest. Each 4-bit sample is adjacent to the
    // next. C rises from 0 to 1, M from 0 to 1 along the other axis.
    let data = page(
        "/Shading << /S << /ShadingType 1 /ColorSpace /DeviceCMYK \
                    /Matrix [100 0 0 100 0 0] /Function 5 0 R >> >>",
        "q 5 0 60 100 re W n /S sh Q q 90 100 -15 -100 re W* n /S sh Q",
        &[stream(
            "/FunctionType 0 /Domain [0 1 0 1] /Size [2 2] /BitsPerSample 4 \
                          /Range [0 1 0 1 0 1 0 1]",
            "~~~~~~~~",
        )],
    );
    let mut data = data;
    let start = data.iter().position(|&b| b == b'~').unwrap();
    data[start..start + 8].copy_from_slice(&[0, 0x34, 0xf0, 0x34, 0x0f, 0x34, 0xff, 0x34]);
    let doc = FastPdf::open(data).unwrap();
    let mut session = FastSessionCache::new();
    let r = doc.render_fit_with_session(0, 100, &mut session).unwrap();
    for y in [1, 17, 61, 96] {
        for x in [12, 39, 63, 82] {
            let v = |n: usize| ((1. - (n as f64 + 0.5) / 100.) * 255. - 68.).round() as u8;
            near(pixel(&r, x, y), [v(x), v(y), 136]);
        }
        for x in [1, 68, 99] {
            assert_eq!(pixel(&r, x, y), [255; 3]);
        }
    }
    assert_eq!(session.last_path(), Some(RenderPath::PsShading));
}

#[test]
fn mixed_scalar_functions_support_reversed_encoding_and_single_sample_axes() {
    let samples = stream(
        "/FunctionType 0 /Domain [0 1 0 1] /Size [1 2] /BitsPerSample 4 \
        /Encode [0 0 1 0] /Decode [1 0] /Range [0 .75] /Order 3",
        "\x0f",
    );
    let linear = stream("/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]", "{ pop }");
    let (r, path) = paint(
        "/S << /ShadingType 1 /ColorSpace /DeviceRGB \
        /Matrix [100 0 0 100 0 0] /Function [5 0 R 6 0 R 5 0 R] >>",
        "/S sh",
        &[samples, linear],
    );
    assert_eq!(path, Some(RenderPath::PsShading));
    near(pixel(&r, 25, 20), [52, 65, 52]);
    near(pixel(&r, 80, 98), [191, 205, 191]);
}

#[test]
fn nested_rectangular_clips_intersect_and_restore_at_fractional_boundaries() {
    let program = stream(
        "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]",
        "{ pop pop 0 }",
    );
    let (r, path) = paint(
        "/S << /ShadingType 1 /ColorSpace /DeviceGray \
        /Matrix [100 0 0 100 0 0] /Function 5 0 R >>",
        "10.25 10 70 80 re W n q 0 10 100 20 re W* n /S sh Q \
         q 0 70 100 30 re W n /S sh Q",
        &[program],
    );
    assert_eq!(path, Some(RenderPath::PsShading));
    for y in [15, 78] {
        near(pixel(&r, 10, y), [64; 3]);
        assert_eq!(pixel(&r, 50, y), [0; 3]);
        assert_eq!(pixel(&r, 82, y), [255; 3]);
    }
    assert_eq!(pixel(&r, 50, 45), [255; 3]);
    assert_eq!(pixel(&r, 50, 97), [255; 3]);
}

#[test]
fn complex_clips_are_never_simplified_to_a_bounding_box() {
    let f = stream(
        "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]",
        "{ pop pop 0 }",
    );
    for path in [
        "0 0 m 80 0 l 0 80 l h W n",
        "0 0 100 100 re 10 10 80 80 re W* n",
        "q .71 .71 -.71 .71 50 0 cm 0 0 70 70 re W n",
    ] {
        let (_, route) = paint(
            "/S << /ShadingType 1 /ColorSpace /DeviceGray \
            /Matrix [100 0 0 100 0 0] /Function 5 0 R >>",
            &format!("{path} /S sh"),
            std::slice::from_ref(&f),
        );
        assert_ne!(route, Some(RenderPath::PsShading));
    }
}

fn binary_function(params: &str, data: &[u8]) -> Vec<u8> {
    let mut doc = page(
        "/Shading << /S << /ShadingType 1 /ColorSpace /DeviceGray \
        /Matrix [100 0 0 100 0 0] /Function 5 0 R >> >>",
        "/S sh",
        &[stream(
            &format!("/FunctionType 0 /Domain [0 1 0 1] /Range [0 1] {params}"),
            &"~".repeat(data.len()),
        )],
    );
    let i = doc.iter().position(|&b| b == b'~').unwrap();
    doc[i..i + data.len()].copy_from_slice(data);
    doc
}

#[test]
fn packed_and_wide_samples_keep_low_bits_and_cross_byte_boundaries() {
    for bits in [1, 2, 4, 8, 12, 16, 24, 32] {
        let mut data = vec![0u8; (4usize * bits).div_ceil(8)];
        for n in bits..3 * bits {
            data[n / 8] |= 0x80 >> (n % 8);
        }
        let pdf = binary_function(&format!("/BitsPerSample {bits} /Size [2 2]"), &data);
        let doc = FastPdf::open(pdf).unwrap();
        let mut session = FastSessionCache::new();
        let r = doc.render_fit_with_session(0, 100, &mut session).unwrap();
        assert_eq!(session.last_path(), Some(RenderPath::PsShading), "{bits}");
        for (col, row) in [(2, 5), (18, 89), (84, 10), (73, 64)] {
            let x = (col as f64 + 0.5) / 100.;
            let y = (row as f64 + 0.5) / 100.;
            near(
                pixel(&r, col, row),
                [((x + y - 2. * x * y) * 255.).round() as u8; 3],
            );
        }
    }
}

#[test]
fn cubic_interpolation_passes_through_knots_and_clamps_to_range() {
    let pdf = binary_function("/BitsPerSample 8 /Size [4 1] /Order 3", &[0, 255, 255, 0]);
    let doc = FastPdf::open(pdf).unwrap();
    let p = doc.page(0).unwrap();
    let sh = super::parse_ps_shading(
        p.resources(),
        &super::Name::new_unescaped(b"S"),
        super::Affine::IDENTITY,
    )
    .unwrap()
    .unwrap();
    for (x, want) in [
        (0., 0.),
        (1. / 6., 0.5),
        (1. / 3., 1.),
        (0.5, 1.),
        (2. / 3., 1.),
        (1., 0.),
    ] {
        let mut out = [0.];
        sh.fns[0].eval_one(&[x, 0.3], &mut out);
        assert!((out[0] - want).abs() < 1e-6, "{x} {out:?}");
    }
}

#[test]
fn oversized_truncated_and_invalid_sample_tables_are_declined_before_rendering() {
    for params in [
        "/BitsPerSample 32 /Size [1073741824 1073741824]",
        "/BitsPerSample 1 /Size [100000000 1]",
        "/BitsPerSample 8 /Size [0 1]",
        "/BitsPerSample 12 /Size [2 2]",
        "/BitsPerSample 3 /Size [1 2]",
        "/BitsPerSample 8 /Size [1 1] /Order 2",
        "/BitsPerSample 8 /Size [1 1] /Encode [1 0]",
    ] {
        let doc = FastPdf::open(binary_function(params, &[0x0f])).unwrap();
        let p = doc.page(0).unwrap();
        assert!(
            super::parse_ps_shading(
                p.resources(),
                &super::Name::new_unescaped(b"S"),
                super::Affine::IDENTITY
            )
            .unwrap()
            .is_none(),
            "{params}"
        );
    }
}

#[test]
fn conversion_to_the_alternate_space_follows_tint_interpolation() {
    let unit = stream("/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]", "{ pop }");
    let (r, path) = paint(
        "/S << /ShadingType 1 /ColorSpace [/Separation /Lake /DeviceCMYK \
        << /FunctionType 2 /Domain [0 1] /N 2 /C0 [0 0 0 0] /C1 [1 0 .5 .25] >>] \
        /Matrix [100 0 0 100 0 0] /Function 5 0 R >>",
        "/S sh",
        &[unit],
    );
    for x in [0, 12, 45, 73, 98] {
        let t = ((x as f64 + 0.5) / 100.).powi(2);
        let want = [1.25, 0.25, 0.75].map(|ink| ((1. - ink * t) * 255.).round() as u8);
        near(pixel(&r, x, 24), want);
    }
    assert_eq!(path, Some(RenderPath::PsShading));
}

#[test]
fn device_n_tints_use_the_selected_channels_in_order() {
    let pair = stream("/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1]", "{ }");
    let transform = stream(
        "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1]",
        "{ exch 0 }",
    );
    let (r, path) = paint(
        "/S << /ShadingType 1 /ColorSpace [/DeviceN [/Purple /Gold] /DeviceRGB 6 0 R] \
        /Matrix [100 0 0 100 0 0] /Function 5 0 R >>",
        "/S sh",
        &[pair, transform],
    );
    near(pixel(&r, 24, 70), [180, 62, 0]);
    assert_eq!(path, Some(RenderPath::PsShading));
}

#[test]
fn linear_calibrated_gray_is_encoded_as_srgb_after_interpolation() {
    let unit = stream("/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]", "{ pop }");
    let (r, path) = paint(
        "/S << /ShadingType 1 /ColorSpace [/CalGray \
        << /WhitePoint [.9642 1 .8249] >>] /Matrix [100 0 0 100 0 0] /Function 5 0 R >>",
        "/S sh",
        &[unit],
    );
    near(pixel(&r, 49, 41), [187; 3]);
    assert_eq!(path, Some(RenderPath::PsShading));
}
