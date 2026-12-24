use crate::pdf_fast::test_pdf::{page, stream};
use crate::{FastPdf, Raster, StreamingPdf};
use std::fmt::Write;

fn render(pdf: Vec<u8>, edge: u32) -> Raster {
    FastPdf::open(pdf).unwrap().render_fit(0, edge).unwrap()
}

fn art(program: &str, in_form: bool) -> Vec<u8> {
    if in_form {
        page(
            "/XObject << /Plan 5 0 R >>",
            "/Plan Do",
            &[stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>",
                program,
            )],
        )
    } else {
        page("", program, &[])
    }
}

fn close(actual: &Raster, expected: &Raster) {
    let different = actual
        .rgba
        .chunks_exact(4)
        .zip(expected.rgba.chunks_exact(4))
        .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| x.abs_diff(*y) > 16))
        .count();
    assert!(
        different <= actual.width as usize / 2,
        "{different} large pixel differences at {}",
        actual.width
    );
}

#[test]
fn a_skewed_land_parcel_survives_changes_of_coordinate_units() {
    let shape = [(16., 12.), (68., 26.), (84., 88.), (32., 74.)];
    for scale in [8192., 16384.] {
        let mut small = format!(
            "q {scale} 0 0 {scale} {} {} cm 0.2 0.5 0.6 rg {} w ",
            -3. * scale,
            7. * scale,
            4. / scale
        );
        let mut full = "q 0.2 0.5 0.6 rg 4 w ".to_string();
        for (i, (x, y)) in shape.into_iter().enumerate() {
            let op = if i == 0 { "m" } else { "l" };
            write!(small, "{} {} {op} ", 3. + x / scale, -7. + y / scale).unwrap();
            write!(full, "{x} {y} {op} ").unwrap();
        }
        for mode in ["h f", "h f*", "s"] {
            let a = format!("{small}{mode} Q");
            let b = format!("{full}{mode} Q");
            for nested in [false, true] {
                let pdf = art(&a, nested);
                let expected = render(art(&b, nested), 300);
                assert!(expected.rgba.iter().any(|&c| c < 160));
                close(&render(pdf.clone(), 300), &expected);
                close(
                    &StreamingPdf::from_bytes(pdf)
                        .unwrap()
                        .render_fit(0, 300)
                        .unwrap(),
                    &expected,
                );
            }
        }
    }
}

fn pixel(img: &Raster, x: usize, y: usize) -> [u8; 4] {
    let i = 4 * (y * img.width as usize + x);
    img.rgba[i..i + 4].try_into().unwrap()
}

#[test]
fn an_oversized_bevel_pen_has_no_reversed_hole_or_doubled_opacity() {
    let trace = "40 40 m 60 40 l 60 60 l 40 60 l h S";
    let boundary = "10 40 m 40 10 l 60 10 l 90 40 l 90 60 l 60 90 l 40 90 l 10 60 l h f";
    for alpha in [0.5, 1.] {
        let res = format!("/ExtGState << /A << /CA {alpha} /ca {alpha} >> >>");
        let stroke = page(&res, &format!("/A gs 0 0 1 RG 60 w 2 j {trace}"), &[]);
        let filled = page(&res, &format!("/A gs 0 0 1 rg {boundary}"), &[]);
        for edge in [200, 600] {
            let expected = render(filled.clone(), edge);
            let actual = render(stroke.clone(), edge);
            let m = (edge / 2) as usize;
            assert_eq!(pixel(&actual, m, m), pixel(&expected, m, m));
            close(&actual, &expected);
        }
    }
}

#[test]
fn a_broad_closed_pen_keeps_its_join_and_leaves_real_holes_clear() {
    for direction in [
        "40 40 m 60 40 l 60 60 l 40 60 l",
        "40 40 m 40 60 l 60 60 l 60 40 l",
    ] {
        for (join, corner) in [(0, true), (1, true), (2, false)] {
            let actual = render(art(&format!("{join} j 60 w {direction} h S"), true), 200);
            assert_eq!(pixel(&actual, 100, 100)[0], 0, "join {join}");
            assert_eq!(pixel(&actual, 43, 43)[0] == 0, corner, "join {join}");
            let narrow = render(art(&format!("{join} j 7 w {direction} h S"), true), 200);
            assert_eq!(pixel(&narrow, 100, 100)[0], 255);
            assert_eq!(pixel(&narrow, 80, 100)[0], 0);
        }
    }
}

#[test]
fn broad_path_and_axial_shading_share_the_same_page() {
    let resources = "/Shading << /Sky << /ShadingType 2 /ColorSpace /DeviceRGB \
      /Coords [0 0 100 0] /Extend [true true] \
      /Function << /FunctionType 2 /Domain [0 1] /C0 [0 1 1] /C1 [1 1 0] /N 1 >> >> >>";
    let pdf = page(
        resources,
        "/Sky sh q 0 0 1 RG 60 w 2 j 40 40 20 20 re S Q",
        &[],
    );
    for edge in [200, 600] {
        let image = render(pdf.clone(), edge);
        let m = (edge / 2) as usize;
        assert_eq!(pixel(&image, m, m), [0, 0, 255, 255]);
        assert!(pixel(&image, 1, 1)[0] < 8);
        assert!(pixel(&image, 2 * m - 2, 1)[0] > 246);
    }
}

#[test]
fn geometry_probe_respects_non_operator_bytes() {
    let path = "0 0 m .02 .001 l .02 .02 l 0 .021 l h";
    let literal = format!("BT ({path} f) Tj ET\n% {path}\n");
    let inline = format!("BI /BPC 8 /CS /G /W {} /H 1 ID {path} EI\n", path.len());
    let prefix = literal + &inline;
    for other in [
        "0 0 m .02 0 l .02 .02 l 0 .02 l h f",
        "0 0 m .02 .012 l .04 .02 l .021 .028 l h f",
        "0 0 m .02 .001 l .02 .02 l 0 .021 l S",
        "0 0 m .02 .001 l .02 .02 l 0 .021 l .04 .04 l f",
    ] {
        assert!(super::preserve_quads(format!("{prefix}{other}").as_bytes()).is_none());
    }
    let twice = format!("{prefix}{path} f {path} W n");
    let updated = super::preserve_quads(twice.as_bytes()).unwrap();
    assert!(updated.starts_with(prefix.as_bytes()));
    assert_eq!(
        String::from_utf8_lossy(&updated)
            .matches("0.01 0.0005 l")
            .count(),
        2
    );
    assert!(super::preserve_quads(&updated).is_none());
}

#[test]
fn joined_page_contents_and_a_legacy_form_preserve_their_skew() {
    use crate::pdf_fast::test_pdf::document;
    let first = "q 8192 0 0 8192 0 0 cm 0 0 m .0078125 .001953125 l";
    let second = ".009765625 .009765625 l .001953125 .0078125 l 0 0 l f Q";
    let split = document(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents [4 0 R 5 0 R] >>".into(),
        stream("", first),
        stream("", second),
    ]);
    let legacy = page(
        "/XObject << /Plan 5 0 R >>",
        "/Plan Do",
        &[stream(
            "/Subtype /Form /BBox [0 0 100 100]",
            &format!("{first} {second}"),
        )],
    );
    let expected = render(page("", "0 0 m 64 16 l 80 80 l 16 64 l 0 0 l f", &[]), 400);
    for pdf in [split, legacy] {
        close(&render(pdf.clone(), 400), &expected);
        close(
            &StreamingPdf::from_bytes(pdf)
                .unwrap()
                .render_fit(0, 400)
                .unwrap(),
            &expected,
        );
    }
}

#[test]
fn open_contours_keep_separate_endpoints_in_small_units() {
    let full = "2 w 0 0 m 80 0 l 80 80 l 12 80 l 12 0 l";
    let small = "4096 0 0 4096 0 0 cm .00048828125 w 0 0 m .01953125 0 l \
                 .01953125 .01953125 l .0029296875 .01953125 l .0029296875 0 l";
    for op in ["f", "f*", "S", "B"] {
        let expected = render(art(&format!("{full} {op}"), false), 200);
        for in_form in [true, false] {
            close(
                &render(art(&format!("{small} {op}"), in_form), 200),
                &expected,
            );
        }
    }
}

#[test]
fn many_paths_do_not_exhaust_resource_substitutions_in_a_later_form() {
    let mut extra = vec![];
    let mut names = "/XObject << ".to_owned();
    let mut ops = String::new();
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100]";
    for n in 0..1024 {
        write!(names, "/Mark{n} {} 0 R ", 5 + n).unwrap();
        write!(ops, "/Mark{n} Do ").unwrap();
        extra.push(stream(
            &format!("{form} /Resources << >>"),
            &format!("0 0 m {n} 0 l n"),
        ));
    }
    let wrapper = extra.len() + 5;
    write!(names, "/Plate {wrapper} 0 R >>").unwrap();
    ops.push_str("/Plate Do");
    extra.push(stream(
        &format!(
            "{form} /Resources << /XObject << /Ink {} 0 R >> >>",
            wrapper + 1
        ),
        "/Ink Do",
    ));
    let gray = "[/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 1 >>]";
    let ink =
        format!("{form} /Resources << /ColorSpace << /DefaultGray {gray} /Linear {gray} >> >>");
    extra.push(stream(
        &ink,
        ".5 g 0 0 50 100 re f /Linear cs .5 sc 50 0 50 100 re f",
    ));
    let result = render(page(&names, &ops, &extra), 128);
    let color = pixel(&result, 96, 64);
    assert!(color[0].abs_diff(188) <= 1);
    assert_eq!(pixel(&result, 32, 64), color);
}

#[test]
fn rectangles_retain_pen_direction_phase_and_the_seam_of_an_open_stroke() {
    // The controls only subdivide the first edge. The pen starts at the
    // same point and traverses the same segments in each pair.
    for (path, control) in [
        (
            "10 10 m 10 90 l 90 90 l 90 10 l h",
            "10 10 m 10 50 l 10 90 l 90 90 l 90 10 l h",
        ),
        (
            "90 90 m 90 10 l 10 10 l 10 90 l h",
            "90 90 m 90 50 l 90 10 l 10 10 l 10 90 l h",
        ),
        (
            "90 90 -80 -80 re",
            "90 90 m 50 90 l 10 90 l 10 10 l 90 10 l h",
        ),
        (
            "10 90 80 -80 re",
            "10 90 m 50 90 l 90 90 l 90 10 l 10 10 l h",
        ),
        (
            "10 10 m 90 10 l 90 90 l 10 90 l 10 10 l",
            "10 10 m 50 10 l 90 10 l 90 90 l 10 90 l 10 10 l",
        ),
    ] {
        for pen in ["6 w [13 6] 2 d", "6 w 0 J 0 j"] {
            let expected = render(art(&format!("{pen} {control} S"), false), 300);
            for nested in [false, true] {
                let actual = render(art(&format!("{pen} {path} S"), nested), 300);
                assert_eq!(
                    pixel(&actual, 23, 276),
                    pixel(&expected, 23, 276),
                    "{path} {pen}"
                );
                close(&actual, &expected);
            }
        }
    }
}

#[test]
fn stroke_width_in_extgstate_keeps_the_same_geometry_inside_forms() {
    for mode in ["Normal", "Multiply"] {
        let res =
            format!("/ExtGState << /Pen << /BM /{mode} /LW 60 >> >> /XObject << /Mark 5 0 R >>");
        let form = stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>",
            "40 40 20 20 re S",
        );
        for ops in ["/Mark Do", "40 40 20 20 re S"] {
            let pdf = page(
                &res,
                &format!("/Pen gs 2 j 0 0 1 RG {ops}"),
                std::slice::from_ref(&form),
            );
            for side in [200, 580] {
                let result = render(pdf.clone(), side);
                let c = side as usize / 2;
                assert_eq!(pixel(&result, c, c), [0, 0, 255, 255], "{mode} {ops}");
            }
        }
    }
}
