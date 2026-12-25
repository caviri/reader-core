use super::*;

fn line(spec: &str) -> Raster {
    draw(
        "",
        "",
        &[&format!(
            "<< /Subtype /Line /Rect [7 50 113 70] /L [10 60 110 60] /C [0 0 1] {spec} >>"
        )],
        120,
    )
}

#[test]
fn a_style_dictionary_replaces_the_entire_legacy_border() {
    let plain = line("/BS << /W 1 >>");
    for bs in ["<< >>", "<< /D [3 7] >>", "<< /S /Unknown >>"] {
        let old = line(&format!("/Border [0 0 0] /BS {bs}"));
        assert!(old.rgba == plain.rgba, "{bs}");
    }
    let none = line("/Border [0 0 4 [3 1]] /BS << /W 0 >>");
    assert!(none.rgba.iter().all(|&b| b == 255));
}

#[test]
fn borders_start_with_the_first_dash_and_repeat_odd_patterns() {
    let blue = &[0, 0, 255, 255];
    let white = &[255; 4];
    let dashed = line("/BS << /W 2 /S /D /D [8 4] >>");
    assert_eq!(pixel(&dashed, 15, 60), blue);
    assert_eq!(pixel(&dashed, 19, 60), white);
    assert_eq!(pixel(&dashed, 22, 60), blue);
    assert!(line("/Border [0 0 2 [8 4]]").rgba == dashed.rgba);
    let default = line("/BS << /W 2 /S /D >>");
    for x in 10..110 {
        let color = if (x - 10) % 6 < 3 { blue } else { white };
        assert_eq!(pixel(&default, x, 60), color, "at {x}");
    }
    let odd = line("/BS << /W 2 /S /D /D [2 3 4] >>");
    assert!(odd.rgba == line("/Border [0 0 2 [2 3 4 2 3 4]]").rgba);
}

#[test]
fn a_subpixel_border_has_bounded_average_coverage() {
    let fine = line("/BS << /W 2 /S /D /D [.0000001 .0000003] >>");
    let px = pixel(&fine, 50, 60);
    assert!(
        px[0].abs_diff(191) <= 1 && px[1] == px[0] && px[2] == 255,
        "{px:?}"
    );
    // An all-zero array cannot make progress and is not a pattern.
    assert!(line("/BS << /W 2 /S /D /D [0 0] >>").rgba == line("/BS << /W 2 >>").rgba);
}

#[test]
fn unstyled_links_do_not_frame_page_content() {
    let content = "0 0 1 rg 15 37 85 1 re f";
    for side in [120, 360] {
        let plain = draw("", content, &[], side);
        for style in ["", "/BS null /Border null /C null", "/Border [0 0 0]"] {
            let data = document(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /Contents 4 0 R \
                 /Annots [5 0 R] >>"
                    .into(),
                stream("", content),
                format!("<< /Subtype /Link /Rect [14 36 101 51] /Dest [3 0 R /Fit] {style} >>"),
            ]);
            let direct = FastPdf::open(data.clone())
                .unwrap()
                .render_fit(0, side)
                .unwrap();
            let streamed = crate::StreamingPdf::from_bytes(data)
                .unwrap()
                .render_fit(0, side)
                .unwrap();
            assert!(
                direct.rgba == plain.rgba && streamed.rgba == plain.rgba,
                "{style}"
            );
        }
    }
    for style in ["/C [1 0 0]", "/Border [0 0 1]", "/BS << >>"] {
        let r = draw(
            "",
            content,
            &[&format!(
                "<< /Subtype /Link /Rect [14 36 101 51] {style} >>"
            )],
            120,
        );
        assert_eq!(pixel(&r, 30, 69)[1], 0, "{style}");
    }
}

#[test]
fn visible_link_borders_stay_inside_and_use_the_requested_style() {
    let link = |spec: &str| {
        draw(
            "",
            "",
            &[&format!(
                "<< /Subtype /Link /Rect [20 20 100 100] /C [1 0 0] {spec} >>"
            )],
            120,
        )
    };
    let red = &[255, 0, 0, 255];
    let white = &[255; 4];
    let rounded = link("/Border [14 8 4]");
    assert_eq!(pixel(&rounded, 21, 21), white);
    assert_eq!(pixel(&rounded, 21, 60), red);
    assert_eq!(pixel(&rounded, 19, 60), white);
    assert_eq!(pixel(&rounded, 52, 21), red);
    let underline = link("/BS << /S /U /W 4 >>");
    assert_eq!(pixel(&underline, 50, 97), red);
    assert_eq!(pixel(&underline, 50, 101), white);
    assert_eq!(pixel(&underline, 21, 60), white);
    assert_eq!(pixel(&underline, 50, 21), white);
    assert!(link("/Border [0 0 0]").rgba.iter().all(|&v| v == 255));
    let quads =
        link("/BS << /S /U /W 4 >> /QuadPoints [30 75 90 75 90 85 30 85 30 35 65 35 65 45 30 45]");
    assert_eq!(pixel(&quads, 50, 43), red);
    assert_eq!(pixel(&quads, 50, 83), red);
    assert_eq!(pixel(&quads, 83, 83), white);
    assert_eq!(pixel(&quads, 50, 97), white);
    let outside = link("/BS << /S /U /W 4 >> /QuadPoints [10 15 30 15 30 25 10 25]");
    assert!(outside.rgba == underline.rgba);
}

#[test]
fn variable_appearances_keep_border_graphics_state_local() {
    for entry in [
        "/Subtype /Widget /FT /Tx /MK << /BC [0 0 0] >>",
        "/Subtype /FreeText /Contents () /DA (/Helv 10 Tf 0 g)",
    ] {
        let rect = |spec: &str| {
            draw(
                "",
                "",
                &[&format!("<< {entry} /Rect [20 20 100 100] {spec} >>")],
                120,
            )
        };
        let dashed = rect("/BS << /S /D /D [8 4] /W 2 >>");
        assert!(pixel(&dashed, 26, 99)[0] < 10, "{entry}");
        assert!(pixel(&dashed, 30, 99)[0] > 245, "{entry}");
        let bottom = rect("/BS << /S /U /W 4 >>");
        assert!(pixel(&bottom, 70, 97)[0] < 10);
        assert!(pixel(&bottom, 21, 50)[0] > 245);
    }
}

#[test]
fn an_underlined_rectangle_keeps_its_interior() {
    let r = draw("", "", &[
        "<< /Subtype /Square /Rect [20 20 100 100] /BS << /S /U /W 4 >> /IC [1 1 0] /C [0 0 1] >>"
    ], 120);
    assert_eq!(pixel(&r, 60, 60), [255, 255, 0, 255]);
    assert_eq!(pixel(&r, 60, 98), [0, 0, 255, 255]);
    assert!(pixel(&r, 60, 21)[0] > 250);
    assert_eq!(pixel(&r, 60, 102), [255; 4]);
}

#[test]
fn recessed_and_raised_edges_reverse_the_highlight_and_shadow() {
    for annot in [
        "/Subtype /Widget /FT /Btn /Ff 65536 /MK << /BC [0] /BG [.6] >>",
        "/Subtype /FreeText /C [.6] /Contents () /DA (0 g)",
        "/Subtype /Square /IC [.6] /C [0]",
        "/Subtype /Link /C [0]",
    ] {
        let appearance = |style: &str| {
            draw(
                "",
                "",
                &[&format!(
                    "<< {annot} /Rect [20 20 100 100] /BS << /S /{style} /W 4 >> >>"
                )],
                120,
            )
        };
        let raised = appearance("B");
        let inset = appearance("I");
        let plain = appearance("S");
        assert_eq!(pixel(&raised, 60, 21), [0, 0, 0, 255]);
        assert_eq!(pixel(&raised, 60, 60), pixel(&plain, 60, 60));
        for ((x1, y1), (x2, y2)) in [((60, 25), (60, 94)), ((25, 60), (94, 60))] {
            let light = pixel(&raised, x1, y1);
            let shade = pixel(&raised, x2, y2);
            assert!(
                light[1].saturating_sub(shade[1]) > 60,
                "{annot} {light:?} {shade:?}"
            );
            assert_eq!(light, pixel(&inset, x2, y2));
            assert_eq!(shade, pixel(&inset, x1, y1));
        }
    }
}

#[test]
fn subpixel_widget_dashes_keep_their_average_coverage() {
    let dashed = draw("", "", &[
        "<< /Subtype /Widget /FT /Tx /Rect [20 20 100 100] /MK << /BC [0] >> /BS << /S /D /D [.0001 .0003] /W 4 >> >>"
    ],120);
    assert!(pixel(&dashed, 60, 21)[0].abs_diff(191) <= 2);
    assert_eq!(pixel(&dashed, 60, 60), [255; 4]);
}

#[test]
fn a_transparent_or_zero_width_border_has_no_bevel() {
    for style in ["B", "I"] {
        for props in ["/C []", "/C [0]"] {
            let width = if props.ends_with("[]") { 4 } else { 0 };
            let r = draw("", "", &[&format!("<< /Subtype /Link /Rect [25 25 95 95] {props} /BS << /W {width} /S /{style} >> >>")],120);
            assert!(r.rgba.iter().all(|&v| v == 255));
        }
    }
}
