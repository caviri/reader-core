use super::*;

#[test]
fn line_ending_shapes_have_distinct_outlines_and_an_independent_fill() {
    for (style, corner) in [
        ("Square", [255, 0, 0, 255]),
        ("Circle", [0, 0, 255, 255]),
        ("Diamond", [255; 4]),
    ] {
        let line = format!(
            "<< /Subtype /Line /Rect [5 40 115 80] /L [20 60 100 60] /C [0 0 1] \
             /IC [1 0 0] /Border [0 0 4] /LE [/{style} /None] >>"
        );
        let r = draw("", "", &[&line], 120);
        assert_eq!(pixel(&r, 20, 60), [255, 0, 0, 255], "{style}");
        assert_eq!(pixel(&r, 28, 68), corner, "{style}");
        assert_eq!(pixel(&r, 50, 60), [0, 0, 255, 255]);
        assert_eq!(pixel(&r, 100, 68), [255; 4]);
    }
}

#[test]
fn arrows_follow_the_first_and_last_nonzero_segments_on_a_rotated_page() {
    let r = draw(
        "/Rotate 90",
        "",
        &[
            "<< /Subtype /PolyLine /Rect [5 5 115 115] /C [0] /IC [0 0 1] /BS << /W 3 >> \
           /Vertices [25 30 25 30 80 30 80 80 80 80] /LE [/ClosedArrow /RClosedArrow] >>",
        ],
        120,
    );
    // (x, y) maps to (y, x). The reverse head extends beyond the last vertex.
    for (x, y) in [(30, 36), (91, 80)] {
        assert_eq!(pixel(&r, x, y), [0, 0, 255, 255]);
    }
    assert_eq!(pixel(&r, 69, 80), [0, 0, 0, 255]);
    assert_eq!(pixel(&r, 55, 55), [255; 4]);
}

#[test]
fn open_arrows_and_ticks_are_solid_strokes_without_interior_color() {
    let r = draw(
        "",
        "",
        &[
            "<< /Subtype /Line /Rect [5 70 115 110] /L [30 90 90 90] /IC [1 0 0] \
           /Border [0 0 3] /LE [/OpenArrow /ROpenArrow] >>",
            "<< /Subtype /Line /Rect [5 10 115 50] /L [30 30 90 30] /IC [1 0 0] \
           /Border [0 0 3] /LE [/Butt /Slash] >>",
        ],
        120,
    );
    for (x, y) in [(42, 36), (102, 36), (30, 96), (94, 82)] {
        assert_eq!(pixel(&r, x, y), [0, 0, 0, 255], "({x},{y})");
    }
    for (x, y) in [(44, 33), (104, 30), (78, 36), (85, 82)] {
        assert_eq!(pixel(&r, x, y), [255; 4], "({x},{y})");
    }
}

#[test]
fn leader_offsets_are_signed_and_the_endings_move_with_the_dimension_line() {
    for (length, body, leader, gap, extension) in [(20, 32, 45, 56, 27), (-20, 88, 75, 64, 93)] {
        let line = format!(
            "<< /Subtype /Line /Rect [5 15 115 105] /L [20 60 100 60] /LL {length} \
              /LLO 8 /LLE 7 /LE [/None /Circle] /IC [1 0 0] /Border [0 0 2] >>"
        );
        let r = draw("", "", &[&line], 120);
        assert_eq!(pixel(&r, 50, body), [0, 0, 0, 255]);
        assert_eq!(pixel(&r, 100, body), [255, 0, 0, 255]);
        for y in [leader, extension] {
            assert_eq!(pixel(&r, 20, y), [0, 0, 0, 255]);
        }
        assert_eq!(pixel(&r, 20, gap), [255; 4]);
        assert_eq!(pixel(&r, 50, 60), [255; 4]);
    }
}

#[test]
fn endpoint_styles_fail_locally_and_preserve_array_positions() {
    let r = draw(
        "",
        "",
        &[
            "<< /Subtype /Line /Rect [5 75 115 105] /L [20 90 100 90] /C [] /IC [0] \
           /BS << /W 3 >> /LE [null 8 0 R] >>",
            "<< /Subtype /Line /Rect [5 45 115 75] /L [20 60 100 60] /IC [] \
           /BS << /W 3 >> /LE [/Unknown /Circle] >>",
            "<< /Subtype /Line /Rect [5 10 115 40] /L [20 25 20 25] /IC [0] \
           /BS << /W 3 >> /LE [/OpenArrow /RClosedArrow] /LL 40 >>",
            "/Circle",
        ],
        120,
    );
    assert_eq!(pixel(&r, 100, 30), [0, 0, 0, 255]);
    assert_eq!(pixel(&r, 100, 68), [0, 0, 0, 255]);
    assert_eq!(pixel(&r, 50, 60), [0, 0, 0, 255]);
    for (x, y) in [(20, 30), (50, 30), (20, 68), (100, 65), (30, 95), (10, 95)] {
        assert_eq!(pixel(&r, x, y), [255; 4], "({x},{y})");
    }
}

#[test]
fn pdf2_paths_override_vertices_and_arrowheads_follow_cubic_tangents() {
    let r = draw(
        "",
        "",
        &[
            "<< /Subtype /PolyLine /Rect [0 0 120 120] /Vertices [10 100 110 100] \
           /Path [[20 20] [20 90 90 90 90 20]] /LE [/ClosedArrow /ClosedArrow] \
           /IC [1 0 0] /BS << /W 3 >> >>",
            "<< /Subtype /Polygon /Rect [0 0 120 120] /Vertices [0 0 10 0 10 10] \
           /Path [[45 10][65 10][65 30][45 30]] /C [] /IC [0 0 1] >>",
        ],
        120,
    );
    for x in [20, 90] {
        assert_eq!(pixel(&r, x, 89), [255, 0, 0, 255]);
    }
    assert_eq!(pixel(&r, 55, 47), [0, 0, 0, 255]);
    assert_eq!(pixel(&r, 55, 100), [0, 0, 255, 255]);
    assert_eq!(pixel(&r, 55, 20), [255; 4]);
}

#[test]
fn line_endings_keep_their_opacity_order_and_visibility_with_embedded_art() {
    let r = draw(
        "",
        "",
        &[
            "<< /Subtype /Line /Rect [10 10 110 100] /F 8 /L [25 70 85 70] /CA .5 \
            /Border [0 0 3] /LE [/Circle /Circle] /IC [1 0 0] >>",
            "<< /Subtype /Line /Rect [45 80 50 90] /AP << /N 8 0 R >> /L [20 40 90 40] \
            /LE [/Circle /Circle] /IC [1 0 0] >>",
            "<< /Subtype /Line /Rect [10 10 110 40] /F 32 /L [25 20 85 20] \
            /LE [/Circle /Circle] /IC [1 0 0] >>",
            &stream("/Subtype /Form /BBox [0 0 1 1]", "0 0 1 rg 0 0 1 1 re f"),
        ],
        240,
    );
    // NoZoom fixes the top left at (20,40). The later form covers the far head.
    assert!(matches!(
        pixel(&r, 35, 70),
        [255, 126..=129, 126..=129, 255]
    ));
    assert_eq!(pixel(&r, 95, 70), [0, 0, 255, 255]);
    assert!(matches!(
        pixel(&r, 60, 70),
        [126..=129, 126..=129, 126..=129, 255]
    ));
    assert_eq!(pixel(&r, 40, 160), [255; 4]);
    assert_eq!(pixel(&r, 50, 200), [255; 4]);
}

#[test]
fn a_bad_path_does_not_draw_its_prefix_or_obsolete_vertices() {
    let r = draw(
        "",
        "",
        &[
            "<< /Subtype /PolyLine /Rect [0 0 120 120] /Vertices [10 90 110 90] \
           /Path [[10 50][110 50][50 60 100 70]] /Border [0 0 4] >>",
            "<< /Subtype /PolyLine /Rect [0 0 120 120] /Vertices [10 70 110 70] \
           /Path (malformed) /Border [0 0 4] >>",
            "<< /Subtype /PolyLine /Rect [0 0 120 120] /Vertices [10 20 110 20] \
           /Path null /Border [0 0 4] >>",
        ],
        120,
    );
    assert_eq!(pixel(&r, 60, 30), [255; 4]);
    assert_eq!(pixel(&r, 60, 50), [255; 4]);
    assert_eq!(pixel(&r, 60, 70), [255; 4]);
    assert_eq!(pixel(&r, 60, 100), [0, 0, 0, 255]);
}

#[test]
fn a_dashed_line_keeps_a_solid_arrowhead() {
    let body = "/Subtype /Line /Rect [10 38 110 82] /L [15 60 105 60] /C [0 0 1] /LE [/None /ClosedArrow] /IC [1 0 0]";
    let render = |extra: &str| {
        draw(
            "",
            "",
            &[&format!("<< {body} /BS << /W 3 {extra} >> >>")],
            120,
        )
    };
    let solid = render("");
    let dashed = render("/S /D /D [7 7]");
    assert_eq!(pixel(&dashed, 25, 60), [255; 4]);
    assert_eq!(pixel(&dashed, 97, 60), [255, 0, 0, 255]);
    // Outside the shaft the entire head must be identical. The
    // partially covered pixels over the shaft blend with its dashes.
    for y in (48..58).chain(62..72) {
        for x in 87..110 {
            assert_eq!(pixel(&solid, x, y), pixel(&dashed, x, y));
        }
    }
}

fn dimension(entries: &str, extra: &str, content: &str) -> Vec<u8> {
    document(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /Annots [4 0 R] /Resources << >> {entries} >>"),
        format!("<< /Subtype /Line /Rect [2 2 118 118] /L [10 40 110 40] /C [0 0 1] /BS << /W 2 >> /Contents {content} {extra} >>"),
        stream("/Subtype /Form /BBox [0 0 116 116]", "1 0 0 rg 0 0 116 116 re f"),
    ])
}

#[test]
fn dimension_captions_leave_a_gap_only_when_crossing_the_line() {
    let image = |flags: &str| {
        FastPdf::open(dimension("", flags, "(20 mm)"))
            .unwrap()
            .render_fit(0, 240)
            .unwrap()
    };
    let plain = image("");
    assert!(plain.rgba == image("/Cap false /CO [30 5]").rgba);
    let inline = image("/Cap true");
    let top = image("/Cap true /CP /Top");
    let offset = image("/Cap true /CO [22 -16]");
    let blue = [0, 0, 255, 255];
    let ink = |r: &Raster, x: std::ops::Range<usize>, y: std::ops::Range<usize>| {
        r.rgba
            .chunks_exact(4)
            .enumerate()
            .filter(|(i, p)| {
                x.contains(&(i % 240))
                    && y.contains(&(i / 240))
                    && p[0] < 150
                    && p[1] < 150
                    && p[2] == 255
            })
            .count()
    };
    assert_eq!(ink(&plain, 80..160, 122..155), 0);
    assert!(ink(&top, 80..160, 122..155) > 90);
    assert!(ink(&offset, 130..197, 176..207) > 90);
    assert!(ink(&inline, 85..155, 149..158) > 35);
    assert!(ink(&inline, 95..145, 159..161) < 75);
    for im in [&plain, &top, &offset] {
        assert_eq!(ink(im, 95..145, 159..161), 100);
    }
    assert_eq!(pixel(&inline, 45, 159), blue);
    assert_eq!(pixel(&inline, 205, 159), blue);
}

#[test]
fn caption_tracks_the_leaders_and_rotated_offset_without_changing_author_art() {
    let flags = "/Cap true /CP /Top /LL 16 /LLO 4 /CO [12 6] /CA .5 /LE [/ClosedArrow /Butt]";
    let pdf = dimension("/Rotate 90", flags, "(15 cm)");
    let a = FastPdf::open(pdf.clone())
        .unwrap()
        .render_fit(0, 240)
        .unwrap();
    let b = crate::StreamingPdf::from_bytes(pdf)
        .unwrap()
        .render_fit(0, 240)
        .unwrap();
    assert!(a.rgba == b.rgba);
    // Rotating clockwise maps the top caption to the right of the shaft.
    let ink = a
        .rgba
        .chunks_exact(4)
        .enumerate()
        .filter(|(i, p)| {
            (134..164).contains(&(i % 240)) && (113..175).contains(&(i / 240)) && p[0] < 220
        })
        .count();
    assert!(ink > 95, "{ink}");
    assert!(a
        .rgba
        .chunks_exact(4)
        .all(|p| p[0] >= 126 && p[0] == p[1] && p[2] == 255));
    let ap = dimension("", "/Cap true /AP << /N 5 0 R >>", "(15 cm)");
    let r = FastPdf::open(ap).unwrap().render_fit(0, 240).unwrap();
    assert_eq!(pixel(&r, 120, 160), [255, 0, 0, 255]);
}

#[cfg(feature = "wasm")]
#[test]
fn only_visible_generated_line_captions_enter_the_text_layer() {
    for (style, visible) in [
        ("/Cap true", true),
        ("/Cap true /CP /Top", true),
        ("/Cap false", false),
        ("/Cap true /F 2", false),
        ("/Cap true /AP << /N 5 0 R >>", false),
    ] {
        let bytes = dimension("", style, "<FEFF003200300020006D006D>");
        let text = crate::wasm::WasmDoc::open(&bytes).unwrap().page_text(0);
        assert_eq!(text.contains("20 mm"), visible, "{style} {text}");
    }
}
