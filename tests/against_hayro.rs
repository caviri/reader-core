//! Each accelerated path against the page it must not take.
//!
//! Every fast path in `pdf_fast` stands in for `hayro::render` on the pages it
//! accepts. These tests hold one page a path is for beside one that differs
//! by a single thing the path does not draw — a clip, a triangle, a gap, an
//! image, a rectangle in the wrong form — and check that the first is taken
//! and the second is handed back with that thing still in the picture.

use std::sync::Arc;

#[path = "../examples/support/mod.rs"]
mod support;
use hayro::hayro_syntax::Pdf;
use hayro::RenderCache;
use reader_core::pdf_fast::FastSessionCache;
use reader_core::{FastPdf, Raster, RenderPath};

// ---------------------------------------------------------------------------
// A PDF, written by hand
// ---------------------------------------------------------------------------

/// A stream object: its dictionary entries, then its bytes.
fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

/// A one-page document. Object 1 is the catalogue, 2 the page tree, 3 the
/// page and 4 its content; `extra` are objects 5 onwards.
fn one_page(media: (u32, u32), resources: &str, content: &str, extra: Vec<Vec<u8>>) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] /Resources {resources} /Contents 4 0 R >>",
            media.0, media.1
        )
        .into_bytes(),
        stream("", content.as_bytes()),
    ];
    objects.extend(extra);
    document(objects)
}

fn document(objects: Vec<Vec<u8>>) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

// ---------------------------------------------------------------------------
// Drawing it twice
// ---------------------------------------------------------------------------

struct Drawn {
    raster: Raster,
    path: Option<RenderPath>,
}

impl Drawn {
    /// The pixel at a point given in page space, origin bottom-left.
    fn at(&self, page: (f64, f64), media: (u32, u32)) -> [u8; 3] {
        let x = (page.0 * f64::from(self.raster.width) / f64::from(media.0)) as u32;
        let y = (page.1 * f64::from(self.raster.height) / f64::from(media.1)) as u32;
        let row = self.raster.height - 1 - y.min(self.raster.height - 1);
        let i = ((row * self.raster.width + x.min(self.raster.width - 1)) * 4) as usize;
        [
            self.raster.rgba[i],
            self.raster.rgba[i + 1],
            self.raster.rgba[i + 2],
        ]
    }
}

fn draw(pdf: &[u8], side: u32) -> Drawn {
    let doc = FastPdf::open(pdf.to_vec()).expect("the engine opens the document");
    let mut session = FastSessionCache::new();
    let raster = doc
        .render_fit_with_session(0, side, &mut session)
        .expect("the engine renders the page");
    Drawn {
        raster,
        path: session.last_path(),
    }
}

/// The same page from stock `hayro`, fitted at the same scale.
fn hayro_reference(pdf: &[u8], width: u32, height: u32) -> Vec<u8> {
    let doc = Pdf::new(Arc::new(pdf.to_vec())).expect("hayro opens the document");
    let pages = doc.pages();
    let page = pages.first().expect("page one");
    support::render(page, &RenderCache::new(), width, height)
        .data_as_u8_slice()
        .to_vec()
}

/// Percentage of pixels that differ from `hayro`'s by more than 48 levels in
/// some channel. Antialiasing along an edge stays under that.
fn off_from_hayro(pdf: &[u8], drawn: &Drawn) -> f64 {
    let reference = hayro_reference(pdf, drawn.raster.width, drawn.raster.height);
    assert_eq!(
        reference.len(),
        drawn.raster.rgba.len(),
        "same size as hayro"
    );
    let different = drawn
        .raster
        .rgba
        .chunks_exact(4)
        .zip(reference.chunks_exact(4))
        .filter(|(a, b)| (0..3).any(|c| (i32::from(a[c]) - i32::from(b[c])).abs() > 48))
        .count();
    different as f64 * 100.0 / (drawn.raster.rgba.len() / 4) as f64
}

fn assert_near(got: [u8; 3], want: [u8; 3], what: &str) {
    let close = (0..3).all(|c| (i32::from(got[c]) - i32::from(want[c])).abs() <= 14);
    assert!(close, "{what}: got {got:?}, wanted about {want:?}");
}

const WHITE: [u8; 3] = [255, 255, 255];
const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];
const YELLOW: [u8; 3] = [255, 255, 0];
const GREEN: [u8; 3] = [0, 153, 0];

// ---------------------------------------------------------------------------
// Function shadings
// ---------------------------------------------------------------------------

const SQUARE: (u32, u32) = (200, 200);

/// A Type 4 function shading that is red everywhere, as objects 5 and 6.
fn red_function_shading() -> Vec<Vec<u8>> {
    vec![
        b"<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 200 0 200] /Function 6 0 R >>"
            .to_vec(),
        stream(
            "/FunctionType 4 /Domain [0 200 0 200] /Range [0 1 0 1 0 1]",
            b"{ pop pop 1 0 0 }",
        ),
    ]
}

#[test]
fn a_page_that_is_only_a_function_shading_is_compiled() {
    let pdf = one_page(
        SQUARE,
        "<< /Shading << /Sh 5 0 R >> >>",
        "/Sh sh",
        red_function_shading(),
    );
    let drawn = draw(&pdf, 400);
    assert_eq!(drawn.path, Some(RenderPath::PsShading));
    assert_near(
        drawn.at((100.0, 100.0), SQUARE),
        RED,
        "the middle of the page",
    );
    assert_near(drawn.at((10.0, 10.0), SQUARE), RED, "a corner of the page");
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn a_clipped_function_shading_stays_inside_its_clip() {
    let pdf = one_page(
        SQUARE,
        "<< /Shading << /Sh 5 0 R >> >>",
        "q 50 50 100 100 re W n /Sh sh Q",
        red_function_shading(),
    );
    let drawn = draw(&pdf, 400);
    assert_eq!(drawn.path, Some(RenderPath::PsShading));
    for (p, colour) in [(49.75, WHITE), (50.25, RED), (149.75, RED), (150.25, WHITE)] {
        assert_eq!(drawn.at((p, 100.), SQUARE), colour, "x = {p}");
        assert_eq!(drawn.at((100., p), SQUARE), colour, "y = {p}");
    }
    assert_near(drawn.at((100.0, 100.0), SQUARE), RED, "inside the clip");
    assert_near(drawn.at((10.0, 10.0), SQUARE), WHITE, "outside the clip");
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn a_function_the_compiler_refuses_is_not_a_broken_page() {
    let mut objects = red_function_shading();
    objects[1] = stream(
        "/FunctionType 4 /Domain [0 200 0 200] /Range [0 1 0 1 0 1]",
        b"{ pop pop 1 0 0 frobnicate }",
    );
    let pdf = one_page(SQUARE, "<< /Shading << /Sh 5 0 R >> >>", "/Sh sh", objects);
    let doc = FastPdf::open(pdf).unwrap();
    let mut session = FastSessionCache::new();
    assert!(doc.render_fit_with_session(0, 200, &mut session).is_ok());
    assert_ne!(session.last_path(), Some(RenderPath::PsShading));
}

/// A comment is white space wherever white space may go, which includes the
/// middle of a reference. In a small file or a large one, the page gets what
/// the reference names.
#[test]
fn a_comment_inside_a_reference_does_not_lose_what_it_refers_to() {
    for padding in [0usize, 5 * 1024 * 1024] {
        let mut objects = red_function_shading();
        objects.push(stream("", &b"A".repeat(padding)));
        let pdf = one_page(
            SQUARE,
            "<< /Shading << /Sh 5 0 %a note\n R >> >>",
            "/Sh sh",
            objects,
        );
        let drawn = draw(&pdf, 200);
        assert_near(
            drawn.at((100.0, 100.0), SQUARE),
            RED,
            "the shading behind a commented reference",
        );
    }
}

// ---------------------------------------------------------------------------
// Nested tiling patterns
// ---------------------------------------------------------------------------

const SHEET: (u32, u32) = (400, 400);

/// A green page filled with a pattern of patterns, four levels deep. Cells
/// are 200, 100, 50 and 25 points across, so at one pixel a point every level
/// is drawn in full and nothing is averaged. `leaf` is the innermost cell.
fn nested_pattern(leaf: &str) -> Vec<u8> {
    let level = |matrix: &str, child: Option<(&str, u32)>, content: String| {
        let resources = match child {
            Some((name, id)) => format!("/Resources << /Pattern << /{name} {id} 0 R >> >>"),
            None => String::new(),
        };
        stream(
            &format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 100 100] \
                 /XStep 100 /YStep 100 /Matrix [{matrix}] {resources}"
            ),
            content.as_bytes(),
        )
    };
    let filled_with =
        |name: &str, piece: &str| format!("/Pattern cs /{name} scn 0 0 100 100 re f {piece}");
    one_page(
        SHEET,
        "<< /Pattern << /P0 5 0 R >> >>",
        "0 0.6 0 rg 0 0 400 400 re f /Pattern cs /P0 scn 0 0 400 400 re f",
        vec![
            level(
                "2 0 0 2 0 0",
                Some(("P1", 6)),
                filled_with("P1", "1 0 0 rg 10 10 30 30 re f"),
            ),
            level(
                "0.5 0 0 0.5 0 0",
                Some(("P2", 7)),
                filled_with("P2", "0 0 1 rg 60 10 30 30 re f"),
            ),
            level(
                "0.5 0 0 0.5 0 0",
                Some(("P3", 8)),
                filled_with("P3", "0 0 0 rg 10 60 30 30 re f"),
            ),
            level("0.5 0 0 0.5 0 0", None, leaf.to_string()),
        ],
    )
}

/// A point that only the innermost cell paints, in the part of that cell
/// `x` and `y` name (in the cell's own 0..100 units).
fn in_leaf_cell(x: f64, y: f64) -> (f64, f64) {
    (125.0 + x * 0.25, 125.0 + y * 0.25)
}

#[test]
fn a_pattern_of_rectangles_is_sampled() {
    let pdf = nested_pattern("1 1 0 rg 0 0 100 100 re f 0 0 1 rg 50 50 40 40 re f");
    let drawn = draw(&pdf, 400);
    assert_eq!(drawn.path, Some(RenderPath::NestedTiling));
    assert_near(
        drawn.at((50.0, 50.0), SHEET),
        RED,
        "the outermost cell's own piece",
    );
    assert_near(
        drawn.at(in_leaf_cell(20.0, 20.0), SHEET),
        YELLOW,
        "the leaf's ground",
    );
    assert_near(
        drawn.at(in_leaf_cell(70.0, 70.0), SHEET),
        BLUE,
        "the leaf's square",
    );
}

#[test]
fn a_rectangle_written_as_four_corners_is_still_a_rectangle() {
    let pdf = nested_pattern(
        "/DeviceRGB cs 1 1 0 sc 0 100 m 0 0 l 100 0 l 100 100 l h f \
         0 0 1 rg 90 50 m 50 50 l 50 90 l 90 90 l f",
    );
    let drawn = draw(&pdf, 400);
    assert_eq!(drawn.path, Some(RenderPath::NestedTiling));
    assert_near(
        drawn.at(in_leaf_cell(20.0, 20.0), SHEET),
        YELLOW,
        "the leaf's ground",
    );
    assert_near(
        drawn.at(in_leaf_cell(70.0, 70.0), SHEET),
        BLUE,
        "the leaf's square",
    );
}

#[test]
fn a_diamond_in_a_pattern_is_not_drawn_as_its_bounding_box() {
    let pdf =
        nested_pattern("1 1 0 rg 0 0 100 100 re f 0 0 1 rg 70 50 m 90 70 l 70 90 l 50 70 l h f");
    let drawn = draw(&pdf, 400);
    assert_eq!(drawn.path, Some(RenderPath::NestedTiling));
    assert_near(
        drawn.at(in_leaf_cell(70.0, 70.0), SHEET),
        BLUE,
        "inside the diamond",
    );
    assert_near(
        drawn.at(in_leaf_cell(86.0, 86.0), SHEET),
        YELLOW,
        "inside its bounding box and outside the diamond",
    );
}

#[test]
fn a_cell_keeps_curves_open_subpaths_and_both_fill_rules() {
    // Two open paths describe the corners of a leaf, followed by a
    // rectangular cutout. The curved path is deliberately not a circle.
    for (op, cutout) in [("f*", "60 60 20 20 re"), ("f", "80 60 -20 20 re")] {
        let pdf = nested_pattern(&format!(
            "1 1 0 rg 0 0 100 100 re f 0 0 1 rg \
             10 10 10 20 re 25 40 m 5 55 l 20 75 l \
             40 40 m 65 30 95 30 95 55 c 95 95 72 95 v 40 95 40 70 y \
             {cutout} {op}"
        ));
        let drawn = draw(&pdf, 400);
        assert_eq!(drawn.path, Some(RenderPath::NestedTiling));
        let at = |x, y| drawn.at(in_leaf_cell(x, y), SHEET);
        assert_near(at(70., 70.), YELLOW, "cutout in the leaf");
        assert_near(at(50., 64.), BLUE, "filled leaf");
        assert_near(at(40., 92.), YELLOW, "outside the curved edge");
        assert_near(at(14., 55.), BLUE, "implicitly closed triangle");
        assert!(
            off_from_hayro(&pdf, &drawn) < 2.,
            "the contours match at all four levels"
        );
    }
}

#[test]
fn a_pattern_with_gaps_shows_what_is_behind_it() {
    let pdf = nested_pattern("0 0 1 rg 50 50 40 40 re f");
    let drawn = draw(&pdf, 400);
    assert_eq!(drawn.path, Some(RenderPath::NestedTiling));
    assert_near(
        drawn.at(in_leaf_cell(70.0, 70.0), SHEET),
        BLUE,
        "the leaf's square",
    );
    assert_near(
        drawn.at(in_leaf_cell(20.0, 20.0), SHEET),
        GREEN,
        "where no level paints, the page beneath",
    );
}

#[test]
fn clipping_inside_a_nested_pattern_still_reaches_the_general_renderer() {
    let pdf =
        nested_pattern("1 1 0 rg 0 0 100 100 re f 50 50 40 40 re W n 0 0 1 rg 0 0 100 100 re f");
    let drawn = draw(&pdf, 400);
    assert_ne!(drawn.path, Some(RenderPath::NestedTiling));
    assert_near(drawn.at(in_leaf_cell(70., 70.), SHEET), BLUE, "inside");
    assert_near(drawn.at(in_leaf_cell(20., 20.), SHEET), YELLOW, "outside");
}

#[test]
fn a_magnified_pattern_keeps_its_form_origin_and_scale() {
    // Each child is one third the size of its parent. In the form the
    // final motif has a period of 20, despite a root matrix too large
    // for a decimal parser that accumulates the mantissa in a u64.
    let levels = 45;
    let scale = 3u128.pow(levels);
    let mut objects = vec![stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 120] /Matrix [2 0 0 1 52 36] \
         /Resources << /Pattern << /Weave 6 0 R >> >>",
        b"0.5 0 0 0.5 0 0 cm /Pattern cs /Weave scn 0 0 200 240 re f",
    )];
    for i in 0..=levels {
        let factor = if i == 0 {
            format!("{scale}.0")
        } else {
            "0.3333333333333333".to_string()
        };
        let (resources, content) = if i == levels {
            (
                "<< >>".to_string(),
                "1 1 0 rg -10 -10 20 20 re f 0 0 1 rg -7 -7 m 7 -7 l 0 7 l f",
            )
        } else {
            (
                format!("<< /Pattern << /Inner {} 0 R >> >>", 7 + i),
                "/Pattern cs /Inner scn -10 -10 20 20 re f",
            )
        };
        objects.push(stream(
            &format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 2 /BBox [-10 -10 10 10] \
                 /XStep 20 /YStep 20 /Matrix [{factor} 0 0 {factor} 0 0] /Resources {resources}"
            ),
            content.as_bytes(),
        ));
    }
    let pdf = one_page(
        (320, 256),
        "<< /XObject << /Fabric 5 0 R >> >>",
        "/Fabric Do",
        objects,
    );
    let drawn = draw(&pdf, 320);
    assert_eq!(drawn.path, Some(RenderPath::NestedTiling));
    for (x, y) in [(92., 56.), (132., 76.), (172., 96.)] {
        assert_near(drawn.at((x, y), (320, 256)), BLUE, "inside motif");
        assert_near(drawn.at((x + 14., y), (320, 256)), YELLOW, "outside motif");
    }
    assert_near(drawn.at((40., 76.), (320, 256)), WHITE, "outside form");
}

#[test]
fn a_minified_pattern_averages_only_the_visible_part_of_its_child() {
    // The leaf is half red and half blue. Its blue half is hidden under
    // an opaque green stripe in the parent. The stripes are too narrow to
    // resolve, but no amount of zooming out should reveal the covered blue.
    let mut levels = Vec::new();
    for i in 0..4 {
        let child = format!("/Pattern << /Fine {} 0 R >>", i + 6);
        let resources = if i == 3 { "" } else { &child };
        let matrix = if i == 0 {
            ".005 0 0 .005 0 0"
        } else {
            "1 0 0 1 0 0"
        };
        let content = match i {
            3 => "1 0 0 rg 0 0 10 20 re f 0 0 1 rg 10 0 10 20 re f",
            2 => "/Pattern cs /Fine scn 0 0 20 20 re f 0 1 0 rg 10 0 10 20 re f",
            _ => "/Pattern cs /Fine scn 0 0 20 20 re f",
        };
        levels.push(stream(
            &format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 20 20] \
                 /XStep 20 /YStep 20 /Matrix [{matrix}] /Resources << {resources} >>"
            ),
            content.as_bytes(),
        ));
    }
    let media = (120, 120);
    let pdf = one_page(
        media,
        "<< /Pattern << /Cloth 5 0 R >> >>",
        "/Pattern cs /Cloth scn 0 0 120 120 re f",
        levels,
    );
    let drawn = draw(&pdf, 120);
    assert_eq!(drawn.path, Some(RenderPath::NestedTiling));
    assert_near(drawn.at((45., 32.), media), [128, 128, 0], "stripe blend");
}

#[test]
fn equal_sized_pattern_cells_keep_their_ink_and_paint_opacity() {
    // Two coloured cells with identical dictionaries share the same
    // nested background. Paint one again at half opacity, alongside a
    // single sparse cell and a shallow repeating cell.
    let cell = |child: u32, step: u32, contents: &str| {
        let resources = if child == 0 {
            String::new()
        } else {
            format!("/Pattern << /Below {child} 0 R >>")
        };
        stream(
            &format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 20 20] \
                 /XStep {step} /YStep {step} /Resources << {resources} >>"
            ),
            contents.as_bytes(),
        )
    };
    let media = (160, 80);
    let pdf = one_page(
        media,
        "<< /Pattern << /R#23#20#2F 5 0 R /B 6 0 R /Sparse 10 0 R /Shallow 11 0 R >> \
         /ExtGState << /Half << /ca 0.5 >> >> >>",
        "/Pattern cs /R#23#20#2F scn 0 40 80 40 re f /B scn 80 40 80 40 re f \
         /Half gs /R#23#20#2F scn 40 0 40 40 re f /B scn 80 0 40 40 re f \
         /Sparse scn 0 0 40 40 re f /Shallow scn 120 0 40 40 re f",
        vec![
            cell(
                7,
                20,
                "/Pattern cs /Below scn 0 0 20 20 re f 1 0 0 rg 0 0 10 20 re f",
            ),
            cell(
                7,
                20,
                "/Pattern cs /Below scn 0 0 20 20 re f 0 0 1 rg 0 0 10 20 re f",
            ),
            cell(8, 20, "/Pattern cs /Below scn 0 0 20 20 re f"),
            cell(9, 20, "/Pattern cs /Below scn 0 0 20 20 re f"),
            cell(0, 20, "1 1 0 rg 0 0 20 20 re f"),
            cell(0, 5000, "0 0 1 rg 0 0 20 20 re f 1 0 0 rg 0 0 10 20 re f"),
            cell(0, 20, "0 0 1 rg 0 0 20 20 re f 1 0 0 rg 0 0 10 20 re f"),
        ],
    );
    let drawn = draw(&pdf, 320);
    assert_eq!(drawn.path, Some(RenderPath::NestedTiling));
    let at = |x, y| drawn.at((x, y), media);
    assert_near(at(5., 50.), RED, "escaped resource name");
    assert_near(at(85., 50.), BLUE, "same dictionary, different stream");
    assert_near(at(95., 50.), YELLOW, "shared background");
    for x in [5., 45., 125.] {
        assert_near(at(x, 10.), [255, 127, 127], "opacity after overlap");
    }
    assert_near(at(85., 10.), [127, 127, 255], "translucent blue");
    assert_near(at(25., 10.), WHITE, "transparent gap");
}

#[test]
fn a_sparse_pattern_keeps_vector_detail_and_both_clips() {
    // A hairline and a colour swatch, rotated a quarter-turn. Only the
    // second cell reaches the page. Space between cells is not image data.
    let pdf = one_page(
        (256, 256),
        "<< /Pattern << /Grid 5 0 R >> >>",
        "/Pattern cs /Grid scn 0 0 256 256 re 120 20 20 120 re f*",
        vec![stream(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [5 10 155 115] \
             /XStep 4000 /YStep -5000 /Matrix [0 1 -1 0 180 -4000] /Resources << >>",
            b"0 0 1 rg 25 0 20 150 re f 1 0 0 RG 1 w 80 0 m 80 150 l S",
        )],
    );
    let drawn = draw(&pdf, 512);
    let at = |x, y| drawn.at((x, y), (256, 256));
    assert_near(at(100., 80.), RED, "one-point rule");
    assert_near(at(100., 81.), WHITE, "next to the rule");
    assert_near(at(100., 30.), BLUE, "cell interior");
    assert_near(at(55., 30.), WHITE, "outside the cell box");
    assert_near(at(130., 30.), WHITE, "even-odd hole in the page path");
}

// ---------------------------------------------------------------------------
// Sub-pixel dashes
// ---------------------------------------------------------------------------

const DASHED_LINE: &str = "0 g [0.05 0.05] 0 d 40 w 0 100 m 200 100 l S";

/// A 2 x 2 red image, unfiltered, as object 5.
fn red_image() -> Vec<u8> {
    stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8",
        &[255, 0, 0].repeat(4),
    )
}

#[test]
fn dashes_finer_than_a_pixel_become_their_duty_cycle() {
    let pdf = one_page(SQUARE, "<< >>", DASHED_LINE, Vec::new());
    let drawn = draw(&pdf, 400);
    assert_eq!(drawn.path, Some(RenderPath::FastVector));
    assert_near(
        drawn.at((100.0, 100.0), SQUARE),
        [128, 128, 128],
        "half ink, half paper",
    );
    assert_near(drawn.at((100.0, 20.0), SQUARE), WHITE, "off the line");
}

#[test]
fn fine_dashes_beside_an_image_keep_the_image() {
    let pdf = one_page(
        SQUARE,
        "<< /XObject << /Im 5 0 R >> >>",
        &format!("q 60 0 0 60 10 10 cm /Im Do Q {DASHED_LINE}"),
        vec![red_image()],
    );
    let drawn = draw(&pdf, 400);
    assert_ne!(drawn.path, Some(RenderPath::FastVector));
    assert_near(drawn.at((40.0, 40.0), SQUARE), RED, "the image");
}

// Subdividing a segment, retracing an outline and splitting a content stream
// are useful controls: they exercise different code paths for the same ink.
#[test]
fn subdividing_an_edge_preserves_paint_order() {
    let draw_square = |edge: &str| {
        let ops = format!(
            "1 0 0 rg 20 20 m {edge} 180 20 l 180 180 l 20 180 l f
             0 0 1 rg 50 50 100 100 re f"
        );
        draw(&one_page(SQUARE, "<< >>", &ops, vec![]), 200)
    };
    let short = draw_square("");
    let long = draw_square(&"100 20 l\n".repeat(40_000));
    assert_eq!(long.path, Some(RenderPath::FastVector));
    for image in [short, long] {
        assert_near(image.at((30., 30.), SQUARE), RED, "first paint");
        assert_near(image.at((90., 90.), SQUARE), BLUE, "overprint");
        assert_near(image.at((10., 10.), SQUARE), WHITE, "outside");
    }
}

#[test]
fn winding_is_evaluated_before_averaging_coverage() {
    // Repeating this contour leaves a quarter of a pixel of ink for nonzero
    // winding. An even number of copies leaves none for the even-odd rule.
    let contours = "10 99.125 180 .25 re\n".repeat(40_000);
    for (op, gray) in [("f", 191), ("f*", 255)] {
        let content = format!("{contours} {op}");
        let drawn = draw(&one_page(SQUARE, "<< >>", &content, vec![]), 200);
        assert_eq!(drawn.path, Some(RenderPath::FastVector));
        assert_near(drawn.at((80., 99.), SQUARE), [gray; 3], op);
        assert_near(drawn.at((80., 98.), SQUARE), WHITE, "adjacent row");
    }
}

#[test]
fn dense_and_short_streams_agree_on_strokes_and_graphics_state() {
    let content = "q 1 0 0 1 20 20 cm 0 0 130 140 re W n
        0 0 1 RG 12 w [20 20] 5 d 0 40 m 0 40 80 40 v 160 40 160 40 y S
        [] 0 d 1 J 1 0 0 RG 20 w 50 100 m 50 100 l S
        2 J 90 100 m 90 100 l S Q 0 .6 0 rg 155 150 30 30 re f";
    let plain = draw(&one_page(SQUARE, "<< >>", content, vec![]), 200);
    let padded = format!("{}{content}", "% empty\n".repeat(4 * 1024 * 1024));
    let dense = draw(&one_page(SQUARE, "<< >>", &padded, vec![]), 200);
    for image in [&plain, &dense] {
        assert_near(image.at((27., 60.), SQUARE), BLUE, "dash");
        assert_near(image.at((45., 60.), SQUARE), WHITE, "gap");
        assert_near(image.at((151., 60.), SQUARE), WHITE, "clip");
        assert_near(image.at((170., 165.), SQUARE), GREEN, "restored state");
    }
    for image in [&plain, &dense] {
        assert_near(image.at((70., 120.), SQUARE), RED, "round cap");
        assert_near(image.at((110., 120.), SQUARE), WHITE, "square cap");
    }
}

#[test]
fn only_round_caps_paint_zero_length_contours() {
    let data = "1 0 0 RG 12 w 2 J
        20 60 m 20 60 l 60 60 m 110 60 l 140 60 m 140 60 l S
        1 J 20 110 m h 60 110 m 60 110 60 110 60 110 c
        110 110 m 110 110 l 110 110 l 150 110 m S";
    let drawn = draw(&one_page(SQUARE, "<< >>", data, vec![]), 400);
    for p in [(20., 60.), (140., 60.), (150., 110.)] {
        assert_near(drawn.at(p, SQUARE), WHITE, "empty contour");
    }
    for p in [(56., 60.), (20., 110.), (60., 110.), (110., 110.)] {
        assert_near(drawn.at(p, SQUARE), RED, "visible cap");
    }
}

#[test]
fn a_clip_takes_effect_after_the_current_paint() {
    for op in ["W S", "W* s", "W B"] {
        let data = format!(
            "q 0 0 1 RG 12 w 40 40 100 100 re {op}
             1 0 0 rg 0 0 200 200 re f Q 0 .6 0 rg 165 10 20 20 re f"
        );
        let drawn = draw(&one_page(SQUARE, "<< >>", &data, vec![]), 200);
        assert_near(drawn.at((38., 80.), SQUARE), BLUE, "outside half of stroke");
        assert_near(drawn.at((45., 80.), SQUARE), RED, "inside clip");
        assert_near(drawn.at((25., 80.), SQUARE), WHITE, "outside clip");
        assert_near(drawn.at((175., 20.), SQUARE), GREEN, "restored clip");
    }
}

#[test]
fn an_invisible_layer_stays_invisible_after_a_long_path() {
    let ops = format!(
        "{} f /OC /Hidden BDC 1 0 0 rg 20 20 120 120 re f EMC
         0 0 1 rg 155 40 15 100 re f",
        "1 1 2 2 re\n".repeat(10_001)
    );
    let pdf = document(vec![
        b"<< /Type /Catalog /Pages 2 0 R /OCProperties
             << /OCGs [5 0 R] /D << /BaseState /ON /OFF [5 0 R] >> >> >>"
            .to_vec(),
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R
             /Resources << /Properties << /Hidden 5 0 R >> >> >>"
            .to_vec(),
        stream("", ops.as_bytes()),
        b"<< /Type /OCG /Name (Corrections) >>".to_vec(),
    ]);
    let drawn = draw(&pdf, 400);
    assert_near(drawn.at((80., 90.), SQUARE), WHITE, "hidden layer");
    assert_near(drawn.at((160., 90.), SQUARE), BLUE, "after the layer");
}

#[cfg(not(target_arch = "wasm32"))]
fn draw_extracted(data: &[u8], name: &str) -> Raster {
    let path = std::env::temp_dir().join(format!("reader-{name}-{}.pdf", std::process::id()));
    std::fs::write(&path, data).unwrap();
    let mut stream = reader_core::StreamingPdf::open(&path).unwrap();
    let result = stream.render_fit(0, 400);
    drop(stream);
    std::fs::remove_file(path).unwrap();
    result.unwrap()
}

#[test]
fn inherited_layer_definitions_apply_at_every_scale() {
    let pdf = document(vec![
        b"<< /Type /Catalog /Pages 3 0 R /OCProperties
             << /OCGs [5 0 R] /D << /OFF [5 0 R] >> >> >>"
            .to_vec(),
        stream(
            "",
            b"/OC /Note BDC 1 0 0 rg 0 0 150 200 re f EMC
                     0 0 1 rg 150 0 50 200 re f",
        ),
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 200 200]
             /Resources << /Properties << /Note 5 0 R >> >> >>"
            .to_vec(),
        b"<< /Type /Page /Parent 3 0 R /Contents 2 0 R >>".to_vec(),
        b"<< /Type /OCG /Name (Annotations) >>".to_vec(),
    ]);
    for side in [100, 400, 800] {
        let drawn = draw(&pdf, side);
        assert_near(drawn.at((80., 90.), SQUARE), WHITE, "hidden correction");
        assert_near(drawn.at((180., 90.), SQUARE), BLUE, "page contents");
        #[cfg(not(target_arch = "wasm32"))]
        if side == 400 {
            assert!(draw_extracted(&pdf, "inherited").rgba == drawn.raster.rgba);
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn extracting_one_page_preserves_the_catalogs_layer_defaults() {
    // Source object 2 is an ordinary resource. Only the newly assembled
    // document uses that number for the page tree.
    let pdf = document(vec![
        b"<< /Type /Catalog /Pages 3 0 R /OCPr#6Fperties 7 0 R >>".to_vec(),
        b"<< /Type /OCG /Name (Labels) >>".to_vec(),
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 200 200] >>".to_vec(),
        b"<< /Type /Page /Parent 3 0 R /Contents 5 0 R
             /Resources << /Properties << /Labels 2 0 R /Notes 6 0 R /Both 10 0 R >> >> >>"
            .to_vec(),
        stream(
            "",
            b"/OC /Labels BDC 0 0 1 rg 10 20 40 160 re f EMC
                     /OC /Notes BDC 1 0 0 rg 80 20 40 160 re f EMC
                     /OC /Both BDC 0 1 0 rg 150 20 40 160 re f EMC",
        ),
        b"<< /Type /OCG /Name (Notes) >>".to_vec(),
        b"<< /OCGs [2 0 R 6 0 R 11 0 R] /D 8 0 R >>".to_vec(),
        b"<< /BaseState 12 0 R /ON 9 0 R >>".to_vec(),
        b"[2 0 R]".to_vec(),
        b"<< /Type /OCMD /OCGs [2 0 R 6 0 R] /P /AllOn >>".to_vec(),
        b"<< /Type /OCG /Name (Unused on this page) >>".to_vec(),
        b"/O#46F".to_vec(),
    ]);
    let expected = draw(&pdf, 400);
    assert_near(expected.at((30., 80.), SQUARE), BLUE, "visible labels");
    assert_near(expected.at((100., 80.), SQUARE), WHITE, "hidden notes");
    assert_near(expected.at((170., 80.), SQUARE), WHITE, "membership policy");
    assert!(draw_extracted(&pdf, "layers").rgba == expected.raster.rgba);
}

#[test]
fn mixed_content_streams_carry_operands_paths_and_cancellation() {
    use flate2::{write::ZlibEncoder, Compression};
    use std::io::Write;

    // Stored DEFLATE blocks force a streaming read without an enormous
    // test file. Split a number at a window edge and an operand list and
    // a contour across streams. A late image is painted where it stands,
    // and late outlined text requires a full retry.
    let mut data = vec![b' '; 3 * 256 * 1024 - 1];
    data.extend_from_slice(b"40.5 40 l 140 140 l 40 140 l");
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::none());
    encoder.write_all(&data).unwrap();
    let compressed = encoder.finish().unwrap();
    for (filter, with_image, retried) in [
        ("/Filter [/FlateDecode]", false, false),
        ("/Filter [/FlateDecode] /DecodeParms [null]", false, false),
        (
            "/Filter /FlateDecode /DecodeParms << /Predictor 1 >>",
            false,
            false,
        ),
        ("/Filter /FlateDecode /DecodeParms << >>", true, false),
        ("/Filter /FlateDecode /DecodeParms << >>", true, true),
    ] {
        let mut last = String::from("h f Q 0 .6 0 rg 155 115 20 20 re f");
        if with_image {
            last.push_str(" q 20 0 0 20 155 50 cm /Im Do Q");
        }
        if retried {
            last.push_str(" q BT 1 Tr ET Q");
        }
        let pdf = document(vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200]
                 /Resources << /XObject << /Im 8 0 R >> >>
                 /Contents [4 0 R 5 0 R 6 0 R 7 0 R] >>"
                .to_vec(),
            stream("", b"q 0 0"),
            stream("", b"1 rg 40 40 m"),
            stream(filter, &compressed),
            stream("", last.as_bytes()),
            red_image(),
        ]);
        let drawn = draw(&pdf, 400);
        assert_eq!(
            drawn.path == Some(RenderPath::MassiveFlate),
            !retried,
            "{filter}"
        );
        assert_near(drawn.at((70., 110.), SQUARE), BLUE, "open contour");
        assert_near(drawn.at((160., 120.), SQUARE), GREEN, "restored fill");
        assert_near(
            drawn.at((160., 60.), SQUARE),
            if with_image { RED } else { WHITE },
            "late image",
        );
    }
}

#[test]
fn harmless_state_changes_do_not_erase_tiny_labels() {
    use std::fmt::Write;
    let render = |size: &str, scale: &str, gap: &str| {
        let mut content = format!("BT /Map {size} Tf ET\n");
        for y in 0..18 {
            for x in 0..72 {
                let (u, v) = (60.01 + x as f64 / 18., 60.01 + y as f64 / 18.);
                writeln!(content, "BT {scale} 0 0 {scale} {u} {v} Tm (M) Tj ET {gap}").unwrap();
            }
        }
        // Cover just the middle of the text run. The next label is clipped
        // out and must stay invisible when Q restores the outer clip.
        content.push_str(
            "1 0 0 rg 61 60 2 1 re f q 1 1 1 1 re W n
            0 g BT /Map .45 Tf 61 60 Td (M) Tj ET Q",
        );
        draw(
            &one_page(
                SQUARE,
                "<< /Font << /Map 5 0 R >> >>",
                &content,
                vec![b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()],
            ),
            200,
        )
    };
    let baseline = render(".05", "1", "");
    assert!(baseline.at((60., 60.), SQUARE)[0] < 225);
    assert_eq!(baseline.at((61., 60.), SQUARE), RED);
    for gap in ["1 w", "0 g", "q Q", "0 0 m n"] {
        let other = render("5", ".01", gap);
        assert!(baseline.raster.rgba == other.raster.rgba, "{gap}");
    }
}

#[test]
fn cached_label_ink_matches_interpreted_text_with_explicit_spacing() {
    use std::fmt::Write;
    let render = |show: &str| {
        let mut content = String::from("0 w 0 0 m 200 0 l S 0 0 1 rg BT /Map .38 Tf ET\n");
        for i in 0..150 {
            writeln!(content, "BT 1 .12 -.15 1 80.1 {i}.4 Tm {show} ET").unwrap();
        }
        draw(
            &one_page(
                SQUARE,
                "<< /Font << /Map 5 0 R >> >>",
                &content,
                vec![b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica
                          /Encoding /WinAnsiEncoding >>"
                    .to_vec()],
            ),
            200,
        )
    };
    let cached = render("[(AB) <4358> (YZAB)] TJ");
    let direct = render("[(AB) 0 (CXYZAB)] TJ");
    assert_eq!(cached.path, Some(RenderPath::FastVector));
    assert!(cached.at((80., 80.), SQUARE)[0] < 253, "small text has ink");
    for (a, b) in cached.raster.rgba.iter().zip(&direct.raster.rgba) {
        assert!(a.abs_diff(*b) <= 1, "glyph metrics changed coverage");
    }
}

#[test]
fn a_state_with_a_dash_is_not_reduced_to_its_line_width() {
    let pdf = one_page(
        SQUARE,
        "<< /ExtGState << /Style 5 0 R >> >>",
        &format!(
            "{} f /Style gs 1 0 0 RG 20 90 m 180 90 l S",
            "1 1 2 2 re\n".repeat(10_001)
        ),
        vec![b"<< /Type /ExtGState /D [[20 20] 0] /LW 8 /LC 1 >>".to_vec()],
    );
    let drawn = draw(&pdf, 400);
    assert_near(drawn.at((30., 90.), SQUARE), RED, "on");
    assert_near(drawn.at((50., 90.), SQUARE), WHITE, "gap from gs");
    assert_near(drawn.at((18., 90.), SQUARE), RED, "cap from gs");
}

#[test]
fn a_stroke_is_the_union_of_its_contours() {
    use std::fmt::Write;
    // Each family of lines covers 1/4 of the area. Their intersection
    // counts once, so (3/4)^2 of each interior pixel stays white.
    let mut lattice = String::new();
    for i in 0..400 {
        let p = 50.125 + f64::from(i) * 0.25;
        writeln!(lattice, "{p} 50 m {p} 150 l 150 {p} m 50 {p} l").unwrap();
    }
    for repeats in [1, 2, 32] {
        let ops = format!(
            "q 40 60 160 100 re W n .0625 w 0 0 1 RG {} S Q
             1 0 0 rg 90 90 20 20 re f",
            lattice.repeat(repeats)
        );
        let drawn = draw(&one_page(SQUARE, "<< >>", &ops, vec![]), 200);
        assert_near(drawn.at((130., 120.), SQUARE), [143, 143, 255], "crossing");
        assert_near(drawn.at((70., 52.), SQUARE), WHITE, "clip");
        assert_near(drawn.at((100., 100.), SQUARE), RED, "later fill");
    }
}

#[test]
fn a_local_stroke_mask_follows_the_pen_transform_and_clip() {
    // Both lines cross x = 78.5 in device space. The transformed width
    // is 1/4 pixel, even when the second line runs in reverse.
    let ops = "q 70 60 20 15 re W n 0 1 -.5 .25 80 50 cm
        .5 w 0 3 m 40 3 l 40 3 m 0 3 l S Q
        1 0 0 rg 77 80 4 4 re f";
    let drawn = draw(&one_page(SQUARE, "<< >>", ops, vec![]), 200);
    assert_near(drawn.at((78., 67.), SQUARE), [191; 3], "retraced stroke");
    assert_near(drawn.at((79., 67.), SQUARE), WHITE, "beside the stroke");
    assert_near(drawn.at((78., 55.), SQUARE), WHITE, "outside the clip");
    assert_near(drawn.at((78., 82.), SQUARE), RED, "later unmasked fill");
}

#[test]
fn a_positive_width_keeps_its_coverage_after_scaling() {
    // A quarter-pixel stroke through a pixel centre is one quarter ink.
    // Setting the width before a transform or restoring the default cap
    // must not turn it into a zero-width device hairline.
    for program in [
        ".25 w 20 50.5 m 180 50.5 l S",
        "1 J 0 J .25 w 20 50.5 m 180 50.5 l S",
        "1 w .25 0 0 .25 0 0 cm 80 202 m 720 202 l S",
        ".25 0 0 .25 0 0 cm 80 202 m 720 202 l S",
        ".25 w q 3 w Q 20 50.5 m 180 50.5 l S",
    ] {
        let drawn = draw(&one_page(SQUARE, "<< >>", program, vec![]), 200);
        assert_near(drawn.at((90., 50.), SQUARE), [191; 3], program);
    }
}

#[test]
fn dash_visibility_depends_on_the_transform_at_stroke_time() {
    for style in ["[1 1] 0 d", "[1 1] 0 % offset\n d", "[1 1] 0 d q [] 0 d Q"] {
        let ops = format!("{style} .1 0 0 .1 0 0 cm 20 w 100 300 m 1800 300 l S");
        let drawn = draw(&one_page(SQUARE, "<< >>", &ops, vec![]), 200);
        assert_eq!(drawn.path, Some(RenderPath::FastVector), "{style}");
        assert_near(drawn.at((90., 30.), SQUARE), [128; 3], "half ink");
    }
}

#[test]
fn device_hairlines_are_invariant_under_anisotropic_scaling() {
    // Both pairs have exactly the same geometry and dash lengths in pixels.
    let program = "0 w q 20 0 0 1 10 0 cm 0 40 m 8 40 l S
        [.5 .5] 0 d 0 120 m 8 120 l S Q
        10 80 m 170 80 l S [10 10] 0 d 10 160 m 170 160 l S";
    let drawn = draw(&one_page(SQUARE, "<< >>", program, vec![]), 200);
    for x in 10..170 {
        let at = |y| drawn.at((x as f64, y as f64), SQUARE)[0];
        assert!(at(40) < 200, "visible solid hairline");
        assert!(at(40).abs_diff(at(80)) < 3);
        assert!(at(120).abs_diff(at(160)) < 3);
    }
    assert!(drawn.at((12., 120.), SQUARE)[0] < 200);
    assert_near(drawn.at((24., 120.), SQUARE), WHITE, "hairline gap");
}

#[test]
fn zero_length_dashes_keep_the_cap_of_the_underlying_stroke() {
    let program = "8 w 2 J [0 14] 0 d 10 30 m 180 30 l S
        [0 .125] 0 d 10 60 m 180 60 l S
        [0 10 5 15] 0 d 10 90 m 180 90 l S
        1 J [0 14] 0 d 10 120 m 180 120 l S";
    let drawn = draw(&one_page(SQUARE, "<< >>", program, vec![]), 400);
    // ISO 32000-1 8.5.3.2 distinguishes dashes on an oriented path
    // from an entire subpath that degenerates to a point.
    for p in [(24., 30.), (70., 60.), (10., 90.), (40., 90.)] {
        assert_near(drawn.at(p, SQUARE), [0; 3], "zero-length square dash");
    }
    assert_near(drawn.at((31., 30.), SQUARE), WHITE, "gap");
    assert_near(drawn.at((22., 90.), SQUARE), [0; 3], "positive dash");
    assert_near(drawn.at((24., 120.), SQUARE), [0; 3], "round dash");
}

#[test]
fn repeated_fractional_coverage_leaves_the_page_opaque() {
    use std::fmt::Write;
    let mut ops = String::from("0 .55 .8 RG 5.3 w\n");
    for i in 0..40 {
        let (y0, y1) = (40. + 0.117 * i as f64, 110. - 0.02 * i as f64);
        writeln!(ops, "[.{} .456] 0 d 10 {y0} m 168 {y1} l S", i * 13 + 1).unwrap();
    }
    let drawn = draw(&one_page(SQUARE, "<< >>", &ops, vec![]), 200);
    let min_alpha = drawn.raster.rgba.chunks_exact(4).map(|p| p[3]).min();
    assert_eq!(min_alpha, Some(255));
}

#[test]
fn fine_dashes_include_cap_coverage_in_the_gap() {
    let ops = "8 w [.05 .05 .05] 0 d
        0 J 10 30 m 190 30 l S 1 J 10 90 m 190 90 l S 2 J 10 150 m 190 150 l S";
    let drawn = draw(&one_page(SQUARE, "<< >>", ops, vec![]), 400);
    assert_near(drawn.at((90., 30.), SQUARE), [128; 3], "butt caps");
    assert_near(drawn.at((90., 90.), SQUARE), [0; 3], "round caps");
    assert_near(drawn.at((90., 150.), SQUARE), [0; 3], "square caps");
}

#[test]
fn intersected_clips_reveal_earlier_fills_and_restore_the_outer_clip() {
    use std::fmt::Write;
    let mut content = String::from("q 10 10 150 180 re W n q 1 0 0 rg 0 0 200 200 re f\n");
    for margin in 20..60 {
        let size = 200 - 2 * margin;
        let rgb = if margin < 40 { "0 0 1" } else { "0 .6 0" };
        writeln!(
            content,
            "{margin} {margin} {size} {size} re W* n {rgb} rg
             200 0 m 200 200 l 0 200 l 0 0 l h f"
        )
        .unwrap();
    }
    content.push_str("Q 1 0 0 rg 140 105 60 14 re f Q 0 .6 0 rg 178 175 10 10 re f");
    let drawn = draw(&one_page(SQUARE, "<< >>", &content, vec![]), 200);
    assert_eq!(drawn.path, Some(RenderPath::FastVector));
    for (p, color) in [
        ((15., 95.), RED),
        ((30., 95.), BLUE),
        ((55., 95.), GREEN),
        ((150., 110.), RED),
        ((170., 110.), WHITE),
        ((180., 180.), GREEN),
    ] {
        assert_near(drawn.at(p, SQUARE), color, "cumulative clip");
    }
}

#[test]
fn subsequent_marks_use_the_surviving_clip_until_restore() {
    let content = format!(
        "q 15 20 165 160 re W n q {} 0 0 1 rg 0 95 200 20 re f
         Q 1 0 0 rg 0 50 200 10 re f Q 0 .6 0 rg 182 12 10 10 re f",
        "45 30 95 130 re 70 70 40 60 re W* n\n".repeat(64)
    );
    let drawn = draw(&one_page(SQUARE, "<< >>", &content, vec![]), 200);
    for (p, color) in [
        ((22., 100.), WHITE),
        ((50., 100.), BLUE),
        ((90., 100.), WHITE),
        ((22., 55.), RED),
        ((5., 55.), WHITE),
        ((185., 15.), GREEN),
    ] {
        assert_near(drawn.at(p, SQUARE), color, "surviving clip");
    }
}

#[test]
fn signed_rectangles_cancel_and_count_all_four_edges() {
    let rects = "12 20 120 8 re 132 20 -120 8 re\n".repeat(5_001);
    let ops = format!(
        "0 0 1 rg 0 0 200 200 re f 1 0 0 rg {rects} f
        {} f",
        "10 99.125 180 .25 re\n".repeat(10_001)
    );
    let drawn = draw(&one_page(SQUARE, "<< >>", &ops, vec![]), 200);
    assert_near(drawn.at((50., 24.), SQUARE), BLUE, "opposite directions");
    assert_near(
        drawn.at((80., 99.), SQUARE),
        [64, 0, 191],
        "quarter coverage",
    );
}

// ---------------------------------------------------------------------------
// Graphs of forms
// ---------------------------------------------------------------------------

const TILE: (u32, u32) = (100, 100);

/// A form holding four half-size copies of the form below it, five levels
/// down to a blue square: 1024 squares in a 32 x 32 grid. `extra` is appended
/// to the content of the third level, whose tiles are an eighth of the page.
fn form_graph(extra: &str) -> Vec<u8> {
    let quarters = "q 0.5 0 0 0.5 0 0 cm /F Do Q q 0.5 0 0 0.5 50 0 cm /F Do Q \
                    q 0.5 0 0 0.5 0 50 cm /F Do Q q 0.5 0 0 0.5 50 50 cm /F Do Q";
    let mut objects = vec![stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100]",
        b"0 0 1 rg 20 20 60 60 re f",
    )];
    for level in 1..=5u32 {
        let content = if level == 3 {
            format!("{quarters} {extra}")
        } else {
            quarters.to_string()
        };
        objects.push(stream(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Group << /S /Transparency /I true >> \
                 /Resources << /XObject << /F {} 0 R >> >>",
                4 + level
            ),
            content.as_bytes(),
        ));
    }
    one_page(TILE, "<< /XObject << /F 10 0 R >> >>", "q /F Do Q", objects)
}

#[test]
fn a_deep_graph_of_forms_is_baked() {
    let pdf = form_graph("");
    let drawn = draw(&pdf, 640);
    assert_eq!(drawn.path, Some(RenderPath::FormDag));
    // Each square's tile is 100/32 points; its square the middle three fifths.
    let tile = 100.0 / 32.0;
    assert_near(
        drawn.at((3.5 * tile, 5.5 * tile), TILE),
        BLUE,
        "the middle of a square",
    );
    assert_near(
        drawn.at((3.05 * tile, 5.5 * tile), TILE),
        WHITE,
        "the gap between two squares",
    );
}

#[test]
fn a_form_that_paints_beside_its_children_keeps_what_it_painted() {
    let pdf = form_graph("1 0 0 rg 0 0 100 12 re f");
    let drawn = draw(&pdf, 640);
    assert_ne!(drawn.path, Some(RenderPath::FormDag));
    // The strip runs along the foot of every third-level tile, over the
    // lower half of the first row of squares.
    let tile = 100.0 / 32.0;
    assert_near(drawn.at((1.5 * tile, 0.25 * tile), TILE), RED, "the strip");
    assert_near(
        drawn.at((1.5 * tile, 1.5 * tile), TILE),
        BLUE,
        "a square in the row above it",
    );
}

// ---------------------------------------------------------------------------
// The session device
// ---------------------------------------------------------------------------

const LEAF: (u32, u32) = (300, 300);

/// A 600 x 600 checkerboard of single pixels: the image that shows soonest
/// whether it was resampled or merely skipped through.
fn checkerboard() -> Vec<u8> {
    let mut data = Vec::with_capacity(600 * 600 * 3);
    for y in 0..600u32 {
        for x in 0..600u32 {
            let v = if (x + y) % 2 == 0 { 255 } else { 0 };
            data.extend_from_slice(&[v, v, v]);
        }
    }
    stream(
        "/Type /XObject /Subtype /Image /Width 600 /Height 600 /ColorSpace /DeviceRGB /BitsPerComponent 8",
        &data,
    )
}

#[test]
fn an_image_drawn_smaller_than_it_is_matches_hayro() {
    let pdf = one_page(
        LEAF,
        "<< /XObject << /Im 5 0 R >> >>",
        "q 200 0 0 200 50 50 cm /Im Do Q",
        vec![checkerboard()],
    );
    let drawn = draw(&pdf, 600);
    assert_eq!(drawn.path, Some(RenderPath::Device));
    assert!(
        off_from_hayro(&pdf, &drawn) < 0.5,
        "the device and hayro resample an image alike"
    );
}

/// Pages commonly share one resource dictionary. What it lists and this page
/// never names is another page's business.
#[test]
fn a_mask_the_page_never_uses_does_not_take_it_off_the_device() {
    let pdf = one_page(
        SQUARE,
        "<< /ExtGState << /GS 5 0 R >> >>",
        "0 0 1 rg 0 0 200 200 re f",
        vec![
            b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R >> >>".to_vec(),
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 200 200] \
                 /Group << /S /Transparency /CS /DeviceGray >>",
                b"0.5 g 0 0 200 200 re f",
            ),
        ],
    );
    let drawn = draw(&pdf, 600);
    assert_eq!(drawn.path, Some(RenderPath::Device));
    assert_near(drawn.at((100.0, 100.0), SQUARE), BLUE, "the unmasked fill");
}

#[test]
fn a_page_with_a_soft_mask_is_not_started_on_the_device() {
    let pdf = one_page(
        SQUARE,
        "<< /ExtGState << /GS 5 0 R >> >>",
        "/GS gs 0 0 1 rg 0 0 200 200 re f",
        vec![
            b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R >> >>".to_vec(),
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 200 200] \
                 /Group << /S /Transparency /CS /DeviceGray >>",
                b"0.5 g 0 0 200 200 re f",
            ),
        ],
    );
    let drawn = draw(&pdf, 600);
    assert_eq!(drawn.path, Some(RenderPath::Hayro));
    assert!(off_from_hayro(&pdf, &drawn) < 0.5);
}
