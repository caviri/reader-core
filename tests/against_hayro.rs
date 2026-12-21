//! Each accelerated path against the page it must not take.
//!
//! Every fast path in `pdf_fast` stands in for `hayro::render` on the pages it
//! accepts. These tests hold one page a path is for beside one that differs
//! by a single thing the path does not draw — a clip, a triangle, a gap, an
//! image, a rectangle in the wrong form — and check that the first is taken
//! and the second is handed back with that thing still in the picture.
//!
//! The last group is the pages too large to hand to `hayro` a mark at a
//! time. Those are painted here either way, so what is checked is that they
//! are painted as written: in order, with their dashes, curves, caps and
//! clips, and with overlapping paint counted once.

use std::sync::Arc;

use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::AlphaColor;
use hayro::{RenderCache, RenderSettings};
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

/// The same page from stock `hayro`, stretched to the same pixels.
fn hayro_reference(pdf: &[u8], width: u32, height: u32) -> Vec<u8> {
    let doc = Pdf::new(Arc::new(pdf.to_vec())).expect("hayro opens the document");
    let pages = doc.pages();
    let page = pages.first().expect("page one");
    let (wpt, hpt) = page.render_dimensions();
    let settings = RenderSettings {
        x_scale: width as f32 / wpt,
        y_scale: height as f32 / hpt,
        width: u16::try_from(width).ok(),
        height: u16::try_from(height).ok(),
        bg_color: AlphaColor::from_rgba8(0xFF, 0xFF, 0xFF, 0xFF),
    };
    let cache = RenderCache::new();
    hayro::render(page, &cache, &InterpreterSettings::default(), &settings)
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
    assert_ne!(drawn.path, Some(RenderPath::PsShading));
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
    assert_ne!(drawn.path, Some(RenderPath::NestedTiling));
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
fn a_pattern_with_gaps_shows_what_is_behind_it() {
    let pdf = nested_pattern("0 0 1 rg 50 50 40 40 re f");
    let drawn = draw(&pdf, 400);
    assert_ne!(drawn.path, Some(RenderPath::NestedTiling));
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

// ---------------------------------------------------------------------------
// Dense pages
// ---------------------------------------------------------------------------

/// A page is read as a dense one once its content passes thirty-two
/// megabytes. Here the operators are a handful and the rest is blank lines,
/// which is a dense page as far as anything deciding how to read it can tell.
fn dense_page(resources: &str, content: &str) -> Vec<u8> {
    let mut padded = String::with_capacity(content.len() + DENSE_BYTES + 1);
    padded.push_str(content);
    padded.extend(std::iter::repeat_n('\n', DENSE_BYTES + 1));
    one_page(SQUARE, resources, &padded, Vec::new())
}

const DENSE_BYTES: usize = 32 * 1024 * 1024;
const BLACK: [u8; 3] = [0, 0, 0];

/// Red squares six tenths of a point across, one to every point of a
/// 160-point field: at a pixel to the point, each covers 36 % of its pixel.
fn field_of_dots() -> String {
    let mut out = String::from("1 0 0 rg\n");
    for y in 20..180 {
        for x in 20..180 {
            out.push_str(&format!("{x}.2 {y}.2 .6 .6 re f\n"));
        }
    }
    out
}

#[test]
fn a_dot_written_before_a_shape_stays_under_it() {
    let content = format!("{}0 0 1 rg 100 20 80 160 re f\n", field_of_dots());
    let pdf = dense_page("<< >>", &content);
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(drawn.at((140.5, 100.5), SQUARE), BLUE, "under the square");
    assert_near(
        drawn.at((60.5, 100.5), SQUARE),
        [255, 163, 163],
        "the dots beside it",
    );
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn a_dot_written_after_a_shape_lies_on_it() {
    let content = format!("0 0 1 rg 100 20 80 160 re f\n{}", field_of_dots());
    let pdf = dense_page("<< >>", &content);
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(
        drawn.at((140.5, 100.5), SQUARE),
        [92, 0, 163],
        "the dots over the square",
    );
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn a_dense_page_keeps_its_dashes() {
    let pdf = dense_page("<< >>", "10 w [20 20] 0 d 20 100 m 180 100 l S\n");
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(drawn.at((30.0, 100.0), SQUARE), BLACK, "a dash");
    assert_near(drawn.at((50.0, 100.0), SQUARE), WHITE, "a gap");
    assert_near(drawn.at((70.0, 100.0), SQUARE), BLACK, "the next dash");
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn a_dense_page_keeps_curves_written_short() {
    // A lens: `v` takes its first control point from where the path is, `y`
    // its second from where the curve ends.
    let pdf = dense_page("<< >>", "50 100 m 100 200 150 100 v 100 0 50 100 y f\n");
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(drawn.at((100.0, 120.0), SQUARE), BLACK, "inside the lens");
    assert_near(drawn.at((100.0, 170.0), SQUARE), WHITE, "above the lens");
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn a_stroke_that_goes_nowhere_is_a_disc_under_round_caps_and_nothing_under_others() {
    let pdf = dense_page(
        "<< >>",
        "20 w 0 J 50 100 m 50 100 l S 1 J 100 100 m 100 100 l S 2 J 150 100 m 150 100 l S\n",
    );
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(drawn.at((50.0, 100.0), SQUARE), WHITE, "butt caps");
    assert_near(drawn.at((100.0, 100.0), SQUARE), BLACK, "round caps");
    assert_near(
        drawn.at((108.0, 108.0), SQUARE),
        WHITE,
        "past the disc, inside its square",
    );
    assert_near(drawn.at((150.0, 100.0), SQUARE), WHITE, "square caps");
}

#[test]
fn a_line_a_tenth_of_a_pixel_wide_is_a_tenth_as_dark() {
    let pdf = dense_page("<< >>", "0.1 w 20 100.5 m 180 100.5 l S\n");
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(
        drawn.at((100.0, 100.5), SQUARE),
        [229, 229, 229],
        "on the line",
    );
    assert_near(drawn.at((100.0, 103.5), SQUARE), WHITE, "beside the line");
}

#[test]
fn hairlines_crowded_into_a_pixel_each_lay_their_ink() {
    // Six hundred lines a fiftieth of a pixel wide, ten to the pixel, in one
    // stroke: a fifth of the band is ink. Widened to a pixel each and faded
    // to match, they would be one faint line's worth.
    let mut content = String::from("0.02 w\n");
    for i in 0..600 {
        let x = 70.05 + 0.1 * f64::from(i);
        content.push_str(&format!("{x:.2} 40 m {x:.2} 160 l\n"));
    }
    content.push_str("S\n");
    let pdf = dense_page("<< >>", &content);
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(
        drawn.at((100.5, 100.5), SQUARE),
        [204, 204, 204],
        "in the band",
    );
    assert_near(drawn.at((60.5, 100.5), SQUARE), WHITE, "beside the band");
    assert_near(drawn.at((100.5, 170.5), SQUARE), WHITE, "past its end");
}

#[test]
fn a_clip_on_a_dense_page_ends_with_the_state_that_set_it() {
    let pdf = dense_page(
        "<< >>",
        "q 50 50 100 100 re W n 1 0 0 rg 0 0 200 200 re f Q 0 0 1 rg 10 10 20 20 re f\n",
    );
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(drawn.at((100.0, 100.0), SQUARE), RED, "inside the clip");
    assert_near(drawn.at((170.0, 170.0), SQUARE), WHITE, "outside the clip");
    assert_near(drawn.at((20.0, 20.0), SQUARE), BLUE, "after the clip");
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn what_the_scanner_does_not_read_the_interpreter_draws() {
    // An extended graphics state is not on the scanner's list.
    let pdf = dense_page(
        "<< /ExtGState << /Half << /ca 0.5 >> >> >>",
        "/Half gs 1 0 0 rg 50 50 100 100 re f\n",
    );
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(
        drawn.at((100.0, 100.0), SQUARE),
        [255, 128, 128],
        "red at half strength",
    );
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn a_dense_page_with_an_image_is_handed_back_with_the_image() {
    let pdf = dense_page(
        "<< >>",
        "1 0 0 rg 20 20 60 60 re f q 50 0 0 50 100 100 cm \
         BI /W 1 /H 1 /CS /RGB /BPC 8 /F /AHx ID 0000FF> EI Q\n",
    );
    let drawn = draw(&pdf, 200);
    assert_ne!(drawn.path, Some(RenderPath::TrueCoverage));
    assert_near(drawn.at((50.0, 50.0), SQUARE), RED, "the square");
    assert_near(drawn.at((125.0, 125.0), SQUARE), BLUE, "the image");
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}

#[test]
fn slivers_piled_in_one_path_cover_their_union() {
    // Six hundred slivers a twentieth of a point wide, scattered over a band
    // twenty points wide: thirty points of sliver. Side by side they would
    // fill the band; scattered, they leave about a fifth of it bare.
    let mut content = String::new();
    let mut seed = 12345u32;
    for _ in 0..600 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = 90.0 + 19.95 * f64::from(seed >> 8) / f64::from(1u32 << 24);
        content.push_str(&format!("{x:.4} 20 0.05 160 re\n"));
    }
    content.push_str("f\n");
    let pdf = dense_page("<< >>", &content);
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::TrueCoverage));
    let mut level = 0u32;
    for x in 91..109 {
        level += u32::from(drawn.at((f64::from(x) + 0.5, 100.5), SQUARE)[0]);
    }
    let level = level / 18;
    assert!(
        (35..=85).contains(&level),
        "the band is neither bare nor solid: {level}"
    );
    assert_near(drawn.at((80.0, 100.0), SQUARE), WHITE, "beside the band");
}

#[test]
fn a_fill_of_very_many_edges_keeps_its_place_in_the_page() {
    // Forty thousand slivers in one path, solid between them, and a square
    // written after them over the lower half.
    let mut content = String::new();
    for i in 0..40_000u32 {
        let x = 90.0 + 19.99 * f64::from(i) / 40_000.0;
        content.push_str(&format!("{x:.4} 90 0.004 20 re\n"));
    }
    content.push_str("f 1 1 0 rg 60 90 80 10 re f\n");
    let pdf = one_page(SQUARE, "<< >>", &content, Vec::new());
    let drawn = draw(&pdf, 200);
    assert_eq!(drawn.path, Some(RenderPath::FastVector));
    assert_near(drawn.at((100.0, 105.0), SQUARE), BLACK, "the slivers");
    assert_near(
        drawn.at((100.0, 95.0), SQUARE),
        YELLOW,
        "the square over them",
    );
    assert!(off_from_hayro(&pdf, &drawn) < 1.0);
}
