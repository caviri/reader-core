//! A heavy element is drawn as well, and as fast, with a page around it.

use super::super::test_pdf::{page, stream};
use super::super::{
    graphics, page_to_device_affine, FastPdf, FastSessionCache, Raster, RenderPath,
};

const SIDE: u32 = 200;

fn render(resources: &str, content: &str, extra: &[String]) -> (Raster, Option<RenderPath>) {
    let doc = FastPdf::open(page(resources, content, extra)).unwrap();
    let mut session = FastSessionCache::new();
    let raster = doc.render_fit_with_session(0, SIDE, &mut session).unwrap();
    (raster, session.last_path())
}

/// The pixel over a point of the page.
fn at(image: &Raster, x: f64, y: f64) -> [u8; 3] {
    let i = ((100. - y) as usize * 2 * SIDE as usize + (2. * x) as usize) * 4;
    [image.rgba[i], image.rgba[i + 1], image.rgba[i + 2]]
}

fn near(got: [u8; 3], want: [u8; 3], what: &str) {
    assert!(
        got.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 3),
        "{what}: {got:?}, not {want:?}"
    );
}

fn form(entries: &str, content: &str) -> String {
    stream(
        &format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] {entries}"),
        content,
    )
}

/// Blue at the left to red at the right, computed at every pixel.
const PLOT: &str = "/ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 100 0 100] /Function 5 0 R";
const PLOT_PROGRAM: &str = "{ pop 100 div dup 1 exch sub 0 exch }";

fn plot() -> String {
    stream(
        "/FunctionType 4 /Domain [0 100 0 100] /Range [0 1 0 1 0 1]",
        PLOT_PROGRAM,
    )
}

#[test]
fn a_computed_plot_keeps_what_is_under_and_over_it() {
    let resources = format!(
        "/Shading << /Plot << {PLOT} >> \
           /Axial << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [1 1 0] /C1 [0 1 1] /N 1 >> >> >> \
         /ExtGState << /Half << /ca .5 >> >> /XObject << /Wrap 6 0 R >> \
         /Pattern << /Ramp << /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceRGB \
             /Coords [60 0 80 0] /Extend [true true] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [0 1 0] /C1 [0 1 0] /N 1 >> >> >> >>"
    );
    let wrap = form(
        &format!("/Resources << /Shading << /Plot << {PLOT} >> >> >>"),
        "q /Plot sh Q",
    );
    // The hole in the clip is a triangle, so it is no rectangle either way.
    let page = |plot: &str| {
        format!(
            "0 .5 0 rg 0 0 100 100 re f \
             q 0 0 100 100 re 10 10 m 40 10 l 10 40 l h W* n {plot} Q \
             q /Half gs 0 0 0 rg 40 60 20 20 re f Q \
             /Pattern cs /Ramp scn 70 60 20 20 re f \
             q 60 10 30 20 re W n /Axial sh Q \
             1 0 0 RG 4 w 0 95 m 100 95 l S \
             1 1 1 rg 0 50 5 5 re f"
        )
    };
    for plot_op in ["/Plot sh", "/Wrap Do", "q 1 0 0 1 0 0 cm /Wrap Do Q"] {
        let (image, path) = render(&resources, &page(plot_op), &[plot(), wrap.clone()]);
        assert_eq!(path, Some(RenderPath::Elements), "{plot_op}");
        near(at(&image, 15., 15.), [0, 128, 0], "through the hole");
        near(at(&image, 25., 50.), [64, 0, 191], "the plot");
        near(at(&image, 50., 70.), [64, 0, 64], "a translucent square");
        near(at(&image, 80., 70.), [0, 255, 0], "a pattern");
        near(at(&image, 75., 20.), [64, 255, 191], "a gradient");
        near(at(&image, 30., 95.), [255, 0, 0], "a line");
        near(at(&image, 2., 52.), [255; 3], "a label");
    }
}

#[test]
fn a_text_object_can_change_colour_between_heavy_elements() {
    let resources = format!(
        "/Shading << /Plot << {PLOT} >> >> \
         /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >>"
    );
    let content = "q 0 0 100 40 re W n /Plot sh Q \
        BT /F 60 Tf 5 45 Td 1 0 0 rg (I) Tj 0 1 0 rg (I) Tj ET 0 0 10 5 re f";
    let (image, path) = render(&resources, content, &[plot()]);
    assert_eq!(path, Some(RenderPath::Elements));
    let has = |rgb: [u8; 3]| image.rgba.chunks_exact(4).any(|p| p[..3] == rgb);
    assert!(has([255, 0, 0]) && has([0, 255, 0]));
    near(
        at(&image, 5., 2.),
        [0, 255, 0],
        "the colour outlives the text",
    );
}

#[test]
fn a_graph_of_forms_can_have_a_background_a_clip_and_a_caption() {
    // Four levels of six: 1,296 dots, each of which is a disc of one colour.
    let level = |child: usize| {
        let mut content = String::new();
        for (x, y) in [(0, 0), (50, 0), (0, 50), (50, 50), (25, 25), (10, 30)] {
            content += &format!("q .5 0 0 .5 {x} {y} cm /F Do Q ");
        }
        form(
            &format!(
                "/Group << /S /Transparency >> /Resources << /XObject << /F {child} 0 R >> >>"
            ),
            &content,
        )
    };
    let extra = [
        level(6),
        level(7),
        level(8),
        level(9),
        form("/Resources << >>", "0 0 1 rg 0 0 100 100 re f"),
    ];
    let content = "1 1 0 rg 0 0 100 100 re f \
        q 50 5 m 95 50 l 50 95 l 5 50 l h W n /F Do Q 1 0 0 rg 45 45 10 10 re f";
    let (image, path) = render("/XObject << /F 5 0 R >>", content, &extra);
    assert_eq!(path, Some(RenderPath::Elements));
    near(at(&image, 5., 5.), [255, 255, 0], "outside the clip");
    near(at(&image, 30., 60.), [0, 0, 255], "the graph");
    near(at(&image, 50., 50.), [255, 0, 0], "over it");
}

#[test]
fn nested_patterns_keep_their_neighbours() {
    let cell = |child: Option<usize>, content: &str| {
        let resources = child
            .map(|id| format!("/Pattern << /P {id} 0 R >>"))
            .unwrap_or_default();
        stream(
            &format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] \
                 /XStep 10 /YStep 10 /Resources << {resources} >>"
            ),
            content,
        )
    };
    let inner = "/Pattern cs /P scn 0 0 10 10 re f";
    let extra = [
        cell(Some(6), inner),
        cell(Some(7), inner),
        cell(Some(8), inner),
        cell(None, "0 0 1 rg 0 0 10 10 re f"),
    ];
    let resources = "/Pattern << /P 5 0 R >> /ExtGState << /Half << /ca .5 >> >> \
        /Shading << /Axial << /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 100 0] \
          /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >> >> >>";
    let content = "1 0 0 rg 0 0 100 100 re f q 0 90 100 10 re W n /Axial sh Q /Pattern cs /P scn 20 20 60 60 re f \
        /Half gs 0 g 40 40 20 20 re f";
    let (image, path) = render(resources, content, &extra);
    assert_eq!(path, Some(RenderPath::Elements));
    near(at(&image, 10., 10.), [255, 0, 0], "beside it");
    near(at(&image, 30., 30.), [0, 0, 255], "the pattern");
    near(at(&image, 50., 50.), [0, 0, 128], "over it");
}

#[test]
fn a_soft_mask_belongs_to_the_matrix_it_was_set_under() {
    let resources = format!(
        "/Shading << /Plot << {PLOT} >> >> \
         /ExtGState << /Mask << /SMask << /S /Luminosity /G 6 0 R >> >> >>"
    );
    let mask = form(
        "/Group << /S /Transparency /CS /DeviceGray >> /Resources << >>",
        "1 g 0 0 50 100 re f",
    );
    let content = "q 0 0 5 5 re W n /Plot sh Q \
        q /Mask gs 1 0 0 1 20 0 cm 1 0 0 rg 0 20 80 60 re f Q";
    let (image, path) = render(&resources, content, &[plot(), mask]);
    assert_eq!(path, Some(RenderPath::Elements));
    near(at(&image, 30., 50.), [255, 0, 0], "inside the mask");
    near(at(&image, 60., 50.), [255; 3], "outside it");
}

#[test]
fn an_ordinary_page_is_not_read_for_heavy_elements() {
    let (_, path) = render(
        "/ExtGState << /Half << /ca .5 >> >>",
        "/Half gs 1 0 0 rg 0 0 50 50 re f",
        &[],
    );
    assert_ne!(path, Some(RenderPath::Elements));
}

#[test]
fn lending_agrees_with_the_general_renderer() {
    let extra = [
        form("/Resources << >>", "0 0 1 rg 20 20 50 50 re f"),
        form(
            "/Group << /S /Transparency >> /Resources << >>",
            "0 .5 0 rg 30 30 50 50 re f 1 0 0 rg 40 40 50 50 re f",
        ),
        stream(
            "/Type /XObject /Subtype /Image /Width 2 /Height 1 /ColorSpace /DeviceGray \
             /BitsPerComponent 8",
            "0z",
        ),
    ];
    let resources = "/XObject << /Plain 5 0 R /Group 6 0 R /Im 7 0 R >> \
        /ExtGState << /Mul << /BM /Multiply >> /Faint << /ca .4 /CA .7 >> \
          /List << /BM [/Unknown /Multiply] >> >> \
        /ColorSpace << /Tint [/Separation /Ink /DeviceRGB << /FunctionType 2 /Domain [0 1] \
          /C0 [1 1 1] /C1 [.2 .6 .1] /N 1 >>] >>";
    for content in [
        "1 1 0 rg 0 0 100 100 re f /Mul gs /Plain Do",
        "1 1 0 rg 0 0 100 100 re f /List gs /Plain Do",
        "/Plain Do /Faint gs /Group Do",
        "/Tint cs .5 scn 10 10 30 30 re f 1 scn 50 50 30 30 re f 0 0 1 rg 60 0 9 9 re f",
        "0 .2 .9 .1 k 10 10 40 40 re f 1 0 0 0 K 5 w 0 60 m 100 60 l S",
        "/Faint gs 1 0 0 rg 0 0 1 RG 8 w 20 20 50 50 re B",
        "q 40 0 0 40 10 10 cm /Im Do Q 1 0 0 rg 80 80 9 9 re f",
        "q 50 10 m 90 90 l 10 90 l h W n /Plain Do /Faint gs 0 0 100 50 re f Q 0 g 0 0 9 9 re f",
    ] {
        let doc = FastPdf::open(page(resources, content, &extra)).unwrap();
        let general = doc.render_fit(0, SIDE).unwrap();
        let page = doc.page(0).unwrap();
        let lent = graphics::render(
            page,
            page_to_device_affine(page, 2., 2.),
            (SIDE, SIDE),
            None,
            &crate::fonts::settings(),
            true,
        )
        .unwrap()
        .expect(content);
        let worst = general.rgba.iter().zip(&lent.rgba);
        let apart = worst.filter(|(a, b)| a.abs_diff(**b) > 12).count();
        assert!(apart <= 40, "{content}: {apart}");
    }
}

/// A page that paints `content` inside a form which then uses another one
/// often enough for forms to be kept as textures.
fn busy(resources: &str, content: &str, extra: &[String]) -> Raster {
    let mut objects = vec![
        form(
            &format!("/Resources << /XObject << /Dot 6 0 R {resources} >> >>"),
            &format!("{content}{}", " /Dot Do".repeat(600)),
        ),
        form("/Resources << >>", "0 g 0 0 1 1 re f"),
    ];
    objects.extend_from_slice(extra);
    render("/XObject << /Busy 5 0 R >>", "/Busy Do", &objects).0
}

#[test]
fn a_form_without_a_group_blends_with_the_page_beneath_it() {
    let image = busy(
        "/Paper 7 0 R /Sub 8 0 R",
        "/Paper Do /Sub Do",
        &[
            form("/Resources << >>", "1 .5 0 rg 0 0 100 100 re f"),
            form(
                "/Resources << /ExtGState << /Mul << /BM /Multiply >> >> /XObject << /Ink 9 0 R >> >>",
                "/Mul gs /Ink Do",
            ),
            form("/Resources << >>", "0 1 1 rg 20 20 60 60 re f"),
        ],
    );
    near(at(&image, 50., 50.), [0, 128, 0], "multiplied");
    near(at(&image, 10., 50.), [255, 128, 0], "the paper");
}

#[test]
fn a_gradient_of_one_ink_goes_through_its_tint() {
    let tint = |space: &str, from: &str, to: &str| {
        form(
            &format!(
                "/Resources << /Shading << /S << /ShadingType 2 /ColorSpace {space} \
                 /Coords [0 0 100 0] /Extend [true true] /Function << /FunctionType 2 \
                 /Domain [0 1] /C0 [{from}] /C1 [{to}] /N 1 >> >> >> >>"
            ),
            "/S sh",
        )
    };
    let ink = "[/Separation /Ink /DeviceRGB << /FunctionType 2 /Domain [0 1] \
        /C0 [1 1 1] /C1 [0 .4 .8] /N 1 >>]";
    let image = busy("/G 7 0 R", "/G Do", &[tint(ink, "1", "1")]);
    near(at(&image, 50., 50.), [0, 102, 204], "a separation");
    let image = busy("/G 7 0 R", "/G Do", &[tint("/DeviceRGB", "1 0 0", "1 0 0")]);
    near(at(&image, 50., 50.), [255, 0, 0], "a device colour");
}

#[test]
fn a_page_of_hundreds_of_page_sized_forms_is_drawn() {
    // As when several documents are imposed onto one sheet.
    let count = 625;
    let mut names = String::new();
    let mut calls = String::new();
    let mut objects = vec![String::new()];
    for i in 0..count {
        names += &format!("/F{i} {} 0 R ", 6 + i);
        calls += &format!("/F{i} Do ");
        let (x, y) = (4 * (i % 25), 4 * (i / 25));
        objects.push(form(
            "/Resources << >>",
            &format!("0 0 1 rg {x} {y} 4 4 re f"),
        ));
    }
    objects[0] = form(&format!("/Resources << /XObject << {names} >> >>"), &calls);
    let (image, _) = render("/XObject << /Sheet 5 0 R >>", "/Sheet Do", &objects);
    assert!(image.rgba.chunks_exact(4).all(|p| p == [0, 0, 255, 255]));
}

#[test]
fn thousands_of_stamps_keep_their_box_and_the_colour_of_the_caller() {
    let stamp = stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 2 2] /Resources << >>",
        "-300 -300 600 600 re f",
    );
    let mut content = String::from("1 1 0 rg 0 0 100 100 re f 0 0 1 rg\n");
    for i in 0..21_000 {
        let (x, y) = (i % 25 * 2, i / 25 % 50 * 2);
        content += &format!("q 1 0 0 1 {x} {y} cm /M Do Q\n");
    }
    let (image, _) = render("/XObject << /M 5 0 R >>", &content, &[stamp]);
    near(at(&image, 25., 50.), [0, 0, 255], "stamped");
    near(at(&image, 75., 50.), [255, 255, 0], "beyond every box");
}

#[test]
fn the_first_known_blend_mode_of_a_list_counts() {
    for (list, want) in [
        ("[/Imagined /Multiply]", [0, 128, 0]),
        ("[/Compatible /Multiply]", [0, 255, 255]),
        ("[/Imagined /Another]", [0, 255, 255]),
        ("/Imagined", [0, 255, 255]),
    ] {
        let (image, _) = render(
            &format!("/ExtGState << /G << /BM {list} >> >>"),
            "1 .5 0 rg 0 0 100 100 re f /G gs 0 1 1 rg 20 20 60 60 re f",
            &[],
        );
        near(at(&image, 50., 50.), want, list);
    }
}

/// Six to the fifth placements, which only the cache of forms can draw.
fn graph() -> Vec<String> {
    let mut extra: Vec<_> = (6..14)
        .map(|child| {
            let calls: String = [(0, 0), (50, 0), (0, 50), (50, 50), (25, 25), (10, 30)]
                .iter()
                .map(|(x, y)| format!("q .5 0 0 .5 {x} {y} cm /F Do Q "))
                .collect();
            form(
                &format!(
                    "/Group << /S /Transparency >> \
                     /Resources << /XObject << /F {child} 0 R >> >>"
                ),
                &calls,
            )
        })
        .collect();
    extra.push(form("/Resources << >>", "0 0 1 rg 0 0 100 100 re f"));
    extra
}

#[test]
fn anything_a_page_can_hold_may_stand_beside_a_graph() {
    let resources = "/XObject << /G 5 0 R >> \
        /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >> \
        /ExtGState << /Pen << /LW 10 /LC 0 /D [[] 0] /CA .5 >> /Half << /ca .5 >> >> \
        /Properties << /On 14 0 R /Off 15 0 R >>";
    // Everything goes on a white square at the bottom left.
    let base = "/G Do 1 g 0 0 50 50 re f 1 0 0 rg 1 0 0 RG ";
    for (what, content, (x, y), want) in [
        (
            "an inline image",
            "q 40 0 0 40 5 5 cm BI /W 1 /H 1 /CS /RGB /BPC 8 /F /AHx ID 00FF00> EI Q",
            (25., 25.),
            [0, 255, 0],
        ),
        (
            "outlined text",
            "BT /F 60 Tf 1 Tr 12 w 5 5 Td (I) Tj 0 Tr ET",
            (8., 25.),
            [255, 0, 0],
        ),
        (
            "text as a clip",
            "q BT /F 60 Tf 7 Tr 5 5 Td (I) Tj ET 0 1 0 rg 0 0 50 50 re f Q",
            (40., 25.),
            [255; 3],
        ),
        (
            "text as a clip",
            "q BT /F 60 Tf 7 Tr 5 5 Td (I) Tj ET 0 1 0 rg 0 0 50 50 re f Q",
            (13.5, 25.),
            [0, 255, 0],
        ),
        (
            "a line style from a state",
            "/Pen gs 0 25 m 50 25 l S",
            (25., 27.),
            [255, 128, 128],
        ),
        (
            "opacity that ends with its state",
            "q /Half gs 0 0 20 20 re f Q 30 0 20 20 re f",
            (40., 10.),
            [255, 0, 0],
        ),
        (
            "a layer that is on",
            "/OC /On BDC 0 0 50 50 re f EMC",
            (25., 25.),
            [255, 0, 0],
        ),
        (
            "a layer that is off",
            "/OC /Off BDC 0 0 50 50 re f BT /F 60 Tf 5 5 Td (I) Tj ET EMC",
            (13.5, 25.),
            [255; 3],
        ),
    ] {
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [14 0 R 15 0 R] \
             /D << /OFF [15 0 R] >> >> >>"
                .to_owned(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_owned(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << {resources} >> /Annots [16 0 R] >>"
            ),
            stream("", &format!("{base}{content}")),
        ];
        objects.extend(graph());
        objects.push("<< /Type /OCG /Name (On) >>".into());
        objects.push("<< /Type /OCG /Name (Off) >>".into());
        objects.push(
            "<< /Type /Annot /Subtype /Square /Rect [60 60 80 80] /AP << /N 17 0 R >> >>".into(),
        );
        objects.push(form("/Resources << >>", "1 1 0 rg 0 0 100 100 re f"));
        // The graph has nine levels, so the numbers above follow it.
        assert_eq!(graph().len(), 9);
        let data = super::super::test_pdf::document(&objects);
        let doc = FastPdf::open(data).unwrap();
        let image = doc.render_fit(0, SIDE).unwrap();
        near(at(&image, x, y), want, what);
        near(at(&image, 25., 75.), [0, 0, 255], what);
        near(at(&image, 70., 70.), [255, 255, 0], what);
    }
}

#[test]
fn the_data_of_an_inline_image_can_contain_its_own_end() {
    use super::inline_image_end;
    let content = b"BI /W 9 /H 1 ID \x01 EI \x02\xff EI Q 1 0 0 rg 0 0 10 10 re f";
    let end = content.windows(4).position(|w| w == b"EI Q").unwrap() + 2;
    assert_eq!(inline_image_end(content, 2, true), Some(Some(end)));
    assert_eq!(inline_image_end(content, 2, false), Some(Some(end)));
    // Too little follows to tell, until it is known to be all.
    assert_eq!(inline_image_end(&content[..end + 2], 2, false), Some(None));
    assert_eq!(
        inline_image_end(&content[..end + 2], 2, true),
        Some(Some(end))
    );
}
