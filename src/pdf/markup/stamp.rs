//! Predefined rubber stamp icons for ISO 32000-1 §12.5.6.12, Table 181.

use hayro::hayro_syntax::object::{dict::keys, Dict, Name, Null};
use hayro::kurbo::{Affine, BezPath, Rect, Shape};
use hayro_font::{Font, FontCache, FontGlyph, StandardFont};
use std::sync::LazyLock;

// A line break offers an alternate layout for narrow rectangles.
const LABELS: &[(&[u8], &str)] = &[
    (b"Approved", "APPROVED"),
    (b"Experimental", "EXPERIMENTAL"),
    (b"NotApproved", "NOT\nAPPROVED"),
    (b"AsIs", "AS\nIS"),
    (b"Expired", "EXPIRED"),
    (b"NotForPublicRelease", "NOT FOR PUBLIC\nRELEASE"),
    (b"Confidential", "CONFIDENTIAL"),
    (b"Final", "FINAL"),
    (b"Sold", "SOLD"),
    (b"Departmental", "DEPARTMENTAL"),
    (b"ForComment", "FOR\nCOMMENT"),
    (b"TopSecret", "TOP\nSECRET"),
    (b"Draft", "DRAFT"),
    (b"ForPublicRelease", "FOR PUBLIC\nRELEASE"),
];

struct Design {
    name: &'static [u8],
    ink: BezPath,
    frame: Rect,
}

impl Design {
    fn fit(&self, rect: Rect) -> (f64, f64) {
        let width = rect.width() / self.frame.width();
        let height = rect.height() / self.frame.height();
        // In a tight space, permit modest condensation of long labels.
        (width.min(height), height.min(width * 1.2))
    }
}

// Only the fixed labels above enter this cache. No bytes or resources from
// the document can change the outlines, their count, or the cost of layout.
static DESIGNS: LazyLock<Option<Vec<Design>>> = LazyLock::new(|| {
    let font = FontCache::new().standard_font(
        StandardFont::HelveticaBold,
        &crate::fonts::settings().font_resolver,
    )?;
    let mut designs = Vec::new();
    for &(name, label) in LABELS {
        designs.push(design(&font, name, &label.replace('\n', " "))?);
        if label.contains('\n') {
            designs.push(design(&font, name, label)?);
        }
    }
    Some(designs)
});

fn design(font: &Font<'_>, name: &'static [u8], label: &str) -> Option<Design> {
    // Hayro returns upright outlines in 1000 units per em. Work in that
    // space, with a little tracking and the first line at the greatest y.
    let mut ink = BezPath::new();
    for (row, line) in label.lines().enumerate() {
        let mut run = BezPath::new();
        let mut x = 0.;
        for byte in line.bytes() {
            let code = font.read_code(&[byte], 0);
            let FontGlyph::Outline(glyph) = font.glyph(font.map_code(code), code) else {
                return None;
            };
            run.extend(Affine::translate((x, 0.)) * glyph.outline());
            x += font.code_advance(code).x + 35.;
        }
        let offset = (-run.bounding_box().center().x, -(row as f64) * 940.);
        ink.extend(Affine::translate(offset) * run);
    }
    let frame = ink.bounding_box().inflate(400., 325.);
    // Opposite winding keeps the frame transparent under nonzero fill.
    ink.extend(frame.to_rounded_rect(210.).to_path(1.));
    ink.extend(
        frame
            .inset(-95.)
            .to_rounded_rect(115.)
            .to_path(1.)
            .reverse_subpaths(),
    );
    Some(Design { name, ink, frame })
}

pub(super) fn path(annot: &Dict<'_>, rect: Rect) -> Option<BezPath> {
    if !rect.is_finite() || rect.width() <= 0. || rect.height() <= 0. {
        return None;
    }
    // Read the declared types directly. The generic object reader also
    // recovers stray tokens as null, which could falsely mark a page Draft.
    let entry = annot.get::<Name<'_>>(keys::NAME);
    let name = match entry.as_deref() {
        Some(name) => name,
        None if !annot.contains_key(keys::NAME) || annot.get::<Null>(keys::NAME).is_some() => {
            b"Draft"
        }
        _ => return None,
    };
    // Prefer the layout with the largest letters.
    let design = DESIGNS
        .as_ref()?
        .iter()
        .filter(|d| d.name == name)
        .max_by(|a, b| a.fit(rect).1.total_cmp(&b.fit(rect).1))?;
    let (sx, sy) = design.fit(rect);
    let place = Affine::translate(rect.center().to_vec2())
        * Affine::scale_non_uniform(sx, sy)
        * Affine::translate(-design.frame.center().to_vec2());
    (sx > 0. && place.is_finite()).then(|| place * &design.ink)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf_fast::test_pdf::{document, stream};
    use crate::FastPdf;
    use hayro::hayro_syntax::object::FromBytes;

    const RECT: Rect = Rect::new(12., -9., 212., 41.);
    const NAMES: &str = "Approved Experimental NotApproved AsIs Expired NotForPublicRelease \
        Confidential Final Sold Departmental ForComment TopSecret Draft ForPublicRelease";

    fn stamp(entries: &str, rect: Rect) -> Option<BezPath> {
        let bytes = format!("<< /Subtype /Stamp {entries} >>");
        path(&Dict::from_bytes(bytes.as_bytes()).unwrap(), rect)
    }

    #[test]
    fn standard_icons_are_distinct_bounded_and_fit_their_rectangles() {
        for rect in [
            RECT,
            Rect::new(7., 12., 26., 89.),
            Rect::new(1., 1., 751., 9.),
        ] {
            let mut icons = Vec::new();
            for name in NAMES.split_whitespace() {
                let icon = stamp(&format!("/Name /{name}"), rect).expect(name);
                assert!(icon.is_finite() && icon.elements().len() < 1024, "{name}");
                assert!(!icons.contains(&icon), "{name}");
                let bounds = icon.bounding_box();
                assert!(
                    bounds.area() > 0. && rect.inflate(1e-6, 1e-6).contains_rect(bounds),
                    "{name}"
                );
                assert!(bounds.center().distance(rect.center()) < 1e-6, "{name}");
                icons.push(icon);
            }
        }
    }

    #[test]
    fn only_absent_names_default_to_draft() {
        let draft = stamp("/Name /Draft", RECT).unwrap();
        assert_eq!(stamp("", RECT).as_ref(), Some(&draft));
        assert_eq!(stamp("/Name null", RECT).as_ref(), Some(&draft));
        assert_eq!(stamp("/Name /D#72aft", RECT).as_ref(), Some(&draft));
        for name in [
            "/draft",
            "/Custom",
            "(Approved)",
            "/ApprovedByMe",
            "Approved",
        ] {
            assert!(stamp(&format!("/Name {name}"), RECT).is_none(), "{name}");
        }
        assert!(stamp("", Rect::ZERO).is_none());
        assert!(stamp("", Rect::new(0., 0., f64::INFINITY, 1.)).is_none());
    }

    #[test]
    fn stamp_uses_ink_and_opacity_only_when_artwork_is_missing() {
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 120] /Resources << >> \
                /Contents 4 0 R /Annots [
                << /Subtype /Stamp /Rect [0 60 240 120] /C [1 0 0] /CA .5 /AP null >>
                << /Subtype /Stamp /Rect [0 0 240 60] /Name /Approved /AP << /N 5 0 R >> >>
            ] >>"
                .into(),
            stream("", ""),
            stream("/Subtype /Form /BBox [0 0 4 1]", "0 0 1 rg 0 0 2 1 re f"),
        ]);
        let image = FastPdf::open(pdf).unwrap().render(0, 1.).unwrap();
        let pixel = |x: usize, y: usize| {
            let i = (y * image.width as usize + x) * 4;
            &image.rgba[i..i + 4]
        };
        // The supplied appearance paints exactly the left half below.
        for y in 60..120 {
            assert!((0..120).all(|x| pixel(x, y) == [0, 0, 255, 255]));
            assert!((120..240).all(|x| pixel(x, y) == [255; 4]));
        }

        let frame = stamp("", Rect::new(0., 60., 240., 120.))
            .unwrap()
            .bounding_box();
        let sample = |x: f64, y: f64| {
            pixel(
                (frame.x0 + x * frame.width()) as usize,
                (120. - frame.y1 + y * frame.height()) as usize,
            )
        };
        let red = sample(0.5, 0.035);
        assert!(matches!(red, [255, 126..=129, 126..=129, 255]));
        assert_eq!(sample(0.5, 0.14), [255; 4]); // Inside the frame.
        assert_eq!(sample(0.115, 0.5), red); // D stem.
        assert_eq!(sample(0.17, 0.5), [255; 4]); // D counter.
        assert_eq!(sample(0.795, 0.29), red); // T crossbar above the stem.
        assert_eq!(sample(0.795, 0.69), [255; 4]);
    }
}
