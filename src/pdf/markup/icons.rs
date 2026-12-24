//! Screen icons for ISO 32000-1, Tables 172, 180, 184 and 185. No
//! file specification or sound stream is needed to paint the symbol.
use super::{color, inner_rect, Mark};
use hayro::hayro_syntax::object::{dict::keys, Dict, Name};
use hayro::kurbo::{Affine, BezPath, Rect};

impl Mark {
    pub(super) fn icon(annot: &Dict<'_>, kind: &[u8], rect: Rect, unit: f64) -> Option<Self> {
        let icon = match (kind, annot.get::<Name<'_>>(keys::NAME).as_deref()) {
            (b"Text", Some(b"Comment")) => "M4 2 H16 Q19 2 19 5 V12 Q19 15 16 15 H10 L5 19 V15 H4 Q1 15 1 12 V5 Q1 2 4 2 Z M5 7 H15 M5 10 H12",
            (b"Text", Some(b"Key")) => "M10 10 L17 17 L19 15 L17 13 L18 12 L16 10 L15 11 L12 8 C14 1 5 -1 2 5 C0 10 6 15 10 10 Z M5 5 H7 V7 H5 Z",
            (b"Text", Some(b"Help")) => "M10 1 A9 9 0 1 1 10 19 A9 9 0 1 1 10 1 Z M7 7 Q7 4 10 4 C14 4 14 8 11 9 Q10 10 10 12 M10 15 V15.5",
            (b"Text", Some(b"Insert")) => "M1 17 L10 3 L19 17 L10 11 Z",
            (b"Text", Some(b"Paragraph")) => "M9 18 V11 C1 11 1 2 9 2 H17 V5 H14 V18 H12 V5 H11 V18 Z",
            (b"Text", Some(b"NewParagraph")) => "M11 18 V11 C4 11 4 2 11 2 H18 V5 H16 V18 H14 V5 H13 V18 Z M1 18 L4 12 L7 18 Z",
            (b"Text", _) => "M2 2 H13 L18 7 V18 H2 Z M13 2 V7 H18 M5 10 H15 M5 13 H12",
            (b"FileAttachment", Some(b"Paperclip")) => "M6 11 L12 5 C15 2 18 5 15 8 L8 15 C3 20 -1 14 3 10 L11 2 C16 -2 22 5 17 10 L9 18 Q6 20 4 18 Q6 18 8 16 L16 8 C20 4 15 0 12 3 L4 11 C1 14 4 17 7 14 L14 7 Q15 5 13 6 L7 12 Z",
            (b"FileAttachment", Some(b"Graph")) => "M1 2 H19 V18 H1 Z M5 14 V10 M10 14 V6 M15 14 V8",
            (b"FileAttachment", Some(b"Tag")) => "M2 2 H9 L19 12 L12 19 L2 9 Z M5 6 A1 1 0 1 0 7 6 A1 1 0 1 0 5 6 Z",
            (b"FileAttachment", _) => "M10 1 L19 10 L17 12 L15 11 L11 15 V18 L7 14 L1 19 L6 13 L2 9 H5 L9 5 L8 3 Z M9 5 L15 11",
            (b"Sound", Some(b"Mic")) => "M7 4 A3 3 0 0 1 13 4 V10 A3 3 0 0 1 7 10 Z M4 9 V10 A6 6 0 0 0 16 10 V9 M10 16 V19 M6 19 H14",
            (b"Sound", _) => "M2 7 H6 L11 3 V17 L6 13 H2 Z M14 7 Q17 10 14 13 M16 4 Q22 10 16 16",
            _ => return None,
        };
        // A note is attached to a point (§12.5.6.4). Its rectangle can
        // also cover the whole subject. Keep its upper-left anchor and
        // cap the size after the implicit NoZoom / NoRotate transform.
        let size = rect.width().min(rect.height());
        let (scale, x, y, default) = if kind == b"Text" {
            let scale = if rect.width() == 0. && rect.height() == 0. {
                1. / unit
            } else {
                (size / 20.).min(1. / unit)
            };
            (scale, rect.x0, rect.y1, [1., 0.89, 0.2])
        } else {
            let size = size.min(20. / unit);
            let center = rect.center();
            (
                size / 20.,
                center.x - size / 2.,
                center.y + size / 2.,
                [0.45, 0.75, 1.],
            )
        };
        if !scale.is_finite() || scale <= 0. {
            return None;
        }
        let to_page = Affine::translate((x, y)) * Affine::scale_non_uniform(scale, -scale);
        Some(Self {
            path: to_page * BezPath::from_svg(icon).ok()?,
            width: scale * 1.2,
            endings: Vec::new(),
            panels: Vec::new(),
            stroke: Some([0.12, 0.12, 0.1]),
            fill: color(annot, b"C", Some(default)),
            multiply: false,
            rectangular: false,
            dashes: Vec::new(),
            stroke_alpha: 1.,
        })
    }
}

pub(super) fn caret(annot: &Dict<'_>, rect: Rect, unit: f64) -> Option<BezPath> {
    let paragraph = annot.get::<Name<'_>>(b"Sy").as_deref() == Some(b"P");
    // An explicit /RD defines the actual boundaries. Otherwise a large
    // target rectangle can be a whole column of text. Center a proofreading
    // mark in it, at most 20 by 14 points plus room for the pilcrow.
    let (rect, body) = if annot.get::<[f64; 4]>(b"RD").is_some() {
        (rect, inner_rect(annot, rect))
    } else {
        let width = if paragraph { 30. } else { 20. };
        let s = (rect.width() / width)
            .min(rect.height() / 14.)
            .min(1. / unit);
        let frame = Rect::from_center_size(rect.center(), (width * s, 14. * s));
        (
            frame,
            Rect::new(frame.x0, frame.y0, frame.x0 + 20. * s, frame.y1),
        )
    };
    let (w, h) = (body.width(), body.height());
    if !body.is_finite() || w <= 0. || h <= 0. {
        return None;
    }
    let mut path = Affine::translate((body.x0, body.y0))
        * Affine::scale_non_uniform(w, h)
        * BezPath::from_svg("M0 0 Q.37 .22 .5 1 Q.63 .22 1 0 Q.67 .02 .5 .38 Q.33 .02 0 0 Z")
            .ok()?;
    if paragraph {
        // /RD reserves the space outside the caret, often to its right.
        // Without a margin, fit the pilcrow beside the upright tip.
        let areas = [
            Rect::new(body.x1, body.y0, rect.x1, body.y1),
            Rect::new(body.x0, body.y1, body.x1, rect.y1),
            Rect::new(rect.x0, body.y0, body.x0, body.y1),
            Rect::new(body.x0, rect.y0, body.x1, body.y0),
            Rect::new(body.x1 - w * 0.26, body.y1 - h * 0.45, body.x1, body.y1),
        ];
        let fit = |r: Rect| (r.width() / 14.).min(r.height() / 20.);
        let area = areas
            .into_iter()
            .max_by(|a, b| fit(*a).total_cmp(&fit(*b)))?;
        let pen = Affine::translate(area.center().to_vec2()) * Affine::scale(fit(area));
        path.extend(
            pen * BezPath::from_svg("M-1 -9 V-1 C-8 -1 -8 9 -1 9 H6 V7 H4 V-9 H2 V7 H1 V-9 Z")
                .ok()?,
        );
    }
    Some(path)
}
