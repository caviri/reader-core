//! Transfer functions on transparent pages (ISO 32000-1 §11.7.5.2).
//!
//! A translucent stroke can reveal a backdrop covered by a transfer
//! function. The composition must still use the *original* backdrop colour.
//! Keep the composited page in device space, and two pictures of the last
//! object at every point, before and after transfer. Paint a nonopaque
//! object's shape black in both pictures. The difference of these pictures
//! is exactly the final adjustment, including partial boundary coverage.
//!
//! Only solid paths and outline text are handled here. Soft masks, patterns,
//! image masks and transparency groups require their own shape semantics.

use std::collections::HashMap;
use std::io::Write;

use hayro::hayro_interpret::{
    color::{AlphaColor, Color},
    font::{Glyph, GlyphRun},
    interpret, BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, Paint, SoftMask,
};
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::{Dict, FromBytes, Name};
use hayro::hayro_syntax::page::Page;
use hayro::hayro_syntax::xref::XRef;
use hayro::kurbo::{Affine, BezPath, Rect};

use super::{push_crop_clip_if_needed, to_peniko_blend, DeepPatternDevice};
use crate::Raster;

/// Return a small, self-contained copy of the state dictionary without
/// transfers. Only serialize resolved scalar values, never file references.
fn plain_states(states: &Dict<'_>) -> Option<(Vec<u8>, bool)> {
    if states.is_empty()
        || states.len() > 256
        || !states.keys().any(|k| {
            states
                .get::<Dict<'_>>(k)
                .is_some_and(|d| d.contains_key(b"TR") || d.contains_key(b"TR2"))
        })
    {
        return None;
    }
    let mut bytes = b"<<".to_vec();
    let mut transparency = false;
    let mut blends = false;
    for name in states.keys() {
        let d = states.get::<Dict<'_>>(&name)?;
        if name.len() > 127 || d.len() > 32 {
            return None;
        }
        bytes.push(b'/');
        for b in name.as_ref() {
            write!(bytes, "#{b:02X}").ok()?;
        }
        bytes.extend_from_slice(b"<<");
        for key in d.keys() {
            match key.as_ref() {
                b"Type" | b"TR" | b"TR2" => {}
                b"ca" | b"CA" | b"LW" | b"LC" | b"LJ" | b"ML" => {
                    let v = d.get::<f64>(&key)?;
                    if !v.is_finite() {
                        return None;
                    }
                    transparency |= matches!(key.as_ref(), b"ca" | b"CA") && v < 1.;
                    write!(bytes, "/{} {v} ", key.as_str()).ok()?;
                }
                b"BM" => {
                    let mode = d.get::<Name<'_>>(&key)?;
                    if !mode.iter().all(u8::is_ascii_alphabetic) || mode.len() > 32 {
                        return None;
                    }
                    blends |= !matches!(mode.as_ref(), b"Normal" | b"Compatible");
                    write!(bytes, "/BM /{}", mode.as_str()).ok()?;
                }
                b"SMask" if d.get::<Name<'_>>(&key).as_deref() == Some(b"None") => {}
                _ => return None,
            }
        }
        bytes.extend_from_slice(b">>");
    }
    bytes.extend_from_slice(b">>");
    (transparency || blends).then_some((bytes, blends))
}

pub(super) fn render(
    page: &Page<'_>,
    xref: &XRef,
    settings: &InterpreterSettings,
    tints: Option<&[u8]>,
    transform: Affine,
    width: u32,
    height: u32,
) -> Option<Raster> {
    let res = page.resources();
    if !res.x_objects.is_empty()
        || !res.patterns.is_empty()
        || !res.shadings.is_empty()
        || page.raw().contains_key(b"Annots")
        || u64::from(width) * u64::from(height) > 8 * 1024 * 1024
    {
        return None;
    }
    let (states, blends) = plain_states(&res.ext_g_states)?;
    // The two pictures must differ only in their transfer functions.
    // Resolve page defaults and vector tints identically to ordinary paint.
    let mut original = res.clone();
    original.ext_g_states = Dict::from_bytes(&states)?;
    let (w, h) = (u16::try_from(width).ok()?, u16::try_from(height).ok()?);
    let empty = HashMap::new();
    let new = || DeepPatternDevice::new(w, h, transform, &empty);
    let bounds = Rect::new(0., 0., width.into(), height.into());
    let cache = InterpreterCache::new();
    let run = |resources, mut picture: Picture<'_>| {
        let mut ctx = Context::new(transform, bounds, &cache, xref, settings.clone());
        let crop = push_crop_clip_if_needed(page, transform, width, height, &mut picture);
        let ops = tints
            .map(TypedIter::new)
            .unwrap_or_else(|| page.typed_operations());
        interpret(ops, resources, &mut ctx, &mut picture);
        if crop {
            picture.pop_clip()
        }
        if picture.top.hit_unsupported || picture.page.as_ref().is_some_and(|p| p.hit_unsupported) {
            return None;
        }
        Some((
            picture.top.finish(),
            picture.page.map(DeepPatternDevice::finish),
        ))
    };
    let (before, result) = run(
        &original,
        Picture {
            top: new(),
            // §11.4.7. Blend against earlier objects only and add
            // the paper in finish(). Normal source-over is associative.
            page: Some(if blends {
                DeepPatternDevice::transparent(w, h, transform, &empty)
            } else {
                new()
            }),
        },
    )?;
    let (after, _) = run(
        res,
        Picture {
            top: new(),
            page: None,
        },
    )?;
    let mut result = result?;
    for ((dst, &a), &b) in result.rgba.iter_mut().zip(&after.rgba).zip(&before.rgba) {
        *dst = (i16::from(*dst) + i16::from(a) - i16::from(b)).clamp(0, 255) as u8;
    }
    Some(result)
}

struct Picture<'d> {
    top: DeepPatternDevice<'d>,
    page: Option<DeepPatternDevice<'d>>,
}

impl<'d> Picture<'d> {
    fn object<'a>(
        &mut self,
        mut props: DrawProps<'a>,
        paint: impl Fn(&mut DeepPatternDevice<'d>, DrawProps<'a>),
    ) {
        let Paint::Color(color) = &props.paint else {
            self.top.hit_unsupported = true;
            return;
        };
        if props.soft_mask.is_some() {
            self.top.hit_unsupported = true;
            return;
        }
        let opaque = props.blend_mode == BlendMode::Normal && color.to_rgba().components()[3] == 1.;
        let blend = props.blend_mode;
        props.blend_mode = BlendMode::Normal;
        if let Some(page) = &mut self.page {
            page.ctx.set_blend_mode(to_peniko_blend(blend));
            paint(page, props.clone());
        }
        if !opaque {
            props.paint = Paint::Color(Color::from_rgba(AlphaColor::BLACK));
        }
        paint(&mut self.top, props);
    }
}

impl<'a> Device<'a> for Picture<'_> {
    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, mode: &DrawMode) {
        self.object(props, |device, props| device.draw_path(path, props, mode));
    }

    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, props: DrawProps<'a>, mode: &DrawMode) {
        if run
            .glyphs()
            .iter()
            .any(|g| !matches!(&**g, Glyph::Outline(_)))
        {
            self.top.hit_unsupported = true;
            return;
        }
        self.object(props, |device, props| {
            device.draw_glyph_run(run, props, mode)
        });
    }

    fn push_clip_path(&mut self, path: &ClipPath) {
        self.top.push_clip_path(path);
        if let Some(p) = &mut self.page {
            p.push_clip_path(path);
        }
    }

    fn pop_clip(&mut self) {
        self.top.pop_clip();
        if let Some(p) = &mut self.page {
            p.pop_clip();
        }
    }

    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {
        self.top.hit_unsupported = true;
    }

    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
        self.top.hit_unsupported = true;
    }

    fn pop_transparency_group(&mut self) {
        self.top.hit_unsupported = true;
    }
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::{test_pdf::page, FastSessionCache};
    use crate::{FastPdf, RenderPath};

    fn render(resources: &str, ops: &str) -> (Vec<u8>, Option<RenderPath>) {
        let data = page(
            resources,
            ops,
            &["<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1] /C1 [0] >>".into()],
        );
        let doc = FastPdf::open(data).unwrap();
        let mut cache = FastSessionCache::new();
        let out = doc.render_fit_with_session(0, 320, &mut cache).unwrap();
        (out.rgba, cache.last_path())
    }

    #[test]
    fn clipped_translucent_outlines_and_text_are_independent_of_the_curve() {
        let resources = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
            /ExtGState << /Half#20Tone << /ca .5 /CA .6 /TR 5 0 R >> >>";
        let ops = "q /Half#20Tone gs 8.3 4 81.1 80 re W n .2 .1 .7 rg \
            BT /F 24 Tf 4 40 Td (Reading) Tj ET 3 w .2 .1 .7 RG 0 20 m 100 40 l S Q";
        let (with, path) = render(resources, ops);
        assert_eq!(path, Some(RenderPath::Groups));
        let (without, _) = render(&resources.replace("/TR 5 0 R", ""), ops);
        assert!(with.chunks_exact(4).filter(|p| p[0] < 225).count() > 1200);
        let diff = with
            .iter()
            .zip(&without)
            .filter(|(a, b)| a.abs_diff(**b) > 1)
            .count();
        assert_eq!(diff, 0);
    }

    #[test]
    fn transfer_and_translucent_paint_use_the_same_calibrated_backdrop() {
        let resources = "/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [.95047 1 1.08883] \
            /Gamma 1 >>] >> /ExtGState << /A << /TR 5 0 R >> /B << /ca .5 >> >>";
        let ops = "/A gs .5 g 0 0 100 100 re f /B gs .25 g 50 0 50 100 re f";
        let (rgba, path) = render(resources, ops);
        assert_eq!(path, Some(RenderPath::Groups));
        // The opaque half transfers 188 to 67. The translucent half
        // instead blends equal amounts of the untreated 188 and 137.
        for (x, expected) in [(80, 67), (240, 163)] {
            let at = (160 * 320 + x) * 4;
            let got = &rgba[at..at + 3];
            assert!(
                got.iter().all(|v| v.abs_diff(expected) <= 1),
                "{x}: {got:?}"
            );
        }
    }

    #[test]
    fn a_first_screen_blend_uses_the_transparent_page_backdrop() {
        let resources = "/ExtGState << /A << /TR 5 0 R /BM /Screen >> >>";
        let (rgba, path) = render(resources, "/A gs 1 0 0 rg 0 0 100 100 re f");
        assert_eq!(path, Some(RenderPath::Groups));
        let at = (160 * 320 + 160) * 4;
        assert_eq!(&rgba[at..at + 4], [255, 0, 0, 255]);
    }

    #[test]
    fn overlapping_transfers_and_clip_boundaries_do_not_leak() {
        let resources = "/ExtGState << /A << /TR2 5 0 R >> /B << /ca .25 >> >>";
        let ops = "/A gs .2 .4 .6 rg 0 0 100 100 re f q 20 40 70 40 re W n /B gs \
            1 0 0 rg 0 0 50 100 re f Q 0 1 0 rg 40 45 8 30 re f";
        let (with, path) = render(resources, ops);
        assert_eq!(path, Some(RenderPath::Groups));
        let at = |x: usize, y: usize| {
            let p = (320 * (319 - y) + x) * 4;
            &with[p..p + 3]
        };
        assert_eq!(at(63, 160), &[204, 153, 102]);
        // 0.75 * 102 is exactly halfway between two byte levels.
        assert!(matches!(at(64, 160), [102, 76 | 77, 115]));
        assert_eq!(at(137, 160), &[255, 0, 255]);
        assert_eq!(at(160, 160), &[204, 153, 102]);
    }
}
