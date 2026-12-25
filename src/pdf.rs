//! Minimal PDF opening & safe pixel extraction helpers for `pdf_fast`.

pub(crate) mod annotations;
mod fields;
pub(crate) use fields::standard_face;
mod strings;
pub(crate) use strings::text_string;
pub(crate) mod glyph;
pub(crate) mod markup;

use std::sync::Arc;

use hayro::hayro_interpret::RectExt;
use hayro::hayro_syntax::object::{dict::keys, Dict, ObjRef, Object, Stream};
use hayro::hayro_syntax::page::{Page, Rotation, A4};
use hayro::vello_cpu::kurbo::{Affine, Rect};
use hayro::vello_cpu::peniko::{ImageQuality, ImageSampler};
use hayro::vello_cpu::{Image, ImageSource, PaintType, Pixmap, RenderContext};

use crate::error::{ReaderError, Result};

/// Keep the requested transform separate from rounding the storage for a
/// page. Only an explicit pair of output dimensions stretches the artwork.
#[derive(Clone, Copy)]
pub(crate) enum PageTarget {
    Fit(u32),
    Scale(f32),
    Exact(u32, u32),
}

impl PageTarget {
    pub(crate) fn resolve(self, w: f64, h: f64) -> Result<(u32, u32, Affine)> {
        if !w.is_finite() || !h.is_finite() || w <= 0. || h <= 0. {
            return Err(ReaderError::EmptyRegion);
        }
        let (width, height, transform) = match self {
            Self::Fit(0) => return Err(ReaderError::EmptyRegion),
            Self::Fit(side) => {
                let longest = w.max(h);
                let fit = |pt: f64| ((pt * f64::from(side) / longest).round() as u32).max(1);
                (fit(w), fit(h), Affine::scale(f64::from(side) / longest))
            }
            Self::Scale(scale) => {
                if !scale.is_finite() || scale <= 0. {
                    return Err(ReaderError::EmptyRegion);
                }
                let scale = f64::from(scale);
                // The public dimensions and scale are f32. Round their
                // product to that precision before taking the ceiling so
                // e.g. 0.2 × 1000 doesn't allocate a blank 201st row.
                let pixels = |pt: f64| (((pt * scale) as f32).ceil() as u32).max(1);
                (pixels(w), pixels(h), Affine::scale(scale))
            }
            Self::Exact(width, height) => (
                width,
                height,
                Affine::scale_non_uniform(f64::from(width) / w, f64::from(height) / h),
            ),
        };
        check_output_size(width, height)?;
        Ok((width, height, transform))
    }
}

/// The output surface must fit the rasterizer and the same pixel budget
/// used for image decoding. Check before any shortcut allocates a surface.
pub(crate) fn check_output_size(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(ReaderError::EmptyRegion);
    }
    if width.max(height) > u32::from(u16::MAX)
        || u64::from(width) * u64::from(height) > crate::pdf_fast::MAX_SAFE_IMAGE_PIXELS
    {
        return Err(ReaderError::Pdf(format!(
            "render target {width}x{height} exceeds rasterizer limits"
        )));
    }
    Ok(())
}

/// Read an inheritable entry when we need the original dictionary or need
/// to distinguish a missing entry from a value supplied by the parser.
pub(crate) fn inherited<'a, T: TryFrom<Object<'a>>>(page: &Page<'a>, key: &[u8]) -> Option<T> {
    let mut node = page.raw().clone();
    // Detect a cycle with one periodically refreshed anchor, as in the
    // streaming walk. Even a one-page file can have many intermediate nodes.
    let mut anchor = node.data().as_ptr();
    for depth in 1_usize..=4096 {
        if let Some(value) = node.get::<Object<'a>>(key).and_then(|o| o.try_into().ok()) {
            return Some(value);
        }
        node = node.get::<Dict<'_>>(keys::PARENT)?;
        let next = node.data().as_ptr();
        if next == anchor {
            return None;
        }
        if depth.is_power_of_two() {
            anchor = next;
        }
    }
    None
}

pub(crate) fn acro_form<'a>(page: &Page<'a>) -> Option<Dict<'a>> {
    let xref = page.xref();
    xref.get::<Dict<'_>>(xref.root_id())?.get(b"AcroForm")
}

/// Generated widgets and free text can name fonts that appear nowhere
/// in page resources. Existing appearance streams use their own resources.
pub(crate) fn appearance_fonts<'a>(page: &Page<'a>) -> Option<Dict<'a>> {
    let fonts = acro_form(page)?.get::<Dict<'_>>(b"DR")?.get(keys::FONT)?;
    annotations::visible(page)
        .any(|a| !a.has_appearance && fields::is_variable(&a.dict))
        .then_some(fonts)
}

/// The normal appearances visible on screen, in document order.
pub(crate) fn normal_appearances<'a>(page: &Page<'a>) -> impl Iterator<Item = Stream<'a>> + 'a {
    annotations::visible(page).filter_map(|a| a.appearance)
}

/// Use the media when the crop is empty or disjoint. If even the media is
/// missing or degenerate, use the common 8.5 by 11 inch viewer fallback.
pub(crate) fn visible_box(media: Option<Rect>, crop: Option<Rect>) -> Rect {
    let valid = |r: &Rect| r.is_finite() && r.width() > 0. && r.height() > 0.;
    let paper = media.filter(valid).unwrap_or(Rect::new(0., 0., 612., 792.));
    crop.map(|r| r.intersect(paper))
        .filter(valid)
        .unwrap_or(paper)
}

/// The stock clip is not usable when the parser substituted a page
/// size or rounded a subunit dimension up to one.
pub(crate) fn needs_box_recovery(page: &Page<'_>) -> bool {
    let crop = page.intersected_crop_box();
    let media = page.media_box();
    crop.width() < 1.
        || crop.height() < 1.
        || (media.width() == A4.width() && media.height() == A4.height())
}

type InheritedBoxMap = std::collections::HashMap<(ObjRef, &'static [u8]), Option<Rect>>;

/// Resolving /Parent parses the parent's dictionary, including a potentially
/// wide /Kids array. Memoize each inherited box (including its absence) by
/// parent reference within this document. Local overrides never enter here.
#[derive(Default)]
pub(crate) struct BoxCache {
    parents: std::sync::Mutex<InheritedBoxMap>,
}

impl BoxCache {
    pub fn geometry(&self, page: &Page<'_>) -> (f64, f64, Affine) {
        box_geometry(resolve_crop(page, Some(self)), page.rotation())
    }
}

pub(crate) fn crop_box(page: &Page<'_>) -> Rect {
    resolve_crop(page, None)
}

/// ISO 32000-1 §§7.7.3.4 and 14.11.2. Intersect the inherited boxes
/// before subtracting endpoints. Hayro stores each rectangle coordinate
/// at f32 precision. For a small crop far from the origin, rounding each
/// endpoint independently can lose whole pixels after applying /UserUnit.
fn resolve_crop(page: &Page<'_>, cache: Option<&BoxCache>) -> Rect {
    // Even two apparently integral endpoints can have lost different
    // fractions during conversion. Read each box at the source precision.
    let parent = cache.and_then(|c| Some((c, page.raw().get_ref(keys::PARENT)?)));
    let precise = |key: &'static [u8]| {
        let read = || {
            let [x0, y0, x1, y1] = inherited::<[f64; 4]>(page, key)?;
            Some(Rect::new(x0, y0, x1, y1).abs())
        };
        let Some((cache, id)) = parent.filter(|_| !page.raw().contains_key(key)) else {
            return read();
        };
        let Ok(mut entries) = cache.parents.lock() else {
            return read();
        };
        if let Some(value) = entries.get(&(id, key)) {
            return *value;
        }
        let value = read();
        if entries.len() < 8192 {
            entries.insert((id, key), value);
        }
        value
    };
    let media = precise(keys::MEDIA_BOX).or_else(|| {
        let r = page.media_box();
        (r.width() != A4.width() || r.height() != A4.height()).then(|| r.to_kurbo())
    });
    visible_box(media, precise(keys::CROP_BOX))
}

/// A user-space unit normally measures one point. Large-format drawings
/// can specify a different physical size on the leaf page. A fit or an
/// exact pixel grid is independent of that size.
pub(crate) fn points_per_unit(unit: Option<f32>) -> f32 {
    unit.filter(|v| v.is_normal() && *v > 0.).unwrap_or(1.)
}

pub(crate) fn user_unit(page: &Page<'_>) -> f32 {
    points_per_unit(page.raw().get::<f32>(keys::USER_UNIT))
}

pub(crate) fn physical_size(w: f64, h: f64, unit: f32) -> (f32, f32) {
    let unit = f64::from(unit);
    ((w * unit) as f32, (h * unit) as f32)
}

pub(crate) fn page_dimensions(page: &Page<'_>) -> (f64, f64) {
    let (w, h, _) = page_geometry(page);
    (w, h)
}

pub(crate) fn page_transform(page: &Page<'_>) -> Affine {
    page_geometry(page).2
}

pub(crate) fn page_geometry(page: &Page<'_>) -> (f64, f64, Affine) {
    box_geometry(crop_box(page), page.rotation())
}

/// Both readers use the same dimensions and origin for the rotated crop,
/// in page coordinates before applying the physical unit.
pub(crate) fn box_geometry(r: Rect, rotation: Rotation) -> (f64, f64, Affine) {
    let (w, h) = (r.width(), r.height());
    let (width, height, coeffs) = match rotation {
        Rotation::None => (w, h, [1., 0., 0., -1., -r.x0, r.y1]),
        Rotation::Horizontal => (h, w, [0., 1., 1., 0., -r.y0, -r.x0]),
        Rotation::Flipped => (w, h, [-1., 0., 0., 1., r.x1, -r.y0]),
        Rotation::FlippedHorizontal => (h, w, [0., -1., -1., 0., r.y1, r.x1]),
    };
    (width, height, Affine::new(coeffs))
}

/// Convert a page rendered on white to straight RGBA. Each compositing
/// step in an 8-bit pipeline can lose a fraction of an alpha unit, even
/// with opaque paper behind the marks. Composite any residual transparency
/// over that same white. Intermediate masks and textures retain their alpha.
pub(crate) fn finish_page(mut rgba: Vec<u8>) -> Vec<u8> {
    // Most of a page is already opaque. Test a cache line at a time
    // without branching on each pixel or writing back unchanged paper.
    const ALPHA: u128 = 0xff000000_ff000000_ff000000_ff000000;
    for block in rgba.chunks_mut(64) {
        if let [a, b, c, d] = block.as_chunks::<16>().0 {
            let common = u128::from_le_bytes(*a)
                & u128::from_le_bytes(*b)
                & u128::from_le_bytes(*c)
                & u128::from_le_bytes(*d);
            if common & ALPHA == ALPHA {
                continue;
            }
        }
        for pixel in block.chunks_exact_mut(4) {
            if pixel[3] != 255 {
                let white = 255 - pixel[3];
                for channel in pixel {
                    *channel = channel.saturating_add(white);
                }
            }
        }
    }
    rgba
}

pub(crate) fn opaque_pixmap_to_rgba(pixmap: &Pixmap) -> Vec<u8> {
    finish_page(pixmap.data_as_u8_slice().to_vec())
}

/// Move typed premultiplied pixels into Vello without a second allocation.
pub(crate) fn premul_pixmap(
    pixels: Vec<hayro::vello_cpu::color::PremulRgba8>,
    width: u16,
    height: u16,
) -> Pixmap {
    use hayro::vello_cpu::{peniko::ImageAlphaType, PixelMetadata};
    Pixmap::from_parts(
        bytemuck::cast_vec(pixels),
        width,
        height,
        PixelMetadata::new(ImageAlphaType::AlphaPremultiplied, true),
    )
}

/// Composite a device-space patch on the current clip, pixel for pixel.
/// Return the bytes retained by the drawing commands for batch accounting.
pub(crate) fn paint_patch(
    ctx: &mut RenderContext,
    x: f64,
    y: f64,
    pixmap: impl Into<Arc<Pixmap>>,
) -> usize {
    let pixmap = pixmap.into();
    let w = usize::from(pixmap.width());
    let h = usize::from(pixmap.height());
    let state = ctx.take_current_state();
    ctx.set_paint_transform(Affine::translate((x, y)));
    ctx.set_paint(PaintType::Image(Image {
        image: ImageSource::Pixmap(pixmap),
        sampler: ImageSampler {
            quality: ImageQuality::Low,
            ..Default::default()
        },
    }));
    ctx.fill_rect(&Rect::new(x, y, x + w as f64, y + h as f64));
    ctx.restore_state(state);
    w * h * 4 + size_of::<Pixmap>() + size_of::<Image>()
}

#[test]
fn finish_page_composites_premultiplied_channels_over_paper() {
    let bytes = vec![12, 34, 55, 255, 0, 42, 128, 128, 0, 0, 0, 0];
    assert_eq!(
        finish_page(bytes),
        [12, 34, 55, 255, 127, 169, 255, 255, 255, 255, 255, 255]
    );
}

#[test]
fn finish_page_checks_every_alpha_lane_and_the_partial_block() {
    for len in 16..=33 {
        for index in 0..len {
            let mut input = [12, 23, 34, 255].repeat(len);
            input[index * 4 + 3] = 100;
            let mut expected = [12, 23, 34, 255].repeat(len);
            expected[index * 4..][..4].copy_from_slice(&[167, 178, 189, 255]);
            assert_eq!(finish_page(input), expected);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::test_pdf::{document, page, stream};
    use crate::{FastPdf, Raster};

    fn render(bytes: Vec<u8>, side: u32) -> Raster {
        FastPdf::open(bytes).unwrap().render_fit(0, side).unwrap()
    }

    fn sample(raster: &Raster, x: u32, y: u32) -> &[u8] {
        let at = ((y * raster.width + x) * 4) as usize;
        &raster.rgba[at..at + 4]
    }

    #[test]
    fn an_unusable_image_does_not_erase_the_rest_of_the_page() {
        for dims in [
            "/Width 0 /Height 12",
            "/Height 6",
            "/Width /Invalid /Height 5",
        ] {
            let pdf = page(
                "/XObject << /Stamp 5 0 R >>",
                "0 0 1 rg 0 0 50 100 re f q /Stamp Do Q 1 0 0 rg 50 0 50 100 re f",
                &[stream(
                    &format!("/Subtype /Image /ColorSpace /DeviceGray /BitsPerComponent 8 {dims}"),
                    "X",
                )],
            );
            let r = render(pdf, 180);
            assert_eq!(sample(&r, 20, 40), [0, 0, 255, 255]);
            assert_eq!(sample(&r, 160, 40), [255, 0, 0, 255]);
        }
    }

    #[test]
    fn compressed_axis_does_not_blur_an_enlarged_barcode_axis() {
        // Two vertical bars. The source rows shrink to five device pixels,
        // the columns grow to 200 each. Interpolation is explicitly off.
        let pdf = page(
            "/XObject << /Bars 5 0 R >>",
            "q 80 0 0 1 10 50 cm /Bars Do Q",
            &[stream(
                "/Subtype /Image /ColorSpace /DeviceGray /BitsPerComponent 8 \
                 /Width 2 /Height 64 /Interpolate false /Filter /ASCIIHexDecode",
                &("00ff".repeat(64) + ">"),
            )],
        );
        let r = render(pdf, 500);
        assert_eq!(sample(&r, 249, 247), [0, 0, 0, 255]);
        assert_eq!(sample(&r, 250, 247), [255; 4]);
    }

    #[test]
    fn reduced_charts_distinguish_thin_positive_widths_from_device_hairlines() {
        for (width, sy, expected) in [("0.05", "1", 0.25), ("0.2", "0.1", 0.1), ("0", "0.1", 1.)] {
            let pdf = page(
                "/XObject << /Plot 5 0 R >>",
                &format!("q 1 0 0 {sy} 0 20 cm /Plot Do Q"),
                &[stream(
                    "/Subtype /Form /BBox [0 0 100 60] /Group << /S /Transparency >>",
                    &format!("{width} w 20 35 m 80 35 l S"),
                )],
            );
            let r = render(pdf, 500);
            let ink: f64 = r
                .rgba
                .chunks_exact(4)
                .map(|p| f64::from(255 - p[0]) / 255.)
                .sum::<f64>()
                / 300.;
            assert!(
                (ink - expected).abs() < 0.025,
                "width {width}, scale {sy}: {ink} vs {expected}"
            );
        }
    }

    #[test]
    fn small_stencils_keep_fractional_coverage_instead_of_growing_to_pixel_edges() {
        // A completely inked image mask has the area of the transformed
        // unit square, even when its edges cut through the output grid.
        for (matrix, area) in [
            ("0.5 0 0 0.8 8.05 9.05", 10.),
            ("0.8 0.4 -0.4 0.8 13.05 15.05", 20.),
        ] {
            let pdf = page(
                "/XObject << /Stamp 5 0 R >>",
                &format!("q {matrix} cm /Stamp Do Q"),
                &[stream(
                    "/Subtype /Image /ImageMask true /BitsPerComponent 1 \
                         /Width 1 /Height 1 /Filter /ASCIIHexDecode",
                    "00>",
                )],
            );
            let r = render(pdf, 500);
            let ink: f64 = r
                .rgba
                .chunks_exact(4)
                .map(|p| f64::from(255 - p[0]) / 255.)
                .sum();
            assert!(
                (ink - area).abs() < 0.2,
                "{matrix} drew {ink} instead of {area}"
            );
        }
    }

    #[test]
    fn a_shrunk_mask_retains_its_ink_area_under_translation_rotation_and_reflection() {
        // One of four columns is inked. Before scaling, its width is
        // exactly one quarter of the image, independent of grid alignment.
        for matrix in [
            "0.5 0 0 0.3 8.05 9.05",
            "0 -0.5 0.3 0 8.08 9.02",
            "-0.5 0 0 0.3 8.11 9.03",
        ] {
            let pdf = page(
                "/XObject << /Sig 5 0 R >>",
                &format!("q 0 0 1 rg {matrix} cm /Sig Do Q"),
                &[stream(
                    "/Subtype /Image /ImageMask true /BitsPerComponent 1 \
                          /Width 4 /Height 2 /Filter /ASCIIHexDecode",
                    "7f7f>",
                )],
            );
            let r = render(pdf, 500);
            assert!(r.rgba.chunks_exact(4).all(|p| p[2] == 255 && p[3] == 255));
            let ink: f64 = r
                .rgba
                .chunks_exact(4)
                .map(|p| f64::from(255 - p[0]) / 255.)
                .sum();
            assert!((ink - 2.5 * 1.5 / 4.).abs() < 0.012, "{matrix}: ink {ink}");
        }
    }

    #[test]
    fn a_downscaled_stencil_uses_the_callers_ink_and_keeps_the_paper_visible() {
        let pdf = page(
            "/XObject << /Mark 5 0 R >>",
            "1 1 0 rg 0 0 100 100 re f 0 0 1 rg 80 0 0 1 10 50 cm /Mark Do",
            &[stream(
                "/Subtype /Image /ImageMask true /Width 8 /Height 64 \
                 /Interpolate false /BitsPerComponent 1 /Filter /ASCIIHexDecode",
                &("0f".repeat(64) + ">"),
            )],
        );
        let r = render(pdf, 500);
        assert_eq!(sample(&r, 249, 247), [0, 0, 255, 255]);
        assert_eq!(sample(&r, 250, 247), [255, 255, 0, 255]);
    }

    #[test]
    fn invalid_destination_sizes_are_rejected_before_painting() {
        let doc = FastPdf::open(page("", "0 0 10 10 re f", &[])).unwrap();
        assert!(doc.render_exact(0, 1., 0, 100).is_err());
        assert!(doc.render(0, f32::NAN).is_err());
        assert!(doc.render_fit(0, 0).is_err());
        assert!(doc.render_exact(0, 1., 65_536, 1).is_err());
        assert!(doc.render_exact(0, 1., u32::MAX, u32::MAX).is_err());
    }

    #[test]
    fn fitting_rounds_the_buffer_without_stretching_the_artwork() {
        use crate::pdf_fast::FastPersistentState;
        let src = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 77.5 100] \
             /Resources << >> /Contents 4 0 R >>"
                .into(),
            stream("", "0 0 70 100 re f"),
        ]);
        let doc = FastPdf::open(src).unwrap();
        for zoom in [1_u32, 9] {
            let side = zoom * 100;
            let x = 70 * zoom;
            let w = (155 * zoom).div_ceil(2);
            for r in [
                doc.render_fit(0, side).unwrap(),
                doc.render_fit_with_cache(0, side, &hayro::RenderCache::new())
                    .unwrap(),
                doc.render_fit_with_persistent(0, side, &mut FastPersistentState::new())
                    .unwrap(),
                doc.render(0, zoom as f32).unwrap(),
            ] {
                assert_eq!((r.width, r.height), (w, side));
                assert!(sample(&r, x - 1, side / 2)[0] < 5);
                assert!(sample(&r, x, side / 2)[0] > 250);
            }
            // Explicit output dimensions still scale each axis independently.
            let stretched = doc.render_exact(0, 1., w, side).unwrap();
            assert!(sample(&stretched, x, side / 2)[0] < 200);
        }
    }

    #[test]
    fn cached_forms_preserve_their_input_and_the_remaining_graphics_state() {
        use crate::pdf_fast::{FastSessionCache, RenderPath};
        let form = stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 24 24]",
            "2 2 20 20 re f 4 4 16 16 re S",
        );
        let doc = FastPdf::open(page(
            "/XObject << /Mark 5 0 R >>",
            "1 0 0 rg q 1 0 0 1 10 10 cm 0 1 0 rg 0 0 1 RG 2 w \
             /Mark Do 35 2 16 20 re f Q 10 60 15 20 re f \
             q 1 0 0 1 55 55 cm /Mark Do Q",
            &[form],
        ))
        .unwrap();
        let mut session = FastSessionCache::new();
        let first = doc.render_fit_with_session(0, 600, &mut session).unwrap();
        assert_eq!(session.last_path(), Some(RenderPath::Device));
        assert_eq!(sample(&first, 120, 480), [0, 255, 0, 255]);
        assert_eq!(sample(&first, 300, 480), [0, 255, 0, 255]);
        assert_eq!(sample(&first, 90, 180), [255, 0, 0, 255]);
        for _ in 0..3 {
            let again = doc.render_fit_with_session(0, 600, &mut session).unwrap();
            assert_eq!(sample(&again, 120, 480), [0, 255, 0, 255]);
            assert_eq!(sample(&again, 300, 480), [0, 255, 0, 255]);
            assert_eq!(sample(&again, 90, 180), [255, 0, 0, 255]);
            assert!(first.rgba == again.rgba);
        }
    }

    #[test]
    fn a_cached_mark_may_inherit_different_resources_on_each_page() {
        use crate::pdf_fast::FastSessionCache;
        let leaf = |i| {
            format!(
                "<< /Type /Page /Parent 2 0 R /Contents 5 0 R \
            /Resources << /XObject << /Mark 6 0 R /Shape {i} 0 R >> >> >>"
            )
        };
        let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100]";
        let doc = FastPdf::open(document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /MediaBox [0 0 100 100] /Count 2 /Kids [3 0 R 4 0 R] >>".into(),
            leaf(7),
            leaf(8),
            stream("", "/Mark Do"),
            stream(form, "/Shape Do"),
            stream(form, "1 0 0 rg 0 0 100 100 re f"),
            stream(form, "0 0 1 rg 0 0 100 100 re f"),
        ]))
        .unwrap();
        let mut session = FastSessionCache::new();
        for p in [0, 0, 1, 0, 1, 1] {
            let r = doc.render_fit_with_session(p, 500, &mut session).unwrap();
            let color = if p == 0 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            };
            assert_eq!(sample(&r, 250, 250), color);
        }
    }

    #[test]
    fn screen_annotations_respect_visibility_and_selected_appearance() {
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 90 30] /Resources << >> \
                /Contents 4 0 R /Annots [5 0 R 6 0 R 7 0 R] >>"
                .into(),
            stream("", "0 1 0 rg 0 0 90 30 re f"),
            "<< /Subtype /Stamp /Rect [0 0 30 30] /F 36 /AP << /N 8 0 R >> >>".into(),
            "<< /Subtype /Widget /Rect [30 0 60 30] /AS /On \
                /AP << /N << /Off 8 0 R /On 9 0 R >> >> >>"
                .into(),
            "<< /Subtype /Stamp /Rect [60 0 90 30] /F 2 /AP << /N 8 0 R >> >>".into(),
            stream(
                "/Subtype /Form /BBox [0 0 10 10]",
                "1 0 0 rg 0 0 10 10 re f",
            ),
            stream(
                "/Subtype /Form /BBox [12 8 22 18]",
                "0 0 1 rg 12 8 10 10 re f",
            ),
        ]);
        for side in [180, 900] {
            let r = render(pdf.clone(), side);
            assert_eq!(sample(&r, side / 6, side / 6), [0, 255, 0, 255]);
            assert_eq!(sample(&r, side / 2, side / 6), [0, 0, 255, 255]);
            assert_eq!(sample(&r, side * 5 / 6, side / 6), [0, 255, 0, 255]);
        }
    }

    #[test]
    fn a_shaded_page_keeps_its_stamp() {
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Annots [6 0 R] \
                /Resources << /Shading << /Sky << /ShadingType 1 /ColorSpace /DeviceRGB \
                    /Domain [0 100 0 100] /Function 5 0 R >> >> >> /Contents 4 0 R >>"
                .into(),
            stream("", "/Sky sh"),
            stream(
                "/FunctionType 4 /Domain [0 100 0 100] /Range [0 1 0 1 0 1]",
                "{ pop pop 0 0 1 }",
            ),
            "<< /Subtype /Stamp /Rect [25 25 75 75] /AP << /N 7 0 R >> >>".into(),
            stream("/Subtype /Form /BBox [0 0 1 1]", "1 0 0 rg 0 0 1 1 re f"),
        ]);
        for side in [180, 600] {
            let r = render(pdf.clone(), side);
            assert_eq!(sample(&r, side / 2, side / 2), [255, 0, 0, 255]);
            assert_eq!(sample(&r, side / 8, side / 8), [0, 0, 255, 255]);
        }
    }

    #[test]
    fn a_nonisolated_highlight_blends_with_the_page_ink() {
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Annots [5 0 R] \
                /Resources << >> /Contents 4 0 R >>"
                .into(),
            stream("", "0 g 30 0 10 100 re f"),
            "<< /Subtype /Highlight /Rect [10 40 90 60] /AS /On \
                /AP << /N << /On 6 0 R >> >> >>"
                .into(),
            stream(
                "/Subtype /Form /BBox [0 0 80 20] /Resources << /XObject << /Ink 7 0 R >> >>",
                "/Ink Do",
            ),
            stream(
                "/Subtype /Form /BBox [0 0 80 20] /Group << /S /Transparency >> \
                /Resources << /ExtGState << /G << /BM /Multiply >> >> >>",
                "/G gs 1 1 0 rg 0 0 80 20 re f",
            ),
        ]);
        for side in [200, 800] {
            let r = render(pdf.clone(), side);
            assert_eq!(sample(&r, side * 35 / 100, side / 2), [0, 0, 0, 255]);
            assert_eq!(sample(&r, side / 2, side / 2), [255, 255, 0, 255]);
            assert_eq!(sample(&r, side / 2, side / 3), [255; 4]);
        }
    }

    #[test]
    fn type3_widths_word_spacing_and_inherited_paints_are_independent() {
        // An unencoded single-byte 32 still contributes Tw. A d1 program
        // supplies shapes, ignoring colour changes inside the CharProc.
        let font = "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
             /FontMatrix [.01 0 0 .01 0 0] /CharProcs << /Bar 6 0 R /Dot 7 0 R >> \
             /FirstChar 65 /LastChar 66 /Widths [100 100] \
             /Encoding << /Type /Encoding /Differences [65 /Bar /Dot] >> >>";
        for mode in [0, 1, 2, 4, 5, 6] {
            let pdf = page(
                "/Font << /Symbols 5 0 R >>",
                &format!(
                    "0 0 1 rg 1 0 0 RG BT /Symbols 20 Tf 10 40 Td {mode} Tr 15 Tw ( A B) Tj ET"
                ),
                &[
                    font.into(),
                    stream(
                        "",
                        "100 0 0 0 100 100 d1 0 1 0 RG 20 w 0 J 0 j [] 0 d 10 50 m 90 50 l S",
                    ),
                    stream("", "100 0 0 0 100 100 d1 0 1 0 rg 10 10 80 80 re f"),
                ],
            );
            let r = render(pdf, 400);
            assert_eq!(sample(&r, 4 * 20, 200), [255; 4]);
            assert_eq!(sample(&r, 4 * 35, 200), [255, 0, 0, 255], "mode {mode}");
            assert_eq!(sample(&r, 4 * 35, 4 * 43), [255; 4]);
            assert_eq!(sample(&r, 4 * 50, 200), [255; 4]);
            assert_eq!(sample(&r, 4 * 70, 200), [0, 0, 255, 255], "mode {mode}");
        }
    }

    #[test]
    fn invisible_type3_glyphs_only_advance_the_text_position() {
        let pdf = page(
            "/Font << /Block 5 0 R >>",
            "0 0 1 rg BT /Block 20 Tf 10 40 Td 3 Tr (AA) Tj 0 Tr (A) Tj ET",
            &[
                "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
                 /FontMatrix [.01 0 0 .01 0 0] /CharProcs << /Box 6 0 R >> \
                 /FirstChar 65 /LastChar 65 /Widths [100] \
                 /Encoding << /Type /Encoding /Differences [65 /Box] >> >>"
                    .into(),
                stream("", "100 0 0 0 100 100 d1 0 0 100 100 re f"),
            ],
        );
        for side in [180, 600] {
            let r = render(pdf.clone(), side);
            assert_eq!(sample(&r, side / 5, side / 2), [255; 4]);
            assert_eq!(sample(&r, 3 * side / 5, side / 2), [0, 0, 255, 255]);
        }
    }

    #[test]
    fn sibling_geometry_keeps_each_leaf_override_with_the_right_parent() {
        let data = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 5 /Resources << >> /MediaBox [0 0 120 210] >>".into(),
            "<< /Type /Pages /Kids [5 0 R 6 0 R 7 0 R] /Count 3 /Parent 2 0 R /CropBox [10.1 3 80.3 35] >>".into(),
            "<< /Type /Pages /Kids [8 0 R 9 0 R] /Count 2 /Parent 2 0 R /Rotate 90 >>".into(),
            "<< /Type /Page /Parent 3 0 R /CropBox [0 0 70 50] /MediaBox [0 0 40 110] >>".into(),
            "<< /Type /Page /Parent 3 0 R /UserUnit 10 >>".into(),
            "<< /Type /Page /Parent 3 0 R /MediaBox [4 5 115 220] /Rotate 90 >>".into(),
            "<< /Type /Page /Parent 4 0 R /CropBox 10 0 R >>".into(),
            "<< /Type /Page /Parent 4 0 R >>".into(),
            "[0 0 55 72]".into(),
        ]);
        let doc = FastPdf::open(data.clone()).unwrap();
        let mut stream = crate::StreamingPdf::from_bytes(data).unwrap();
        let dims = [
            (40., 50.),
            (702., 320.),
            (30., 70.2),
            (72., 55.),
            (210., 120.),
        ];
        for i in [0, 4, 1, 2, 3, 4, 0, 2, 1, 3] {
            assert_eq!(doc.page_size(i).unwrap(), dims[i]);
            assert_eq!(doc.page_size(i).unwrap(), stream.page_size(i).unwrap());
            let (w, h, _) = super::page_geometry(doc.page(i).unwrap());
            assert_eq!(
                super::physical_size(w, h, super::user_unit(doc.page(i).unwrap())),
                dims[i]
            );
        }
    }

    #[test]
    fn fractional_endpoints_can_both_look_integral_at_lower_precision() {
        let bytes = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 14400 14400] \
               /CropBox [12001.0001 10 12002.0004 11] /Resources << >> >>"
                .into(),
            "<< /Type /Page /Parent 2 0 R /UserUnit 1000 /Contents 4 0 R >>".into(),
            stream("", "0 0 1 rg 12001.0001 10 1.0003 1 re f"),
        ]);
        let mut sparse = crate::StreamingPdf::from_bytes(bytes.clone()).unwrap();
        let direct = FastPdf::open(bytes).unwrap();
        assert_eq!(sparse.page_size(0).unwrap(), (1000.3, 1000.));
        assert_eq!(direct.page_size(0).unwrap(), sparse.page_size(0).unwrap());
        let raster = direct.render(0, 1.).unwrap();
        assert_eq!((raster.width, raster.height), (1001, 1000));
        let fit = direct.render_fit(0, 257).unwrap();
        assert!(fit.rgba == sparse.render_fit(0, 257).unwrap().rgba);
    }

    #[test]
    fn a_translated_crop_does_not_round_its_endpoints_before_subtraction() {
        // A detail in large-format user space. Zooming the detail should not
        // enlarge the rounding error of the two far-from-origin coordinates.
        let data = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [10800 0 11000 100] \
             /CropBox [10874.2 50 10874.4 50.5] /Rotate 90 /Resources << >> >>"
                .into(),
            "<< /Type /Page /Parent 2 0 R /UserUnit 1000 /Contents 4 0 R >>".into(),
            stream("", "0 0 1 rg 10874.2 50 .1 .5 re f"),
        ]);
        let mut sparse = crate::StreamingPdf::from_bytes(data.clone()).unwrap();
        let direct = FastPdf::open(data).unwrap();
        let size = (500., 200.);
        assert_eq!(sparse.page_size(0).unwrap(), size);
        assert_eq!(direct.page_size(0).unwrap(), size);
        let physical = direct.render(0, 1.).unwrap();
        assert_eq!((physical.width, physical.height), (500, 200));
        for raster in [
            direct.render_fit(0, 1000).unwrap(),
            sparse.render_fit(0, 1000).unwrap(),
        ] {
            assert_eq!((raster.width, raster.height), (1000, 400));
            assert_eq!(sample(&raster, 500, 199), [0, 0, 255, 255]);
            assert_eq!(sample(&raster, 500, 200), [255; 4]);
        }
    }

    #[test]
    fn a_remote_resource_owner_still_supplies_the_page_shading() {
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [5 0 R] /MediaBox [0 0 100 100] \
             /Resources << /Shading << /S << /ShadingType 1 /ColorSpace [/CalGray \
             << /WhitePoint [.9642 1 .8249] >>] /Matrix [100 0 0 100 0 0] /Function 3 0 R >> >> >> >>".into(),
            stream("/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]", "{ pop }"),
            stream("", "/S sh"),
        ];
        let mut parent = 2;
        for id in 5..165 {
            objects.push(format!(
                "<< /Type /Pages /Parent {parent} 0 R /Kids [{} 0 R] /Count 1 >>",
                id + 1
            ));
            parent = id;
        }
        objects.push(format!(
            "<< /Type /Page /Parent {parent} 0 R /Contents 4 0 R >>"
        ));
        let data = document(&objects);
        let mut sparse = crate::StreamingPdf::from_bytes(data.clone()).unwrap();
        let direct = FastPdf::open(data).unwrap();
        let a = direct.render_fit(0, 100).unwrap();
        let b = sparse.render_fit(0, 100).unwrap();
        assert_eq!(sample(&a, 49, 50), sample(&b, 49, 50));
        assert!(a.rgba == b.rgba);
    }

    #[test]
    fn physical_units_are_applied_before_rounding_a_small_crop() {
        let data = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] /Resources << >> /MediaBox [0 0 14400 14400] \
             /CropBox [12032.1 12005.7 12032.11 12005.704] >>"
                .into(),
            "<< /Type /Page /Parent 2 0 R /UserUnit 50000 /Contents 4 0 R /Thumb 5 0 R >>".into(),
            stream("", "0.5 g 12032.1 12005.7 .01 .004 re f"),
            stream(
                "/Subtype /Image /Width 5 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8",
                "zzzzzzzzzz",
            ),
        ]);
        let mut sparse = crate::StreamingPdf::from_bytes(data.clone()).unwrap();
        let direct = FastPdf::open(data).unwrap();
        assert_eq!(sparse.page_size(0).unwrap(), (500., 200.));
        assert_eq!(direct.page_size(0).unwrap(), (500., 200.));
        let full = direct.render(0, 1.).unwrap();
        assert_eq!((full.width, full.height), (500, 200));
        for tiny in [
            direct.render_fit(0, 5).unwrap(),
            sparse.render_fit(0, 5).unwrap(),
        ] {
            assert_eq!((tiny.width, tiny.height), (5, 2));
            assert_eq!(sample(&tiny, 2, 1), [128, 128, 128, 255]);
        }
    }

    #[test]
    fn a_reversed_offset_paper_box_does_not_add_a_blank_column() {
        let data = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [1255.42 792 643.42 0] /Resources << >> >>".into(),
            "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>".into(),
            stream("", "0 0 1 rg 643.42 0 612 792 re f"),
        ]);
        let mut sparse = crate::StreamingPdf::from_bytes(data.clone()).unwrap();
        let direct = FastPdf::open(data).unwrap();
        assert_eq!(sparse.page_size(0).unwrap(), (612., 792.));
        assert_eq!(direct.page_size(0).unwrap(), (612., 792.));
        let physical = direct.render(0, 1.).unwrap();
        assert_eq!((physical.width, physical.height), (612, 792));
        assert_eq!(sample(&physical, 611, 46), [0, 0, 255, 255]);
    }

    #[test]
    fn a_subunit_page_box_keeps_its_real_size_and_orientation() {
        for angle in [0, 90, 180, 270] {
            let data = document(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                "<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [-1 -1 1 1] \
                    /CropBox [-.25 -.125 .25 .625] >>"
                    .into(),
                format!(
                    "<< /Type /Page /Parent 2 0 R /Rotate {angle} /UserUnit 800 \
                      /Resources << >> /Contents 4 0 R >>"
                ),
                stream(
                    "",
                    "1 0 0 rg -.25 -.125 .5 .75 re f 0 0 1 rg -.25 -.125 .25 .375 re f",
                ),
            ]);
            let mut sparse = crate::StreamingPdf::from_bytes(data.clone()).unwrap();
            let doc = FastPdf::open(data).unwrap();
            let size = if angle % 180 == 0 {
                (400., 600.)
            } else {
                (600., 400.)
            };
            assert_eq!(doc.page_size(0).unwrap(), size);
            assert_eq!(sparse.page_size(0).unwrap(), size);
            let fit = doc.render_fit(0, 120).unwrap();
            assert_eq!(
                (fit.width, fit.height),
                (size.0 as u32 / 5, size.1 as u32 / 5)
            );
            let (x, y) = match angle {
                0 => (3, fit.height - 4),
                90 => (3, 3),
                180 => (fit.width - 4, 3),
                _ => (fit.width - 4, fit.height - 4),
            };
            assert_eq!(sample(&fit, x, y), [0, 0, 255, 255]);
            assert_eq!(
                sample(&fit, fit.width - 1 - x, fit.height - 1 - y),
                [255, 0, 0, 255]
            );
            assert!(fit.rgba == sparse.render_fit(0, 120).unwrap().rgba);
        }
    }

    #[test]
    fn user_units_scale_physical_paper_but_not_a_fitted_page() {
        let file = |unit: &str| {
            document(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                "<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [0 0 180 140] >>".into(),
                "<< /Type /Page /Parent 2 0 R /CropBox [10 20 90 60] /Rotate 90 \
                /UserUnit 5 0 R /Resources << >> /Contents 4 0 R >>"
                    .into(),
                stream("", "0 0 1 rg 10 20 40 20 re f"),
                unit.into(),
            ])
        };
        let reference = render(file("1"), 173);
        for (value, factor) in [("2.5", 2.5), (".5", 0.5), ("-1", 1.), ("0", 1.)] {
            let bytes = file(value);
            let doc = FastPdf::open(bytes.clone()).unwrap();
            let size = (40. * factor, 80. * factor);
            assert_eq!(doc.page_size(0).unwrap(), size);
            let r = doc.render(0, 1.5).unwrap();
            assert_eq!(
                (r.width, r.height),
                ((size.0 * 1.5) as u32, (size.1 * 1.5) as u32)
            );
            assert_eq!(sample(&r, 3, 3), [0, 0, 255, 255]);
            assert_eq!(sample(&r, r.width - 4, r.height - 4), [255; 4]);
            assert_eq!(doc.render_fit(0, 173).unwrap().rgba, reference.rgba);
            #[cfg(not(target_arch = "wasm32"))]
            {
                let mut streamed = crate::StreamingPdf::from_bytes(bytes).unwrap();
                assert_eq!(streamed.page_size(0).unwrap(), size);
                assert_eq!(streamed.render_fit(0, 173).unwrap().rgba, reference.rgba);
            }
        }
    }

    #[test]
    fn malformed_page_boxes_preserve_visible_art_and_inherited_paper() {
        for (parent, leaf, size) in [
            ("", "", (612., 792.)),
            ("", "/MediaBox [0 0 0 0]", (612., 792.)),
            (
                "/MediaBox [0 0 400 200]",
                "/CropBox [10 20 10 20]",
                (400., 200.),
            ),
            (
                "",
                "/MediaBox [0 0 400 200] /CropBox [500 0 600 100] /Rotate 90",
                (200., 400.),
            ),
            (
                "/MediaBox [0 0 400 200]",
                "/CropBox [0 0 120 60]",
                (120., 60.),
            ),
        ] {
            let pdf = document(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                format!("<< /Type /Pages /Count 1 /Kids [3 0 R] {parent} >>"),
                format!("<< /Type /Page /Parent 2 0 R {leaf} /Resources << >> /Contents 4 0 R >>"),
                stream("", "0 0 1 rg 0 0 50 50 re f"),
            ]);
            let doc = FastPdf::open(pdf).unwrap();
            assert_eq!(doc.page_size(0).unwrap(), size, "{parent} {leaf}");
            for side in [150, 850] {
                let r = doc.render_fit(0, side).unwrap();
                let y = if leaf.contains("/Rotate") {
                    3
                } else {
                    r.height - 4
                };
                assert_eq!(sample(&r, 3, y), [0, 0, 255, 255], "{parent} {leaf}");
                assert_eq!(sample(&r, r.width - 4, y), [255; 4]);
            }
        }
    }
}
