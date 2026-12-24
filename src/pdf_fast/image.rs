//! Raster images and stencils on the session device. Downsample only the
//! axes that shrink. Expanding the other axis here can blur sharp artwork
//! and turn even a two-column image into a very large temporary allocation.

use std::sync::Arc;

use hayro::hayro_interpret::{Image, ImageData, LumaData, Paint};
#[cfg(test)]
use hayro::hayro_syntax::object::Stream;
use hayro::kurbo::{Affine, Rect};
use hayro::vello_cpu::peniko::{Extend, ImageAlphaType, ImageQuality, ImageSampler};
use hayro::vello_cpu::{Image as VelloImage, ImageSource, PaintType, PixelMetadata, Pixmap};
use pic_scale::{
    ImageSize, ImageStore, ImageStoreMut, PicScaleError, Resampling, ResamplingFunction, Scaler,
};

use super::{DeepPatternDevice, Dict, Object};

pub(super) mod calibrated;
mod coverage;
pub(super) mod jpx;
pub(super) mod tiles;

pub(crate) use coverage::uses_paired_grid;
use coverage::{area_mask, paired_decoding_cost};

/// The interpreter treats the presence of a mask key as an override of
/// the graphics-state soft mask. Remove nulls and disabled masks first.
pub(super) fn needs_projection(dict: &Dict<'_>) -> bool {
    dict.contains_key(b"SMaskInData")
        || [b"Mask".as_slice(), b"SMask"].iter().any(|key| {
            dict.contains_key(key) && matches!(dict.get::<Object<'_>>(key), Some(Object::Null(_)))
        })
        || jpx::needs_projection(dict)
}

/// The lengths of the two transformed basis vectors determine resolution.
/// Translating a scan, including the translation in the PDF Y flip, should
/// never change which resolution the decoder picks.
fn projected_size(transform: Affine, width: u32, height: u32) -> (u32, u32) {
    let [a, b, c, d, ..] = transform.as_coeffs();
    let extent = |n: u32, scale: f64| ((f64::from(n) * scale).ceil() as u32).clamp(1, n.max(1));
    (extent(width, a.hypot(b)), extent(height, c.hypot(d)))
}

enum Samples {
    Raster(ImageData, Option<LumaData>),
    Stencil(LumaData, [u8; 4]),
}

impl Samples {
    fn pixels(self, size: (usize, usize), to: (usize, usize)) -> Option<Vec<u8>> {
        let gray = |plane: LumaData| {
            if size == to {
                Some(plane.data)
            } else {
                resample::<1>(&plane.data, size, to, |s, a, b| {
                    s.plan_planar_resampling(a, b)
                })
            }
        };
        let rgba = |pixels: Vec<[u8; 4]>| bytemuck::cast_vec(pixels);
        match self {
            Self::Stencil(plane, [r, g, b, alpha]) => {
                // Filter just the mask, and apply the ink once at output resolution.
                Some(rgba(
                    gray(plane)?
                        .into_iter()
                        .map(|v| {
                            let a = (u16::from(v) * u16::from(alpha) + 127) / 255;
                            [r, g, b, a as u8]
                        })
                        .collect(),
                ))
            }
            Self::Raster(ImageData::Luma(plane), None) => Some(rgba(
                gray(plane)?.into_iter().map(|v| [v, v, v, 255]).collect(),
            )),
            Self::Raster(ImageData::Rgb(rgb), None) => {
                let data = if size == to {
                    rgb.data
                } else {
                    resample::<3>(&rgb.data, size, to, |s, a, b| s.plan_rgb_resampling(a, b))?
                };
                Some(rgba(
                    data.chunks_exact(3)
                        .map(|p| [p[0], p[1], p[2], 255])
                        .collect(),
                ))
            }
            Self::Raster(image, Some(alpha)) => {
                let data = rgba(match image {
                    ImageData::Rgb(rgb) => rgb
                        .data
                        .chunks_exact(3)
                        .zip(alpha.data)
                        .map(|(p, a)| [p[0], p[1], p[2], a])
                        .collect(),
                    ImageData::Luma(luma) => luma
                        .data
                        .into_iter()
                        .zip(alpha.data)
                        .map(|(v, a)| [v, v, v, a])
                        .collect(),
                });
                if size == to {
                    Some(data)
                } else {
                    resample::<4>(&data, size, to, |s, a, b| {
                        s.plan_rgba_resampling(a, b, true)
                    })
                }
            }
        }
    }
}

impl<'a: 'd, 'd> crate::pdf::markup::AppearanceDevice<'a> for DeepPatternDevice<'d> {
    fn canvas(&mut self) -> Option<&mut hayro::vello_cpu::RenderContext> {
        Some(&mut self.ctx)
    }

    fn draw_appearance(
        &mut self,
        data: &[u8],
        resources: &hayro::hayro_syntax::page::Resources<'a>,
        context: &mut hayro::hayro_interpret::Context<'a>,
    ) {
        self.calibration = calibrated::for_scope(resources, || Some(data));
        hayro::hayro_interpret::interpret(
            hayro::hayro_syntax::content::TypedIter::new(data),
            resources,
            context,
            self,
        );
        self.calibration = None;
    }
}

impl DeepPatternDevice<'_> {
    pub(crate) fn paint_image(
        &mut self,
        image: Image<'_, '_>,
        transform: Affine,
        scope: Option<&calibrated::PageColors<'_>>,
    ) {
        if image.width() == 0 || image.height() == 0 || !transform.is_finite() {
            return;
        }
        let local = Rect::new(0., 0., f64::from(image.width()), f64::from(image.height()));
        let screen = Rect::new(0., 0., f64::from(self.width), f64::from(self.height));
        let visible = transform.transform_rect_bbox(local).intersect(screen);
        if visible.is_zero_area() {
            return;
        }
        let target = projected_size(transform, image.width(), image.height());
        match image {
            Image::Raster(r) => {
                if let Some(samples) = scope.or(self.calibration.as_ref()).and_then(|colors| {
                    calibrated::convert(r.stream(), colors, &mut self.calibration_budget)
                }) {
                    self.draw_samples(samples, transform, None);
                    return;
                }
                let place = self
                    .image_tiles
                    .as_ref()
                    .and_then(|_| tiles::Placement::new(r.stream(), transform, visible));
                if let (Some(cache), Some(place)) = (&self.image_tiles, place) {
                    if let Some(pixels) = cache.get(place) {
                        crate::pdf::paint_patch(&mut self.ctx, place.x, place.y, pixels);
                        return;
                    }
                }
                let mut hint = Some(target);
                if let Some(left) = paired_decoding_cost(r.stream(), target)
                    .and_then(|cost| self.jpx_budget.checked_sub(cost))
                {
                    self.jpx_budget = left;
                    hint = None;
                }
                let mut decoded = false;
                r.with_rgba(
                    |image, alpha| {
                        decoded = true;
                        self.draw_samples(
                            Samples::Raster(image, alpha),
                            transform,
                            if hint.is_none() { place } else { None },
                        );
                    },
                    hint,
                );
                if !decoded {
                    if let Some(data) = jpx::fallback(r.stream(), &mut self.jpx_budget) {
                        self.draw_samples(Samples::Raster(data, None), transform, None);
                    }
                }
            }
            Image::Stencil(s) => s.with_stencil(
                |stencil, paint| {
                    let Paint::Color(color) = paint else {
                        // Pattern ink needs a separate mask layer.
                        self.hit_unsupported = true;
                        return;
                    };
                    self.draw_samples(
                        Samples::Stencil(stencil, color.to_rgba().to_rgba8()),
                        transform,
                        None,
                    );
                },
                Some(target),
            ),
        }
    }

    fn draw_samples(
        &mut self,
        samples: Samples,
        transform: Affine,
        place: Option<tiles::Placement>,
    ) {
        let (width, height, interpolate, (sx, sy), has_alpha) = match &samples {
            Samples::Raster(image, alpha) => (
                image.width(),
                image.height(),
                image.interpolate(),
                image.scale_factors(),
                alpha.is_some(),
            ),
            Samples::Stencil(s, _) => (s.width, s.height, s.interpolate, s.scale_factors, true),
        };
        if width == 0 || height == 0 {
            return;
        }
        let transform = transform * Affine::scale_non_uniform(f64::from(sx), f64::from(sy));
        if let Some((x, y, patch)) = area_mask(&samples, transform, (self.width, self.height)) {
            let patch = Arc::new(patch);
            if let (Some(cache), Some(place)) = (&mut self.image_tiles, place) {
                cache.insert(place, x, y, &patch);
            }
            crate::pdf::paint_patch(&mut self.ctx, x, y, patch);
            return;
        }
        // Interpolation or a non-orthogonal transform may require independent
        // layers. Never zip planes whose rows or sampling rules differ.
        if let Samples::Raster(_, Some(alpha)) = &samples {
            if alpha.width != width || alpha.height != height || alpha.interpolate != interpolate {
                self.hit_unsupported = true;
                return;
            }
        }
        let (new_w, new_h) = projected_size(transform, width, height);
        let (Ok(pix_w), Ok(pix_h)) = (u16::try_from(new_w), u16::try_from(new_h)) else {
            self.hit_unsupported = true;
            return;
        };
        let new_size = (new_w as usize, new_h as usize);
        let Some(rgba) = samples.pixels((width as usize, height as usize), new_size) else {
            self.hit_unsupported = true;
            return;
        };
        if rgba.len() != new_size.0 * new_size.1 * 4 {
            self.hit_unsupported = true;
            return;
        }
        // Both the typed pixel vectors and the resampler allocate whole
        // pixels. Vello can take ownership and premultiply in place.
        let pixmap = Pixmap::from_parts(
            rgba,
            pix_w,
            pix_h,
            PixelMetadata::new(ImageAlphaType::Alpha, has_alpha),
        );
        let fitted = transform
            * Affine::scale_non_uniform(
                f64::from(width) / f64::from(new_w),
                f64::from(height) / f64::from(new_h),
            );
        // Opaque scan strips have to meet without a hairline seam. The
        // silhouette of a mask, on the other hand, is itself part of the
        // artwork. Snapping it outwards fattens small bitmap glyphs.
        if !has_alpha {
            self.ctx.set_aliasing_threshold(Some(1));
        }
        self.ctx.set_transform(fitted);
        self.ctx.set_paint_transform(Affine::IDENTITY);
        self.ctx.set_paint(PaintType::Image(VelloImage {
            image: ImageSource::Pixmap(Arc::new(pixmap)),
            sampler: ImageSampler {
                x_extend: Extend::Pad,
                y_extend: Extend::Pad,
                quality: if interpolate {
                    ImageQuality::Medium
                } else {
                    ImageQuality::Low
                },
                alpha: 1.0,
            },
        }));
        self.ctx
            .fill_rect(&Rect::new(0.0, 0.0, f64::from(new_w), f64::from(new_h)));
        self.ctx.set_aliasing_threshold(None);
    }
}

/// Resample `N` interleaved 8-bit channels with the filter `hayro::render`
/// uses, so a page drawn by the session device and one drawn by `hayro` hold
/// the same picture of the same image.
fn resample<const N: usize>(
    data: &[u8],
    from: (usize, usize),
    to: (usize, usize),
    plan: impl FnOnce(
        &Scaler,
        ImageSize,
        ImageSize,
    ) -> std::result::Result<Arc<Resampling<u8, N>>, PicScaleError>,
) -> Option<Vec<u8>> {
    let scaler = Scaler::new(ResamplingFunction::CatmullRom);
    let plan = plan(
        &scaler,
        ImageSize::new(from.0, from.1),
        ImageSize::new(to.0, to.1),
    )
    .ok()?;
    let mut out = vec![0u8; to.0 * to.1 * N];
    let src = ImageStore::<u8, N>::from_slice(data, from.0, from.1).ok()?;
    let mut dst = ImageStoreMut::<u8, N>::from_slice(&mut out, to.0, to.1).ok()?;
    plan.resample(&src, &mut dst).ok()?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 32×32 lossless, single-component JP2 image (§7.4.9). Each row
    /// alternates 255 and 0. Four decomposition levels let the decoder
    /// supply the mask at a smaller resolution than the underlying image.
    const STRIPES: &[u8] = b"\
        \0\0\0\x0cjP  \r\n\x87\n\0\0\0\x14ftypjp2 \0\0\0\0jp2 \
        \0\0\0\x2djp2h\0\0\0\x16ihdr\0\0\0\x20\0\0\0\x20\0\x01\x07\x07\0\0\
        \0\0\0\x0fcolr\x01\0\0\0\0\0\x11\0\0\0\x74jp2c\
        \xff\x4f\xff\x51\x00\x29\x00\x00\x00\x00\x00\x20\x00\x00\x00\x20\
        \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x20\x00\x00\x00\x20\
        \x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x07\x01\x01\xff\x52\x00\
        \x0c\x00\x00\x00\x01\x00\x04\x04\x04\x00\x01\xff\x5c\x00\x10\x40\
        \x40\x48\x48\x50\x48\x48\x50\x48\x48\x50\x48\x48\x50\
        \xff\x90\x00\x0a\x00\x00\x00\x00\x00\x1d\x00\x01\xff\x93\x80\x80\
        \x80\x80\xcf\xc0\x20\x11\x50\x54\x9d\xa3\x0a\xff\x7f\xff\xd9";

    fn striped_photo(content: &str, nested: bool) -> Vec<u8> {
        use crate::pdf_fast::test_pdf::{page, stream};
        // Red and blue stripes. Every blue sample is fully transparent,
        // so any blue ink in a downsampled pixel indicates color leakage.
        let photo = stream(
            "/Type /XObject /Subtype /Image /Width 32 /Height 32 \
             /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 6 0 R",
            &"\x7f\0\0\0\0\x7f".repeat(512),
        );
        let mask = stream(
            "/Type /XObject /Subtype /Image /Width 32 /Height 32 \
             /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /JPXDecode",
            &"~".repeat(STRIPES.len()),
        );
        let mut pdf = if nested {
            let group = stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Group << /S /Transparency /I true /CS /DeviceRGB >> \
                 /Resources << /XObject << /Im 5 0 R >> >>",
                content,
            );
            page(
                "/XObject << /G 7 0 R >> /ExtGState << /M << /BM /Multiply >> >>",
                "q /M gs /G Do Q",
                &[photo, mask, group],
            )
        } else {
            page("/XObject << /Im 5 0 R >>", content, &[photo, mask])
        };
        let pos = pdf.iter().position(|b| *b == b'~').unwrap();
        pdf[pos..pos + STRIPES.len()].copy_from_slice(STRIPES);
        pdf
    }

    #[test]
    fn a_mismatched_jpx_grid_cannot_request_a_full_decode() {
        let bytes = striped_photo("/Im Do", false);
        let cost = |pdf: Vec<u8>| {
            let doc = crate::pdf_fast::FastPdf::open(pdf).unwrap();
            let image = doc
                .page(0)
                .unwrap()
                .resources()
                .x_objects
                .get::<Stream<'_>>(b"Im")
                .unwrap();
            paired_decoding_cost(&image, (8, 8))
        };
        assert_eq!(cost(bytes.clone()), Some(32 * 32 * 4));
        for (marker, shift) in [
            (b"/Width 32".as_slice(), 7),
            (b"/Height 32", 8),
            (b"jp2c", 15),
        ] {
            let mut bad = bytes.clone();
            let i = bad
                .windows(marker.len())
                .rposition(|x| x == marker)
                .unwrap();
            bad[i + shift] += 1;
            assert_eq!(cost(bad), None, "{marker:?}");
        }
    }

    #[test]
    fn wavelet_opacity_and_rgb_samples_stay_together_in_forms_and_on_pages() {
        use crate::{EngineDoc, StreamingPdf};
        for nested in [false, true] {
            let data = striped_photo("q 100 0 0 100 0 0 cm /Im Do Q", nested);
            for mut doc in [
                EngineDoc::from_bytes(data.clone()).unwrap(),
                EngineDoc::Streaming(StreamingPdf::from_bytes(data).unwrap()),
            ] {
                let full = doc.render_fit(0, 32).unwrap();
                assert_eq!(&full.rgba[0..8], &[127, 0, 0, 255, 255, 255, 255, 255]);
                for edge in [8, 16] {
                    let r = doc.render_fit(0, edge).unwrap();
                    for px in r.rgba.chunks_exact(4) {
                        assert!(
                            px[0].abs_diff(191) <= 1 && px[1].abs_diff(127) <= 1 && px[1] == px[2],
                            "nested={nested}, side={edge}, {px:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_opaque_and_transparent_columns_keep_their_color_under_a_budget() {
        use hayro::hayro_interpret::{
            interpret_page, Context, InterpreterCache, InterpreterSettings,
        };
        let doc = crate::FastPdf::open(striped_photo(
            "q 50 0 0 100 0 0 cm /Im Do Q q 50 0 0 100 50 0 cm /Im Do Q",
            false,
        ))
        .unwrap();
        let page = doc.page(0).unwrap();
        let base = Affine::scale(0.16) * crate::pdf::page_transform(page);
        let cache = InterpreterCache::new();
        let none = std::collections::HashMap::new();
        let mut device = DeepPatternDevice::new(16, 16, base, &none);
        // Enough full-resolution work for the first placement only.
        device.jpx_budget = 32 * 32 * 4;
        device.image_tiles = tiles::Tiles::for_page(page);
        let mut ctx = Context::new(
            base,
            Rect::new(0., 0., 16., 16.),
            &cache,
            page.xref(),
            InterpreterSettings::default(),
        );
        interpret_page(page, &mut ctx, &mut device);
        assert_eq!(device.jpx_budget, 0);
        let r = device.finish();
        for p in r.rgba.chunks_exact(4) {
            assert!(
                p[0].abs_diff(191) <= 1 && p[1].abs_diff(127) <= 1 && p[1] == p[2],
                "{p:?}"
            );
        }
    }

    #[test]
    fn transparent_edges_respect_translation_and_quarter_turns() {
        // The 32 samples cover eight pixels and begin half a pixel in.
        // Each edge sees one red and one transparent sample. All interior
        // pixels see two red and two transparent samples.
        for (matrix, vertical) in [
            ("100 0 0 100 6.25 0", false),
            ("-100 0 0 100 106.25 0", false),
            ("0 -100 100 0 0 93.75", true),
        ] {
            let pdf = striped_photo(&format!("q {matrix} cm /Im Do Q"), false);
            let mut doc = crate::EngineDoc::from_bytes(pdf).unwrap();
            let r = doc.render_fit(0, 8).unwrap();
            for (i, pixel) in r.rgba.chunks_exact(4).enumerate() {
                let partial = if vertical { i / 8 == 0 } else { i % 8 == 0 };
                let expected = if partial {
                    [223, 191, 191, 255]
                } else {
                    [191, 127, 127, 255]
                };
                assert!(
                    pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
                    "{matrix} {i} {pixel:?}"
                );
            }
        }
    }

    #[test]
    fn different_resolution_masks_share_the_unit_square() {
        use crate::pdf_fast::test_pdf::{page, stream};
        // A two-sample mask covers one-and-a-half of every three RGB
        // samples. Exactly one R and half a G are visible, never any B.
        for (colors, alphas, expected) in [
            ("\x7f\0\0\0\x7f\0\0\0\x7f", "ff00", [170, 149, 128]),
            ("\x7f\0\0\0\0\x7f", "ffff0000", [191, 128, 128]),
            ("\x7f\0\0\x7f\0\0\0\0\x7f\0\0\x7f", "ff00", [191, 128, 128]),
        ] {
            let photo = stream(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {} /Height 32 \
                    /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 6 0 R",
                    8 * colors.len() / 3
                ),
                &colors.repeat(8 * 32),
            );
            let mask = stream(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {} /Height 32 \
                    /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                    8 * alphas.len() / 2
                ),
                &(alphas.repeat(8 * 32) + ">"),
            );
            for matrix in [
                "100 0 0 100 0 0",
                "0 100 -100 0 100 0",
                "-100 0 0 -100 100 100",
            ] {
                let pdf = page(
                    "/XObject << /P 5 0 R >>",
                    &format!("q {matrix} cm /P Do Q"),
                    &[photo.clone(), mask.clone()],
                );
                let mut doc = crate::EngineDoc::from_bytes(pdf).unwrap();
                let mut session = doc.session();
                for side in [4, 8, 100, 8] {
                    let raster = session.render_fit(0, side).unwrap();
                    if side == 100 {
                        // Enlarging the image must preserve joint coverage
                        // when the session zooms back out.
                        continue;
                    }
                    for px in raster.rgba.chunks_exact(4) {
                        assert!(
                            px.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
                            "{side} {matrix} {px:?} {expected:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_axis_reductions_hide_the_color_of_fully_transparent_rows() {
        use crate::pdf_fast::test_pdf::{page, stream};
        for mw in [7, 8, 9] {
            let photo = stream(
                "/Subtype /Image /Width 8 /Height 32 /ColorSpace /DeviceRGB \
                 /BitsPerComponent 8 /SMask 6 0 R",
                &("\x7f\0\0".repeat(8) + &"\0\0\x7f".repeat(8)).repeat(16),
            );
            let alpha = stream(
                &format!(
                    "/Subtype /Image /Width {mw} /Height 32 /ColorSpace /DeviceGray \
                    /BitsPerComponent 8 /Filter /ASCIIHexDecode"
                ),
                &(("ff".repeat(mw) + &"00".repeat(mw)).repeat(16) + ">"),
            );
            let pdf = page(
                "/XObject << /P 5 0 R >>",
                "q 100 0 0 100 0 0 cm /P Do Q",
                &[photo, alpha],
            );
            let mut doc = crate::EngineDoc::from_bytes(pdf).unwrap();
            let r = doc.render_fit(0, 16).unwrap();
            for p in r.rgba.chunks_exact(4) {
                assert!(
                    p[0].abs_diff(191) <= 1 && p[1].abs_diff(127) <= 1 && p[1] == p[2],
                    "{mw}: {p:?}"
                );
            }
        }
    }

    #[test]
    fn jpx_images_and_soft_masks_ignore_the_decode_array() {
        use crate::pdf_fast::test_pdf::{page, stream};
        use crate::{EngineDoc, StreamingPdf};

        for is_mask in [false, true] {
            for filter in ["/JPXDecode", "[/JPXDecode]", "7 0 R"] {
                let jp2 = stream(
                    &format!(
                        "/Subtype /Image /Width 32 /Height 32 /ColorSpace /DeviceGray \
                        /BitsPerComponent 8 /Decode [1 0] /Filter {filter}"
                    ),
                    &"~".repeat(STRIPES.len()),
                );
                let mut pdf = page(
                    if is_mask {
                        "/XObject << /Pic 6 0 R >>"
                    } else {
                        "/XObject << /Pic 5 0 R >>"
                    },
                    "q 100 0 0 100 0 0 cm /Pic Do Q",
                    &[
                        jp2,
                        stream(
                            "/Subtype /Image /Width 32 /Height 32 /ColorSpace /DeviceGray \
                            /BitsPerComponent 8 /SMask 5 0 R",
                            &"\0".repeat(32 * 32),
                        ),
                        "[8 0 R]".into(),
                        "/JPX#44ecode".into(),
                    ],
                );
                let offset = pdf.iter().position(|&b| b == b'~').unwrap();
                pdf[offset..offset + STRIPES.len()].copy_from_slice(STRIPES);
                for mut doc in [
                    EngineDoc::from_bytes(pdf.clone()).unwrap(),
                    EngineDoc::Streaming(StreamingPdf::from_bytes(pdf.clone()).unwrap()),
                ] {
                    let mut session = doc.session();
                    for _ in 0..2 {
                        let r = session.render_fit(0, 32).unwrap();
                        let expected = if is_mask { [0, 255] } else { [255, 0] };
                        assert_eq!([r.rgba[0], r.rgba[4]], expected, "{filter}, mask={is_mask}");
                    }
                }
            }
        }
    }

    #[test]
    fn gray_downsampling_weights_only_visible_samples_on_a_shared_grid() {
        let plane = |data: Vec<u8>, interpolate| LumaData {
            width: 4,
            height: 1,
            data,
            interpolate,
            scale_factors: (1., 1.),
        };
        let patch = |interpolate, scale| {
            let color = plane(vec![20, 100, 255, 32], interpolate);
            let mut alpha = plane(vec![64, 192, 0, 0], interpolate);
            alpha.scale_factors.0 = scale;
            area_mask(
                &Samples::Raster(ImageData::Luma(color), Some(alpha)),
                Affine::scale_non_uniform(0.5, 1.),
                (2, 1),
            )
        };
        let (_, _, pixels) = patch(false, 1.).unwrap();
        assert_eq!(pixels.data_as_u8_slice(), &[40, 40, 40, 128, 0, 0, 0, 0]);
        // Leave interpolation and independent mask placement to the existing sampler.
        assert!(patch(true, 1.).is_none());
        assert!(patch(false, 2.).is_none());
    }

    #[test]
    fn decoder_size_follows_rotated_axes_without_the_page_origin() {
        let matrix = Affine::new([0., -0.25, -2., 0., 1900., -740.]);
        assert_eq!(projected_size(matrix, 200, 80), (50, 80));
        assert_eq!(
            projected_size(Affine::scale_non_uniform(1e10, 0.01), 2, 6000),
            (2, 60)
        );
    }
}
