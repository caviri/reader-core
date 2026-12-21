//! Minimal PDF opening & safe pixel extraction helpers for `pdf_fast`.

use std::sync::Arc;

use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::kurbo::{Affine, Rect};
use hayro::vello_cpu::peniko::{ImageQuality, ImageSampler};
use hayro::vello_cpu::{Image, ImageSource, PaintType, Pixmap, RenderContext};

use crate::error::{ReaderError, Result};

/// Convert a page rendered on white to straight RGBA. Each compositing
/// step in an 8-bit pipeline can lose a fraction of an alpha unit, even
/// with opaque paper behind the marks. Composite any residual transparency
/// over that same white. Intermediate masks and textures retain their alpha.
pub(crate) fn finish_page(mut rgba: Vec<u8>) -> Vec<u8> {
    for pixel in rgba.chunks_exact_mut(4) {
        if pixel[3] != 255 {
            let white = 255 - pixel[3];
            for channel in pixel {
                *channel = channel.saturating_add(white);
            }
        }
    }
    rgba
}

pub(crate) fn opaque_pixmap_to_rgba(pixmap: &Pixmap) -> Vec<u8> {
    finish_page(pixmap.data_as_u8_slice().to_vec())
}

/// Composite a device-space patch on the current clip, pixel for pixel.
/// Return the bytes retained by the drawing commands for batch accounting.
pub(crate) fn paint_patch(ctx: &mut RenderContext, x: f64, y: f64, pixmap: Pixmap) -> usize {
    let w = usize::from(pixmap.width());
    let h = usize::from(pixmap.height());
    let state = ctx.take_current_state();
    ctx.set_paint_transform(Affine::translate((x, y)));
    ctx.set_paint(PaintType::Image(Image {
        image: ImageSource::Pixmap(Arc::new(pixmap)),
        sampler: ImageSampler {
            quality: ImageQuality::Low,
            ..Default::default()
        },
    }));
    ctx.fill_rect(&Rect::new(x, y, x + w as f64, y + h as f64));
    ctx.restore_state(state);
    w * h * 4 + size_of::<Pixmap>() + size_of::<Image>()
}

/// Open a `Pdf`, with comments inside dictionaries and arrays blanked first
/// and a pre-flight guard against degenerate `/Pages` trees (`> 2,000`
/// `/Type /Pages` nodes).
///
/// The blanking is done for every file, whatever its size. It used to be
/// skipped above 4 MiB unless the file then failed to open — but a comment
/// inside one reference does not fail the file, it fails that reference, and
/// the page is drawn without whatever the reference named: a mask, a font, a
/// shading. One pass over the bytes costs about a third of a millisecond per
/// megabyte.
pub(crate) fn open_pdf(mut data: Vec<u8>) -> Result<Arc<Pdf>> {
    if crate::pdf_fast::has_deep_page_tree(&data, 2_000) {
        return Err(ReaderError::Pdf(
            "page tree node count exceeds safe in-memory limit".into(),
        ));
    }
    crate::pdf_fast::sanitize_pdf_ref_comments(&mut data);
    Pdf::new(Arc::new(data))
        .map(Arc::new)
        .map_err(|e| ReaderError::Pdf(format!("{e:?}")))
}

#[test]
fn finish_page_composites_premultiplied_channels_over_paper() {
    let bytes = vec![12, 34, 55, 255, 0, 42, 128, 128, 0, 0, 0, 0];
    assert_eq!(
        finish_page(bytes),
        [12, 34, 55, 255, 127, 169, 255, 255, 255, 255, 255, 255]
    );
}
