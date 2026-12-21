//! Minimal PDF opening & safe pixel extraction helpers for `pdf_fast`.

use std::sync::Arc;

use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::Pixmap;

use crate::error::{ReaderError, Result};

/// Extract straight RGBA bytes from a `vello_cpu::Pixmap` rendered onto an
/// opaque background (where every pixel has `a == 255`, so premultiplied
/// `PremulRgba8` is bit-identical to unpremultiplied RGBA8 — zero `unsafe` and
/// zero per-pixel alpha division).
#[inline]
pub(crate) fn opaque_pixmap_to_rgba(pixmap: &Pixmap) -> Vec<u8> {
    pixmap.data_as_u8_slice().to_vec()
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
