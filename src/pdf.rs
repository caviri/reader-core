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

/// Open a `Pdf` with automatic comment sanitization for small/medium files
/// (`<= 4 MiB`) and lazy fallback for larger files, plus a fast pre-flight
/// guard against degenerate `/Pages` trees (`> 2,000` `/Type /Pages` nodes).
pub(crate) fn open_pdf_with_lazy_sanitize(mut data: Vec<u8>) -> Result<Arc<Pdf>> {
    if crate::pdf_fast::has_deep_page_tree(&data, 2_000) {
        return Err(ReaderError::Pdf(
            "page tree node count exceeds safe in-memory limit".into(),
        ));
    }
    if data.len() <= 4 * 1024 * 1024 {
        crate::pdf_fast::sanitize_pdf_ref_comments(&mut data);
        let shared = Arc::new(data);
        return Pdf::new(shared)
            .map(Arc::new)
            .map_err(|e| ReaderError::Pdf(format!("{e:?}")));
    }
    let shared = Arc::new(data);
    match Pdf::new(Arc::clone(&shared)) {
        Ok(pdf) if !pdf.pages().is_empty() => Ok(Arc::new(pdf)),
        first_res => {
            let first_err = match first_res {
                Ok(pdf) => {
                    drop(pdf);
                    None
                }
                Err(e) => Some(e),
            };
            let mut raw = Arc::try_unwrap(shared).unwrap_or_else(|a| (*a).clone());
            crate::pdf_fast::sanitize_pdf_ref_comments(&mut raw);
            let shared2 = Arc::new(raw);
            match Pdf::new(shared2) {
                Ok(pdf) => Ok(Arc::new(pdf)),
                Err(e) => Err(ReaderError::Pdf(format!("{:?}", first_err.unwrap_or(e)))),
            }
        }
    }
}
