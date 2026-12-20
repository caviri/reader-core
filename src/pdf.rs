//! Minimal PDF opening & zero-copy pixel conversion helpers for `pdf_fast`.

use std::sync::Arc;

use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::Rgba8;

use crate::error::{ReaderError, Result};

/// Zero-copy reinterpret of a `Vec<Rgba8>` into a `Vec<u8>`.
#[inline]
pub(crate) fn rgba8_vec_to_bytes(pixels: Vec<Rgba8>) -> Vec<u8> {
    const {
        assert!(core::mem::size_of::<Rgba8>() == 4);
        assert!(core::mem::align_of::<Rgba8>() == 1);
    }
    let mut pixels = core::mem::ManuallyDrop::new(pixels);
    let ptr = pixels.as_mut_ptr().cast::<u8>();
    let len = pixels
        .len()
        .checked_mul(4)
        .expect("rgba8 byte length overflow");
    let cap = pixels
        .capacity()
        .checked_mul(4)
        .expect("rgba8 byte capacity overflow");
    // SAFETY: `Rgba8` is `#[repr(C)]` with 4 `u8` fields (size 4, align 1 ==
    // align_of::<u8>()), so the allocation layout `(cap * 4, 1)` matches
    // `Vec<u8>`'s allocator layout identically, all `len * 4` bytes are
    // initialized, and `ManuallyDrop` prevents double-free.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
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
