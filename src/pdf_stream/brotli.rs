//! PDF Association EXTN-BROTLI-1 §5.2. The compressed data is an RFC
//! 7932 stream, including RFC 9841's large-window option. No extra framing
//! or custom dictionary is used. The same predictors as Flate apply.

use crate::{ReaderError, Result};
use brotli_decompressor::{
    Allocator, BrotliDecompressStream, BrotliResult, BrotliState, StandardAlloc,
};

pub(super) const MAX_STREAM: usize = if cfg!(target_arch = "wasm32") {
    64
} else {
    256
} << 20;
const MAX_HISTORY: usize = if cfg!(target_arch = "wasm32") { 32 } else { 64 } << 20;

fn invalid() -> ReaderError {
    ReaderError::Pdf("invalid Brotli stream or filter chain".into())
}

fn too_large() -> ReaderError {
    ReaderError::Pdf("Brotli stream exceeds the decoding budget".into())
}

/// A declared large window would otherwise allocate up to a GiB before
/// producing a byte. Limit the actual history allocation, not the encoded
/// parameter: a small final meta-block can use far less than its window.
struct Window;
impl Allocator<u8> for Window {
    type AllocatedMemory = <StandardAlloc as Allocator<u8>>::AllocatedMemory;
    fn alloc_cell(&mut self, n: usize) -> Self::AllocatedMemory {
        // The decoder needs a small write-ahead area after the ring.
        if n > MAX_HISTORY + 4096 {
            return Self::AllocatedMemory::default();
        }
        StandardAlloc::default().alloc_cell(n)
    }
    fn free_cell(&mut self, _: Self::AllocatedMemory) {}
}

pub(super) fn decode(src: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut state = BrotliState::new(Window, StandardAlloc::default(), StandardAlloc::default());
    let mut available = src.len();
    let (mut offset, mut total) = (0, 0);
    let mut output = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let mut room = chunk
            .len()
            .min(limit.saturating_sub(output.len()).saturating_add(1));
        let mut written = 0;
        let status = BrotliDecompressStream(
            &mut available,
            &mut offset,
            src,
            &mut room,
            &mut written,
            &mut chunk,
            &mut total,
            &mut state,
        );
        if written > limit - output.len() {
            return Err(too_large());
        }
        output.try_reserve(written).map_err(|_| too_large())?;
        output.extend_from_slice(&chunk[..written]);
        match status {
            BrotliResult::ResultSuccess if available == 0 && offset == src.len() => {
                return Ok(output)
            }
            BrotliResult::NeedsMoreOutput if written != 0 => {}
            // The whole declared stream was supplied. A request for more
            // input is truncation, even if valid pixels were produced.
            _ => return Err(invalid()),
        }
    }
}
