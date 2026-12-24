//! A Form can be placed with a different Tc, Tw, Tz, Ts or TL each time.
//! Use the positions from that invocation. A device unable to collect
//! them still gets the ordinary path in the private page program.
use super::{Block, MAX_ELEMENTS};
use hayro::hayro_interpret::font::GlyphRun;
use hayro::hayro_interpret::{ClipPath, DrawMode, FillRule};
use hayro::kurbo::Affine;
use std::hash::{BuildHasher, RandomState};
use std::sync::LazyLock;

// A process-local tag prefix avoids collisions with author marked content.
// It is used only inside a temporary view and is never written to a file.
pub(super) static PREFIX: LazyLock<String> =
    LazyLock::new(|| format!("ReaderClip{:016X}", RandomState::new().hash_one("text")));

#[derive(Default)]
pub(crate) struct Live(Option<Box<Pending>>);

struct Pending {
    block: Block,
    remaining: Option<usize>,
    show: bool,
    filled: bool,
    apply: bool,
}

impl Live {
    pub(crate) fn begin(&mut self, tag: &[u8]) {
        if !tag.starts_with(b"ReaderClip") {
            return;
        }
        let Some(kind) = tag.strip_prefix(PREFIX.as_bytes()) else {
            return;
        };
        match kind {
            b"First" => {
                self.0 = Some(Box::new(Pending {
                    block: Block::default(),
                    remaining: Some(MAX_ELEMENTS),
                    show: true,
                    filled: false,
                    apply: false,
                }))
            }
            b"Next" => {
                if let Some(pending) = self.0.as_mut() {
                    pending.show = true;
                    pending.filled = false;
                }
            }
            b"Apply" => {
                if let Some(pending) = self.0.as_mut() {
                    pending.apply = true;
                }
            }
            _ => {}
        }
    }

    pub(crate) fn end(&mut self) {
        if let Some(pending) = self.0.as_mut() {
            pending.show = false;
            if pending.apply {
                self.0 = None;
            }
        }
    }

    #[inline]
    pub(crate) fn glyphs(&mut self, run: &GlyphRun<'_, '_>, transform: Affine, mode: &DrawMode) {
        let Some(pending) = self.0.as_mut() else {
            return;
        };
        // Mode 6 issues two paint callbacks for the same show.
        if pending.show && !(pending.filled && matches!(mode, DrawMode::Stroke(_))) {
            pending.filled = matches!(mode, DrawMode::Fill(_));
            pending.block.append(run, transform, &mut pending.remaining);
        }
    }

    pub(crate) fn take(&mut self) -> Option<ClipPath> {
        if !self.0.as_ref()?.apply {
            return None;
        }
        let pending = self.0.take()?;
        pending.remaining?;
        let path = pending.block.path;
        (!path.is_empty() && path.is_finite()).then_some(ClipPath {
            path,
            fill: FillRule::NonZero,
        })
    }
}
