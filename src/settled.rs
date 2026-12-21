//! A `vello_cpu` context that is never taken from under its workers.
//!
//! Given more than one thread, `vello_cpu` hands batches of paths to workers
//! as they are drawn, and each worker answers on a channel the context owns.
//! Resetting the context, or dropping it, closes that channel. A worker
//! still on a batch then fails to send its answer and panics, and a panic on
//! a pool's thread is not unwound: the process aborts.
//!
//! Nothing that renders what it drew can meet this, because rendering waits
//! for the workers first. A context that is abandoned can, and here they are
//! abandoned as a matter of course: every time a page turns out to hold
//! something a renderer does not draw, the renderer hands the page back and
//! what it had drawn so far is thrown away.
//!
//! [`SettledContext`] is a `RenderContext` in every other respect. It
//! flushes before it is reset and before it is dropped, which waits for the
//! workers, and which is nothing at all for a context already rendered.

use std::ops::{Deref, DerefMut};

use hayro::vello_cpu::{RenderContext, RenderSettings};

pub(crate) struct SettledContext(RenderContext);

impl SettledContext {
    pub(crate) fn new(width: u16, height: u16, settings: RenderSettings) -> Self {
        Self(RenderContext::new_with(width, height, settings))
    }

    /// Empty the context for another drawing, once its workers are done
    /// with this one.
    pub(crate) fn reset(&mut self) {
        self.0.flush();
        self.0.reset();
    }
}

impl Deref for SettledContext {
    type Target = RenderContext;

    fn deref(&self) -> &RenderContext {
        &self.0
    }
}

impl DerefMut for SettledContext {
    fn deref_mut(&mut self) -> &mut RenderContext {
        &mut self.0
    }
}

impl Drop for SettledContext {
    fn drop(&mut self) {
        self.0.flush();
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use hayro::vello_cpu::color::AlphaColor;
    use hayro::vello_cpu::kurbo::{BezPath, Rect, Shape};
    use hayro::vello_cpu::PaintType;

    /// Enough paths that the workers are handed batches and are still on
    /// them when this returns.
    fn keep_the_workers_busy(ctx: &mut RenderContext) {
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(10, 20, 30, 255)));
        let mut path = BezPath::new();
        for i in 0..4000 {
            let x = f64::from(i % 400);
            path.extend(Rect::new(x, 0.0, x + 0.7, 400.0).to_path(0.1));
        }
        for _ in 0..8 {
            ctx.fill_path(&path);
        }
    }

    fn threaded() -> RenderSettings {
        RenderSettings {
            num_threads: 4,
            ..RenderSettings::default()
        }
    }

    // Each of these aborts the test process when the context is a bare
    // `RenderContext`.

    #[test]
    fn a_context_dropped_with_work_in_flight_waits_for_it() {
        for _ in 0..50 {
            let mut ctx = SettledContext::new(400, 400, threaded());
            keep_the_workers_busy(&mut ctx);
        }
    }

    #[test]
    fn a_context_reset_with_work_in_flight_waits_for_it() {
        let mut ctx = SettledContext::new(400, 400, threaded());
        for _ in 0..50 {
            keep_the_workers_busy(&mut ctx);
            ctx.reset();
        }
    }
}
