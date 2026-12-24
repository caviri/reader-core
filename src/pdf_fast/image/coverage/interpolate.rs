//! One device pixel along an image axis. Each plane can independently
//! require a box filter (reduction) or linear interpolation (enlargement).
//! Combining the two axes yields bilinear sampling at image sample centers.

use crate::raster::Span;

#[derive(Clone, Copy)]
pub(super) enum Footprint {
    Area(Span),
    Coincident(Span, f64),
    Independent(Span, Span, f64),
}

impl Footprint {
    /// Coordinates and returned weights use color sample units. Keep the
    /// original pixel center even when the image boundary clips the pixel.
    pub(super) fn new(start: f64, end: f64, n: usize, m: usize, smooth: [bool; 2]) -> Self {
        let color = Span::clipped(start, end, n);
        if smooth == [false; 2] {
            return Self::Area(color);
        }
        let center = (start + end) * 0.5;
        let ratio = m as f64 / n as f64;
        // A unit box centered on the sample has exactly the two linear
        // weights. Clamp its center to avoid fading along the edges.
        let linear = |center: f64, count: usize| {
            let x = (center - 0.5).clamp(0., (count - 1) as f64);
            Span::clipped(x, x + 1., count)
        };
        if !smooth[0] {
            return Self::Independent(color, linear(center * ratio, m), 1.);
        }
        let color = linear(center, n);
        if !smooth[1] {
            let mask = Span::clipped(start * ratio, end * ratio, m);
            return Self::Independent(color, mask, n as f64 / m as f64);
        }
        let length = (end.clamp(0., n as f64) - start.clamp(0., n as f64)).abs();
        if n == m {
            // Interpolate coincident samples together so fully transparent
            // neighbors cannot tint a pixel.
            Self::Coincident(color, length)
        } else {
            Self::Independent(color, linear(center * ratio, m), length)
        }
    }

    #[inline]
    pub(super) fn each(self, n: usize, m: usize, mut add: impl FnMut(usize, usize, f64)) {
        match self {
            Self::Area(span) if n != m => {
                for (i, j, weight) in span.paired_weights(n, m) {
                    add(i, j, weight);
                }
            }
            Self::Area(span) => {
                for (i, weight) in span.weights() {
                    add(i, i, weight);
                }
            }
            Self::Coincident(span, length) => {
                for (i, weight) in span.weights() {
                    add(i, i, weight * length);
                }
            }
            Self::Independent(color, mask, scale) => {
                for (i, wx) in color.weights() {
                    for (j, wy) in mask.weights() {
                        add(i, j, wx * wy * scale);
                    }
                }
            }
        }
    }
}
