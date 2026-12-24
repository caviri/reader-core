//! Antialias disjoint hatching without compositing the background twice.

use std::collections::{BTreeMap, VecDeque};

use hayro::vello_cpu::color::AlphaColor;
use hayro::vello_cpu::kurbo::{BezPath, Cap, PathEl, Point, Vec2};
use hayro::vello_cpu::peniko::{BlendMode, Compose, Mix};
use hayro::vello_cpu::{PaintType, RenderContext};

use super::{max_scale_factor, GState};

const UNITS_PER_PIXEL: f64 = 65536.;

struct Strip {
    end: i64,
    points: [Point; 4],
    ink: [f32; 4],
}

/// Adjacent filled strips share edge pixels but no ink. Source-over on
/// antialiased strips would let the paper shine through the shared edge.
/// Sum premultiplied coverage on a transparent layer, then paint it once.
#[derive(Default)]
pub(super) struct Bands {
    normal: Vec2,
    strips: BTreeMap<i64, Strip>,
}

impl Bands {
    pub(super) fn is_empty(&self) -> bool {
        self.strips.is_empty()
    }

    pub(super) fn add(&mut self, path: &BezPath, state: &GState) -> bool {
        let [PathEl::MoveTo(p), PathEl::LineTo(q)] = path.elements() else {
            return false;
        };
        if state.line_cap != Cap::Butt || state.line_width <= 0. || self.strips.len() >= 8192 {
            return false;
        }
        let mut alpha = state.stroke_alpha;
        if !state.dash_array.is_empty() {
            let Some(duty) =
                super::subpixel_dash_alpha(&state.dash_array, max_scale_factor(state.ctm))
            else {
                return false;
            };
            alpha *= duty as f32;
        }
        // Form the butt-capped outline in user space before applying a
        // potentially skewed or non-uniform transform.
        let v = *q - *p;
        let delta = Vec2::new(-v.y, v.x) * (0.5 * state.line_width / v.hypot());
        let points = [*p - delta, *q - delta, *q + delta, *p + delta].map(|p| state.ctm * p);
        if !points.iter().all(|p| p.is_finite()) {
            return false;
        }
        if self.strips.is_empty() {
            let edge = points[1] - points[0];
            if edge.hypot() <= 0. {
                return false;
            }
            self.normal = Vec2::new(-edge.y, edge.x).normalize();
        }
        // Disjoint projections prove separation in two dimensions, even
        // if the document paints the strips out of order. The intervals
        // already stored are disjoint, so only the last one starting
        // before the new right edge could overlap. Allow one 16.16 unit
        // of rounding at a shared edge, far less than one alpha level.
        let projected =
            points.map(|p| (UNITS_PER_PIXEL * self.normal.dot(p.to_vec2())).round() as i64);
        let lo = *projected.iter().min().unwrap();
        let hi = *projected.iter().max().unwrap();
        if hi.saturating_sub(lo) <= 1
            || self
                .strips
                .range(..hi - 1)
                .next_back()
                .is_some_and(|(_, strip)| strip.end > lo + 1)
        {
            return false;
        }
        let [r, g, b] = state.stroke_rgb;
        self.strips.insert(
            lo,
            Strip {
                end: hi,
                points,
                ink: [r, g, b, alpha],
            },
        );
        true
    }

    pub(super) fn flush(&mut self, ctx: &mut RenderContext) -> usize {
        let n = self.strips.len();
        if n == 0 {
            return 0;
        }

        // Plus saturates. Apply edge coverage before adding the result,
        // otherwise two dense half-pixels leave a white seam. Strips that
        // cannot touch the same pixel can share one layer. The sorted
        // ends mean the first layer in the queue is always free first.
        let pixel_span =
            (UNITS_PER_PIXEL * (self.normal.x.abs() + self.normal.y.abs())).ceil() as i64;
        let mut layers: VecDeque<(i64, Vec<Strip>)> = VecDeque::new();
        for (start, strip) in std::mem::take(&mut self.strips) {
            let mut layer = if layers
                .front()
                .is_some_and(|(end, _)| start.saturating_sub(*end) > pixel_span)
            {
                layers.pop_front().unwrap().1
            } else {
                Vec::new()
            };
            let end = strip.end;
            layer.push(strip);
            layers.push_back((end, layer));
        }

        let state = ctx.take_current_state();
        let combine = layers.len() > 1;
        if combine {
            ctx.push_layer(None, None, None, None, None);
        }
        let mut path = BezPath::with_capacity(5);
        for (_, layer) in layers {
            if combine {
                ctx.push_layer(
                    None,
                    Some(BlendMode::new(Mix::Normal, Compose::Plus)),
                    None,
                    None,
                    None,
                );
            }
            for strip in layer {
                let [a, b, c, d] = strip.points;
                path.truncate(0);
                path.move_to(a);
                path.line_to(b);
                path.line_to(c);
                path.line_to(d);
                path.close_path();
                ctx.set_paint(PaintType::Solid(AlphaColor::new(strip.ink)));
                ctx.fill_path(&path);
            }
            if combine {
                ctx.pop_layer();
            }
        }
        if combine {
            ctx.pop_layer();
        }
        ctx.restore_state(state);
        5 * n
    }
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::{test_pdf::page, FastPdf};

    fn sample(ops: &str, x: usize, y: usize) -> [u8; 3] {
        let doc = FastPdf::open(page("", ops, &[])).unwrap();
        let r = doc.render_fit(0, 100).unwrap();
        let i = (y * 100 + x) * 4;
        r.rgba[i..i + 3].try_into().unwrap()
    }

    #[test]
    fn neighbouring_hatches_share_a_pixel_without_an_extra_white_seam() {
        // Two half-pixel lines, each 50% inked. The strips touch but
        // never overlap, so red and blue cover one quarter each.
        let ops = "[.02 .02] 0 d .5 w \
                   1 0 0 RG 10 50.25 m 90 50.25 l S \
                   0 0 1 RG 90 50.75 m 10 50.75 l S";
        let pixel = sample(ops, 55, 49);
        for (value, expected) in pixel.into_iter().zip([191, 128, 191]) {
            assert!(value.abs_diff(expected) <= 2, "{pixel:?}");
        }
        assert_eq!(sample(ops, 95, 49), [255; 3]);
        assert_eq!(sample(ops, 55, 50), [255; 3]);
    }

    #[test]
    fn high_ink_density_is_applied_after_fractional_coverage() {
        for (dash, paper) in [("[.09 .01]", 26), ("[.1 0]", 0)] {
            let ops = format!(
                "{dash} 0 d .5 w \
                0 50.25 m 100 50.25 l S 0 50.75 m 100 50.75 l S"
            );
            let pixel = sample(&ops, 20, 49);
            assert!(pixel[1].abs_diff(paper) <= 2, "{pixel:?}");
        }
    }

    #[test]
    fn out_of_order_hatching_has_the_same_coverage_after_rotation() {
        for transform in ["", "0 1 -1 0 100 0 cm"] {
            let content = format!(
                "{transform} [.01 .01] 0 d .25 w \
                0 50.125 m 100 50.125 l S 0 50.875 m 100 50.875 l S \
                0 50.375 m 100 50.375 l S 0 50.625 m 100 50.625 l S"
            );
            let pixel = sample(&content, 49, 49);
            assert!(pixel[0].abs_diff(128) <= 2, "{pixel:?}");
        }
    }

    #[test]
    fn overlapping_or_clipped_hatches_keep_their_paint_order() {
        let ops = "[.02 .02] 0 d 1 w 1 0 0 RG 10 50.5 m 90 50.5 l S \
                   0 0 1 RG 10 50.5 m 90 50.5 l S \
                   q 0 0 20 100 re W n .5 w \
                   10 30.25 m 90 30.25 l S 10 30.75 m 90 30.75 l S Q \
                   0 1 0 rg 25 20 10 40 re f";
        let [r, g, b] = sample(ops, 50, 49);
        assert!(r.abs_diff(128) <= 2 && g.abs_diff(64) <= 2 && b.abs_diff(192) <= 2);
        assert_eq!(sample(ops, 50, 69), [255; 3]);
        assert_eq!(sample(ops, 30, 69), [0, 255, 0]);
        assert!(sample(ops, 15, 69)[0].abs_diff(128) <= 2);
    }
}
