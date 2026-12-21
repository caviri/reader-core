//! A run of opaque round caps with no line between them.
//!
//! Resolving every tiny disc separately and blending the resulting alpha
//! makes repeated strokes grow darker. Here the first disc has analytic
//! coverage. Where discs overlap, each sample belongs to the last disc
//! covering it. Vello receives the result in paint order, under its own clip.
//!
//! The sample budget is separate from the tile index and resolved colours
//! (two and four bytes per pixel of a touched tile). At a budget boundary,
//! later samples composite over that tile's resolved RGBA backdrop.

use std::sync::Arc;

use hayro::vello_cpu::color::PremulRgba8;
use hayro::vello_cpu::kurbo::{Affine, Point, Rect};
use hayro::vello_cpu::peniko::{ImageQuality, ImageSampler};
use hayro::vello_cpu::{Image, ImageSource, PaintType, Pixmap, RenderContext};

type Rgb = [u8; 3];
const SIDE: usize = 32;
const TILE_PIXELS: usize = SIDE * SIDE;
const WORKING_BYTES: usize = 32 * 1024 * 1024;

/// A disc relative to one pixel. Subtract the pixel origin before narrowing
/// to f32, even if the translation or the original page coordinates are huge.
#[derive(Clone, Copy, PartialEq)]
struct Disc {
    x: f32,
    y: f32,
    r: f32,
}

impl Disc {
    /// Area of the disc inside [0,1]². In a quadrant, subtract the two
    /// circular segments outside the rectangle if its corner is outside
    /// the circle. Otherwise the entire rectangle is inside.
    fn area(self) -> f32 {
        let Self { x, y, r } = self;
        let rr = r * r;
        if x >= r && y >= r && x + r <= 1.0 && y + r <= 1.0 {
            return std::f32::consts::PI * rr;
        }
        let integral = |v: f32| {
            let v = v.min(r);
            0.5 * (v * (rr - v * v).sqrt() + rr * (v / r).asin())
        };
        let quadrant = |u: f32, v: f32| {
            if u * u + v * v <= rr {
                u * v
            } else {
                let area = integral(u.abs()) + integral(v.abs()) - std::f32::consts::FRAC_PI_4 * rr;
                area.copysign(u * v)
            }
        };
        (quadrant(1.0 - x, 1.0 - y) - quadrant(-x, 1.0 - y) - quadrant(1.0 - x, -y)
            + quadrant(-x, -y))
        .clamp(0.0, 1.0)
    }

    /// An 8 × 8 grid fits in one machine word. Each horizontal chord of
    /// the disc occupies a contiguous range of bits in its row.
    #[inline]
    fn mask(self) -> u64 {
        let x = self.x * 8.0 - 0.5;
        let y = self.y * 8.0 - 0.5;
        let r = self.r * 8.0;
        if r < 1.0 {
            // At most the two nearest rows and columns can be covered.
            let i = (x as u32).min(6);
            let j = (y as u32).min(6);
            let dx = x - i as f32;
            let dy = y - j as f32;
            let x0 = dx * dx;
            let y0 = dy * dy;
            let x1 = (dx - 1.0) * (dx - 1.0);
            let y1 = (dy - 1.0) * (dy - 1.0);
            let rr = r * r;
            let bits = u64::from(x0 + y0 <= rr)
                | (u64::from(x1 + y0 <= rr) << 1)
                | (u64::from(x0 + y1 <= rr) << 8)
                | (u64::from(x1 + y1 <= rr) << 9);
            return bits << (j * 8 + i);
        }
        let mut bits = 0u64;
        for row in (y - r).ceil() as u32..((y + r + 1.0) as u32).min(8) {
            let dy = row as f32 - y;
            let dx = (r * r - dy * dy).max(0.0).sqrt();
            let left = ((x - dx).ceil() as u32).min(8);
            let right = ((x + dx + 1.0) as u32).min(8);
            bits |= ((1u64 << right) - (1u64 << left)) << (row * 8);
        }
        bits
    }
}

enum Pixel {
    One(Disc, Rgb),
    Union(u64, Rgb),
    Mixed(u64, Box<[Rgb; 64]>),
}

impl Pixel {
    #[inline]
    fn cover(&mut self, disc: Disc, rgb: Rgb, bytes: &mut usize) {
        let (covered, old) = match self {
            Self::One(first, color) if *first == disc => {
                *color = rgb;
                return;
            }
            Self::One(first, color) => (first.mask(), *color),
            Self::Union(u64::MAX, color) if *color == rgb => return,
            Self::Union(bits, color) => (*bits, *color),
            Self::Mixed(covered, colors) => {
                let bits = disc.mask();
                *covered |= bits;
                Self::write_samples(colors, bits, rgb);
                return;
            }
        };
        let bits = disc.mask();
        if bits == 0 {
            return;
        }
        if old == rgb || covered & !bits == 0 {
            *self = Self::Union(covered | bits, rgb);
        } else {
            // Only pixels that actually contain several colours need this
            // allocation. Further colours update it in place.
            let mut colors = Box::new([old; 64]);
            *bytes += size_of::<[Rgb; 64]>();
            Self::write_samples(&mut colors, bits, rgb);
            *self = Self::Mixed(covered | bits, colors);
        }
    }

    fn write_samples(colors: &mut [Rgb; 64], mut bits: u64, rgb: Rgb) {
        while bits != 0 {
            colors[bits.trailing_zeros() as usize] = rgb;
            bits &= bits - 1;
        }
    }

    fn resolve(&self) -> PremulRgba8 {
        let (rgb, area) = match self {
            Self::One(disc, rgb) => (*rgb, disc.area()),
            Self::Union(bits, rgb) => (*rgb, bits.count_ones() as f32 / 64.0),
            Self::Mixed(bits, colors) => {
                let mut sums = [0u16; 4];
                let mut bits = *bits;
                while bits != 0 {
                    let sample = colors[bits.trailing_zeros() as usize];
                    for i in 0..3 {
                        sums[i] += u16::from(sample[i]);
                    }
                    sums[3] += 255;
                    bits &= bits - 1;
                }
                return PremulRgba8::from_u8_array(sums.map(|v| ((v + 32) / 64) as u8));
            }
        };
        let [r, g, b] = rgb;
        PremulRgba8::from_u8_array([r, g, b, 255].map(|v| (f32::from(v) * area + 0.5) as u8))
    }
}

struct Tile {
    index: usize,
    /// One-based indices. A scattered point cloud pays for samples only at
    /// the pixels a disc touches, even when it reaches every tile on a page.
    slots: Box<[u16; TILE_PIXELS]>,
    pixels: Vec<Pixel>,
    prior: Box<[PremulRgba8]>,
    // Half-open bounds of touched pixels within the tile.
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl Tile {
    fn new(index: usize) -> Self {
        Self {
            index,
            slots: Box::new([0; TILE_PIXELS]),
            pixels: Vec::new(),
            prior: Box::default(),
            x0: SIDE,
            y0: SIDE,
            x1: 0,
            y1: 0,
        }
    }

    #[inline]
    fn cover(&mut self, x: usize, y: usize, disc: Disc, rgb: Rgb, bytes: &mut usize) {
        let slot = &mut self.slots[y * SIDE + x];
        if *slot == 0 {
            self.x0 = self.x0.min(x);
            self.x1 = self.x1.max(x + 1);
            self.y0 = self.y0.min(y);
            self.y1 = self.y1.max(y + 1);
            let before = self.pixels.capacity();
            self.pixels.push(Pixel::One(disc, rgb));
            *bytes += (self.pixels.capacity() - before) * size_of::<Pixel>();
            *slot = self.pixels.len() as u16;
        } else {
            self.pixels[usize::from(*slot) - 1].cover(disc, rgb, bytes);
        }
    }

    fn resolve(&self, i: usize) -> PremulRgba8 {
        let dst = self
            .prior
            .get(i)
            .copied()
            .unwrap_or(PremulRgba8::from_u32(0));
        let slot = self.slots[i];
        if slot == 0 {
            return dst;
        }
        let src = self.pixels[usize::from(slot) - 1].resolve();
        if dst.a == 0 || src.a == 255 {
            return src;
        }
        let keep = 255 - u16::from(src.a);
        let dst = dst.to_u8_array();
        let src = src.to_u8_array();
        PremulRgba8::from_u8_array(std::array::from_fn(|k| {
            src[k] + ((u16::from(dst[k]) * keep + 127) / 255) as u8
        }))
    }

    /// Recover sample storage under pressure. Keep the resolved colours in
    /// the tile so that Vello retains at most one image per tile in this run.
    fn compact(&mut self) {
        if self.pixels.is_empty() {
            return;
        }
        self.prior = (0..TILE_PIXELS).map(|i| self.resolve(i)).collect();
        self.slots.fill(0);
        self.pixels = Vec::new();
    }

    fn paint(self, ctx: &mut RenderContext, columns: usize) -> usize {
        let width = self.x1 - self.x0;
        let height = self.y1 - self.y0;
        let mut pixels = Vec::with_capacity(width * height);
        for y in self.y0..self.y1 {
            pixels.extend((self.x0..self.x1).map(|x| self.resolve(y * SIDE + x)));
        }
        let x = (self.index % columns * SIDE + self.x0) as f64;
        let y = (self.index / columns * SIDE + self.y0) as f64;
        let pixmap = Pixmap::from_parts(pixels, width as u16, height as u16);
        ctx.set_paint_transform(Affine::translate((x, y)));
        ctx.set_paint(PaintType::Image(Image {
            image: ImageSource::Pixmap(Arc::new(pixmap)),
            sampler: ImageSampler {
                quality: ImageQuality::Low,
                ..Default::default()
            },
        }));
        ctx.fill_rect(&Rect::new(x, y, x + width as f64, y + height as f64));
        width * height * size_of::<PremulRgba8>() + size_of::<Pixmap>() + size_of::<Image>()
    }
}

/// Flush before changing clip or drawing anything except another opaque disc.
#[derive(Default)]
pub(crate) struct RoundMarks {
    /// One-based indices into `tiles`, zero for an untouched tile.
    lookup: Vec<u32>,
    tiles: Vec<Tile>,
    bytes: usize,
}

impl RoundMarks {
    pub(crate) fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Accept device-space discs at most four pixels across. The caller can
    /// draw larger ones as ordinary paths without an appreciable cost.
    pub(crate) fn add(
        &mut self,
        ctx: &mut RenderContext,
        center: Point,
        radius: f64,
        rgb: Rgb,
    ) -> bool {
        if !center.is_finite() || !(radius > 0.0 && radius <= 2.0) {
            return false;
        }
        let w = usize::from(ctx.width());
        let h = usize::from(ctx.height());
        let x0 = (center.x - radius) as usize;
        let y0 = (center.y - radius) as usize;
        let x1 = ((center.x + radius).ceil() as usize).min(w);
        let y1 = ((center.y + radius).ceil() as usize).min(h);
        if x0 >= x1 || y0 >= y1 {
            return true;
        }
        if self.bytes >= WORKING_BYTES {
            for tile in &mut self.tiles {
                tile.compact();
            }
            self.bytes = 0;
        }
        let columns = w.div_ceil(SIDE);
        if self.is_empty() {
            self.lookup.resize(columns * h.div_ceil(SIDE), 0);
        }
        for y in y0..y1 {
            for x in x0..x1 {
                let disc = Disc {
                    x: (center.x - x as f64) as f32,
                    y: (center.y - y as f64) as f32,
                    r: radius as f32,
                };
                let index = y / SIDE * columns + x / SIDE;
                let slot = &mut self.lookup[index];
                if *slot == 0 {
                    self.tiles.push(Tile::new(index));
                    *slot = self.tiles.len() as u32;
                }
                let tile = &mut self.tiles[*slot as usize - 1];
                tile.cover(x % SIDE, y % SIDE, disc, rgb, &mut self.bytes);
            }
        }
        true
    }

    /// Return an estimate of the image bytes retained by Vello, for the
    /// caller's display-list budget.
    pub(crate) fn flush(&mut self, ctx: &mut RenderContext) -> usize {
        if self.is_empty() {
            return 0;
        }
        let state = ctx.take_current_state();
        let columns = usize::from(ctx.width()).div_ceil(SIDE);
        let mut retained = 0usize;
        for tile in self.tiles.drain(..) {
            self.lookup[tile.index] = 0;
            retained = retained.saturating_add(tile.paint(ctx, columns));
        }
        ctx.restore_state(state);
        self.bytes = 0;
        retained
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::vello_cpu::color::AlphaColor;
    use hayro::vello_cpu::kurbo::Shape;
    use hayro::vello_cpu::{RenderSettings, Resources};

    const RED: Rgb = [255, 0, 0];
    const BLUE: Rgb = [0, 0, 255];

    fn canvas() -> RenderContext {
        RenderContext::new_with(
            67,
            45,
            RenderSettings {
                num_threads: 0,
                ..Default::default()
            },
        )
    }

    fn draw(mut ctx: RenderContext) -> Pixmap {
        let mut result = Pixmap::new(ctx.width(), ctx.height());
        ctx.flush();
        ctx.render_to_pixmap(&mut Resources::new(), &mut result);
        result
    }

    fn pixel(pix: &Pixmap, x: usize, y: usize) -> [u8; 4] {
        let start = (y * usize::from(pix.width()) + x) * 4;
        pix.data_as_u8_slice()[start..start + 4].try_into().unwrap()
    }

    #[test]
    fn coverage_matches_point_tests_across_pixel_boundaries() {
        for r in [0.04, 0.09, 0.124, 0.125, 0.17, 0.5, 1.1, 2.0] {
            for i in -16..=32 {
                for j in -16..=32 {
                    let x = i as f32 / 16.0;
                    let y = j as f32 / 16.0;
                    let mut expected = 0u64;
                    for k in 0..64 {
                        let dx = (k % 8) as f32 / 8.0 + 0.0625 - x;
                        let dy = (k / 8) as f32 / 8.0 + 0.0625 - y;
                        if dx * dx + dy * dy <= r * r {
                            expected |= 1 << k;
                        }
                    }
                    assert_eq!(Disc { x, y, r }.mask(), expected, "({x}, {y}) r={r}");
                }
            }
        }
    }

    #[test]
    fn repeated_isolated_discs_keep_their_area_even_between_samples() {
        let mut ctx = canvas();
        let mut dots = RoundMarks::default();
        for _ in 0..100 {
            assert!(dots.add(&mut ctx, Point::new(12.5, 9.5), 0.07, RED));
            assert!(dots.add(&mut ctx, Point::new(32.0, 32.0), 0.5, BLUE));
        }
        dots.flush(&mut ctx);
        let image = draw(ctx);
        assert_eq!(pixel(&image, 12, 9), [4, 0, 0, 4]);
        // Four quarter-discs straddling both tile boundaries.
        for y in 31..=32 {
            for x in 31..=32 {
                assert_eq!(pixel(&image, x, y), [0, 0, 50, 50]);
            }
        }
        assert_eq!(pixel(&image, 33, 31), [0; 4]);
    }

    #[test]
    fn the_last_colour_wins_only_where_it_painted() {
        let mut ctx = canvas();
        let mut dots = RoundMarks::default();
        let left = Point::new(21.25, 3.5);
        let right = Point::new(21.75, 3.5);
        assert!(dots.add(&mut ctx, left, 0.25, RED));
        assert!(dots.add(&mut ctx, right, 0.25, BLUE));
        let working_bytes = dots.bytes;
        for i in 0..1000u16 {
            let [r, g] = i.to_le_bytes();
            assert!(dots.add(&mut ctx, right, 0.25, [r, g, 20]));
        }
        assert!(dots.add(&mut ctx, right, 0.25, BLUE));
        assert_eq!(dots.bytes, working_bytes);
        dots.flush(&mut ctx);
        // Twelve of the 64 samples in each of two disjoint discs.
        let image = draw(ctx);
        assert_eq!(pixel(&image, 21, 3), [48, 0, 48, 96]);
    }

    #[test]
    fn compaction_reuses_one_backdrop_and_preserves_old_ink() {
        let mut ctx = canvas();
        let mut dots = RoundMarks::default();
        let at = Point::new(8.5, 12.5);
        assert!(dots.add(&mut ctx, at, 1.0, RED));
        // Exercise two budget boundaries without allocating a large image.
        dots.bytes = WORKING_BYTES;
        assert!(dots.add(&mut ctx, at, 0.25, BLUE));
        dots.bytes = WORKING_BYTES;
        assert!(dots.add(&mut ctx, Point::new(11.5, 12.5), 1.0, BLUE));
        let retained = dots.flush(&mut ctx);
        // The three draws share one 6 × 3 cropped image.
        assert_eq!(
            retained,
            6 * 3 * 4 + size_of::<Pixmap>() + size_of::<Image>()
        );
        assert_eq!(dots.flush(&mut ctx), 0);
        let image = draw(ctx);
        assert_eq!(pixel(&image, 8, 12), [205, 0, 50, 255]);
        assert_eq!(pixel(&image, 11, 12), [0, 0, 255, 255]);
        assert_eq!(pixel(&image, 6, 12), [0; 4]);
    }

    #[test]
    fn follows_vector_clips_and_restores_the_current_paint_and_transform() {
        let mut ctx = canvas();
        let mut dots = RoundMarks::default();
        ctx.push_clip_path(&Rect::new(0.0, 0.0, 65.0, 45.0).to_path(0.1));
        let translation = Affine::translate((8.0, 3.0));
        ctx.set_transform(translation);
        ctx.set_paint(AlphaColor::from_rgba8(0, 255, 0, 255));
        assert!(dots.add(&mut ctx, Point::new(65.0, 19.5), 2.0, RED));
        assert!(dots.add(&mut ctx, Point::new(12.5, 6.5), 1.0, BLUE));
        dots.flush(&mut ctx);
        assert!(dots.is_empty());
        assert_eq!(*ctx.transform(), translation);
        ctx.pop_clip_path();
        ctx.fill_rect(&Rect::new(4.0, 3.0, 5.0, 4.0));
        assert!(dots.add(&mut ctx, Point::new(66.5, 44.5), 1.0, BLUE));
        dots.flush(&mut ctx);
        let image = draw(ctx);
        assert_eq!(pixel(&image, 64, 19), [255, 0, 0, 255]);
        assert_eq!(pixel(&image, 65, 19), [0; 4]);
        assert_eq!(pixel(&image, 12, 6), [0, 255, 0, 255]);
        assert_eq!(pixel(&image, 66, 44), [0, 0, 255, 255]);
    }

    #[test]
    fn invalid_and_off_page_discs_allocate_no_tiles() {
        let mut ctx = canvas();
        let mut dots = RoundMarks::default();
        for radius in [0.0, -2.0, 4.0, f64::NAN, f64::INFINITY] {
            assert!(!dots.add(&mut ctx, Point::ZERO, radius, RED));
        }
        assert!(!dots.add(&mut ctx, Point::new(0.0, f64::NAN), 1.0, RED));
        assert!(dots.add(&mut ctx, Point::new(0.0, -4.0), 1.0, RED));
        assert!(dots.add(&mut ctx, Point::new(1e100, 2.0), 0.1, RED));
        assert!(dots.is_empty());
        assert!(dots.lookup.is_empty());
    }
}
