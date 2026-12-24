//! RGBA8 pixel buffers and the resampling used for tiles and thumbnails.

use crate::error::{ReaderError, Result};

/// An unpremultiplied RGBA8 image. This is the layout `ImageData` wants, so it
/// crosses into JavaScript without any per-pixel conversion.
pub struct Raster {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Raster {
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Self {
        debug_assert_eq!(rgba.len(), (width as usize) * (height as usize) * 4);
        Self {
            width,
            height,
            rgba,
        }
    }

    pub fn byte_len(&self) -> usize {
        self.rgba.len()
    }

    /// Resample part of a page. Each shrinking axis integrates pixel area,
    /// and each growing axis interpolates between sample centres. Accumulate
    /// premultiplied values so transparent neighbours cannot leak colour.
    pub fn resample_region(
        &self,
        sx: f32,
        sy: f32,
        sw: f32,
        sh: f32,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<Raster> {
        let valid_source = self.width > 0
            && self.height > 0
            && u64::from(self.width) * u64::from(self.height) == (self.rgba.len() / 4) as u64
            && self.rgba.len().is_multiple_of(4);
        if !valid_source
            || ![sx, sy, sw, sh].into_iter().all(f32::is_finite)
            || sw <= 0.
            || sh <= 0.
        {
            return Err(ReaderError::EmptyRegion);
        }
        crate::pdf::check_output_size(dst_w, dst_h)?;
        if sx == 0.
            && sy == 0.
            && sw == self.width as f32
            && sh == self.height as f32
            && (dst_w, dst_h) == (self.width, self.height)
        {
            return Ok(Self::from_rgba(dst_w, dst_h, self.rgba.clone()));
        }
        let mut out = vec![0u8; dst_w as usize * dst_h as usize * 4];
        let xs = spans(sx, sw, self.width, dst_w);
        let ys = spans(sy, sh, self.height, dst_h);

        // Filter the shrinking axis first for a mixed resize. The two
        // neighbouring samples are then reused across an entire enlargement
        // instead of repeatedly scanning the long dimension of a thin image.
        let transpose = sw > dst_w as f32 && sh < dst_h as f32;
        let (outer, inner) = if transpose { (&xs, &ys) } else { (&ys, &xs) };
        let index = |i: usize, j: usize, stride: u32| {
            if transpose {
                i * stride as usize + j
            } else {
                j * stride as usize + i
            }
        };
        for (j, &row) in outer.iter().enumerate() {
            let mut cache = [(usize::MAX, [0.; 4]); 2];
            for (i, &column) in inner.iter().enumerate() {
                let mut sum = [0.; 4];
                for (x, wx) in column.weights() {
                    let (last, sample) = &mut cache[x % 2];
                    if *last != x {
                        *last = x;
                        *sample = [0.; 4];
                        for (y, wy) in row.weights() {
                            let at = index(x, y, self.width) * 4;
                            let p = &self.rgba[at..at + 4];
                            let alpha = f64::from(p[3]) * wy;
                            for c in 0..3 {
                                sample[c] += f64::from(p[c]) * alpha;
                            }
                            sample[3] += alpha;
                        }
                    }
                    for c in 0..4 {
                        sum[c] += sample[c] * wx;
                    }
                }
                if sum[3] > 0. {
                    let at = index(i, j, dst_w) * 4;
                    for c in 0..3 {
                        out[at + c] = (sum[c] / sum[3]).round() as u8;
                    }
                    out[at + 3] = (sum[3] / (row.length() * column.length())).round() as u8;
                }
            }
        }
        Ok(Self::from_rgba(dst_w, dst_h, out))
    }

    /// Scale the whole image to fit inside a `max_px` box, preserving aspect.
    /// Used for sidebar thumbnails.
    pub fn fit_within(&self, max_px: u32) -> Result<Raster> {
        if max_px == 0 {
            return Err(ReaderError::EmptyRegion);
        }
        let longest = self.width.max(self.height) as f32;
        let factor = (max_px as f32 / longest).min(1.0);
        let dw = ((self.width as f32 * factor).round() as u32).max(1);
        let dh = ((self.height as f32 * factor).round() as u32).max(1);
        self.resample_region(0.0, 0.0, self.width as f32, self.height as f32, dw, dh)
    }
}

/// The part of one axis covered by a destination pixel, in source
/// coordinates. Extents may be reversed by a reflection or page rotation.
#[derive(Clone, Copy)]
pub(crate) struct Span {
    lo: f64,
    hi: f64,
}

impl Span {
    pub(crate) fn clipped(a: f64, b: f64, count: usize) -> Self {
        let clip = |v: f64| v.clamp(0., count as f64);
        Self {
            lo: clip(a.min(b)),
            hi: clip(a.max(b)),
        }
    }

    fn length(self) -> f64 {
        self.hi - self.lo
    }

    /// Split a footprint at the pixel boundaries of both planes. Coordinates
    /// and returned weights are in units of the first plane. The two indices
    /// refer to the same interval in the unit square (§§8.9.6.3, 11.6.5.3).
    #[inline]
    pub(crate) fn paired_weights(
        self,
        count: usize,
        other: usize,
    ) -> impl Iterator<Item = (usize, usize, f64)> {
        let mut lo = self.lo;
        let mut i = lo as usize;
        let mut j = (lo * other as f64 / count as f64) as usize;
        std::iter::from_fn(move || {
            while lo < self.hi && i < count && j < other {
                let a = (i + 1) as f64;
                let b = (j + 1) as f64 * count as f64 / other as f64;
                let end = a.min(b).min(self.hi);
                let segment = (i, j, end - lo);
                if a <= b {
                    i += 1;
                }
                if b <= a {
                    j += 1;
                }
                // The division that selected j may round down exactly at
                // a boundary. Skip that empty interval without moving back.
                if end > lo {
                    lo = end;
                    return Some(segment);
                }
            }
            None
        })
    }

    #[inline]
    pub(crate) fn weights(self) -> impl Iterator<Item = (usize, f64)> {
        (self.lo as usize..self.hi.ceil() as usize)
            .map(move |i| (i, self.hi.min(i as f64 + 1.) - self.lo.max(i as f64)))
    }
}

fn spans(start: f32, size: f32, source: u32, dest: u32) -> Vec<Span> {
    let step = f64::from(size) / f64::from(dest);
    (0..dest)
        .map(|i| {
            let left = f64::from(start) + f64::from(i) * step;
            if step >= 1. {
                Span::clipped(left, left + step, source as usize)
            } else {
                // A unit box centred on the requested point has exactly
                // the two bilinear weights, including at a clamped edge.
                let x = (left + 0.5 * step - 0.5).clamp(0., f64::from(source - 1));
                Span { lo: x, hi: x + 1. }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(w: u32, h: u32, values: &[u8]) -> Raster {
        Raster::from_rgba(w, h, values.iter().flat_map(|&v| [v, v, v, 255]).collect())
    }

    #[test]
    fn paired_spans_conserve_each_planes_fractional_coverage() {
        // Exhaust both directions and coprime lengths. A direct overlap
        // calculation is independent of the linear sweep used for painting.
        for count in 1..=13 {
            for other in 1..=17 {
                for (a, b) in [(-0.3, 16.5), (4.625, 0.25), (1., 1.), (0.625, 1.1)] {
                    let span = Span::clipped(a, b, count);
                    let mut covered = vec![0.; count * other];
                    for (i, j, weight) in span.paired_weights(count, other) {
                        assert!(weight > 0. && i < count && j < other);
                        covered[i * other + j] += weight;
                    }
                    for i in 0..count {
                        for j in 0..other {
                            let size = count as f64 / other as f64;
                            let left = span.lo.max(i as f64).max(j as f64 * size);
                            let right = span.hi.min((i + 1) as f64).min((j + 1) as f64 * size);
                            let expected = (right - left).max(0.);
                            assert!((covered[i * other + j] - expected).abs() < 1e-12);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fractional_downsampling_weights_the_partial_edge_cells() {
        let pixels = gray(3, 1, &[0, 255, 0]);
        let resized = pixels.fit_within(2).unwrap();
        assert_eq!(resized.rgba, [85, 85, 85, 255, 85, 85, 85, 255]);
        let crop = pixels.resample_region(0.5, 0., 1.5, 1., 1, 1).unwrap();
        assert_eq!(crop.rgba, [170, 170, 170, 255]);
    }

    #[test]
    fn reducing_one_axis_does_not_disable_interpolation_on_the_other() {
        let horizontal = gray(2, 2, &[0, 255, 0, 255])
            .resample_region(0., 0., 2., 2., 4, 1)
            .unwrap();
        let vertical = gray(2, 2, &[0, 0, 255, 255])
            .resample_region(0., 0., 2., 2., 1, 4)
            .unwrap();
        let expected = gray(4, 1, &[0, 64, 191, 255]);
        assert_eq!(horizontal.rgba, expected.rgba);
        assert_eq!(vertical.rgba, expected.rgba);
    }

    #[test]
    fn invisible_samples_do_not_tint_their_neighbours() {
        let rgba = vec![255, 0, 0, 255, 0, 0, 255, 0];
        let pixels = Raster::from_rgba(2, 1, rgba.clone());
        let large = pixels.resample_region(0., 0., 2., 1., 3, 1).unwrap();
        assert_eq!(&large.rgba[4..8], [255, 0, 0, 128]);
        assert_eq!(pixels.fit_within(1).unwrap().rgba, [255, 0, 0, 128]);
        assert_eq!(pixels.fit_within(5).unwrap().rgba, rgba);
    }

    #[test]
    fn invalid_regions_are_rejected_before_allocating() {
        let img = gray(1, 1, &[1]);
        assert!(img.resample_region(0., f32::NAN, 1., 1., 1, 1).is_err());
        assert!(img
            .resample_region(0., 0., 1., 1., u32::MAX, u32::MAX)
            .is_err());
        assert!(img.fit_within(0).is_err());
        assert!(gray(0, 0, &[])
            .resample_region(0., 0., 1., 1., 1, 1)
            .is_err());
    }
}
