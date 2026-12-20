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

    #[inline]
    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }

    /// Resample an arbitrary source rectangle into a `dst_w x dst_h` buffer.
    ///
    /// This is the single primitive behind both tiling (source rect = the tile's
    /// footprint in image space) and thumbnails (source rect = the whole image).
    /// Downscaling uses an area average so shrunk pages stay legible instead of
    /// aliasing into noise; upscaling uses bilinear interpolation.
    pub fn resample_region(
        &self,
        sx: f32,
        sy: f32,
        sw: f32,
        sh: f32,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<Raster> {
        if dst_w == 0 || dst_h == 0 || sw <= 0.0 || sh <= 0.0 {
            return Err(ReaderError::EmptyRegion);
        }

        let downscaling = (sw / dst_w as f32) > 1.0 || (sh / dst_h as f32) > 1.0;
        let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];

        let x_step = sw / dst_w as f32;
        let y_step = sh / dst_h as f32;

        for dy in 0..dst_h {
            for dx in 0..dst_w {
                let px = if downscaling {
                    self.area_average(
                        sx + dx as f32 * x_step,
                        sy + dy as f32 * y_step,
                        x_step,
                        y_step,
                    )
                } else {
                    self.bilinear(
                        sx + (dx as f32 + 0.5) * x_step - 0.5,
                        sy + (dy as f32 + 0.5) * y_step - 0.5,
                    )
                };
                let i = ((dy as usize) * (dst_w as usize) + (dx as usize)) * 4;
                out[i..i + 4].copy_from_slice(&px);
            }
        }

        Ok(Raster::from_rgba(dst_w, dst_h, out))
    }

    /// Average every source pixel covered by one destination pixel's footprint.
    fn area_average(&self, x: f32, y: f32, w: f32, h: f32) -> [u8; 4] {
        let x0 = x.floor().max(0.0) as i64;
        let y0 = y.floor().max(0.0) as i64;
        let x1 = ((x + w).ceil() as i64).min(self.width as i64);
        let y1 = ((y + h).ceil() as i64).min(self.height as i64);

        if x1 <= x0 || y1 <= y0 {
            return [0, 0, 0, 0];
        }

        // u32 accumulators are enough: a single footprint never covers more than
        // a few thousand pixels in practice, and 255 * 2^24 still fits.
        let (mut r, mut g, mut b, mut a, mut n) = (0u32, 0u32, 0u32, 0u32, 0u32);
        for yy in y0..y1 {
            for xx in x0..x1 {
                let p = self.pixel(xx as u32, yy as u32);
                r += p[0] as u32;
                g += p[1] as u32;
                b += p[2] as u32;
                a += p[3] as u32;
                n += 1;
            }
        }

        [(r / n) as u8, (g / n) as u8, (b / n) as u8, (a / n) as u8]
    }

    fn bilinear(&self, x: f32, y: f32) -> [u8; 4] {
        let cx = x.clamp(0.0, (self.width - 1) as f32);
        let cy = y.clamp(0.0, (self.height - 1) as f32);

        let x0 = cx.floor() as u32;
        let y0 = cy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);

        let fx = cx - x0 as f32;
        let fy = cy - y0 as f32;

        let p00 = self.pixel(x0, y0);
        let p10 = self.pixel(x1, y0);
        let p01 = self.pixel(x0, y1);
        let p11 = self.pixel(x1, y1);

        let mut out = [0u8; 4];
        for c in 0..4 {
            let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
            let bottom = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
            out[c] = (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    /// Scale the whole image to fit inside a `max_px` box, preserving aspect.
    /// Used for sidebar thumbnails.
    pub fn fit_within(&self, max_px: u32) -> Result<Raster> {
        let longest = self.width.max(self.height) as f32;
        let factor = (max_px as f32 / longest).min(1.0);
        let dw = ((self.width as f32 * factor).round() as u32).max(1);
        let dh = ((self.height as f32 * factor).round() as u32).max(1);
        self.resample_region(0.0, 0.0, self.width as f32, self.height as f32, dw, dh)
    }
}
