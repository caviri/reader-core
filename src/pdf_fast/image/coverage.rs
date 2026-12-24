//! Pair an image with a separate mask in the unit square. The two
//! sample grids need not coincide (§§8.9.6.3, 11.6.5.3 and Table 145).

use hayro::hayro_interpret::{ImageData, LumaData};
use hayro::hayro_syntax::object::{Dict, Stream};
use hayro::kurbo::Affine;
use hayro::vello_cpu::{peniko::ImageAlphaType, PixelMetadata, Pixmap};

use super::{jpx, Samples};

mod interpolate;

/// Bound the work even for crossed grids, e.g. a very wide color image
/// and a very tall mask. Never allocate an intermediate upscaled plane.
pub(super) fn pair_size((w, h): (u32, u32), (mw, mh): (u32, u32)) -> Option<usize> {
    let pixels = u64::from(w.max(mw)) * u64::from(h.max(mh));
    let max = if cfg!(target_arch = "wasm32") {
        8 << 20
    } else {
        16 << 20
    };
    if w.min(h).min(mw).min(mh) == 0 || pixels > max {
        return None;
    }
    Some(pixels as usize)
}

struct Plane {
    size: (u32, u32),
    interpolate: bool,
}

impl Plane {
    fn read(d: &Dict<'_>) -> Option<Self> {
        let width = d.get::<u32>(b"W").or_else(|| d.get::<u32>(b"Width"))?;
        let height = d.get::<u32>(b"H").or_else(|| d.get::<u32>(b"Height"))?;
        let interpolate = d
            .get::<bool>(b"I")
            .or_else(|| d.get::<bool>(b"Interpolate"))
            .unwrap_or(false);
        Some(Self {
            size: (width, height),
            interpolate,
        })
    }
}

fn paired_grid<'a>(image: &Dict<'a>) -> Option<(Stream<'a>, Plane, Plane, usize)> {
    let mask = image
        .get::<Stream<'_>>(b"SMask")
        .or_else(|| image.get::<Stream<'_>>(b"Mask"))?;
    let color = Plane::read(image)?;
    let opacity = Plane::read(mask.dict())?;
    if color.size != opacity.size && mask.dict().contains_key(b"Matte") {
        return None;
    }
    let size = pair_size(color.size, opacity.size)?;
    Some((mask, color, opacity, size))
}

/// Surveying resources must not read image data, including for unused images.
pub(crate) fn uses_paired_grid(image: &Dict<'_>) -> bool {
    paired_grid(image).is_some_and(|(mask, color, opacity, _)| {
        !color.interpolate
            || !opacity.interpolate
            || color.size != opacity.size
            || jpx::has_jpx(image)
            || jpx::has_jpx(mask.dict())
    })
}

/// Independently dropping JPEG 2000 resolution levels can pass color
/// from a transparent sample to its opaque neighbor. Reserve the full
/// grids when the actual codestream dimensions can be checked.
pub(super) fn paired_decoding_cost(image: &Stream<'_>, target: (u32, u32)) -> Option<usize> {
    let (mask, color, opacity, pixels) = paired_grid(image.dict())?;
    let mut reduced = false;
    for (stream, size) in [(image, color.size), (&mask, opacity.size)] {
        if jpx::has_jpx(stream.dict()) {
            if !jpx::can_decode_full(stream, size) {
                return None;
            }
            reduced |= target.0 < size.0 || target.1 < size.1;
        }
    }
    reduced.then_some(pixels * 4)
}

/// Sample each plane with its own interpolation rule, combining coverage
/// and premultiplied color on the final device grid. Rounding a resized
/// mask before placing it can move a sharp edge by a pixel.
pub(super) fn area_mask(
    samples: &Samples,
    transform: Affine,
    screen: (u32, u32),
) -> Option<(f64, f64, Pixmap)> {
    match samples {
        Samples::Stencil(plane, ink) => integrate(
            plane,
            (plane.width, plane.height),
            [false; 2],
            transform,
            screen,
            |i, _| [f64::from(plane.data[i])],
            |[value], area| {
                let mut pixel = *ink;
                pixel[3] = (value * area * f64::from(ink[3]) / 255.).round() as u8;
                pixel
            },
        ),
        Samples::Raster(color, Some(alpha)) if alpha.scale_factors == color.scale_factors() => {
            let size = (color.width(), color.height());
            let smooth = [color.interpolate(), alpha.interpolate];
            if smooth == [true; 2] && size == (alpha.width, alpha.height) {
                // The ordinary RGBA sampler already handles matching interpolation.
                return None;
            }
            let count = (size.0 as usize).checked_mul(size.1 as usize)?;
            let rgba = |[r, g, b, a]: [f64; 4], area: f64| {
                if a == 0. {
                    return [0; 4];
                }
                [
                    (r / a).round() as u8,
                    (g / a).round() as u8,
                    (b / a).round() as u8,
                    (a * area).round() as u8,
                ]
            };
            match color {
                ImageData::Rgb(rgb) if rgb.data.len() == count.checked_mul(3)? => integrate(
                    alpha,
                    size,
                    smooth,
                    transform,
                    screen,
                    |i, k| {
                        let a = f64::from(alpha.data[k]);
                        let p = &rgb.data[3 * i..3 * i + 3];
                        [
                            a * f64::from(p[0]),
                            a * f64::from(p[1]),
                            a * f64::from(p[2]),
                            a,
                        ]
                    },
                    rgba,
                ),
                ImageData::Luma(gray) if gray.data.len() == count => integrate(
                    alpha,
                    size,
                    smooth,
                    transform,
                    screen,
                    |i, k| {
                        let a = f64::from(alpha.data[k]);
                        [a * f64::from(gray.data[i]), a]
                    },
                    |[g, a], area| rgba([g, g, g, a], area),
                ),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Swapped basis vectors handle quarter turns without transposing source data.
/// Small channel arrays keep a stencil at one accumulator per column and a
/// grayscale image with opacity at two.
fn integrate<const N: usize>(
    plane: &LumaData,
    color: (u32, u32),
    smooth: [bool; 2],
    transform: Affine,
    screen: (u32, u32),
    sample: impl Fn(usize, usize) -> [f64; N],
    pixel: impl Fn([f64; N], f64) -> [u8; 4],
) -> Option<(f64, f64, Pixmap)> {
    if !transform.is_finite() || screen.0.max(screen.1) > u32::from(u16::MAX) {
        return None;
    }
    let [a, b, c, d, e, f] = transform.as_coeffs();
    let transpose = a == 0. && d == 0.;
    if !transpose && (b != 0. || c != 0.) {
        return None;
    }
    let (dx, dy) = if transpose { (b, c) } else { (a, d) };
    let mask = (plane.width, plane.height);
    let separate = color != mask || smooth != [false; 2];
    if separate {
        pair_size(color, mask)?;
    }
    let (w, h) = (color.0 as usize, color.1 as usize);
    let (mw, mh) = (mask.0 as usize, mask.1 as usize);
    if w == 0 || h == 0 || plane.data.len() != mw.checked_mul(mh)? {
        return None;
    }
    // On enlargement a matching pair can be sampled as one RGBA texture.
    // Different grids must still meet in the same unit square.
    let width = dx.abs() * w as f64;
    let height = dy.abs() * h as f64;
    let max_width = w.max(mw) as f64;
    let max_height = h.max(mh) as f64;
    if !(width > 0. && height > 0. && (separate || width < max_width || height < max_height)) {
        return None;
    }
    let axis = |n: usize, m: usize, limit: u32, origin: f64, step: f64| {
        let extent = step.abs() * n as f64;
        let linear = [
            smooth[0] && extent >= n as f64,
            smooth[1] && extent >= m as f64,
        ];
        let end = origin + step * n as f64;
        let lo = origin.min(end).floor().max(0.);
        let hi = origin.max(end).ceil().min(f64::from(limit));
        let spans = (0..(hi - lo) as usize)
            .map(|i| {
                let offset = lo + i as f64 - origin;
                interpolate::Footprint::new(offset / step, (offset + 1.) / step, n, m, linear)
            })
            .collect::<Vec<_>>();
        (lo, spans)
    };
    let ((left, horizontal), (top, vertical)) = if transpose {
        (axis(h, mh, screen.0, e, dy), axis(w, mw, screen.1, f, dx))
    } else {
        (axis(w, mw, screen.0, e, dx), axis(h, mh, screen.1, f, dy))
    };
    let (pw, ph) = (horizontal.len(), vertical.len());
    if pw == 0 || ph == 0 {
        return None;
    }
    let (cols, rows) = if transpose {
        (vertical, horizontal)
    } else {
        (horizontal, vertical)
    };
    if smooth != [false; 2] || width > max_width || height > max_height {
        if !separate && plane.interpolate {
            return None;
        }
        // An expanding axis repeats work from the shrinking axis. Count
        // visible pixels, including fractionally covered edge pixels.
        pair_size(
            (color.0.max(mask.0), color.1.max(mask.1)),
            (cols.len().try_into().ok()?, rows.len().try_into().ok()?),
        )?;
    }
    let mut pixels = vec![[0; 4]; pw.checked_mul(ph)?];
    let area = (dx * dy).abs();
    let mut sums = vec![[0.; N]; cols.len()];
    for (y, ys) in rows.iter().enumerate() {
        sums.fill([0.; N]);
        ys.each(h, mh, |j, mj, wy| {
            for (sum, span) in sums.iter_mut().zip(&cols) {
                let mut value = [0.; N];
                span.each(w, mw, |i, mi, wx| {
                    let p = sample(j * w + i, mj * mw + mi);
                    for c in 0..N {
                        value[c] += p[c] * wx;
                    }
                });
                for c in 0..N {
                    sum[c] += value[c] * wy;
                }
            }
        });
        for (x, value) in sums.iter().enumerate() {
            let offset = if transpose { x * pw + y } else { y * pw + x };
            pixels[offset] = pixel(*value, area);
        }
    }
    let pixmap = Pixmap::from_parts(
        bytemuck::cast_vec(pixels),
        pw as u16,
        ph as u16,
        PixelMetadata::new(ImageAlphaType::Alpha, true),
    );
    Some((left, top, pixmap))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(values: &[u8], interpolate: bool) -> LumaData {
        LumaData {
            width: values.len() as u32,
            height: 1,
            data: values.to_vec(),
            interpolate,
            scale_factors: (1., 1.),
        }
    }

    fn check_patch(samples: Samples, matrix: Affine, size: (u32, u32), expected: &[[u8; 4]]) {
        let (x, y, pixels) = area_mask(&samples, matrix, size).unwrap();
        assert_eq!((x, y), (0., 0.));
        assert_eq!(
            (pixels.width(), pixels.height()),
            (size.0 as u16, size.1 as u16)
        );
        let got = pixels.data_as_u8_slice();
        assert_eq!(got.len(), expected.len() * 4);
        for (p, want) in got.chunks_exact(4).zip(expected) {
            assert!(
                p.iter()
                    .zip(want)
                    .all(|(v, target)| v.abs_diff(*target) <= 1),
                "{p:?} vs {want:?}"
            );
        }
    }

    #[test]
    fn only_the_plane_requesting_interpolation_is_smoothed() {
        // On a premultiplied texture the inner two output pixels sample
        // the interpolated ramp at one quarter and three quarters.
        for (smooth_color, expected) in [
            (
                true,
                [
                    [0, 0, 0, 64],
                    [16, 16, 16, 64],
                    [144, 144, 144, 192],
                    [192; 4],
                ],
            ),
            (false, [[0, 0, 0, 64], [0, 0, 0, 96], [160; 4], [192; 4]]),
        ] {
            check_patch(
                Samples::Raster(
                    ImageData::Luma(row(&[0, 255], smooth_color)),
                    Some(row(&[64, 192], !smooth_color)),
                ),
                Affine::scale_non_uniform(2., 1.),
                (4, 1),
                &expected,
            );
        }
    }

    #[test]
    fn different_grids_interpolate_at_their_own_sample_centers() {
        // Two color cells span six output pixels, three mask cells span
        // those same six. The two ramps therefore have different slopes.
        check_patch(
            Samples::Raster(
                ImageData::Luma(row(&[0, 255], true)),
                Some(row(&[0, 120, 240], true)),
            ),
            Affine::scale_non_uniform(3., 1.),
            (6, 1),
            &[
                [0; 4],
                [0, 0, 0, 30],
                [30, 30, 30, 90],
                [100, 100, 100, 150],
                [210; 4],
                [240; 4],
            ],
        );
    }

    #[test]
    fn one_grid_can_shrink_while_the_other_enlarges() {
        for (color, mask, scale, expected) in [
            (
                [0, 255].as_slice(),
                [0, 64, 128, 192, 255, 255, 0, 0].as_slice(),
                2.,
                [
                    [0, 0, 0, 32],
                    [40, 40, 40, 160],
                    [191, 191, 191, 255],
                    [0; 4],
                ],
            ),
            (
                [0, 64, 128, 192, 255, 255, 0, 0].as_slice(),
                [0, 255].as_slice(),
                0.5,
                [[0; 4], [40, 40, 40, 64], [191; 4], [0, 0, 0, 255]],
            ),
        ] {
            check_patch(
                Samples::Raster(ImageData::Luma(row(color, true)), Some(row(mask, true))),
                Affine::scale_non_uniform(scale, 1.),
                (4, 1),
                &expected,
            );
        }
    }

    #[test]
    fn a_clipped_quarter_turn_preserves_fractional_phase() {
        check_patch(
            Samples::Raster(
                ImageData::Luma(row(&[0, 255], true)),
                Some(row(&[255, 255], false)),
            ),
            Affine::new([0., -2., 1., 0., 0., 3.5]),
            (1, 4),
            &[
                [255; 4],
                [128, 128, 128, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 128],
            ],
        );
    }

    #[test]
    fn reduction_integrates_premultiplied_color_before_interpolation() {
        use hayro::hayro_interpret::RgbData;
        for (color, mask) in [(true, true), (true, false), (false, true)] {
            let rgb = RgbData {
                data: vec![255, 0, 0, 0, 255, 0, 0, 0, 255],
                width: 3,
                height: 1,
                interpolate: color,
                scale_factors: (1., 1.),
            };
            check_patch(
                Samples::Raster(ImageData::Rgb(rgb), Some(row(&[255, 0], mask))),
                Affine::scale_non_uniform(1. / 3., 1.),
                (1, 1),
                &[[85, 43, 0, 128]],
            );
        }
    }

    #[test]
    fn a_shared_interpolated_axis_cannot_leak_transparent_ink() {
        use hayro::hayro_interpret::RgbData;
        let rgb = RgbData {
            width: 1,
            height: 2,
            data: vec![255, 0, 0, 0, 0, 255],
            interpolate: true,
            scale_factors: (1., 1.),
        };
        let opacity = LumaData {
            width: 2,
            height: 2,
            data: vec![255, 255, 0, 0],
            interpolate: true,
            scale_factors: (1., 1.),
        };
        check_patch(
            Samples::Raster(ImageData::Rgb(rgb), Some(opacity)),
            Affine::scale_non_uniform(1., 2.),
            (1, 4),
            &[[255, 0, 0, 255], [191, 0, 0, 191], [64, 0, 0, 64], [0; 4]],
        );
    }

    #[test]
    fn a_calibrated_image_can_have_its_own_bilinear_opacity_grid() {
        use crate::pdf_fast::test_pdf::{page, stream};
        let data = page(
            "/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [.95047 1 1.08883] >>] >> \
             /XObject << /Image 5 0 R >>",
            "100 0 0 100 0 0 cm /Image Do",
            &[
                stream(
                    "/Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray \
                        /BitsPerComponent 8 /Filter /ASCIIHexDecode /SMask 6 0 R",
                    "0040ff7f>",
                ),
                stream(
                    "/Subtype /Image /Width 2 /Height 3 /ColorSpace /DeviceGray \
                        /BitsPerComponent 8 /Filter /ASCIIHexDecode /Interpolate true",
                    "00ff8080ff00>",
                ),
            ],
        );
        let mut doc = crate::EngineDoc::from_bytes(data).unwrap();
        let r = doc.session().render_fit(0, 6).unwrap();
        // On row 1 mask values interpolate 25% towards 128 from the
        // top row. Color 64 in the right half is linear gray (sRGB 137).
        for (x, expected) in [(1, 223), (2, 159), (4, 152)] {
            let i = (6 + x) * 4;
            assert!(
                r.rgba[i..i + 3].iter().all(|v| v.abs_diff(expected) <= 1),
                "x={x}: {:?}",
                &r.rgba[i..i + 3]
            );
        }
    }

    #[test]
    fn interpolated_images_charge_only_the_visible_grid() {
        let samples = Samples::Raster(
            ImageData::Luma(row(&[0, 255], true)),
            Some(row(&[255, 255], false)),
        );
        let zoom = Affine::new([5000., 0., 0., 5000., -4999.5, -2500.]);
        assert!(area_mask(&samples, Affine::scale(5000.), (5000, 5000)).is_none());
        check_patch(samples, zoom, (1, 1), &[[128, 128, 128, 255]]);
    }

    #[test]
    fn crossed_grids_can_be_costly_despite_two_small_planes() {
        assert_eq!(pair_size((4, 11), (6, 5)), Some(66));
        assert!(pair_size((1, 120_000), (120_000, 1)).is_none());
        assert!(pair_size((2, 0), (16, 1)).is_none());
        assert!(pair_size((u32::MAX, u32::MAX), (1, 1)).is_none());
    }

    #[test]
    fn independent_grids_and_clipped_offsets_match_an_explicit_subdivision() {
        let plane = |width, height, data| LumaData {
            width,
            height,
            data,
            interpolate: false,
            scale_factors: (1., 1.),
        };
        // Common subdivisions only in this control. The color plane is 3 by
        // 2, the mask 2 by 5, so a 6 by 10 grid represents both exactly.
        let (g, a) = (
            [0, 145, 67, 237, 161, 8],
            [0, 81, 170, 45, 243, 22, 103, 244, 45, 7],
        );
        let original = Samples::Raster(
            ImageData::Luma(plane(3, 2, g.to_vec())),
            Some(plane(2, 5, a.to_vec())),
        );
        let tiled = Samples::Raster(
            ImageData::Luma(plane(
                6,
                10,
                (0..60).map(|i| g[(i / 30) * 3 + (i % 6) / 2]).collect(),
            )),
            Some(plane(
                6,
                10,
                (0..60).map(|i| a[(i / 12) * 2 + (i % 6) / 3]).collect(),
            )),
        );
        for transform in [
            Affine::new([0.75, 0., 0., 1.75, -0.25, -0.125]),
            Affine::new([0., -0.75, 1.75, 0., 0.25, 2.125]),
            Affine::new([-0.625, 0., 0., -2.25, 2.75, 4.125]),
        ] {
            let subdivided = transform * Affine::scale_non_uniform(0.5, 0.2);
            let (x, y, pixels) = area_mask(&original, transform, (3, 4)).unwrap();
            let (sx, sy, reference) = area_mask(&tiled, subdivided, (3, 4)).unwrap();
            assert_eq!(
                (x, y, pixels.width(), pixels.height()),
                (sx, sy, reference.width(), reference.height())
            );
            assert!(pixels
                .data_as_u8_slice()
                .iter()
                .zip(reference.data_as_u8_slice())
                .all(|(&p, &q)| p.abs_diff(q) <= 1));
        }
    }
}
