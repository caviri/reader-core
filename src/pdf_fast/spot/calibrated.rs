//! ISO 32000-1 §§8.6.5.2–3, 10.2. Convert calibrated paint to the
//! screen's sRGB space before quantising. Adapt the white in the same
//! cone space as the colour, not by dividing cone responses by XYZ.
use std::io::Write;

use hayro::hayro_syntax::object::{dict::keys, Array, Dict, Name};
use hayro::vello_cpu::color::{Chromaticity, ColorSpace, LinearSrgb, Srgb, XyzD65};

pub(in crate::pdf_fast) enum Calibration {
    Gray(f32),
    Rgb {
        gamma: [f32; 3],
        columns: [[f32; 3]; 3],
    },
}

impl Calibration {
    pub(in crate::pdf_fast) fn new(space: &Array<'_>) -> Option<Self> {
        let mut items = space.flex_iter();
        let name = items.next::<Name<'_>>()?;
        if !matches!(name.as_ref(), b"CalRGB" | b"CalGray") {
            return None;
        }
        let dict = items.next::<Dict<'_>>()?;
        let [x, y, z] = dict.get::<[f32; 3]>(keys::WHITE_POINT)?;
        if y != 1. || x <= 0. || z <= 0. || !(x + y + z).is_finite() {
            return None;
        }
        if dict.contains_key(keys::BLACK_POINT) {
            let black = dict.get::<[f32; 3]>(keys::BLACK_POINT)?;
            // A diffuse black as bright as white cannot define a usable
            // contrast range. Ignore that hint. Leave genuine nonzero
            // black points to the interpreter's gamut mapping.
            if black.iter().any(|&v| !v.is_finite() || v < 0.)
                || (black[1] < 1. && black != [0.; 3])
            {
                return None;
            }
        }
        if name.as_ref() == b"CalGray" {
            let gamma = if dict.contains_key(keys::GAMMA) {
                dict.get::<f32>(keys::GAMMA)?
            } else {
                1.
            };
            return (gamma.is_finite() && gamma > 0.).then_some(Self::Gray(gamma));
        }
        let gamma = if dict.contains_key(keys::GAMMA) {
            dict.get::<[f32; 3]>(keys::GAMMA)?
        } else {
            [1.; 3]
        };
        if gamma.iter().any(|&g| !g.is_finite() || g <= 0.) {
            return None;
        }
        let matrix = if dict.contains_key(keys::MATRIX) {
            dict.get::<[f32; 9]>(keys::MATRIX)?
        } else {
            [1., 0., 0., 0., 1., 0., 0., 0., 1.]
        };
        let white = Chromaticity {
            x: x / (x + y + z),
            y: y / (x + y + z),
        };
        // PDF stores XA YA ZA XB YB ZB XC YC ZC. Precompose each
        // column with linear Bradford adaptation and XYZ → linear sRGB.
        let columns: [[f32; 3]; 3] = std::array::from_fn(|i| {
            let xyz = [matrix[3 * i], matrix[3 * i + 1], matrix[3 * i + 2]];
            LinearSrgb::chromatically_adapt(XyzD65::to_linear_srgb(xyz), white, Chromaticity::D65)
        });
        columns
            .iter()
            .flatten()
            .all(|c| c.is_finite())
            .then_some(Self::Rgb { gamma, columns })
    }

    pub(in crate::pdf_fast) fn components(&self) -> usize {
        match self {
            Self::Gray(_) => 1,
            Self::Rgb { .. } => 3,
        }
    }

    pub(in crate::pdf_fast) fn srgb(&self, input: &[f64]) -> Option<[f32; 3]> {
        let value = |i: usize, gamma| (input[i].clamp(0., 1.) as f32).powf(gamma);
        let linear = match self {
            Self::Gray(gamma) => [value(0, *gamma); 3],
            Self::Rgb { gamma, columns } => {
                let [a, b, c] = std::array::from_fn(|i| value(i, gamma[i]));
                std::array::from_fn(|i| a * columns[0][i] + b * columns[1][i] + c * columns[2][i])
            }
        };
        if !linear.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(Srgb::from_linear_srgb(linear.map(|v| v.clamp(0., 1.))))
    }

    pub(super) fn write(&self, input: &[f64], stroke: bool, out: &mut Vec<u8>) -> Option<()> {
        for v in self.srgb(input)? {
            write!(out, " {v:.8}").ok()?;
        }
        out.extend_from_slice(if stroke { b" RG " } else { b" rg " });
        Some(())
    }
}
