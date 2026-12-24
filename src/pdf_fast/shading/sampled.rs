//! Two-input sampled functions (ISO 32000-1 §7.10.2, Table 39).
//! Function samples, unlike mesh vertices, have no byte padding.

use crate::pdf_fast::{limited_bytes, pdf_numbers};
use hayro::hayro_syntax::bit_reader::BitReader;
use hayro::hayro_syntax::object::{dict::keys, Array, Stream};

pub(super) struct Samples {
    pub domain: [f64; 4],
    size: [usize; 2],
    encode: [f64; 4],
    decode: Vec<f64>,
    range: Vec<f64>,
    scale: f64,
    cubic: bool,
    values: Vec<u32>,
}

impl Samples {
    pub fn read(stream: &Stream<'_>, outputs: usize, remaining: &mut usize) -> Option<Self> {
        let dict = stream.dict();
        let array = |key, count| pdf_numbers(&dict.get::<Array<'_>>(key)?, count);
        let domain: [f64; 4] = array(keys::DOMAIN, 4)?.try_into().ok()?;
        let range = array(keys::RANGE, 2 * outputs)?;
        if domain.chunks_exact(2).any(|a| a[0] > a[1]) || range.chunks_exact(2).any(|a| a[0] > a[1])
        {
            return None;
        }
        let size = dict.get::<[usize; 2]>(keys::SIZE)?;
        if size.contains(&0) {
            return None;
        }
        let count = size[0].checked_mul(size[1])?.checked_mul(outputs)?;
        let bits = dict.get::<u8>(keys::BITS_PER_SAMPLE)?;
        if !matches!(bits, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) {
            return None;
        }
        let cubic = if dict.contains_key(b"Order") {
            match dict.get::<i32>(b"Order")? {
                1 => false,
                3 => true,
                _ => return None,
            }
        } else {
            false
        };
        let encode = if dict.contains_key(keys::ENCODE) {
            array(keys::ENCODE, 4)?.try_into().ok()?
        } else {
            [0., (size[0] - 1) as f64, 0., (size[1] - 1) as f64]
        };
        let decode = if dict.contains_key(keys::DECODE) {
            array(keys::DECODE, 2 * outputs)?
        } else {
            range.clone()
        };
        // Charge expanded samples, including one-bit tables. Never
        // allocate from /Size before checking the actual stream length.
        *remaining = remaining.checked_sub(count.checked_mul(4)?)?;
        let need = count.checked_mul(usize::from(bits))?.div_ceil(8);
        let bytes = limited_bytes(stream.clone(), need)?;
        if bytes.len() != need {
            return None;
        }
        let mut reader = BitReader::new(&bytes);
        let values = (0..count)
            .map(|_| reader.read(bits))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            domain,
            size,
            encode,
            decode,
            range,
            scale: 1. / ((1u64 << bits) - 1) as f64,
            cubic,
            values,
        })
    }

    fn axis(&self, axis: usize, v: f64) -> Axis {
        let i = 2 * axis;
        let lo = self.domain[i];
        let hi = self.domain[i + 1];
        let t = if hi == lo {
            0.
        } else {
            (v.clamp(lo, hi) - lo) / (hi - lo)
        };
        let e = self.encode[i] + t * (self.encode[i + 1] - self.encode[i]);
        Axis::new(e, self.size[axis], self.cubic)
    }

    pub fn eval(&self, input: &[f64; 2], out: &mut [f64]) {
        let x = self.axis(0, input[0]);
        let y = self.axis(1, input[1]);
        out.fill(0.);
        for &(row, wy) in y.taps() {
            for &(col, wx) in x.taps() {
                // The first input varies fastest, outputs are interleaved.
                let offset = (row * self.size[0] + col) * out.len();
                let weight = wx * wy;
                for (c, v) in out.iter_mut().enumerate() {
                    *v += weight * f64::from(self.values[offset + c]);
                }
            }
        }
        for (i, v) in out.iter_mut().enumerate() {
            let j = 2 * i;
            let value = self.decode[j] + *v * self.scale * (self.decode[j + 1] - self.decode[j]);
            *v = value.clamp(self.range[j], self.range[j + 1]);
        }
    }
}

struct Axis {
    points: [(usize, f64); 4],
    count: usize,
}

impl Axis {
    fn new(value: f64, size: usize, cubic: bool) -> Self {
        let last = size - 1;
        let pos = value.clamp(0., last as f64);
        let i = pos as usize;
        let t = pos - i as f64;
        if t == 0. {
            return Self {
                points: [(i, 1.); 4],
                count: 1,
            };
        }
        // PDF specifies a cubic spline without fixing its boundary
        // conditions. Use Catmull–Rom with repeated endpoints, reverting
        // to linear for dimensions with fewer than four samples.
        if !cubic || size < 4 {
            return Self {
                points: [(i, 1. - t), (i + 1, t), (0, 0.), (0, 0.)],
                count: 2,
            };
        }
        let t2 = t * t;
        let t3 = t2 * t;
        Self {
            points: [
                (i.saturating_sub(1), -0.5 * t + t2 - 0.5 * t3),
                (i, 1. - 2.5 * t2 + 1.5 * t3),
                (i + 1, 0.5 * t + 2. * t2 - 1.5 * t3),
                ((i + 2).min(last), -0.5 * t2 + 0.5 * t3),
            ],
            count: 4,
        }
    }

    fn taps(&self) -> &[(usize, f64)] {
        &self.points[..self.count]
    }
}
