//! ISO 32000-1 §8.7.4.4. Interpolate in the specified colour space.
//! In particular the tint transform can be nonlinear and must be last.

use super::{Functions, StreamFunction};
use crate::pdf_fast::{device_components_to_rgb, spot::calibrated::Calibration};
use crate::Result;
use hayro::hayro_interpret::Function;
use hayro::hayro_syntax::object::{Array, Name, Object};
use hayro::hayro_syntax::page::Resources;
use std::sync::Arc;

enum Process {
    Device(usize),
    Calibrated(Calibration),
}

impl Process {
    fn new(resources: &Resources<'_>, obj: &Object<'_>) -> Option<Self> {
        let device = match obj {
            Object::Array(a) => return Calibration::new(a).map(Self::Calibrated),
            Object::Name(n) => n.as_ref(),
            _ => return None,
        };
        let (count, key): (usize, &[u8]) = match device {
            b"DeviceGray" => (1, b"DefaultGray"),
            b"DeviceRGB" => (3, b"DefaultRGB"),
            b"DeviceCMYK" => (4, b"DefaultCMYK"),
            _ => return None,
        };
        // Unhandled mappings (in particular ICC profiles) need the colour
        // management of the general interpreter.
        match resources.get_color_space(&Name::new_unescaped(key)) {
            None => Some(Self::Device(count)),
            Some(Object::Array(a)) => Calibration::new(&a)
                .filter(|cal| cal.components() == count)
                .map(Self::Calibrated),
            _ => None,
        }
    }

    fn components(&self) -> usize {
        match self {
            Self::Device(n) => *n,
            Self::Calibrated(c) => c.components(),
        }
    }

    fn rgb(&self, values: &[f64]) -> Option<[f64; 3]> {
        match self {
            Self::Device(_) => device_components_to_rgb(values),
            Self::Calibrated(c) => Some(c.srgb(values)?.map(f64::from)),
        }
    }
}

enum Tint {
    Exponential(Function),
    Stream(Arc<StreamFunction>),
}

pub(super) struct Color {
    pub components: usize,
    process: Process,
    tint: Option<Tint>,
}

impl Color {
    pub fn new(
        resources: &Resources<'_>,
        obj: Object<'_>,
        functions: &mut Functions,
    ) -> Result<Option<Self>> {
        if let Some(process) = Process::new(resources, &obj) {
            return Ok(Some(Self {
                components: process.components(),
                process,
                tint: None,
            }));
        }
        let Object::Array(space) = obj else {
            return Ok(None);
        };
        let mut items = space.flex_iter();
        let ordinary = |n: &Name<'_>| !matches!(n.as_ref(), b"None" | b"All");
        let components = match items.next::<Name<'_>>().as_deref() {
            Some(b"Separation") if items.next::<Name<'_>>().is_some_and(|n| ordinary(&n)) => 1,
            Some(b"DeviceN") => {
                let Some(names) = items.next::<Array<'_>>() else {
                    return Ok(None);
                };
                let mut count = 0;
                for o in names.iter::<Object<'_>>() {
                    if count >= 4 || !matches!(o,Object::Name(n) if ordinary(&n)) {
                        return Ok(None);
                    }
                    count += 1;
                }
                if count == 0 {
                    return Ok(None);
                }
                count
            }
            _ => return Ok(None),
        };
        let Some(process) = items
            .next::<Object<'_>>()
            .and_then(|o| Process::new(resources, &o))
        else {
            return Ok(None);
        };
        let outputs = process.components();
        let tint = match items.next::<Object<'_>>() {
            Some(Object::Dict(dict))
                if components == 1 && dict.get::<i32>(b"FunctionType") == Some(2) =>
            {
                let Some(f) = Function::new(&Object::Dict(dict)) else {
                    return Ok(None);
                };
                if f.num_inputs() != 1 || f.num_outputs() != outputs {
                    return Ok(None);
                }
                Tint::Exponential(f)
            }
            Some(Object::Stream(s)) => {
                let Some(f) = functions.get(&s, components, outputs)? else {
                    return Ok(None);
                };
                Tint::Stream(f)
            }
            _ => return Ok(None),
        };
        Ok(Some(Self {
            components,
            process,
            tint: Some(tint),
        }))
    }

    pub fn rgb(&self, values: &[f64]) -> Option<[f64; 3]> {
        let Some(tint) = &self.tint else {
            return self.process.rgb(values);
        };
        let mut input = [0.; 4];
        for (dst, value) in input.iter_mut().zip(values) {
            *dst = value.clamp(0., 1.);
        }
        let n = self.process.components();
        let mut out = [0.; 4];
        match tint {
            Tint::Exponential(f) => {
                let mut device = [0f32; 4];
                f.eval(&[input[0] as f32], &mut device[..n])?;
                out = device.map(f64::from);
            }
            Tint::Stream(f) => f.eval_one(&input[..values.len()], &mut out[..n]),
        }
        self.process.rgb(&out[..n])
    }
}
