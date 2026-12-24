//! Materialize supported JPEG 2000 opacity channels as ordinary PDF
//! soft masks, before interpretation and at most once per image object.

use super::*;
use crate::pdf_fast::JpxSpace;
use crate::pdf_stream::filter_entries;
use crate::pdf_stream::{inject_before_dict_end, set_decoded_length};

pub(in crate::pdf_stream) struct Plane {
    pub mask: Attachment,
    pub profile: Option<Attachment>,
}

pub(in crate::pdf_stream) struct Attachment {
    pub body: Vec<u8>,
    pub data: Vec<u8>,
}

/// Charge both compressed input and decoded components. Limit the
/// amount added to the one-page view even for many small image objects.
pub(in crate::pdf_stream) const MAX_BYTES: usize = if WASM32 { 64 } else { 128 } << 20;

impl StreamingPdf {
    // Preserve the PDF color space, including its palette or tint function.
    // Only its input dimension matters while splitting the opacity channel.
    fn jpx_space(&mut self, body: &[u8], profiles: &mut Profiles) -> Option<JpxSpace> {
        let cs = key(body, b"CS", b"ColorSpace");
        if find_top_level_dict_entry(body, cs).is_none() {
            return Some(JpxSpace::Embedded);
        }
        if let Some(n) = self.image_components(body, profiles) {
            return Some(JpxSpace::Components(n));
        }
        let value = self.resolved_entry(body, cs)?;
        let entries = filter_entries(&value)?;
        let (family, arguments) = entries.split_first()?;
        let family = match parse_single_ref(family) {
            Some(id) => self.read_object(id).ok()?.body,
            None => family.to_vec(),
        };
        let n = match (
            Name::new(family.trim_ascii().strip_prefix(b"/")?)?.as_ref(),
            arguments,
        ) {
            (b"CalGray", [_]) | (b"Separation", [_, _, _]) => 1,
            (b"CalRGB" | b"Lab", [_]) => 3,
            (b"Indexed", [_, _, _]) => return Some(JpxSpace::Indexed),
            (b"DeviceN", [names, _, _] | [names, _, _, _]) => {
                let indirect;
                let names = if let Some(id) = parse_single_ref(names) {
                    indirect = self.read_object(id).ok()?.body;
                    indirect.trim_ascii()
                } else {
                    names.trim_ascii()
                };
                if !names.starts_with(b"[") {
                    return None;
                }
                filter_entries(names)?.len()
            }
            _ => return None,
        };
        (1..=4).contains(&n).then_some(JpxSpace::Components(n))
    }

    pub(in crate::pdf_stream) fn split_embedded_mask(
        &mut self,
        obj: &RawObj,
        body: &mut Vec<u8>,
        decoded: &mut Option<Vec<u8>>,
        profiles: &mut Profiles,
        budget: &mut usize,
    ) -> Option<Plane> {
        let prefix = self.normalize_image(body)?;
        let mode = self.image_integer(body, b"SMaskInData", 0)?;
        if !matches!(mode, 1 | 2) || find_top_level_dict_entry(body, b"F").is_some() {
            return None;
        }
        // Table 87: non-zero SMaskInData takes precedence even if a
        // conflicting soft-mask reference was also supplied.
        if find_top_level_dict_entry(body, b"SMask").is_some() {
            *body = strip_dict_key(body, b"SMask");
        }
        let w = u32::try_from(self.image_integer(body, key(body, b"W", b"Width"), 0)?).ok()?;
        let h = u32::try_from(self.image_integer(body, key(body, b"H", b"Height"), 0)?).ok()?;
        let space = self.jpx_space(body, profiles)?;
        let interpolate = self
            .resolved_entry(body, key(body, b"I", b"Interpolate"))
            .is_some_and(|v| v.trim_ascii() == b"true");
        if prefix > 3 {
            return None;
        }
        const MAX_INPUT: usize = 32 << 20;
        let mut bytes = if let Some(bytes) = decoded.as_deref() {
            if bytes.len() > MAX_INPUT {
                return None;
            }
            *budget = budget.checked_sub(bytes.len())?;
            std::borrow::Cow::Borrowed(bytes)
        } else {
            let n = usize::try_from(obj.stream_len?).ok()?;
            if n > MAX_INPUT {
                return None;
            }
            *budget = budget.checked_sub(n)?;
            let mut storage = vec![0; n];
            self.file.seek(SeekFrom::Start(obj.stream_offset?)).ok()?;
            self.file.read_exact(&mut storage).ok()?;
            std::borrow::Cow::Owned(storage)
        };
        if prefix != 0 {
            bytes = self.jpx_payload(body, bytes, MAX_INPUT, budget)?;
        }
        let planes = crate::pdf_fast::split_opacity(&bytes, (w, h), space, mode == 2, budget)?;
        let (color, alpha) = (planes.color, planes.alpha);
        let default_space = if space == JpxSpace::Embedded && planes.profile.is_none() {
            match color.len() / alpha.len() {
                1 => " /ColorSpace /DeviceGray",
                3 => " /ColorSpace /DeviceRGB",
                4 => " /ColorSpace /DeviceCMYK",
                _ => return None,
            }
        } else {
            ""
        };
        let profile = planes.profile.map(|data| {
            let (n, len) = (color.len() / alpha.len(), data.len());
            Attachment {
                body: format!("<< /N {n} /Length {len} >>").into_bytes(),
                data,
            }
        });
        for key in [
            b"SMaskInData".as_slice(),
            b"Mask",
            b"BitsPerComponent",
            b"BPC",
            b"Matte",
        ] {
            *body = strip_dict_key(body, key);
        }
        set_decoded_length(body, color.len());
        inject_before_dict_end(
            body,
            format!(" /BitsPerComponent 8{default_space} ").as_bytes(),
        );
        *decoded = Some(color);
        let length = alpha.len();
        let mask = Attachment {
            body: format!(
                "<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent 8 \
                /ColorSpace /DeviceGray /Interpolate {interpolate} /Length {length} >>"
            )
            .into_bytes(),
            data: alpha,
        };
        Some(Plane { mask, profile })
    }
}
