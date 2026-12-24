//! Preserve inheritable field values and layout when extracting one page.
//! Following /Fields or /Kids would pull in widgets from unrelated pages,
//! including their page resources through /P.
use super::{
    dictionary_entries, extract_dict_ref, find_top_level_dict_entry, parse_single_ref, skip_ws,
    strip_dict_key, StreamingPdf,
};
use hayro::hayro_syntax::content::{ops::TypedInstruction as Op, TypedIter};
use hayro::hayro_syntax::object::{
    Array, FromBytes, MaybeRef, Name, Null, Object, String as PdfString,
};
use std::collections::{BTreeSet, HashSet};

// The source reader blanks comments in place, including those between
// an indirect object's header and its first token.
fn value<'a, T: FromBytes<'a>>(raw: &'a [u8]) -> Option<T> {
    T::from_bytes(&raw[skip_ws(raw, 0)..])
}

#[derive(Default)]
pub(super) struct Fields {
    annotations: HashSet<u32>,
    parents: HashSet<u32>,
    appearance_refs: BTreeSet<u32>,
    fonts: HashSet<Vec<u8>>,
    rich_text: bool,
    colors: HashSet<Vec<u8>>,
    scanned: usize,
    pub needs_defaults: bool,
}

impl Fields {
    pub fn new(document: &mut StreamingPdf, page: &mut Vec<u8>) -> Self {
        let mut fields = Self::default();
        let Some((_, start, end)) = find_top_level_dict_entry(page, b"Annots") else {
            return fields;
        };
        let Some(annots) = document.resolved_entry(page, b"Annots") else {
            return fields;
        };
        let Some(array) = Array::from_bytes(annots.trim_ascii()) else {
            return fields;
        };
        // An annotation can also appear directly in the array. Rebuild
        // only mixed arrays so long lists of references stay cheap.
        let mut projected = super::find_bytes(&annots, b"<<").map(|_| vec![b'[']);
        for item in array.raw_iter() {
            match item {
                MaybeRef::Ref(id) => {
                    fields.annotations.insert(id.obj_number);
                    if let Some(view) = &mut projected {
                        view.extend_from_slice(
                            format!("{} {} R ", id.obj_number, id.gen_number).as_bytes(),
                        );
                    }
                }
                MaybeRef::NotRef(Object::Dict(d)) => {
                    let variable = fields.variable(document, d.data());
                    if let Some(view) = &mut projected {
                        view.extend_from_slice(&Self::annotation(d.data(), variable));
                    }
                }
                _ => {}
            }
        }
        if let Some(mut view) = projected {
            view.push(b']');
            page.splice(start..end, view);
        }
        fields
    }

    // A link destination may be another page with a new set of links.
    // File, sound and action payloads do not contribute pixels or field
    // text, either. Omit them only from the transient single-page view.
    fn annotation(dict: &[u8], variable: bool) -> Vec<u8> {
        let mut out = b"<<".to_vec();
        for (name, start, _, end) in dictionary_entries(dict) {
            match name.as_ref() {
                b"A" | b"AA" | b"PA" | b"Dest" | b"P" | b"Popup" | b"IRT" | b"Kids" | b"FS"
                | b"AF" | b"Sound" | b"Movie" | b"RichMediaContent" | b"RichMediaSettings"
                | b"3DD" | b"3DA" | b"Metadata" => continue,
                b"Parent" if !variable => continue,
                _ => {}
            }
            out.push(b' ');
            out.extend_from_slice(&dict[start..end]);
        }
        out.extend_from_slice(b" >>");
        out
    }

    fn variable(&mut self, doc: &mut StreamingPdf, dict: &[u8]) -> bool {
        let Some(subtype) = doc.resolved_entry(dict, b"Subtype") else {
            return false;
        };
        let subtype = value::<Name<'_>>(&subtype);
        if !matches!(subtype.as_deref(), Some(b"Widget" | b"FreeText")) {
            return false;
        }
        // A null entry is absent (§7.3.9), even when indirect. A blank
        // appearance dictionary is intentional and must stay blank.
        if let Some((_, start, end)) = find_top_level_dict_entry(dict, b"AP") {
            let Some(id) = parse_single_ref(&dict[start..end]) else {
                return false;
            };
            if !doc
                .read_object(id)
                .is_ok_and(|obj| value::<Null>(&obj.body).is_some())
            {
                return false;
            }
        }
        if subtype.as_deref() == Some(b"Widget") {
            self.track_parent(dict);
        }
        self.appearance(dict);
        self.needs_defaults = true;
        true
    }

    fn track_parent(&mut self, dict: &[u8]) {
        if let Some(parent) = extract_dict_ref(dict, b"Parent") {
            self.parents.insert(parent);
        }
    }

    pub fn dependency(&mut self, doc: &mut StreamingPdf, id: u32, dict: &[u8]) -> Vec<u8> {
        if self.annotations.contains(&id) {
            return Self::annotation(dict, self.variable(doc, dict));
        }
        if !self.parents.contains(&id) {
            return strip_dict_key(dict, b"Parent");
        }
        self.track_parent(dict);
        self.appearance(dict);
        let mut out = b"<<".to_vec();
        for (name, start, _, end) in dictionary_entries(dict) {
            if matches!(
                name.as_ref(),
                b"Parent"
                    | b"FT"
                    | b"Ff"
                    | b"V"
                    | b"RV"
                    | b"DS"
                    | b"DA"
                    | b"Q"
                    | b"MaxLen"
                    | b"Opt"
                    | b"TI"
                    | b"I"
            ) {
                out.push(b' ');
                out.extend_from_slice(&dict[start..end]);
            }
        }
        out.extend_from_slice(b" >>");
        out
    }

    fn appearance(&mut self, dict: &[u8]) {
        self.rich_text |= find_top_level_dict_entry(dict, b"RV").is_some()
            || find_top_level_dict_entry(dict, b"RC").is_some();
        let Some((_, start, end)) = find_top_level_dict_entry(dict, b"DA") else {
            return;
        };
        let raw = &dict[start..end];
        if let Some(id) = parse_single_ref(raw) {
            if self.appearance_refs.len() < 256 {
                self.appearance_refs.insert(id);
            }
        } else {
            self.collect_names(raw);
        }
    }

    // Collect only resources used by the selected annotations and their
    // ancestors. A document-wide /DR can include many other pages' fonts.
    fn collect_names(&mut self, raw: &[u8]) {
        // A literal can encode one byte as a four-byte octal escape.
        if raw.len() > 4 * 8192 + 2 || self.scanned + raw.len() > 1 << 20 {
            return;
        }
        self.scanned += raw.len();
        let Some(data) = value::<PdfString<'_>>(raw).filter(|s| s.len() <= 8192) else {
            return;
        };
        // Only the final font and colour are used for the generated text.
        // Without a preceding space selection, sc and scn use DeviceGray.
        let mut font = None;
        let mut space = None;
        let mut ops = TypedIter::new(&data);
        while let Some(op) = ops.next() {
            match op {
                Op::TextFont(f) if f.0.len() <= 127 => font = Some(f.0.clone()),
                Op::ColorSpaceNonStroke(c) if c.0.len() <= 127 => space = Some(c.0.clone()),
                Op::NonStrokeColorDeviceGray(_) => space = Some(Name::new_unescaped(b"DeviceGray")),
                Op::NonStrokeColorDeviceRgb(_) => space = Some(Name::new_unescaped(b"DeviceRGB")),
                Op::NonStrokeColorCmyk(_) => space = Some(Name::new_unescaped(b"DeviceCMYK")),
                Op::NonStrokeColor(_) | Op::NonStrokeColorNamed(_) if space.is_none() => {
                    space = Some(Name::new_unescaped(b"DeviceGray"))
                }
                _ => {}
            }
        }
        if let Some(name) = font.filter(|_| self.fonts.len() < 4096) {
            self.fonts.insert(name.to_vec());
        }
        if let Some(name) = space.filter(|_| self.colors.len() < 256) {
            let color = match name.as_ref() {
                b"DeviceGray" => b"DefaultGray".as_slice(),
                b"DeviceRGB" => b"DefaultRGB",
                b"DeviceCMYK" | b"Pattern" => return,
                name => name,
            };
            self.colors.insert(color.to_vec());
        }
    }

    pub(super) fn defaults(&mut self, doc: &mut StreamingPdf) -> Option<Vec<u8>> {
        let catalog = doc.read_object(doc.catalog_id).ok()?;
        let form = doc.resolved_entry(&catalog.body, b"AcroForm")?;
        self.appearance(&form);
        for id in std::mem::take(&mut self.appearance_refs) {
            if let Ok(value) = doc.read_object(id) {
                self.collect_names(&value.body);
            }
        }
        // The page annotations are the entry points. This transient view
        // has no editable field tree, calculation order, actions, or XFA.
        let mut out = b"<< /Fields []".to_vec();
        for (name, start, _, end) in dictionary_entries(&form) {
            if matches!(name.as_ref(), b"DA" | b"Q") {
                out.push(b' ');
                out.extend_from_slice(&form[start..end]);
            }
        }
        if let Some(dr) = doc.resolved_entry(&form, b"DR") {
            out.extend_from_slice(b" /DR <<");
            for (key, wanted) in [
                (b"Font".as_slice(), &self.fonts),
                (b"ColorSpace", &self.colors),
            ] {
                let resolve_faces = self.rich_text && key == b"Font";
                if wanted.is_empty() && !resolve_faces {
                    continue;
                }
                let Some(entries) = doc.resolved_entry(&dr, key) else {
                    continue;
                };
                out.extend_from_slice(b" /");
                out.extend_from_slice(key);
                out.extend_from_slice(b" <<");
                let mut need_gray = false;
                let mut need_rgb = false;
                // A rich run can select a face by /BaseFont without
                // naming its resource key in /DA. Mirror the bounded
                // lookup in fields::rich, at most one key per face.
                let mut faces = HashSet::new();
                for (i, (name, start, value, end)) in dictionary_entries(&entries).enumerate() {
                    let by_face = resolve_faces
                        && entries.len() <= 65536
                        && i < 32
                        && name.len() <= 127
                        && standard_font(doc, &entries[value..end])
                            .is_some_and(|face| faces.insert(face));
                    if !by_face && !wanted.contains(name.as_ref()) {
                        continue;
                    }
                    if key == b"ColorSpace" {
                        match color_space(doc, &entries[value..end]) {
                            Some(Space::DeviceGray) => need_gray = true,
                            Some(Space::DeviceRgb) => need_rgb = true,
                            Some(_) => {}
                            None => continue,
                        }
                    }
                    out.push(b' ');
                    out.extend_from_slice(&entries[start..end]);
                }
                // A device alias uses the same default as an explicit g/rg.
                // The default may precede the alias in this dictionary.
                for (name, needed, kind) in [
                    (b"DefaultGray".as_slice(), need_gray, Space::CalGray),
                    (b"DefaultRGB", need_rgb, Space::CalRgb),
                ] {
                    if !needed || wanted.contains(name) {
                        continue;
                    }
                    if let Some((start, value, end)) = find_top_level_dict_entry(&entries, name) {
                        if color_space(doc, &entries[value..end]) == Some(kind) {
                            out.push(b' ');
                            out.extend_from_slice(&entries[start..end]);
                        }
                    }
                }
                out.extend_from_slice(b" >>");
            }
            out.extend_from_slice(b" >>");
        }
        out.extend_from_slice(b" >>");
        Some(out)
    }
}

fn standard_font(doc: &mut StreamingPdf, raw: &[u8]) -> Option<&'static [u8]> {
    let object;
    let data = if let Some(id) = parse_single_ref(raw) {
        object = doc.read_object(id).ok()?;
        object.body.as_slice()
    } else {
        raw
    };
    if data.len() > 65536 {
        return None;
    }
    let base = doc.resolved_entry(data, b"BaseFont")?;
    crate::pdf::standard_face(&value::<Name<'_>>(&base)?)
}

#[derive(PartialEq)]
enum Space {
    DeviceGray,
    DeviceRgb,
    DeviceCmyk,
    CalGray,
    CalRgb,
}

// A selected name can refer to a large profile or tint program. Keep only
// supported families, resolving at most the space and its first element.
fn color_space(doc: &mut StreamingPdf, raw: &[u8]) -> Option<Space> {
    let object;
    let data = if let Some(id) = parse_single_ref(raw) {
        object = doc.read_object(id).ok()?.body;
        object.as_slice()
    } else {
        raw
    };
    let family;
    let (name, params) = if let Some(space) = value::<Array<'_>>(data) {
        let mut items = space.raw_iter();
        let name = match items.next()? {
            MaybeRef::NotRef(Object::Name(n)) => n,
            MaybeRef::Ref(id) => {
                family = doc.read_object(id.obj_number).ok()?.body;
                value::<Name<'_>>(&family)?
            }
            _ => return None,
        };
        let params = match items.next() {
            None => false,
            Some(MaybeRef::NotRef(Object::Dict(_)) | MaybeRef::Ref(_))
                if items.next().is_none() =>
            {
                true
            }
            _ => return None,
        };
        (name, params)
    } else {
        (value::<Name<'_>>(data)?, false)
    };
    match (name.as_ref(), params) {
        (b"DeviceGray", false) => Some(Space::DeviceGray),
        (b"DeviceRGB", false) => Some(Space::DeviceRgb),
        (b"DeviceCMYK", false) => Some(Space::DeviceCmyk),
        (b"CalGray", true) => Some(Space::CalGray),
        (b"CalRGB", true) => Some(Space::CalRgb),
        _ => None,
    }
}

#[cfg(test)]
#[test]
fn indirect_appearance_pulls_only_referenced_fonts_and_calibrated_spaces() {
    use crate::pdf_fast::test_pdf::document;
    let data = document(&[
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /DR \
            << /Font << /Body 6 0 R /Unused 7 0 R >> /ColorSpace \
            << /DefaultRGB 8 0 R /Unused 9 0 R >> >> >> >>"
            .into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 60] /Resources << >> \
             /Annots [4 0 R] >>"
            .into(),
        "<< /Subtype /Widget /Rect [0 0 100 60] /FT /Tx /T (Order) /DA 5 0 R /V (HI) >>".into(),
        "(/Unused 9 Tf /Unused cs 0 sc /Body 36 Tf .5 .25 0 rg)".into(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".into(),
        "[/CalRGB << /WhitePoint [.95047 1 1.08883] \
            /Matrix [.4124 .2126 .0193 .3576 .7152 .1192 .1805 .0722 .9505] >>]"
            .into(),
        "[/CalGray << /WhitePoint [.95047 1 1.08883] >>]".into(),
    ]);
    let mut doc = StreamingPdf::from_bytes(data).unwrap();
    let mut fields = Fields::default();
    let widget = doc.read_object(4).unwrap();
    assert!(fields.variable(&mut doc, &widget.body));
    let dr = fields.defaults(&mut doc).unwrap();
    assert_eq!(super::find_all_refs(&dr), vec![6, 8]);
    let image = doc.render_fit(0, 300).unwrap();
    assert!(image
        .rgba
        .chunks_exact(4)
        .any(|c| matches!(c, [187..=189, 136..=138, 0..=2, 255])));
}

#[cfg(test)]
#[test]
fn drawing_a_page_never_follows_link_destinations_or_attachment_payloads() {
    use super::{find_bytes, PageTarget};
    use crate::pdf_fast::test_pdf::{document, stream};
    let link = "<< /Subtype /Link /P 3 0 R /Rect [10 10 40 40] /AP << /N 8 0 R >> \
                /A << /S /GoTo /D [4 0 R /Fit] >> >>";
    let file = "<< /Subtype /FileAttachment /F 2 /Rect [55 10 95 50] /FS 10 0 R >>";
    for direct in [false, true] {
        let array = if direct {
            format!("[{link} {file}]")
        } else {
            "[5 0 R 6 0 R]".to_owned()
        };
        for annots in [array.as_str(), "9 0 R"] {
            let bytes = document(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                "<< /Type /Pages /Count 2 /Kids [3 0 R 4 0 R] /MediaBox [0 0 100 100] /Resources << >> >>".into(),
                format!("<< /Type /Page /Parent 2 0 R /Annots {annots} >>"),
                "<< /Type /Page /Parent 2 0 R /Contents 7 0 R >>".into(),
                link.into(),
                file.into(),
                stream("", "% destination-only-content\n0 0 1 rg 0 0 100 100 re f"),
                stream("/Subtype /Form /BBox [0 0 1 1]", "1 0 0 rg 0 0 1 1 re f"),
                array.clone(),
                "<< /Type /Filespec /F (data.txt) /EF << /F 11 0 R >> >>".into(),
                stream("/Type /EmbeddedFile", "attachment-only-content"),
            ]);
            let mut doc = StreamingPdf::from_bytes(bytes).unwrap();
            let (id, page, attributes) = doc.locate_page(0).unwrap();
            let view = doc
                .materialize_single_page_pdf_with_threshold(
                    id,
                    &page,
                    &attributes,
                    PageTarget::Fit(100),
                    u64::MAX,
                )
                .unwrap();
            for sentinel in [
                b"destination-only-content".as_slice(),
                b"attachment-only-content",
            ] {
                assert!(
                    find_bytes(&view, sentinel).is_none(),
                    "{annots}: {sentinel:?}"
                );
            }
            for (page, color) in [(0, [255, 0, 0]), (1, [0, 0, 255])] {
                let raster = doc.render_fit(page, 100).unwrap();
                let at = (75 * 100 + 25) * 4;
                assert_eq!(&raster.rgba[at..at + 3], &color, "{annots} page {page}");
            }
        }
    }
}
