//! Faces installed on this computer, for documents that name a font
//! without carrying it (ISO 32000-1 §9.6.2.2, §9.9).
//!
//! The interpreter forgets the name of a missing simple font before it asks
//! for a substitute. Instead, the installed program is added to a private
//! copy of the document as an incremental update (§7.5.6), so that every
//! renderer reads it as it reads any embedded font. The PDF's encoding,
//! widths and text positions stay as they are.
//!
//! Only a face with the very name the document gives is used. The standard
//! 14 fonts keep the bundled programs, whose metrics the format fixes.

use crate::pdf_stream::dictionary_entries;
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::object::dict::keys::*;
use hayro::hayro_syntax::object::{Dict, Name, Object, ObjectIdentifier, Stream};
use hayro::hayro_syntax::{page::Page, Pdf};
use hayro_font::hayro_cmap::{BfString, CMap};
use hayro_font::FontCache;
use read_fonts::tables::name::Name as NameTable;
use read_fonts::types::NameId;
use read_fonts::{FontData, FontRead, FontRef, TableProvider};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

const MAX_FONT_BYTES: u64 = 64 << 20;
const MAX_FILES: usize = 8192;
/// A copy of the document is made, so leave very large files alone.
const MAX_DOCUMENT_BYTES: usize = 64 << 20;
const MAX_OBJECTS: usize = 200_000;
const MAX_FONTS: usize = 256;
const MAX_FORMS: usize = 256;
const MAX_ADDED_BYTES: usize = 128 << 20;

/// A font name without its subset tag, punctuation or case, so that
/// `Arial,Bold` and `ABCDEF+Arial Bold` are one name.
fn key(name: &str) -> Option<String> {
    let name = match name.split_once('+') {
        Some((tag, rest)) if tag.len() == 6 => rest,
        _ => name,
    };
    if !name.is_ascii() {
        return None;
    }
    let key: String = name
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    (!key.is_empty()).then_some(key)
}

fn is_standard(key: &str) -> bool {
    let style = ["helvetica", "courier", "times"]
        .iter()
        .find_map(|family| key.strip_prefix(family));
    matches!(
        style,
        Some("" | "roman" | "bold" | "italic" | "oblique" | "bolditalic" | "boldoblique")
    ) || matches!(key, "symbol" | "zapfdingbats")
}

fn wanted(font: &Dict<'_>) -> Option<String> {
    let name = font.get::<Name<'_>>(BASE_FONT)?;
    key(name.as_str()).filter(|k| !is_standard(k))
}

#[derive(Clone)]
struct Face {
    path: PathBuf,
    index: usize,
}

/// Installed TrueType faces by every English name they state.
#[derive(Default)]
struct Installed(HashMap<String, Face>);

impl Installed {
    fn here() -> &'static Self {
        static FACES: LazyLock<Installed> = LazyLock::new(|| Installed::scan(&directories()));
        &FACES
    }

    fn scan(roots: &[PathBuf]) -> Self {
        let mut found = Self::default();
        let mut pending: Vec<_> = roots.iter().rev().map(|r| (r.clone(), 0)).collect();
        let mut left = MAX_FILES;
        while let Some((dir, depth)) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).collect();
            // The order of a directory is not stable between computers.
            entries.sort();
            for path in entries {
                if path.is_dir() {
                    if depth < 6 {
                        pending.push((path, depth + 1));
                    }
                    continue;
                }
                let known = path.extension().is_some_and(|e| {
                    ["ttf", "ttc", "otf", "otc"]
                        .iter()
                        .any(|k| e.eq_ignore_ascii_case(k))
                });
                if !known {
                    continue;
                }
                if left == 0 {
                    return found;
                }
                left -= 1;
                let _ = found.add(&path);
            }
        }
        found
    }

    /// Read the table directory and the names, never the whole file.
    fn add(&mut self, path: &Path) -> Option<()> {
        let mut file = File::open(path).ok()?;
        for (index, offset) in faces(&mut file)?.into_iter().enumerate() {
            let tables = tables(&mut file, offset)?;
            let has = |tag: &[u8; 4]| tables.iter().any(|t| &t.tag == tag);
            if !(has(b"glyf") && has(b"loca") && has(b"cmap")) {
                continue;
            }
            let Some(name) = tables.iter().find(|t| &t.tag == b"name") else {
                continue;
            };
            let bytes = read_at(&mut file, name.offset, (name.length as usize).min(1 << 20))?;
            for name in names(&bytes) {
                self.0.entry(name).or_insert_with(|| Face {
                    path: path.to_owned(),
                    index,
                });
            }
        }
        Some(())
    }
}

fn names(table: &[u8]) -> Vec<String> {
    let Ok(table) = NameTable::read(FontData::new(table)) else {
        return Vec::new();
    };
    let mut parts: [Option<String>; 4] = Default::default();
    let mut out = Vec::new();
    for record in table.name_record() {
        // A translated style beside a Latin family would lose its style.
        if !matches!(
            (record.platform_id(), record.language_id()),
            (3, 0x409) | (1, 0) | (0, _)
        ) {
            continue;
        }
        let Ok(text) = record.string(table.string_data()) else {
            continue;
        };
        let Some(text) = key(&text.chars().collect::<String>()) else {
            continue;
        };
        let part = match record.name_id() {
            NameId::FULL_NAME | NameId::POSTSCRIPT_NAME => {
                out.push(text);
                continue;
            }
            NameId::FAMILY_NAME => 0,
            NameId::SUBFAMILY_NAME => 1,
            NameId::TYPOGRAPHIC_FAMILY_NAME => 2,
            NameId::TYPOGRAPHIC_SUBFAMILY_NAME => 3,
            _ => continue,
        };
        parts[part].get_or_insert(text);
    }
    for pair in parts.chunks_exact(2) {
        if let [Some(family), Some(style)] = pair {
            if style == "regular" {
                out.push(family.clone());
            }
            out.push(format!("{family}{style}"));
        }
    }
    out
}

struct Table {
    tag: [u8; 4],
    offset: u64,
    length: u32,
}

fn read_at(file: &mut File, offset: u64, len: usize) -> Option<Vec<u8>> {
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut bytes = vec![0; len];
    file.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

fn be32(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |n, &b| (n << 8) | u32::from(b))
}

/// Where each face of a font file or collection starts.
fn faces(file: &mut File) -> Option<Vec<u64>> {
    let head = read_at(file, 0, 12)?;
    if &head[..4] != b"ttcf" {
        return Some(vec![0]);
    }
    let count = (be32(&head[8..]) as usize).min(256);
    let offsets = read_at(file, 12, count * 4)?;
    Some(offsets.chunks_exact(4).map(|o| be32(o).into()).collect())
}

fn tables(file: &mut File, face: u64) -> Option<Vec<Table>> {
    let head = read_at(file, face, 12)?;
    let count = usize::from(head[4]) << 8 | usize::from(head[5]);
    let records = read_at(file, face + 12, count.min(256) * 16)?;
    Some(
        records
            .chunks_exact(16)
            .map(|r| Table {
                tag: [r[0], r[1], r[2], r[3]],
                offset: be32(&r[8..12]).into(),
                length: be32(&r[12..]),
            })
            .collect(),
    )
}

/// The tables a PDF needs of one face, as a font file of its own (§9.9).
fn program(face: &Face) -> Option<Vec<u8>> {
    let mut file = File::open(&face.path).ok()?;
    let offset = *faces(&mut file)?.get(face.index)?;
    let mut tables = tables(&mut file, offset)?;
    tables.retain(|t| {
        [
            b"cmap", b"cvt ", b"fpgm", b"glyf", b"head", b"hhea", b"hmtx", b"loca", b"maxp",
            b"post", b"prep", b"OS/2",
        ]
        .contains(&&t.tag)
    });
    if tables.iter().map(|t| u64::from(t.length)).sum::<u64>() > MAX_FONT_BYTES {
        return None;
    }
    let mut out = vec![0, 1, 0, 0, 0, tables.len() as u8, 0, 0, 0, 0, 0, 0];
    let mut body = Vec::new();
    let start = 12 + 16 * tables.len();
    for table in &tables {
        out.extend_from_slice(&table.tag);
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&((start + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(&table.length.to_be_bytes());
        body.extend(read_at(&mut file, table.offset, table.length as usize)?);
        body.resize(body.len().next_multiple_of(4), 0);
    }
    out.extend(body);
    let font = FontRef::new(&out).ok()?;
    (font.head().is_ok() && font.maxp().is_ok() && font.hmtx().is_ok() && font.cmap().is_ok())
        .then_some(out)
}

#[cfg(windows)]
fn directories() -> Vec<PathBuf> {
    let under = |key: &str, rest: &str| Some(PathBuf::from(std::env::var_os(key)?).join(rest));
    [
        under("WINDIR", "Fonts"),
        under("LOCALAPPDATA", "Microsoft/Windows/Fonts"),
    ]
    .into_iter()
    .flatten()
    .collect()
}

#[cfg(not(windows))]
fn directories() -> Vec<PathBuf> {
    let (shared, own): (&[&str], &[&str]) = if cfg!(target_os = "macos") {
        (
            &["/System/Library/Fonts", "/Library/Fonts"],
            &["Library/Fonts"],
        )
    } else {
        (
            &["/usr/share/fonts", "/usr/local/share/fonts"],
            &[".local/share/fonts", ".fonts"],
        )
    };
    let home = std::env::var_os("HOME").map(PathBuf::from);
    shared
        .iter()
        .map(PathBuf::from)
        .chain(own.iter().filter_map(|d| Some(home.as_ref()?.join(d))))
        .collect()
}

/// Note in `asked` every request for a font the document does not provide,
/// including one whose embedded program cannot be read.
pub(crate) fn watch(settings: &mut InterpreterSettings, asked: Arc<AtomicBool>) {
    let resolve = settings.font_resolver.clone();
    settings.font_resolver = Arc::new(move |query| {
        asked.store(true, Ordering::Relaxed);
        resolve(query)
    });
}

fn forms<'a>(objects: &Dict<'a>, pending: &mut Vec<Stream<'a>>) {
    let names = objects.keys().take(MAX_FORMS);
    pending.extend(names.filter_map(|name| objects.get::<Stream<'_>>(name)));
}

/// Whether the page, its forms or its annotations name a font that they do
/// not carry. What this short look misses, such as an unreadable program, is
/// noticed when it is first drawn.
pub(crate) fn is_missing_font(page: &Page<'_>) -> bool {
    let lacks = |fonts: &Dict<'_>| {
        fonts.keys().take(MAX_FONTS).any(|name| {
            fonts.get::<Dict<'_>>(name).is_some_and(|font| {
                descriptor(&font).is_some_and(|(_, d)| !has_program(&d)) && wanted(&font).is_some()
            })
        })
    };
    let resources = page.resources();
    if lacks(&resources.fonts) {
        return true;
    }
    let mut seen = HashSet::new();
    let mut pending: Vec<Stream<'_>> = crate::pdf::normal_appearances(page)
        .take(MAX_FORMS)
        .collect();
    forms(&resources.x_objects, &mut pending);
    while let Some(form) = pending.pop() {
        if seen.len() == MAX_FORMS {
            break;
        }
        if !seen.insert(form.obj_id()) {
            continue;
        }
        let Some(own) = form.dict().get::<Dict<'_>>(RESOURCES) else {
            continue;
        };
        if own.get::<Dict<'_>>(FONT).is_some_and(|fonts| lacks(&fonts)) {
            return true;
        }
        if let Some(objects) = own.get::<Dict<'_>>(XOBJECT) {
            forms(&objects, &mut pending);
        }
    }
    false
}

/// The font or descendant font with the descriptor, and the descriptor.
/// `None` for Type 3 fonts and collections that need a regional face.
fn descriptor<'a>(font: &Dict<'a>) -> Option<(Option<Dict<'a>>, Dict<'a>)> {
    let subtype = font.get::<Name<'_>>(SUBTYPE)?;
    match subtype.as_ref() {
        b"Type1" | b"MMType1" | b"TrueType" => {
            Some((None, font.get(FONT_DESC).unwrap_or_default()))
        }
        b"Type0" => {
            let encoding = font.get::<Name<'_>>(ENCODING)?;
            let child = font
                .get::<hayro::hayro_syntax::object::Array<'_>>(DESCENDANT_FONTS)?
                .iter::<Dict<'_>>()
                .next()?;
            let info = child.get::<Dict<'_>>(b"CIDSystemInfo")?;
            let ordering = info.get::<hayro::hayro_syntax::object::String<'_>>(b"Ordering")?;
            if !matches!(encoding.as_ref(), b"Identity-H" | b"Identity-V")
                || child.get::<Name<'_>>(SUBTYPE)?.as_ref() != b"CIDFontType2"
                || ordering.as_ref() != b"Identity"
            {
                return None;
            }
            let descriptor = child.get(FONT_DESC).unwrap_or_default();
            Some((Some(child), descriptor))
        }
        _ => None,
    }
}

fn has_program(descriptor: &Dict<'_>) -> bool {
    [FONT_FILE, FONT_FILE2, FONT_FILE3]
        .iter()
        .any(|k| descriptor.contains_key(k))
}

fn is_unreadable(font: &Dict<'_>, settings: &InterpreterSettings) -> bool {
    let asked = Arc::new(AtomicBool::new(false));
    let mut settings = settings.clone();
    watch(&mut settings, asked.clone());
    let _ = FontCache::new().font(font, &settings.font_resolver, &settings.cmap_resolver);
    asked.load(Ordering::Relaxed)
}

/// A copy of the document in which the missing fonts that are installed
/// here are embedded, or `None` if there are none or it cannot be made.
pub(crate) fn embed(pdf: &Pdf, settings: &InterpreterSettings) -> Option<Vec<u8>> {
    embed_from(pdf, settings, Installed::here)
}

fn embed_from<'i>(
    pdf: &Pdf,
    settings: &InterpreterSettings,
    installed: impl FnOnce() -> &'i Installed,
) -> Option<Vec<u8>> {
    let data = pdf.data().as_ref();
    if data.len() > MAX_DOCUMENT_BYTES
        || pdf.len() > MAX_OBJECTS
        // The strings copied below would have to be encrypted again.
        || memchr::memmem::find(data, b"/Encrypt").is_some()
    {
        return None;
    }
    let mut seen = HashSet::new();
    let fonts: Vec<_> = pdf
        .objects()
        .into_iter()
        .filter_map(Object::into_dict)
        .filter_map(|font| {
            let name = wanted(&font)?;
            let id = font.obj_id()?;
            let (child, descriptor) = descriptor(&font)?;
            seen.insert(id)
                .then_some((id, name, font, child, descriptor))
        })
        .take(MAX_FONTS)
        .collect();
    if fonts.is_empty() {
        return None;
    }
    let installed = installed();
    let mut update = Update::new(pdf)?;
    let mut programs = HashMap::new();
    for (id, name, font, child, descriptor) in fonts {
        let Some(face) = installed.0.get(&name) else {
            continue;
        };
        if has_program(&descriptor) && !is_unreadable(&font, settings) {
            continue;
        }
        let place = (face.path.clone(), face.index);
        let program = programs.entry(place).or_insert_with(|| {
            let bytes = program(face)?;
            (update.out.len() + bytes.len() < data.len() + MAX_ADDED_BYTES)
                .then(|| (update.stream(&bytes), bytes))
        });
        let Some((file, bytes)) = program else {
            continue;
        };
        embed_font(&mut update, id, &font, child, &descriptor, *file, bytes);
    }
    update.finish(pdf)
}

fn embed_font(
    update: &mut Update,
    id: ObjectIdentifier,
    font: &Dict<'_>,
    child: Option<Dict<'_>>,
    descriptor: &Dict<'_>,
    file: u32,
    bytes: &[u8],
) -> Option<()> {
    let program = FontRef::new(bytes).ok()?;
    let cmap = program.cmap().ok()?;
    let is_symbol = cmap.best_subtable()?.1.is_symbol();
    // Producers often mark a text font they did not embed as symbolic. The
    // program itself says how its codes are to be read (§9.6.6.4).
    let flags = descriptor.get::<u32>(FLAGS).unwrap_or(0) & !(4 | 32);
    let flags = flags | if is_symbol { 4 } else { 32 };
    let mut entries = copy(
        descriptor,
        &[FLAGS, FONT_FILE, FONT_FILE2, FONT_FILE3, TYPE],
    );
    entries
        .extend(format!("/Type /FontDescriptor /Flags {flags} /FontFile2 {file} 0 R").into_bytes());
    let descriptor = update.dict(&entries);
    let link = format!("/FontDescriptor {descriptor} 0 R");
    let Some(child) = child else {
        let mut entries = copy(font, &[SUBTYPE, FONT_DESC]);
        entries.extend(format!("/Subtype /TrueType {link}").into_bytes());
        update.replace(id, &entries);
        return Some(());
    };
    let mut entries = copy(&child, &[FONT_DESC, CID_TO_GID_MAP]);
    entries.extend(link.into_bytes());
    if let Some(map) = glyph_map(font, &child, &program) {
        let map = update.stream(&map);
        entries.extend(format!(" /CIDToGIDMap {map} 0 R").into_bytes());
    }
    let child = update.dict(&entries);
    let mut entries = copy(font, &[DESCENDANT_FONTS]);
    entries.extend(format!("/DescendantFonts [{child} 0 R]").into_bytes());
    update.replace(id, &entries);
    Some(())
}

/// Glyph numbers belong to the version of the font the producer had. The
/// characters, where the PDF states them, find the same glyph in another.
fn glyph_map(font: &Dict<'_>, child: &Dict<'_>, program: &FontRef<'_>) -> Option<Vec<u8>> {
    let own = child
        .get::<Stream<'_>>(CID_TO_GID_MAP)
        .and_then(|s| Some(s.decoded_data().ok()?.into_owned()));
    let unicode = font
        .get::<Stream<'_>>(TO_UNICODE)
        .and_then(|s| CMap::parse(&s.decoded_data().ok()?, |_| None));
    if own.is_none() && unicode.is_none() {
        return None;
    }
    let cmap = program.cmap().ok()?;
    let map = (0..=u16::MAX).flat_map(|cid| {
        let by_character = || match unicode.as_ref()?.lookup_bf_string(cid.into())? {
            BfString::Char(ch) => u16::try_from(cmap.map_codepoint(ch)?.to_u32()).ok(),
            BfString::String(_) => None,
        };
        by_character()
            .unwrap_or_else(|| match &own {
                Some(map) => map
                    .get(usize::from(cid) * 2..usize::from(cid) * 2 + 2)
                    .map_or(0, |g| u16::from_be_bytes([g[0], g[1]])),
                None => cid,
            })
            .to_be_bytes()
    });
    Some(map.collect())
}

/// The entries of a dictionary without the ones about to be replaced.
fn copy(dict: &Dict<'_>, except: &[&[u8]]) -> Vec<u8> {
    let data = dict.data();
    let mut out = Vec::new();
    for (key, start, _, end) in dictionary_entries(data) {
        if !except.contains(&key.as_ref()) {
            out.extend_from_slice(&data[start..end]);
            out.push(b' ');
        }
    }
    out
}

/// Objects appended after the end of a document (§7.5.6).
struct Update {
    out: Vec<u8>,
    next: u32,
    written: Vec<(ObjectIdentifier, usize)>,
    previous: usize,
}

impl Update {
    fn new(pdf: &Pdf) -> Option<Self> {
        let data: &[u8] = pdf.data().as_ref();
        let at = memchr::memmem::rfind(data, b"startxref")? + b"startxref".len();
        let previous = data[at..]
            .iter()
            .skip_while(|b| b.is_ascii_whitespace())
            .take_while(|b| b.is_ascii_digit())
            .take(12)
            .fold(0, |n, b| n * 10 + usize::from(b - b'0'));
        // Free numbers past every object the file defines.
        let mut next = u32::try_from(pdf.len()).ok()?.checked_add(1)?;
        let sizes = memchr::memmem::find_iter(data, b"/Size").filter_map(|i| {
            let digits: String = data[i + 5..]
                .iter()
                .skip_while(|b| b.is_ascii_whitespace())
                .take_while(|b| b.is_ascii_digit())
                .take(8)
                .map(|&b| b as char)
                .collect();
            digits.parse::<u32>().ok()
        });
        next = sizes.fold(next, u32::max);
        for object in pdf.objects() {
            let id = match &object {
                Object::Dict(d) => d.obj_id(),
                Object::Stream(s) => Some(s.obj_id()),
                _ => None,
            };
            next = next.max(id.map_or(0, |id| id.obj_number.saturating_add(1)));
        }
        let mut out = Vec::with_capacity(data.len() + (2 << 20));
        out.extend_from_slice(data);
        out.push(b'\n');
        (next < 8_000_000).then_some(Self {
            out,
            next,
            written: Vec::new(),
            previous,
        })
    }

    fn write(&mut self, id: ObjectIdentifier, parts: &[&[u8]]) {
        self.written.push((id, self.out.len()));
        self.out
            .extend(format!("{} {} obj\n", id.obj_number, id.gen_number).into_bytes());
        for part in parts {
            self.out.extend_from_slice(part);
        }
        self.out.extend_from_slice(b"\nendobj\n");
    }

    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn stream(&mut self, data: &[u8]) -> u32 {
        let id = self.fresh();
        let head = format!("<< /Length {0} /Length1 {0} >>\nstream\n", data.len());
        self.write(
            ObjectIdentifier::new(id, 0),
            &[head.as_bytes(), data, b"\nendstream"],
        );
        id
    }

    fn dict(&mut self, entries: &[u8]) -> u32 {
        let id = self.fresh();
        self.replace(ObjectIdentifier::new(id, 0), entries);
        id
    }

    fn replace(&mut self, id: ObjectIdentifier, entries: &[u8]) {
        self.write(id, &[b"<< ", entries, b" >>"]);
    }

    fn finish(mut self, pdf: &Pdf) -> Option<Vec<u8>> {
        if self.written.is_empty() {
            return None;
        }
        self.written.sort();
        let start = self.out.len();
        let mut table = String::from("xref\n");
        for (id, offset) in &self.written {
            table += &format!(
                "{} 1\n{offset:010} {:05} n \n",
                id.obj_number, id.gen_number
            );
        }
        let root = pdf.xref().root_id();
        table += &format!(
            "trailer\n<< /Size {} /Root {} {} R /Prev {} >>\nstartxref\n{start}\n%%EOF\n",
            self.next, root.obj_number, root.gen_number, self.previous
        );
        self.out.extend(table.into_bytes());
        Some(self.out)
    }
}

#[cfg(test)]
mod tests;
