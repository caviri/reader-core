//! Static text from a PDF rich text string (§12.7.3.4, Tables 223–225).
//! Accept the XHTML vocabulary only. Neither XML nor style declarations
//! enter the generated PDF program. Keep run boundaries as byte offsets
//! into one decoded value. Layout can use either individual runs or their
//! shared formatting when it needs to shape the whole paragraph.

use super::{Dict, FromBytes, Name, Resources, Style};
use roxmltree::{Document, Node, ParsingOptions};
use std::fmt::Write;
use std::sync::LazyLock;

const FACES: [[&str; 4]; 3] = [
    [
        "Helvetica",
        "Helvetica-Bold",
        "Helvetica-Oblique",
        "Helvetica-BoldOblique",
    ],
    [
        "Courier",
        "Courier-Bold",
        "Courier-Oblique",
        "Courier-BoldOblique",
    ],
    [
        "Times-Roman",
        "Times-Bold",
        "Times-Italic",
        "Times-BoldItalic",
    ],
];

pub(crate) fn standard_face(base: &[u8]) -> Option<&'static [u8]> {
    FACES
        .iter()
        .flatten()
        .find(|name| name.as_bytes() == base)
        .map(|name| name.as_bytes())
}

/// Prefer a name from the active font dictionary to an unembedded
/// substitute, regardless of the resource key used in the file.
pub(super) fn resource_name(resources: &Resources<'_>, face: &[u8]) -> Option<Vec<u8>> {
    if resources.fonts.data().len() > 65536 {
        return None;
    }
    // Resolve duplicate faces in file order. A dictionary's internal
    // key order can change after unrelated page resources are dropped.
    crate::pdf_stream::dictionary_entries(resources.fonts.data())
        .take(32)
        .find_map(|(key, _, _, _)| {
            if key.len() > 127 {
                return None;
            }
            let font = resources.fonts.get::<Dict<'_>>(&key)?;
            let name = font.get::<Name<'_>>(b"BaseFont")?;
            (name.as_ref() == face).then(|| key.to_vec())
        })
}

pub(super) fn fallback<'a>() -> Resources<'a> {
    static DICT: LazyLock<String> = LazyLock::new(|| {
        let mut dict = String::from("<< /Font << ");
        for name in FACES.iter().flatten() {
            write!(dict, "/{name} << /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding >> ").unwrap();
        }
        dict.push_str(">> >>");
        dict
    });
    Resources::new(Dict::from_bytes(DICT.as_bytes()).unwrap())
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Attributes {
    pub align: Option<u32>,
    size: Option<f64>,
    rgb: Option<[u8; 3]>,
    family: Option<usize>,
    bold: Option<bool>,
    italic: Option<bool>,
    pub rise: f64,
    pub stretch: Option<f64>,
    pub decoration: Option<Decoration>,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Decoration {
    Underline,
    Strike,
}

pub(super) struct Run {
    pub end: usize,
    pub attrs: Attributes,
}

#[derive(Default)]
pub(super) struct Format {
    pub common: Attributes,
    pub runs: Vec<Run>,
}

fn family(name: &str) -> Option<usize> {
    name.split(',')
        .find_map(|s| match s.trim().trim_matches(['\'', '"']) {
            "helvetica" | "arial" | "sans-serif" => Some(0),
            "courier" | "courier new" | "monospace" => Some(1),
            "times" | "times-roman" | "times new roman" | "serif" => Some(2),
            _ => None,
        })
}

fn color(v: &str) -> Option<[u8; 3]> {
    if let Some(s) = v.strip_prefix('#') {
        if s.len() != 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let [_, r, g, b] = u32::from_str_radix(s, 16).ok()?.to_be_bytes();
        return Some([r, g, b]);
    }
    let mut parts = v.strip_prefix("rgb(")?.strip_suffix(')')?.split(',');
    let rgb = [(); 3].map(|_| parts.next()?.trim().parse::<u8>().ok());
    let [r, g, b] = rgb;
    parts.next().is_none().then_some([r?, g?, b?])
}

fn points(v: &str) -> Option<f64> {
    let n = v.strip_suffix("pt")?.parse::<f64>().ok()?;
    (n > 0. && n <= 16384.).then_some(n)
}

impl Attributes {
    fn apply(&mut self, css: &str) {
        let css = css.to_ascii_lowercase();
        for prop in css.split(';') {
            let Some((key, value)) = prop.split_once(':') else {
                continue;
            };
            let value = value.trim();
            match key.trim() {
                "color" => self.rgb = color(value).or(self.rgb),
                "font-size" => self.size = points(value).or(self.size),
                "vertical-align" => {
                    if let Some(n) = value
                        .strip_suffix("pt")
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|n| n.abs() <= 16384.)
                    {
                        self.rise = n;
                    }
                }
                "text-decoration" => {
                    self.decoration = match value {
                        "underline" => Some(Decoration::Underline),
                        "line-through" => Some(Decoration::Strike),
                        "none" => None,
                        _ => self.decoration,
                    }
                }
                // Use the CSS width class when a separate width face is
                // unavailable. Keep the advance and outline scale together.
                "font-stretch" => {
                    self.stretch = match value {
                        "ultra-condensed" => Some(0.5),
                        "extra-condensed" => Some(0.625),
                        "condensed" => Some(0.75),
                        "semi-condensed" => Some(0.875),
                        "normal" => Some(1.),
                        "semi-expanded" => Some(1.125),
                        "expanded" => Some(1.25),
                        "extra-expanded" => Some(1.5),
                        "ultra-expanded" => Some(2.),
                        _ => self.stretch,
                    }
                }
                "text-align" => {
                    self.align = match value {
                        "left" => Some(0),
                        "center" => Some(1),
                        "right" => Some(2),
                        _ => self.align,
                    }
                }
                "font-family" => self.family = family(value).or(self.family),
                "font-weight" => {
                    self.bold = match value {
                        "normal" => Some(false),
                        "bold" => Some(true),
                        _ => value
                            .parse::<u16>()
                            .ok()
                            .filter(|v| *v >= 100 && *v <= 900 && v.is_multiple_of(100))
                            .map(|v| v >= 600)
                            .or(self.bold),
                    }
                }
                "font-style" => {
                    self.italic = match value {
                        "normal" => Some(false),
                        "italic" => Some(true),
                        _ => self.italic,
                    }
                }
                "font" => {
                    let mut words = value.split_ascii_whitespace();
                    let (mut bold, mut italic) = (false, false);
                    for part in words.by_ref() {
                        if let Some(size) = points(part) {
                            self.size = Some(size);
                            self.bold = Some(bold);
                            self.italic = Some(italic);
                            self.family = family(&words.collect::<Vec<_>>().join(" "));
                            break;
                        }
                        bold |= matches!(part, "bold" | "600" | "700" | "800" | "900");
                        italic |= part == "italic";
                    }
                }
                _ => {}
            }
        }
    }

    fn shared(mut self, other: Self, defaults: Self) -> Self {
        if self.align != other.align {
            self.align = defaults.align;
        }
        if self.size != other.size {
            self.size = defaults.size;
        }
        if self.rgb != other.rgb {
            self.rgb = defaults.rgb;
        }
        if self.family != other.family {
            self.family = defaults.family;
        }
        if self.bold != other.bold {
            self.bold = defaults.bold;
        }
        if self.italic != other.italic {
            self.italic = defaults.italic;
        }
        self
    }

    /// Prefer the selected document font when it already matches. Only
    /// request substitution using one of the static names above.
    pub fn style(&self, style: &mut Style, resources: &Resources<'_>) -> Option<&'static [u8]> {
        if let Some(size) = self.size {
            style.size = size;
        }
        if let Some(rgb) = self.rgb {
            style.rgb = rgb.map(|v| f64::from(v) / 255.);
        }
        if self.family.is_none() && self.bold.is_none() && self.italic.is_none() {
            return None;
        }
        let base = resources
            .fonts
            .get::<Dict<'_>>(&style.font)
            .and_then(|f| f.get::<Name<'_>>(b"BaseFont"));
        let current = FACES.iter().enumerate().find_map(|(family, faces)| {
            let index = faces
                .iter()
                .position(|f| Some(f.as_bytes()) == base.as_deref())?;
            Some((family, index))
        });
        let (family, variant) = current.unwrap_or_default();
        let index = usize::from(self.bold.unwrap_or(variant & 1 != 0))
            + 2 * usize::from(self.italic.unwrap_or(variant & 2 != 0));
        let face = self.family.unwrap_or(family);
        if current == Some((face, index))
            || (current.is_none() && self.family.is_none() && base.is_some())
        {
            return None;
        }
        Some(FACES[face][index].as_bytes())
    }
}

#[derive(Default)]
struct Text {
    value: String,
    // The first collapsed separator belongs to the run that supplied it.
    space: Option<Attributes>,
    paragraph: bool,
    defaults: Attributes,
    common: Option<Attributes>,
    runs: Vec<Run>,
}

impl Text {
    fn record(&mut self, style: Attributes) {
        let end = self.value.len();
        if let Some(last) = self.runs.last_mut().filter(|r| r.attrs == style) {
            last.end = end;
        } else {
            self.runs.push(Run { end, attrs: style });
        }
        self.common = Some(
            self.common
                .map_or(style, |v| v.shared(style, self.defaults)),
        );
    }

    fn visit(
        &mut self,
        node: Node<'_, '_>,
        mut style: Attributes,
        depth: u32,
        preserve: bool,
    ) -> Option<()> {
        if depth >= 48
            || !matches!(
                node.tag_name().namespace(),
                None | Some("http://www.w3.org/1999/xhtml")
            )
        {
            return None;
        }
        match node.tag_name().name() {
            "body" if depth == 0 => {}
            _ if depth == 0 => return None,
            "p" => {
                if self.paragraph || !self.value.is_empty() {
                    self.value.push('\n');
                }
                self.paragraph = true;
                self.space = None;
            }
            "br" => {
                self.value.push('\n');
                self.space = None;
            }
            "b" => style.bold = Some(true),
            "i" => style.italic = Some(true),
            "span" => {}
            _ => return None,
        }
        if let Some(css) = node.attribute("style") {
            style.apply(css);
        }
        let preserve = match node.attribute(("http://www.w3.org/XML/1998/namespace", "space")) {
            Some("preserve") => true,
            Some("default") => false,
            _ => preserve,
        };
        for child in node.children() {
            if child.is_element() {
                self.visit(child, style, depth + 1, preserve)?;
            } else if child.is_text() {
                let start = self.value.len();
                for ch in child.text()?.chars() {
                    if !preserve && matches!(ch, ' ' | '\r' | '\n' | '\t') {
                        self.space.get_or_insert(style);
                        continue;
                    }
                    if let Some(source) = self.space.take() {
                        if !self.value.is_empty() && !self.value.ends_with('\n') {
                            self.value.push(' ');
                            if source != style {
                                self.record(source);
                            }
                        }
                    }
                    self.value.push(ch);
                }
                if self.value.len() != start {
                    self.record(style);
                }
            }
        }
        Some(())
    }
}

pub(super) fn read(xml: &str, ds: &str) -> Option<(String, Format)> {
    let doc = Document::parse_with_options(
        xml,
        ParsingOptions {
            allow_dtd: false,
            nodes_limit: 4096,
            entity_resolver: None,
        },
    )
    .ok()?;
    let mut text = Text::default();
    text.defaults.apply(ds);
    text.visit(doc.root_element(), text.defaults, 0, false)?;
    let common = text.common.unwrap_or(text.defaults);
    if text.runs.len() == 1
        && common.rise == 0.
        && common.decoration.is_none()
        && common.stretch.is_none()
    {
        text.runs.clear();
    }
    Some((
        text.value,
        Format {
            common,
            runs: text.runs,
        },
    ))
}
