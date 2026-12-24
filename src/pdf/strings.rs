/// A PDF text string uses a byte order mark for Unicode. Without one the
/// encoding is PDFDocEncoding, which differs from Latin-1 in these slots.
pub(crate) fn text_string(data: &[u8]) -> Option<String> {
    // Language and country codes bracketed by ESC in Unicode strings
    // are metadata, not characters to copy (§7.9.2.2).
    let plain = |s: String| {
        if !s.contains('\u{1b}') {
            return s;
        }
        let mut text = String::new();
        let mut rest = s.as_str();
        while let Some((before, after)) = rest.split_once('\u{1b}') {
            let Some((_, tail)) = after.split_once('\u{1b}') else {
                break;
            };
            text.push_str(before);
            rest = tail;
        }
        text.push_str(rest);
        text
    };
    if let Some(s) = data.strip_prefix(&[0xFE, 0xFF]) {
        if !s.len().is_multiple_of(2) {
            return None;
        }
        let units = s.chunks_exact(2).map(|p| u16::from_be_bytes([p[0], p[1]]));
        return char::decode_utf16(units)
            .collect::<Result<_, _>>()
            .ok()
            .map(plain);
    }
    if let Some(s) = data.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return std::str::from_utf8(s).ok().map(str::to_owned).map(plain);
    }
    const ACCENTS: [char; 8] = ['˘', 'ˇ', 'ˆ', '˙', '˝', '˛', '˚', '˜'];
    const SYMBOLS: [char; 32] = [
        '•',
        '†',
        '‡',
        '…',
        '—',
        '–',
        'ƒ',
        '⁄',
        '‹',
        '›',
        '−',
        '‰',
        '„',
        '“',
        '”',
        '‘',
        '’',
        '‚',
        '™',
        'ﬁ',
        'ﬂ',
        'Ł',
        'Œ',
        'Š',
        'Ÿ',
        'Ž',
        'ı',
        'ł',
        'œ',
        'š',
        'ž',
        char::REPLACEMENT_CHARACTER,
    ];
    Some(
        data.iter()
            .map(|&b| match b {
                0x18..=0x1f => ACCENTS[usize::from(b - 0x18)],
                0x80..=0x9f => SYMBOLS[usize::from(b - 0x80)],
                0xa0 => '€',
                0x7f | 0xad => char::REPLACEMENT_CHARACTER,
                _ => char::from(b),
            })
            .collect(),
    )
}
