//! Bounded lossless stages shared by stream normalization and image samples.
//! ISO 32000-1 §§7.4.2–5. Each stage must finish before the next one starts.

use super::{image, is_ws};
use crate::{ReaderError, Result};
use flate2::{Decompress, FlushDecompress, Status};

fn invalid() -> ReaderError {
    ReaderError::Pdf("invalid lossless filter data".into())
}

fn too_large() -> ReaderError {
    ReaderError::Pdf("filter output exceeds the decoding budget".into())
}

/// DecodeParms for lossless filters. Resolve the same defaults for the
/// seekable reader and for already parsed image dictionaries (§7.4.4).
#[derive(Clone, Copy)]
pub(crate) struct Params {
    pub(super) predictor: [i64; 4],
    pub(super) early_change: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            predictor: [1, 1, 1, 8],
            early_change: true,
        }
    }
}

impl Params {
    pub(crate) fn read(
        filter: &[u8],
        mut integer: impl FnMut(&[u8], i64) -> Option<i64>,
    ) -> Option<Self> {
        let lzw = matches!(filter, b"LZWDecode" | b"LZW");
        if !lzw && !matches!(filter, b"FlateDecode" | b"Fl" | b"BrotliDecode") {
            return Some(Self::default());
        }
        let early_change = if lzw {
            match integer(b"EarlyChange", 1)? {
                0 => false,
                1 => true,
                _ => return None,
            }
        } else {
            true
        };
        Some(Self {
            predictor: [
                integer(b"Predictor", 1)?,
                integer(b"Colors", 1)?,
                integer(b"Columns", 1)?,
                integer(b"BitsPerComponent", 8)?,
            ],
            early_change,
        })
    }
}

/// Return the decoded bytes and the exact end offset of the encoded data.
/// Inline images use this offset to verify the separator before EI.
pub(crate) fn decode(
    name: &[u8],
    src: &[u8],
    limit: usize,
    params: Params,
) -> Result<(Vec<u8>, usize)> {
    let (mut bytes, used) = match name {
        b"ASCIIHexDecode" | b"AHx" => ascii_hex(src, limit)?,
        b"ASCII85Decode" | b"A85" => ascii85(src, limit)?,
        b"FlateDecode" | b"Fl" => inflate(src, limit)?,
        b"RunLengthDecode" | b"RL" => run_length(src, limit)?,
        b"LZWDecode" | b"LZW" => lzw(src, limit, params.early_change)?,
        b"BrotliDecode" => (super::brotli::decode(src, limit)?, src.len()),
        _ => return Err(ReaderError::Pdf("unsupported lossless filter".into())),
    };
    if params.predictor[0] != 1 {
        image::undo_prediction(&mut bytes, params.predictor)?;
    }
    Ok((bytes, used))
}

fn run_length(src: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(&tag) = src.get(pos) {
        pos += 1;
        let count = match tag {
            128 => return Ok((out, pos)),
            0..=127 => usize::from(tag) + 1,
            _ => 257 - usize::from(tag),
        };
        if count > limit - out.len() {
            return Err(too_large());
        }
        if tag < 128 {
            out.extend_from_slice(src.get(pos..pos + count).ok_or_else(invalid)?);
            pos += count;
        } else {
            out.resize(out.len() + count, *src.get(pos).ok_or_else(invalid)?);
            pos += 1;
        }
    }
    Err(invalid())
}

// §7.4.4.2. Each entry is a range in the output already produced.
// The next word starts with the last byte of the new entry. This lets
// us store the entire dictionary without allocating strings or following
// chains of prefixes, including for deeply nested repeated sequences.
fn lzw(src: &[u8], limit: usize, early_change: bool) -> Result<(Vec<u8>, usize)> {
    let mut dict = vec![(0usize, 0usize); 4096];
    let mut next = 258;
    let mut previous = None;
    let (mut width, mut bits, mut value) = (9, 0, 0u32);
    let mut out = Vec::new();
    let mut pos = 0;
    loop {
        while bits < width {
            value = (value << 8) | u32::from(*src.get(pos).ok_or_else(invalid)?);
            pos += 1;
            bits += 8;
        }
        bits -= width;
        let code = ((value >> bits) & ((1 << width) - 1)) as usize;
        let start = out.len();
        match code {
            256 => {
                width = 9;
                next = 258;
                previous = None;
                continue;
            }
            257 => return Ok((out, pos)),
            0..=255 if start < limit => out.push(code as u8),
            0..=255 => return Err(too_large()),
            _ => {
                let (begin, end) = if code < next {
                    dict[code]
                } else if code == next {
                    // The encoder can emit the word being defined. Its
                    // final byte is the first byte of the previous word.
                    (previous.ok_or_else(invalid)?, start)
                } else {
                    return Err(invalid());
                };
                if end - begin + usize::from(code == next) > limit - start {
                    return Err(too_large());
                }
                out.extend_from_within(begin..end);
                if code == next {
                    out.push(out[begin]);
                }
            }
        }
        if let Some(prev) = previous {
            if next < dict.len() {
                dict[next] = (prev, start + 1);
                next += 1;
                if width < 12 && next + usize::from(early_change) == 1 << width {
                    width += 1;
                }
            }
        }
        previous = Some(start);
    }
}

// Require the end of the zlib stream, including its checksum. A prefix
// containing exactly the expected number of samples is not sufficient.
fn inflate(src: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let mut z = Decompress::new(true);
    let mut out = Vec::new();
    loop {
        let used = z.total_in() as usize;
        let start = out.len();
        let chunk = (limit - start).min(65535) + 1;
        out.try_reserve(chunk).map_err(|_| too_large())?;
        out.resize(start + chunk, 0);
        let status = z
            .decompress(&src[used..], &mut out[start..], FlushDecompress::None)
            .map_err(|_| invalid())?;
        out.truncate(z.total_out() as usize);
        if out.len() > limit {
            return Err(too_large());
        }
        if status == Status::StreamEnd {
            return Ok((out, z.total_in() as usize));
        }
        if start == out.len() && used == z.total_in() as usize {
            return Err(invalid());
        }
    }
}

fn ascii_hex(src: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let mut data = Vec::new();
    let mut high = None;
    for (index, &c) in src.iter().enumerate() {
        if is_ws(c) {
            continue;
        }
        if c == b'>' {
            if let Some(v) = high {
                data.push(v);
            }
            return Ok((data, index + 1));
        }
        let nibble = (c as char).to_digit(16).ok_or_else(invalid)? as u8;
        if let Some(v) = high.take() {
            data.push(v | nibble);
        } else {
            if data.len() == limit {
                return Err(too_large());
            }
            high = Some(nibble << 4);
        }
    }
    Err(invalid())
}

fn ascii85(src: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let mut data = Vec::new();
    let mut word = 0u64;
    let mut n = 0;
    let mut chars = src.iter().copied().enumerate().filter(|&(_, c)| !is_ws(c));
    while let Some((_, c)) = chars.next() {
        match c {
            b'~' if n != 1 => {
                let Some((end, b'>')) = chars.next() else {
                    return Err(invalid());
                };
                if n != 0 {
                    for _ in n..5 {
                        word = 85 * word + 84;
                    }
                    let value = u32::try_from(word).map_err(|_| invalid())?;
                    data.extend_from_slice(&value.to_be_bytes()[..n - 1]);
                }
                return if data.len() <= limit {
                    Ok((data, end + 1))
                } else {
                    Err(too_large())
                };
            }
            b'z' if n == 0 => data.extend_from_slice(&[0; 4]),
            b'!'..=b'u' => {
                word = 85 * word + u64::from(c - b'!');
                n += 1;
                if n == 5 {
                    let value = u32::try_from(word).map_err(|_| invalid())?;
                    data.extend_from_slice(&value.to_be_bytes());
                    n = 0;
                    word = 0;
                }
            }
            _ => return Err(invalid()),
        }
        if data.len() > limit {
            return Err(too_large());
        }
    }
    Err(invalid())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn ascii_stages_bound_partial_words_zeros_and_odd_nibbles() {
        for (name, raw, expected) in [
            ("ASCIIHexDecode", b" 0 f 1>".as_slice(), [15, 16].as_slice()),
            ("ASCII85Decode", b"z~>", &[0; 4]),
            ("ASCII85Decode", b"5_&~>", &[64, 128]),
        ] {
            let run = |max| decode(name.as_bytes(), raw, max, Params::default());
            let (samples, used) = run(expected.len()).unwrap();
            assert_eq!(samples, expected);
            assert_eq!(used, raw.len());
            assert!(run(expected.len() - 1).is_err());
        }
        assert!(ascii_hex(b"Fa", 1).is_err());
        assert!(ascii85(b"!~>", 4).is_err());
        assert!(ascii85(b"uuuuu~>", 4).is_err());
    }

    #[test]
    fn packet_and_dictionary_decoders_stop_at_eod_and_bound_expansion() {
        // §7.4.4.2, example 2. Includes a code for the entry about to
        // be added to the table.
        let sample = &[0x80, 0x0B, 0x60, 0x50, 0x22, 0x0C, 0x0C, 0x85, 0x01];
        for (name, input, plain) in [
            ("LZWDecode", sample.as_slice(), b"-----A---B".as_slice()),
            (
                "RunLengthDecode",
                b"\xfc-\x00A\xfe-\x00B\x80",
                b"-----A---B",
            ),
        ] {
            let decode = |bytes: &[u8], n| decode(name.as_bytes(), bytes, n, Params::default());
            let (result, used) = decode(&[input, b" EI"].concat(), plain.len()).unwrap();
            assert_eq!(result, plain);
            assert_eq!(used, input.len());
            assert!(decode(input, plain.len() - 1).is_err());
            for end in 0..input.len() {
                assert!(decode(&input[..end], plain.len()).is_err());
            }
        }
    }

    #[test]
    fn both_lzw_width_schedules_reset_mid_byte_after_twelve_bit_codes() {
        // A literal-only encoder. The widths below follow directly from
        // the number of literals, independently of the decoder's table.
        for early in [false, true] {
            let mut binary = Vec::<u8>::new();
            let mut used = 0;
            let mut emit = |code: usize, width: usize| {
                for bit in (0..width).rev() {
                    if used == 0 {
                        binary.push(0);
                    }
                    *binary.last_mut().unwrap() |= (((code >> bit) & 1) as u8) << (7 - used);
                    used = (used + 1) % 8;
                }
            };
            emit(256, 9);
            let bytes: Vec<_> = (0..3701).map(|n| (n * 73) as u8).collect();
            for (i, &byte) in bytes.iter().enumerate() {
                let widths = [255, 767, 1791];
                let width = 9 + widths
                    .iter()
                    .filter(|&&n| i + usize::from(early) >= n)
                    .count();
                emit(usize::from(byte), width);
            }
            emit(256, 12);
            emit(112, 9);
            emit(258, 9);
            emit(257, 9);
            let expected = [bytes.as_slice(), b"ppp"].concat();
            let limit = expected.len();
            let (out, used) = lzw(&binary, limit, early).unwrap();
            assert_eq!(used, binary.len());
            assert_eq!(out, expected);
            assert!(lzw(&binary, limit - 1, early).is_err());
        }
    }

    #[test]
    fn incomplete_flate_is_rejected_even_if_all_pixels_are_present() {
        let raw = vec![53; 131072];
        let mut writer = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
        writer.write_all(&raw).unwrap();
        let zlib = writer.finish().unwrap();
        assert_eq!(
            inflate(&zlib, raw.len()).unwrap(),
            (raw.clone(), zlib.len())
        );
        assert!(inflate(&zlib, raw.len() - 1).is_err());
        assert!(inflate(&zlib[..zlib.len() - 1], raw.len()).is_err());
    }
}
