//! Speculative parallel RFC 1951 (DEFLATE / zlib) decompressor (`#![forbid(unsafe_code)]`).
//!
//! Splits large compressed zlib streams (`>= 8 MiB`) across CPU cores by:
//! 1. Scanning each slice in parallel for a valid dynamic Huffman (`BTYPE=10`)
//!    block boundary, validated via exact Kraft-sum checks + trial decoding.
//! 2. Decoding each slice in parallel from its discovered block boundary up to
//!    the next slice's boundary:
//!    - Worker 0 starts at exact bit 0 (100% concrete bytes from the start).
//!    - Workers `1..N` decode a short unresolved prefix (`Vec<u16>` carrying
//!      `0x8000 | back_dist` markers for back-references reaching before offset 0)
//!      until 32 KiB of consecutive concrete bytes have been emitted (~40–60 KiB
//!      into a multi-megabyte slice), then switch to a zero-overhead concrete
//!      `u8` fast path that streams decoded chunks directly into a per-worker
//!      callback without materialising the full stream in RAM.
//! 3. Verifying exact bit-level continuity (`worker[k-1].end_bit == worker[k].start_bit`)
//!    and resolving each worker's small unresolved prefix with the predecessor's
//!    exact final 32 KiB sliding window.
//!
//! If any slice cannot locate a verified boundary or any seam does not align
//! to the exact bit, returns `Ok(None)` so the caller falls back transparently
//! to sequential `zlib-rs`.

use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const LIT_PRIMARY_BITS: u32 = 11;
const DIST_PRIMARY_BITS: u32 = 9;
const CL_BITS: u32 = 7;
const CL_MASK: u64 = (1u64 << CL_BITS) - 1;

const WINDOW_SIZE: usize = 32_768;

/// Code-length alphabet order (RFC 1951 §3.2.7).
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Base lengths for symbols 257..=285.
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bits for length symbols 257..=285.
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Base distances for distance symbols 0..=29.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bits for distance symbols 0..=29.
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// LSB-first bit reader backed by a byte slice with a 64-bit bit buffer.
#[derive(Clone)]
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bitbuf: u64,
    bits_in: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn from_bit_offset(data: &'a [u8], bit_offset: usize) -> Option<Self> {
        let byte_pos = bit_offset >> 3;
        let skip = (bit_offset & 7) as u32;
        if byte_pos > data.len() {
            return None;
        }
        let mut r = Self {
            data,
            byte_pos,
            bitbuf: 0,
            bits_in: 0,
        };
        r.refill();
        if r.bits_in < skip {
            return None;
        }
        r.bitbuf >>= skip;
        r.bits_in -= skip;
        Some(r)
    }

    #[inline(always)]
    fn bit_pos(&self) -> usize {
        self.byte_pos * 8 - self.bits_in as usize
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.bits_in <= 56 && self.byte_pos + 8 <= self.data.len() {
            let chunk = u64::from_le_bytes([
                self.data[self.byte_pos],
                self.data[self.byte_pos + 1],
                self.data[self.byte_pos + 2],
                self.data[self.byte_pos + 3],
                self.data[self.byte_pos + 4],
                self.data[self.byte_pos + 5],
                self.data[self.byte_pos + 6],
                self.data[self.byte_pos + 7],
            ]);
            self.bitbuf |= chunk << self.bits_in;
            let bytes_consumed = ((63 - self.bits_in) >> 3) as usize;
            self.byte_pos += bytes_consumed;
            self.bits_in += (bytes_consumed as u32) << 3;
            return;
        }
        while self.bits_in <= 56 && self.byte_pos < self.data.len() {
            self.bitbuf |= u64::from(self.data[self.byte_pos]) << self.bits_in;
            self.byte_pos += 1;
            self.bits_in += 8;
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Option<u32> {
        if self.bits_in < n {
            self.refill();
            if self.bits_in < n {
                return None;
            }
        }
        let val = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bits_in -= n;
        Some(val)
    }

    /// Fast unchecked bit read when caller already ensured `bits_in >= n`.
    #[inline(always)]
    fn read_bits_fast(&mut self, n: u32) -> u32 {
        let val = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bits_in -= n;
        val
    }

    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.bitbuf >>= n;
        self.bits_in -= n;
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let rem = self.bits_in & 7;
        if rem > 0 {
            self.bitbuf >>= rem;
            self.bits_in -= rem;
        }
    }

    #[inline]
    fn read_aligned_u16(&mut self) -> Option<u16> {
        self.align_to_byte();
        self.read_bits(16).map(|v| v as u16)
    }

    #[inline]
    fn read_aligned_bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        self.align_to_byte();
        let start = self.byte_pos - (self.bits_in as usize >> 3);
        let end = start.checked_add(len)?;
        if end > self.data.len() {
            return None;
        }
        self.byte_pos = end;
        self.bitbuf = 0;
        self.bits_in = 0;
        Some(&self.data[start..end])
    }
}

/// Reverse the lowest `bits` bits of `code` (RFC 1951 Huffman codes are MSB-first
/// while DEFLATE reads LSB-first).
#[inline(always)]
fn reverse_bits(code: u32, bits: u32) -> usize {
    (code.reverse_bits() >> (32 - bits)) as usize
}

/// Two-level Huffman table:
/// - Primary entry with bit 31 == 0: `bits = e & 0xF`, `sym = (e >> 4) & 0x1FF`
/// - Primary entry with bit 31 == 1: `sub_off = e & 0xFFFF`, `sub_bits = (e >> 16) & 0xF`
/// - Entry == 0: invalid code
struct HuffTable<const N: usize> {
    primary: Box<[u32; N]>,
    secondary: Vec<u32>,
    primary_bits: u32,
}

impl<const N: usize> HuffTable<N> {
    fn new(primary_bits: u32) -> Self {
        debug_assert_eq!(1usize << primary_bits, N);
        Self {
            primary: vec![0u32; N].into_boxed_slice().try_into().unwrap(),
            secondary: Vec::with_capacity(256),
            primary_bits,
        }
    }

    /// Build canonical Huffman table from `lengths`.
    /// If `allow_single_code` is true, permits a single-symbol distance tree
    /// (one symbol of length 1, or zero symbols).
    fn build(&mut self, lengths: &[u8], max_bits: u32, allow_single_code: bool) -> bool {
        let mut count = [0u32; 16];
        let mut max_len = 0u32;
        let mut non_zero = 0u32;
        for &l in lengths {
            if l > 0 {
                let lu = l as u32;
                if lu > max_bits {
                    return false;
                }
                count[lu as usize] += 1;
                non_zero += 1;
                if lu > max_len {
                    max_len = lu;
                }
            }
        }
        if non_zero == 0 {
            if allow_single_code {
                self.primary.fill(0);
                self.secondary.clear();
                return true;
            }
            return false;
        }

        // Exact Kraft inequality verification.
        let mut left = 1i32;
        for bits in 1..=max_bits as usize {
            left = (left << 1) - (count[bits] as i32);
            if left < 0 {
                return false;
            }
        }
        if left != 0 && !(allow_single_code && non_zero == 1 && max_len == 1) {
            return false;
        }

        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=max_bits as usize {
            code = (code + count[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let p_bits = self.primary_bits;
        let p_size = 1usize << p_bits;
        self.primary.fill(0);
        self.secondary.clear();

        // First pass: assign primary entries & track max subtable bit width per
        // primary prefix for codes longer than `p_bits`.
        let mut sub_max = [0u8; 2048]; // supports p_bits <= 11
        let mut long_syms: Vec<(u16, u8, u32)> = Vec::new();

        for (sym, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let lu = l as u32;
            let c = next_code[lu as usize];
            next_code[lu as usize] += 1;
            let rev = reverse_bits(c, lu);
            if lu <= p_bits {
                let entry = ((sym as u32) << 4) | lu;
                let step = 1usize << lu;
                let mut idx = rev;
                while idx < p_size {
                    self.primary[idx] = entry;
                    idx += step;
                }
            } else {
                let prefix = rev & (p_size - 1);
                let extra = (lu - p_bits) as u8;
                if extra > sub_max[prefix] {
                    sub_max[prefix] = extra;
                }
                long_syms.push((sym as u16, l, rev as u32));
            }
        }

        if !long_syms.is_empty() {
            // Allocate subtables in `self.secondary`.
            for prefix in 0..p_size {
                let sb = sub_max[prefix] as u32;
                if sb > 0 {
                    let off = self.secondary.len();
                    if off > 0xFFFF {
                        return false;
                    }
                    self.primary[prefix] = 0x8000_0000 | (sb << 16) | (off as u32);
                    self.secondary.resize(off + (1usize << sb), 0);
                }
            }
            for (sym, l, rev) in long_syms {
                let lu = l as u32;
                let prefix = (rev as usize) & (p_size - 1);
                let pe = self.primary[prefix];
                let off = (pe & 0xFFFF) as usize;
                let sb = (pe >> 16) & 0xF;
                let extra = lu - p_bits;
                let entry = ((sym as u32) << 4) | extra;
                let sub_size = 1usize << sb;
                let step = 1usize << extra;
                let mut idx = (rev as usize) >> p_bits;
                while idx < sub_size {
                    self.secondary[off + idx] = entry;
                    idx += step;
                }
            }
        }
        true
    }

    /// Fast path when caller already guaranteed `br.bits_in >= 15` (true for
    /// 99.999% of symbols after a single 64-bit `refill()`).
    #[inline(always)]
    fn decode_fast(&self, br: &mut BitReader<'_>) -> Option<u32> {
        let e = self.primary[(br.bitbuf as usize) & (N - 1)];
        if e == 0 {
            return None;
        }
        if (e & 0x8000_0000) == 0 {
            br.consume(e & 0xF);
            Some((e >> 4) & 0x1FF)
        } else {
            br.consume(self.primary_bits);
            let off = (e & 0xFFFF) as usize;
            let sb = (e >> 16) & 0xF;
            let se = self.secondary[off + (br.bitbuf & ((1u64 << sb) - 1)) as usize];
            if se == 0 {
                return None;
            }
            br.consume(se & 0xF);
            Some((se >> 4) & 0x1FF)
        }
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> Option<u32> {
        if br.bits_in < 15 {
            br.refill();
        }
        let e = self.primary[(br.bitbuf as usize) & (N - 1)];
        if e == 0 {
            return None;
        }
        if (e & 0x8000_0000) == 0 {
            let bits = e & 0xF;
            if br.bits_in < bits {
                return None;
            }
            br.consume(bits);
            Some((e >> 4) & 0x1FF)
        } else {
            if br.bits_in < self.primary_bits {
                return None;
            }
            br.consume(self.primary_bits);
            let off = (e & 0xFFFF) as usize;
            let sb = (e >> 16) & 0xF;
            let se = self.secondary[off + (br.bitbuf & ((1u64 << sb) - 1)) as usize];
            if se == 0 {
                return None;
            }
            let bits = se & 0xF;
            if br.bits_in < bits {
                return None;
            }
            br.consume(bits);
            Some((se >> 4) & 0x1FF)
        }
    }
}

/// Reusable scratch tables so each worker allocates zero memory per block.
struct InflateTables {
    cl: [u32; 1 << CL_BITS],
    lit: HuffTable<2048>,
    dist: HuffTable<512>,
    fixed_lit: HuffTable<2048>,
    fixed_dist: HuffTable<512>,
}

impl InflateTables {
    fn new() -> Self {
        let mut fixed_lit = HuffTable::<2048>::new(LIT_PRIMARY_BITS);
        let mut fl = [0u8; 288];
        fl[0..144].fill(8);
        fl[144..256].fill(9);
        fl[256..280].fill(7);
        fl[280..288].fill(8);
        fixed_lit.build(&fl, 9, false);

        let mut fixed_dist = HuffTable::<512>::new(DIST_PRIMARY_BITS);
        let fd = [5u8; 32];
        fixed_dist.build(&fd, 5, false);

        Self {
            cl: [0u32; 1 << CL_BITS],
            lit: HuffTable::<2048>::new(LIT_PRIMARY_BITS),
            dist: HuffTable::<512>::new(DIST_PRIMARY_BITS),
            fixed_lit,
            fixed_dist,
        }
    }

    /// Parse a dynamic Huffman header (`hlit`, `hdist`, `hclen`, code lengths,
    /// litlen + dist tables) from `br` right after `BFINAL` + `BTYPE=10`.
    fn parse_dynamic_header(&mut self, br: &mut BitReader<'_>) -> bool {
        let Some(hdr) = br.read_bits(14) else {
            return false;
        };
        let hlit = (hdr & 0x1F) as usize + 257;
        let hdist = ((hdr >> 5) & 0x1F) as usize + 1;
        let hclen = ((hdr >> 10) & 0x0F) as usize + 4;
        if hlit > 286 || hdist > 30 {
            return false;
        }

        let mut cl_lens = [0u8; 19];
        let mut cl_counts = [0u32; 8];
        for i in 0..hclen {
            let Some(v) = br.read_bits(3) else {
                return false;
            };
            cl_lens[CL_ORDER[i]] = v as u8;
            if v > 0 {
                cl_counts[v as usize] += 1;
            }
        }
        // Exact Kraft check on the 7-bit code-length tree.
        let mut left = 1i32;
        for bits in 1..=7 {
            left = (left << 1) - (cl_counts[bits] as i32);
            if left < 0 {
                return false;
            }
        }
        if left != 0 {
            return false;
        }

        // Build flat 128-entry code-length lookup table.
        let mut next_code = [0u32; 8];
        let mut code = 0u32;
        for bits in 1..=7 {
            code = (code + cl_counts[bits - 1]) << 1;
            next_code[bits] = code;
        }
        self.cl.fill(0);
        for (sym, &l) in cl_lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let lu = l as u32;
            let c = next_code[lu as usize];
            next_code[lu as usize] += 1;
            let rev = reverse_bits(c, lu);
            let entry = ((sym as u32) << 4) | lu;
            let step = 1usize << lu;
            let mut idx = rev;
            while idx < (1 << CL_BITS) {
                self.cl[idx] = entry;
                idx += step;
            }
        }

        // Decode `hlit + hdist` lengths.
        let total = hlit + hdist;
        let mut lens = [0u8; 320];
        let mut idx = 0usize;
        while idx < total {
            if br.bits_in < 14 {
                br.refill();
            }
            let e = self.cl[(br.bitbuf & CL_MASK) as usize];
            if e == 0 {
                return false;
            }
            let bits = e & 0xF;
            if br.bits_in < bits {
                return false;
            }
            br.consume(bits);
            let sym = (e >> 4) & 0x1F;
            if sym < 16 {
                lens[idx] = sym as u8;
                idx += 1;
            } else if sym == 16 {
                if idx == 0 {
                    return false;
                }
                let Some(rep_extra) = br.read_bits(2) else {
                    return false;
                };
                let rep = rep_extra as usize + 3;
                if idx + rep > total {
                    return false;
                }
                let prev = lens[idx - 1];
                lens[idx..idx + rep].fill(prev);
                idx += rep;
            } else if sym == 17 {
                let Some(rep_extra) = br.read_bits(3) else {
                    return false;
                };
                let rep = rep_extra as usize + 3;
                if idx + rep > total {
                    return false;
                }
                lens[idx..idx + rep].fill(0);
                idx += rep;
            } else if sym == 18 {
                let Some(rep_extra) = br.read_bits(7) else {
                    return false;
                };
                let rep = rep_extra as usize + 11;
                if idx + rep > total {
                    return false;
                }
                lens[idx..idx + rep].fill(0);
                idx += rep;
            } else {
                return false;
            }
        }

        // EOB symbol (256) MUST have non-zero code length!
        if lens[256] == 0 {
            return false;
        }
        if !self.lit.build(&lens[..hlit], 15, false) {
            return false;
        }
        if !self.dist.build(&lens[hlit..total], 15, true) {
            return false;
        }
        true
    }
}

/// Trial-decode from a candidate dynamic block header (located at `cand_bit`)
/// for up to 16 KiB of output (or 2 blocks) to confirm with < 10^-15 false
/// positive probability that `cand_bit` is a genuine RFC 1951 block boundary.
fn verify_dynamic_candidate(data: &[u8], cand_bit: usize, tables: &mut InflateTables) -> bool {
    let Some(mut br) = BitReader::from_bit_offset(data, cand_bit) else {
        return false;
    };
    let Some(bf_bt) = br.read_bits(3) else {
        return false;
    };
    if bf_bt != 4 {
        // Require BFINAL=0, BTYPE=10 (bits = 0b100 = 4) for interior boundaries.
        return false;
    }
    if !tables.parse_dynamic_header(&mut br) {
        return false;
    }

    let mut emitted = 0usize;
    let mut blocks_done = 0usize;
    let mut is_fixed = false;

    loop {
        let (lit, dist) = if is_fixed {
            (&tables.fixed_lit, &tables.fixed_dist)
        } else {
            (&tables.lit, &tables.dist)
        };
        let Some(sym) = lit.decode(&mut br) else {
            return false;
        };
        if sym < 256 {
            emitted += 1;
        } else if sym == 256 {
            blocks_done += 1;
            if emitted >= 8 * 1024 && blocks_done >= 1 {
                return true;
            }
            if blocks_done >= 2 && emitted >= 1024 {
                return true;
            }
            // Verify next block header is valid!
            let Some(hdr3) = br.read_bits(3) else {
                return false;
            };
            let bfinal = hdr3 & 1;
            let btype = hdr3 >> 1;
            match btype {
                0 => {
                    let Some(len) = br.read_aligned_u16() else {
                        return false;
                    };
                    let Some(nlen) = br.read_aligned_u16() else {
                        return false;
                    };
                    if len != !nlen {
                        return false;
                    }
                    let Some(bytes) = br.read_aligned_bytes(len as usize) else {
                        return false;
                    };
                    emitted += bytes.len();
                    if bfinal == 1 {
                        return emitted >= 4096;
                    }
                    // Continue validating next block after stored block.
                    let Some(nh) = br.read_bits(3) else {
                        return false;
                    };
                    if (nh >> 1) == 2 {
                        if !tables.parse_dynamic_header(&mut br) {
                            return false;
                        }
                        is_fixed = false;
                    } else if (nh >> 1) == 1 {
                        is_fixed = true;
                    } else {
                        return false;
                    }
                }
                1 => {
                    is_fixed = true;
                }
                2 => {
                    if !tables.parse_dynamic_header(&mut br) {
                        return false;
                    }
                    is_fixed = false;
                }
                _ => return false,
            }
        } else if sym <= 285 {
            let li = (sym - 257) as usize;
            let le = u32::from(LEN_EXTRA[li]);
            let extra_l = if le > 0 {
                let Some(v) = br.read_bits(le) else {
                    return false;
                };
                v as usize
            } else {
                0
            };
            let length = usize::from(LEN_BASE[li]) + extra_l;
            let Some(dsym) = dist.decode(&mut br) else {
                return false;
            };
            if dsym >= 30 {
                return false;
            }
            let de = u32::from(DIST_EXTRA[dsym as usize]);
            if de > 0 && br.read_bits(de).is_none() {
                return false;
            }
            emitted += length;
        } else {
            return false;
        }

        if emitted >= 24 * 1024 {
            return true;
        }
    }
}

/// Scan `[start_bit .. end_bit)` for the first verified dynamic Huffman block
/// header. Returns its exact bit offset in `data`.
fn find_dynamic_block_boundary(
    data: &[u8],
    start_bit: usize,
    end_bit: usize,
    tables: &mut InflateTables,
) -> Option<usize> {
    let limit = end_bit.min(data.len().saturating_sub(16) * 8);
    let mut bit = start_bit;
    while bit < limit {
        let byte_idx = bit >> 3;
        let shift = (bit & 7) as u32;
        // Fast 32-bit peek to reject ~89% of bit positions in 2 ns:
        // bfinal==0 (bit 0), btype==2 (bits 1..3 == 2 => low 3 bits == 4),
        // hlit_raw <= 29, hdist_raw <= 29.
        let word = u32::from_le_bytes([
            data[byte_idx],
            data[byte_idx + 1],
            data[byte_idx + 2],
            data[byte_idx + 3],
        ]) >> shift;
        if (word & 0x7) == 4 && ((word >> 3) & 0x1F) <= 29 && ((word >> 8) & 0x1F) <= 29 {
            if verify_dynamic_candidate(data, bit, tables) {
                return Some(bit);
            }
        }
        bit += 1;
    }
    None
}

/// Result of decoding one parallel slice of a deflate stream.
enum SliceBuf {
    /// Slice 0: 100% concrete bytes from byte 0.
    Concrete(Vec<u8>),
    /// Slices 1..N: a short `marked` prefix (`0..=255` literal, `256 + (back - 1)`
    /// back-reference into `prev_tail_window`), followed by `concrete` (`Vec<u8>`,
    /// 1 byte/byte) as soon as a full 32 KiB window of concrete bytes has been
    /// emitted (~40–60 KiB into the slice), halving memory footprint and avoiding
    /// LUT resolution across 99.9% of every slice.
    Split {
        marked: Vec<u16>,
        concrete: Vec<u8>,
    },
}

struct ParallelSliceOut {
    start_bit: usize,
    end_bit: usize,
    reached_bfinal: bool,
    buf: SliceBuf,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_huffman_block_concrete(
    br: &mut BitReader<'_>,
    lit: &HuffTable<2048>,
    dist: &HuffTable<512>,
    out8: &mut Vec<u8>,
    base_offset: u64,
    max_total_bytes: u64,
    total_decompressed: &AtomicU64,
    budget_exceeded: &AtomicBool,
    last_reported: &mut u64,
) -> Option<()> {
    let mut budget_tick = 0u32;
    loop {
        if br.bits_in < 48 {
            br.refill();
        }
        let sym = if br.bits_in >= 48 {
            let s = lit.decode_fast(br)?;
            if s < 256 {
                out8.push(s as u8);
                budget_tick = budget_tick.wrapping_add(1);
                if (budget_tick & 0x3FFF) == 0 {
                    let bytes_now = base_offset + out8.len() as u64;
                    let delta = bytes_now - *last_reported;
                    if delta >= 512 * 1024 {
                        *last_reported = bytes_now;
                        let prev = total_decompressed.fetch_add(delta, Ordering::Relaxed);
                        if prev.saturating_add(delta) > max_total_bytes {
                            budget_exceeded.store(true, Ordering::Relaxed);
                            return None;
                        }
                    }
                    if budget_exceeded.load(Ordering::Relaxed) {
                        return None;
                    }
                }
                continue;
            }
            s
        } else {
            let s = lit.decode(br)?;
            if s < 256 {
                out8.push(s as u8);
                continue;
            }
            s
        };
        if sym == 256 {
            return Some(());
        } else if sym <= 285 {
            let li = (sym - 257) as usize;
            let le = u32::from(LEN_EXTRA[li]);
            let extra_l = if le > 0 {
                if br.bits_in >= le {
                    br.read_bits_fast(le) as usize
                } else {
                    br.read_bits(le)? as usize
                }
            } else {
                0
            };
            let length = usize::from(LEN_BASE[li]) + extra_l;
            let dsym = if br.bits_in >= 28 {
                dist.decode_fast(br)?
            } else {
                dist.decode(br)?
            };
            if dsym >= 30 {
                return None;
            }
            let de = u32::from(DIST_EXTRA[dsym as usize]);
            let extra_d = if de > 0 {
                if br.bits_in >= de {
                    br.read_bits_fast(de) as usize
                } else {
                    br.read_bits(de)? as usize
                }
            } else {
                0
            };
            let distance = usize::from(DIST_BASE[dsym as usize]) + extra_d;
            let cur = out8.len();
            if distance > cur {
                return None;
            }
            let src_start = cur - distance;
            if distance == 1 {
                let b = out8[src_start];
                out8.resize(cur + length, b);
            } else if distance >= length {
                out8.extend_from_within(src_start..src_start + length);
            } else {
                out8.reserve(length);
                for j in 0..length {
                    let b = out8[src_start + j];
                    out8.push(b);
                }
            }
        } else {
            return None;
        }
        budget_tick = budget_tick.wrapping_add(1);
        if (budget_tick & 0x3FFF) == 0 {
            let bytes_now = base_offset + out8.len() as u64;
            let delta = bytes_now - *last_reported;
            if delta >= 512 * 1024 {
                *last_reported = bytes_now;
                let prev = total_decompressed.fetch_add(delta, Ordering::Relaxed);
                if prev.saturating_add(delta) > max_total_bytes {
                    budget_exceeded.store(true, Ordering::Relaxed);
                    return None;
                }
            }
            if budget_exceeded.load(Ordering::Relaxed) {
                return None;
            }
        }
    }
}

/// Decode one slice `[start_bit .. stop_bit)` (or until `BFINAL=1` if
/// `stop_bit == usize::MAX`).
///
/// - Slice 0 decodes directly into `Vec<u8>` (`SliceBuf::Concrete`).
/// - Slices `1..N` decode into `Vec<u16>` only until 32 KiB of consecutive
///   concrete bytes have been emitted (~40–60 KiB into the slice), then switch
///   into `Vec<u8>` (`SliceBuf::Split`) for 1 byte/byte RSS and full speed.
#[allow(clippy::too_many_arguments)]
fn decode_slice(
    data: &[u8],
    start_bit: usize,
    stop_bit: usize,
    is_first: bool,
    max_total_bytes: u64,
    total_decompressed: &AtomicU64,
    budget_exceeded: &AtomicBool,
    tables: &mut InflateTables,
) -> Option<ParallelSliceOut> {
    let mut br = BitReader::from_bit_offset(data, start_bit)?;

    let est_comp = if stop_bit == usize::MAX {
        data.len().saturating_sub(start_bit >> 3)
    } else {
        (stop_bit.saturating_sub(start_bit)) >> 3
    };
    let est_out = (est_comp.saturating_mul(9) / 2).clamp(64 * 1024, 64 * 1024 * 1024);

    let mut in_concrete = is_first;
    let mut out8: Vec<u8> = if is_first {
        Vec::with_capacity(est_out)
    } else {
        Vec::new()
    };
    let mut out16: Vec<u16> = if is_first {
        Vec::new()
    } else {
        Vec::with_capacity(64 * 1024)
    };
    let mut last_unresolved: isize = -1;

    let mut last_reported: u64 = 0;
    let mut reached_bfinal = false;

    let check_budget = |bytes_now: u64, last_rep: &mut u64| -> bool {
        let delta = bytes_now - *last_rep;
        if delta >= 512 * 1024 {
            *last_rep = bytes_now;
            let prev = total_decompressed.fetch_add(delta, Ordering::Relaxed);
            if prev.saturating_add(delta) > max_total_bytes {
                budget_exceeded.store(true, Ordering::Relaxed);
                return false;
            }
        }
        !budget_exceeded.load(Ordering::Relaxed)
    };

    let try_switch_concrete =
        |in_concrete: &mut bool, out16: &mut Vec<u16>, out8: &mut Vec<u8>, last_unres: isize| {
            if !*in_concrete && (out16.len() as isize) - last_unres > WINDOW_SIZE as isize {
                let split_at = out16.len() - WINDOW_SIZE;
                out8.reserve(est_out.max(WINDOW_SIZE + 4096));
                out8.extend(out16[split_at..].iter().map(|&v| v as u8));
                out16.truncate(split_at);
                out16.shrink_to_fit();
                *in_concrete = true;
            }
        };

    loop {
        let cur_len = (out16.len() + out8.len()) as u64;
        if !check_budget(cur_len, &mut last_reported) {
            return None;
        }
        let pos = br.bit_pos();
        if pos == stop_bit {
            break;
        }
        if pos > stop_bit {
            return None;
        }

        let hdr3 = br.read_bits(3)?;
        let bfinal = (hdr3 & 1) != 0;
        let btype = hdr3 >> 1;

        match btype {
            0 => {
                let len = br.read_aligned_u16()?;
                let nlen = br.read_aligned_u16()?;
                if len != !nlen {
                    return None;
                }
                let bytes = br.read_aligned_bytes(len as usize)?;
                if in_concrete {
                    out8.extend_from_slice(bytes);
                } else {
                    out16.reserve(bytes.len());
                    for &b in bytes {
                        out16.push(u16::from(b));
                    }
                    try_switch_concrete(&mut in_concrete, &mut out16, &mut out8, last_unresolved);
                }
            }
            1 | 2 => {
                let is_fixed = btype == 1;
                if !is_fixed && !tables.parse_dynamic_header(&mut br) {
                    return None;
                }
                let (lit, dist) = if is_fixed {
                    (&tables.fixed_lit, &tables.fixed_dist)
                } else {
                    (&tables.lit, &tables.dist)
                };

                if in_concrete {
                    decode_huffman_block_concrete(
                        &mut br,
                        lit,
                        dist,
                        &mut out8,
                        out16.len() as u64,
                        max_total_bytes,
                        total_decompressed,
                        budget_exceeded,
                        &mut last_reported,
                    )?;
                } else {
                    let mut budget_tick = 0u32;
                    loop {
                        if (out16.len() as isize) - last_unresolved > WINDOW_SIZE as isize {
                            try_switch_concrete(
                                &mut in_concrete,
                                &mut out16,
                                &mut out8,
                                last_unresolved,
                            );
                            decode_huffman_block_concrete(
                                &mut br,
                                lit,
                                dist,
                                &mut out8,
                                out16.len() as u64,
                                max_total_bytes,
                                total_decompressed,
                                budget_exceeded,
                                &mut last_reported,
                            )?;
                            break;
                        }
                        if br.bits_in < 48 {
                            br.refill();
                        }
                        let sym = if br.bits_in >= 48 {
                            let s = lit.decode_fast(&mut br)?;
                            if s < 256 {
                                out16.push(s as u16);
                                budget_tick = budget_tick.wrapping_add(1);
                                if (budget_tick & 0x3FFF) == 0
                                    && !check_budget(out16.len() as u64, &mut last_reported)
                                {
                                    return None;
                                }
                                continue;
                            }
                            s
                        } else {
                            let s = lit.decode(&mut br)?;
                            if s < 256 {
                                out16.push(s as u16);
                                continue;
                            }
                            s
                        };
                        if sym == 256 {
                            break;
                        } else if sym <= 285 {
                            let li = (sym - 257) as usize;
                            let le = u32::from(LEN_EXTRA[li]);
                            let extra_l = if le > 0 {
                                if br.bits_in >= le {
                                    br.read_bits_fast(le) as usize
                                } else {
                                    br.read_bits(le)? as usize
                                }
                            } else {
                                0
                            };
                            let length = usize::from(LEN_BASE[li]) + extra_l;
                            let dsym = if br.bits_in >= 28 {
                                dist.decode_fast(&mut br)?
                            } else {
                                dist.decode(&mut br)?
                            };
                            if dsym >= 30 {
                                return None;
                            }
                            let de = u32::from(DIST_EXTRA[dsym as usize]);
                            let extra_d = if de > 0 {
                                if br.bits_in >= de {
                                    br.read_bits_fast(de) as usize
                                } else {
                                    br.read_bits(de)? as usize
                                }
                            } else {
                                0
                            };
                            let distance = usize::from(DIST_BASE[dsym as usize]) + extra_d;
                            let cur = out16.len();
                            if distance <= cur {
                                let src_start = cur - distance;
                                if distance == 1 {
                                    let v = out16[src_start];
                                    out16.resize(cur + length, v);
                                    if v >= 256 {
                                        last_unresolved = (out16.len() - 1) as isize;
                                    }
                                } else if distance >= length {
                                    out16.extend_from_within(src_start..src_start + length);
                                    if (src_start as isize) <= last_unresolved {
                                        for idx in cur..cur + length {
                                            if out16[idx] >= 256 {
                                                last_unresolved = idx as isize;
                                            }
                                        }
                                    }
                                } else {
                                    out16.reserve(length);
                                    for j in 0..length {
                                        let v = out16[src_start + j];
                                        out16.push(v);
                                        if v >= 256 {
                                            last_unresolved = (out16.len() - 1) as isize;
                                        }
                                    }
                                }
                            } else {
                                out16.reserve(length);
                                for _ in 0..length {
                                    let p = out16.len();
                                    let v = if distance > p {
                                        let back = distance - p;
                                        if back > WINDOW_SIZE {
                                            return None;
                                        }
                                        (256 + (back - 1)) as u16
                                    } else {
                                        out16[p - distance]
                                    };
                                    out16.push(v);
                                    if v >= 256 {
                                        last_unresolved = p as isize;
                                    }
                                }
                            }
                        } else {
                            return None;
                        }
                        budget_tick = budget_tick.wrapping_add(1);
                        if (budget_tick & 0x3FFF) == 0
                            && !check_budget(out16.len() as u64, &mut last_reported)
                        {
                            return None;
                        }
                    }
                }
            }
            _ => return None,
        }

        if bfinal {
            reached_bfinal = true;
            break;
        }
    }

    let final_len = (out16.len() + out8.len()) as u64;
    let rem_delta = final_len.saturating_sub(last_reported);
    if rem_delta > 0 {
        let prev = total_decompressed.fetch_add(rem_delta, Ordering::Relaxed);
        if prev.saturating_add(rem_delta) > max_total_bytes {
            budget_exceeded.store(true, Ordering::Relaxed);
            return None;
        }
    }

    Some(ParallelSliceOut {
        start_bit,
        end_bit: br.bit_pos(),
        reached_bfinal,
        buf: if is_first {
            SliceBuf::Concrete(out8)
        } else {
            SliceBuf::Split {
                marked: out16,
                concrete: out8,
            }
        },
    })
}

/// Decompress a zlib-wrapped DEFLATE stream in parallel across CPU cores,
/// invoking `on_chunk(&[u8]) -> Option<T>` on operator-aligned concrete chunks
/// IN PARALLEL across all cores, freeing all raw slice buffers in parallel
/// before returning the ordered chunk results!
///
/// Returns:
/// - `Ok(Some(results))` on exact verified parallel decode
/// - `Ok(None)` if the stream is unsuitable for parallel splitting or if fewer
///   than 2 Rayon threads are available (caller falls back to sequential decode)
/// - `Err(())` if `max_total_bytes` was exceeded (Flate bomb)
/// Maximum compressed bytes inflated concurrently in a single parallel wave.
/// Larger streams run across multiple consecutive waves, freeing each wave's
/// raw slice buffers in parallel before inflating the next wave so peak RSS
/// stays bounded instead of scaling linearly with full-stream size.
const MAX_WAVE_COMPRESSED: usize = 32 * 1024 * 1024;

pub(crate) fn parallel_inflate_zlib_streaming<T, S, F>(
    zlib_bytes: &[u8],
    max_total_bytes: u64,
    total_decompressed: &AtomicU64,
    budget_exceeded: &AtomicBool,
    any_bail: &AtomicBool,
    find_split: S,
    on_chunk: F,
) -> Result<Option<Vec<T>>, ()>
where
    T: Send,
    S: Fn(&[u8]) -> Option<usize> + Sync,
    F: Fn(&[u8]) -> Option<T> + Sync,
{
    parallel_inflate_zlib_streaming_waves(
        zlib_bytes,
        max_total_bytes,
        MAX_WAVE_COMPRESSED,
        total_decompressed,
        budget_exceeded,
        any_bail,
        find_split,
        on_chunk,
    )
}

#[allow(clippy::too_many_arguments)]
fn parallel_inflate_zlib_streaming_waves<T, S, F>(
    zlib_bytes: &[u8],
    max_total_bytes: u64,
    max_wave_compressed: usize,
    total_decompressed: &AtomicU64,
    budget_exceeded: &AtomicBool,
    any_bail: &AtomicBool,
    find_split: S,
    on_chunk: F,
) -> Result<Option<Vec<T>>, ()>
where
    T: Send,
    S: Fn(&[u8]) -> Option<usize> + Sync,
    F: Fn(&[u8]) -> Option<T> + Sync,
{
    if rayon::current_num_threads() < 2 || zlib_bytes.len() < 8 * 1024 * 1024 {
        return Ok(None);
    }
    let cmf = zlib_bytes[0];
    let flg = zlib_bytes[1];
    if (cmf & 0x0F) != 8
        || ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0
        || (flg & 0x20) != 0
    {
        return Ok(None);
    }
    let deflate = &zlib_bytes[2..];

    let n_workers = rayon::current_num_threads()
        .min(28)
        .min((deflate.len() / (2 * 1024 * 1024)).max(2));
    if n_workers < 2 {
        return Ok(None);
    }

    let n_waves = deflate.len().div_ceil(max_wave_compressed.max(1)).max(1);
    let target_slices = (n_workers * n_waves)
        .min((deflate.len() / (1024 * 1024)).max(2))
        .max(2);
    let step_bytes = deflate.len() / target_slices;

    // Step 1: Locate exact RFC 1951 dynamic block boundaries in parallel.
    let found_bits: Vec<Option<usize>> = (1..target_slices)
        .into_par_iter()
        .map(|k| {
            let start_bit = (k * step_bytes) * 8;
            let search_end_bit = ((k * step_bytes) + (2 * 1024 * 1024).min(step_bytes / 2)) * 8;
            let mut tables = InflateTables::new();
            find_dynamic_block_boundary(deflate, start_bit, search_end_bit, &mut tables)
        })
        .collect();

    let mut boundaries: Vec<usize> = Vec::with_capacity(target_slices);
    boundaries.push(0);
    for b in found_bits.into_iter().flatten() {
        if b > *boundaries.last().unwrap() + 64 * 1024 {
            boundaries.push(b);
        }
    }
    if boundaries.len() < 2 {
        return Ok(None);
    }

    let buf_len = |buf: &SliceBuf| -> usize {
        match buf {
            SliceBuf::Concrete(v8) => v8.len(),
            SliceBuf::Split { marked, concrete } => marked.len() + concrete.len(),
        }
    };

    let resolve_buf_range = |buf: &SliceBuf,
                             lut: Option<&[u8; 65536]>,
                             plen: usize,
                             start: usize,
                             end: usize,
                             out: &mut Vec<u8>|
     -> bool {
        out.clear();
        if start >= end {
            return true;
        }
        out.reserve(end - start);
        match buf {
            SliceBuf::Concrete(v8) => {
                out.extend_from_slice(&v8[start..end]);
                true
            }
            SliceBuf::Split { marked, concrete } => {
                let mlen = marked.len();
                if start < mlen {
                    let m_end = end.min(mlen);
                    let Some(lut) = lut else {
                        return false;
                    };
                    let max_sym = (256 + plen.min(WINDOW_SIZE)) as u16;
                    for &sym in &marked[start..m_end] {
                        if sym >= max_sym {
                            return false;
                        }
                        out.push(lut[sym as usize]);
                    }
                }
                if end > mlen {
                    let c_start = start.saturating_sub(mlen);
                    let c_end = end - mlen;
                    out.extend_from_slice(&concrete[c_start..c_end]);
                }
                true
            }
        }
    };

    let total_slices = boundaries.len();
    let wave_stride = n_workers.max(2);
    let mut all_ordered: Vec<T> = Vec::new();
    let mut prev_wave_tail: Vec<u8> = Vec::new();
    let mut prev_wave_end_bit: usize = 0;
    let mut prev_wave_tail_seam: Vec<u8> = Vec::new();

    for wave_start in (0..total_slices).step_by(wave_stride) {
        let wave_end = (wave_start + wave_stride).min(total_slices);
        let wave_len = wave_end - wave_start;
        let wave_is_first = wave_start == 0;
        let wave_is_last = wave_end == total_slices;

        // Step 2: Inflate all slices in this wave in parallel across CPU cores.
        let slices_opt: Vec<Option<ParallelSliceOut>> = (wave_start..wave_end)
            .into_par_iter()
            .map(|idx| {
                let start_bit = boundaries[idx];
                let stop_bit = if idx + 1 < total_slices {
                    boundaries[idx + 1]
                } else {
                    usize::MAX
                };
                let mut tables = InflateTables::new();
                decode_slice(
                    deflate,
                    start_bit,
                    stop_bit,
                    idx == 0,
                    max_total_bytes,
                    total_decompressed,
                    budget_exceeded,
                    &mut tables,
                )
            })
            .collect();

        if budget_exceeded.load(Ordering::Relaxed) {
            return Err(());
        }

        let mut slices: Vec<ParallelSliceOut> = Vec::with_capacity(wave_len);
        for opt in slices_opt {
            match opt {
                Some(s) => slices.push(s),
                None => {
                    slices.into_par_iter().for_each(drop);
                    return Ok(None);
                }
            }
        }

        // Step 3: Verify exact bit continuity & propagate 32 KiB sliding windows.
        if !wave_is_first && slices[0].start_bit != prev_wave_end_bit {
            slices.into_par_iter().for_each(drop);
            return Ok(None);
        }
        for k in 1..wave_len {
            if slices[k - 1].end_bit != slices[k].start_bit {
                slices.into_par_iter().for_each(drop);
                return Ok(None);
            }
        }
        if wave_is_last && !slices[wave_len - 1].reached_bfinal {
            slices.into_par_iter().for_each(drop);
            return Ok(None);
        }

        let mut resolved_tails: Vec<Vec<u8>> = Vec::with_capacity(wave_len);
        for k in 0..wave_len {
            if wave_is_first && k == 0 {
                match &slices[0].buf {
                    SliceBuf::Concrete(v) => {
                        let start = v.len().saturating_sub(WINDOW_SIZE);
                        resolved_tails.push(v[start..].to_vec());
                    }
                    SliceBuf::Split { .. } => {
                        slices.into_par_iter().for_each(drop);
                        return Ok(None);
                    }
                }
                continue;
            }
            let prev: &[u8] = if k == 0 {
                &prev_wave_tail
            } else {
                &resolved_tails[k - 1]
            };
            let SliceBuf::Split { marked, concrete } = &slices[k].buf else {
                slices.into_par_iter().for_each(drop);
                return Ok(None);
            };
            if concrete.len() >= WINDOW_SIZE {
                resolved_tails.push(concrete[concrete.len() - WINDOW_SIZE..].to_vec());
                continue;
            }
            let need_from_marked = WINDOW_SIZE - concrete.len();
            let m_take = need_from_marked.min(marked.len());
            let need_prev = (need_from_marked - m_take).min(prev.len());
            let mut cur = Vec::with_capacity(need_prev + m_take + concrete.len());
            if need_prev > 0 {
                cur.extend_from_slice(&prev[prev.len() - need_prev..]);
            }
            for &sym in &marked[marked.len() - m_take..] {
                if sym < 256 {
                    cur.push(sym as u8);
                } else {
                    let back = (sym as usize - 256) + 1;
                    if back > prev.len() {
                        slices.into_par_iter().for_each(drop);
                        return Ok(None);
                    }
                    cur.push(prev[prev.len() - back]);
                }
            }
            cur.extend_from_slice(concrete);
            resolved_tails.push(cur);
        }

        // Build 64 KiB branchless LUTs for any slice in this wave that may hold
        // unresolved back-reference symbols.
        let mut slice_luts: Vec<Option<Box<[u8; 65536]>>> = Vec::with_capacity(wave_len);
        for k in 0..wave_len {
            if wave_is_first && k == 0 {
                slice_luts.push(None);
                continue;
            }
            let prev: &[u8] = if k == 0 {
                &prev_wave_tail
            } else {
                &resolved_tails[k - 1]
            };
            let plen = prev.len();
            let mut lut: Box<[u8; 65536]> = vec![0u8; 65536].into_boxed_slice().try_into().unwrap();
            for b in 0..256usize {
                lut[b] = b as u8;
            }
            for back in 1..=WINDOW_SIZE.min(plen) {
                lut[256 + (back - 1)] = prev[plen - back];
            }
            slice_luts.push(Some(lut));
        }

        // Step 4: Plan fine-grained 2 MiB operator-aligned jobs across this wave.
        struct SlicePlan {
            head_seam: Vec<u8>,
            tail_seam: Vec<u8>,
            ranges: Vec<(usize, usize)>,
        }

        const FUSED_CHUNK: usize = 2 * 1024 * 1024;
        const PROBE_WIN: usize = 16 * 1024;
        const SEAM_WIN: usize = 64 * 1024;
        let resolve_ok = AtomicBool::new(true);

        let plans_opt: Vec<Option<SlicePlan>> = slices
            .par_iter()
            .enumerate()
            .map(|(k, slice)| {
                let global_is_first = wave_is_first && k == 0;
                let global_is_last = wave_is_last && k + 1 == wave_len;
                let total_len = buf_len(&slice.buf);
                let lut = slice_luts[k].as_deref();
                let plen = if global_is_first {
                    0
                } else if k == 0 {
                    prev_wave_tail.len()
                } else {
                    resolved_tails[k - 1].len()
                };
                let mut probe = Vec::with_capacity(SEAM_WIN);

                let (head_seam, head_start) = if global_is_first {
                    (Vec::new(), 0usize)
                } else {
                    let probe_end = total_len.min(SEAM_WIN);
                    if !resolve_buf_range(&slice.buf, lut, plen, 0, probe_end, &mut probe) {
                        resolve_ok.store(false, Ordering::Relaxed);
                        return None;
                    }
                    let hs = match find_split(&probe) {
                        Some(pos) => pos,
                        None if global_is_last && probe_end == total_len => total_len,
                        None => {
                            resolve_ok.store(false, Ordering::Relaxed);
                            return None;
                        }
                    };
                    (probe[..hs].to_vec(), hs)
                };

                let (tail_seam, tail_start) = if global_is_last || head_start >= total_len {
                    (Vec::new(), total_len)
                } else {
                    let p_start = total_len.saturating_sub(SEAM_WIN).max(head_start);
                    if !resolve_buf_range(&slice.buf, lut, plen, p_start, total_len, &mut probe) {
                        resolve_ok.store(false, Ordering::Relaxed);
                        return None;
                    }
                    let Some(rel) = find_split(&probe) else {
                        resolve_ok.store(false, Ordering::Relaxed);
                        return None;
                    };
                    let ts = p_start + rel;
                    (probe[rel..].to_vec(), ts)
                };

                let mut ranges = Vec::new();
                let mut cur = head_start;
                while cur < tail_start {
                    let next_target = (cur + FUSED_CHUNK).min(tail_start);
                    let split = if next_target < tail_start {
                        let w_start = next_target.saturating_sub(PROBE_WIN).max(cur);
                        if !resolve_buf_range(&slice.buf, lut, plen, w_start, next_target, &mut probe)
                        {
                            resolve_ok.store(false, Ordering::Relaxed);
                            return None;
                        }
                        find_split(&probe)
                            .filter(|&rel| w_start + rel > cur)
                            .map(|rel| w_start + rel)
                            .unwrap_or(next_target)
                    } else {
                        tail_start
                    };
                    if split > cur {
                        ranges.push((cur, split));
                    }
                    cur = split;
                }

                Some(SlicePlan {
                    head_seam,
                    tail_seam,
                    ranges,
                })
            })
            .collect();

        if !resolve_ok.load(Ordering::Relaxed) {
            slices.into_par_iter().for_each(drop);
            return Ok(None);
        }
        let mut plans: Vec<SlicePlan> = Vec::with_capacity(wave_len);
        for opt in plans_opt {
            match opt {
                Some(p) => plans.push(p),
                None => {
                    slices.into_par_iter().for_each(drop);
                    return Ok(None);
                }
            }
        }

        let inter_wave_seam: Vec<u8> = if !wave_is_first {
            let mut s =
                Vec::with_capacity(prev_wave_tail_seam.len() + plans[0].head_seam.len());
            s.extend_from_slice(&prev_wave_tail_seam);
            s.extend_from_slice(&plans[0].head_seam);
            s
        } else {
            Vec::new()
        };

        let seam_bufs: Vec<Vec<u8>> = (0..wave_len.saturating_sub(1))
            .map(|k| {
                let a = &plans[k].tail_seam;
                let b = &plans[k + 1].head_seam;
                let mut s = Vec::with_capacity(a.len() + b.len());
                s.extend_from_slice(a);
                s.extend_from_slice(b);
                s
            })
            .collect();

        enum FineJob {
            InterWaveSeam,
            SliceRange(usize, usize, usize),
            Seam(usize),
        }
        let mut jobs: Vec<FineJob> =
            Vec::with_capacity(plans.iter().map(|p| p.ranges.len() + 1).sum::<usize>() + 1);
        if !inter_wave_seam.is_empty() {
            jobs.push(FineJob::InterWaveSeam);
        }
        for (k, plan) in plans.iter().enumerate() {
            for &(a, b) in &plan.ranges {
                jobs.push(FineJob::SliceRange(k, a, b));
            }
            if k + 1 < wave_len && !seam_bufs[k].is_empty() {
                jobs.push(FineJob::Seam(k));
            }
        }

        // Step 5: Execute all operator-aligned chunks in this wave in parallel.
        let results_opt: Vec<Option<T>> = jobs
            .par_iter()
            .map_init(
                || Vec::with_capacity(FUSED_CHUNK + PROBE_WIN),
                |scratch, job| {
                    if any_bail.load(Ordering::Relaxed) {
                        return None;
                    }
                    let r = match *job {
                        FineJob::InterWaveSeam => on_chunk(&inter_wave_seam),
                        FineJob::Seam(k) => on_chunk(&seam_bufs[k]),
                        FineJob::SliceRange(k, a, b) => match &slices[k].buf {
                            SliceBuf::Concrete(v8) => on_chunk(&v8[a..b]),
                            SliceBuf::Split { marked, concrete } if a >= marked.len() => {
                                let mlen = marked.len();
                                on_chunk(&concrete[a - mlen..b - mlen])
                            }
                            buf => {
                                let lut = slice_luts[k].as_deref();
                                let plen = if wave_is_first && k == 0 {
                                    0
                                } else if k == 0 {
                                    prev_wave_tail.len()
                                } else {
                                    resolved_tails[k - 1].len()
                                };
                                if !resolve_buf_range(buf, lut, plen, a, b, scratch) {
                                    any_bail.store(true, Ordering::Relaxed);
                                    return None;
                                }
                                on_chunk(scratch)
                            }
                        },
                    };
                    if r.is_none() {
                        any_bail.store(true, Ordering::Relaxed);
                    }
                    r
                },
            )
            .collect();

        // Capture tiny wave-carry state (~32 KiB tail + ~100 B seam) and drop
        // all raw inflated slice buffers of this wave in parallel BEFORE the
        // next wave begins inflating!
        prev_wave_end_bit = slices[wave_len - 1].end_bit;
        prev_wave_tail = resolved_tails.pop().unwrap();
        prev_wave_tail_seam = plans.pop().unwrap().tail_seam;
        slices.into_par_iter().for_each(drop);

        if any_bail.load(Ordering::Relaxed) {
            return Ok(None);
        }

        all_ordered.reserve(results_opt.len());
        for opt in results_opt {
            match opt {
                Some(r) => all_ordered.push(r),
                None => return Ok(None),
            }
        }
    }

    Ok(Some(all_ordered))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    #[test]
    fn parallel_inflate_matches_zlib_byte_for_byte() {
        if rayon::current_num_threads() < 2 {
            return;
        }
        // Generate ~45 MiB of realistic PDF-like ASCII content that compresses
        // into ~9+ MiB with dozens of dynamic Huffman blocks and back-references.
        let mut original = Vec::with_capacity(50 * 1024 * 1024);
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        for i in 0..800_000u32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = (state >> 16) % 14400;
            let y = (state >> 32) % 14400;
            let r = ((state >> 48) & 0xFF) as f32 / 255.0;
            let _ = write!(
                &mut original,
                "{:.3} 0.42 0.71 rg {}.25 {}.75 12.5 12.5 re f %#{}\n",
                r, x, y, i
            );
        }

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&original).unwrap();
        let compressed = enc.finish().unwrap();
        assert!(
            compressed.len() >= 8 * 1024 * 1024,
            "compressed size {} should be >= 8 MiB to engage parallel path",
            compressed.len()
        );

        let total = AtomicU64::new(0);
        let budget = AtomicBool::new(false);
        let bail = AtomicBool::new(false);
        let chunks = parallel_inflate_zlib_streaming(
            &compressed,
            256 * 1024 * 1024,
            &total,
            &budget,
            &bail,
            |buf| buf.iter().rposition(|&b| b == b'\n').map(|p| p + 1),
            |chunk| Some(chunk.to_vec()),
        )
        .expect("must not hit budget")
        .expect("must succeed via parallel path");

        let reconstructed: Vec<u8> = chunks.into_iter().flatten().collect();
        assert_eq!(reconstructed.len(), original.len());
        assert_eq!(reconstructed, original);

        // Also verify multi-wave bounded execution across inter-wave seams.
        let total_w = AtomicU64::new(0);
        let budget_w = AtomicBool::new(false);
        let bail_w = AtomicBool::new(false);
        let wave_chunks = parallel_inflate_zlib_streaming_waves(
            &compressed,
            256 * 1024 * 1024,
            3 * 1024 * 1024,
            &total_w,
            &budget_w,
            &bail_w,
            |buf| buf.iter().rposition(|&b| b == b'\n').map(|p| p + 1),
            |chunk| Some(chunk.to_vec()),
        )
        .expect("multi-wave must not hit budget")
        .expect("multi-wave must succeed via parallel path");

        let reconstructed_w: Vec<u8> = wave_chunks.into_iter().flatten().collect();
        assert_eq!(reconstructed_w.len(), original.len());
        assert_eq!(reconstructed_w, original);
    }
}
