//! Font bytes come exclusively from the build's trusted assets. These
//! independent lazy faces are shared between all document handles.
use harfrust::Font;
use std::sync::LazyLock;

fn load(mut data: &[u8]) -> Option<Font> {
    let mut bytes = Vec::new();
    brotli_decompressor::BrotliDecompress(&mut data, &mut bytes).ok()?;
    Font::new(bytes, 0)
}

macro_rules! face {
    ($name:ident, $file:literal) => {
        pub(crate) static $name: LazyLock<Option<Font>> =
            LazyLock::new(|| load(include_bytes!(concat!(env!("OUT_DIR"), "/", $file, ".br"))));
    };
}

face!(SANS, "sans");
face!(BOLD, "sans-bold");
face!(SERIF, "serif");
face!(SERIF_BOLD, "serif-bold");
face!(MONO, "mono");
face!(MONO_BOLD, "mono-bold");
