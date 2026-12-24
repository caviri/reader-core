//! Ship the unmodified DejaVu programs as independent compressed blocks.
//! The reader inflates only the faces actually used by a document.
#![forbid(unsafe_code)]

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "unicode-fallback")]
    pack_fonts().expect("compress bundled fonts");
}

#[cfg(feature = "unicode-fallback")]
fn pack_fonts() -> std::io::Result<()> {
    use brotli::enc::BrotliEncoderParams;
    use std::io::BufWriter;

    let dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let params = BrotliEncoderParams {
        quality: 6,
        lgwin: 20,
        ..Default::default()
    };
    for (name, mut bytes) in [
        ("sans", dejavu::sans::regular()),
        ("sans-bold", dejavu::sans::bold()),
        ("serif", dejavu::serif::regular()),
        ("serif-bold", dejavu::serif::bold()),
        ("mono", dejavu::sans_mono::regular()),
        ("mono-bold", dejavu::sans_mono::bold()),
    ] {
        let file = std::fs::File::create(dir.join(format!("{name}.br")))?;
        let mut out = BufWriter::new(file);
        brotli::BrotliCompress(&mut bytes, &mut out, &params)?;
        std::io::Write::flush(&mut out)?;
    }
    Ok(())
}
