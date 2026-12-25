//! `reader-core` — `pdf-arena` benchmark CLI adapter.
//!
//! Protocol (`pdf-arena/medir/adaptadores/comun.h`):
//!
//! ```text
//! reader-core <FILE.pdf> <SIDE_PX> <PREFIX> <PAGE> [PAGE...]
//! ```
//!
//! Emits one JSON line per step (`motor`, `abrir`, `pagina`) on stdout and
//! writes `<PREFIX>_p<N>.ppm` (P6 binary RGB) outside the timed region.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use reader_core::EngineDoc;

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn emit(line: String) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

fn emit_error(step: &str, n: usize, msg: &str) {
    let num = if n > 0 {
        format!(",\"n\":{n}")
    } else {
        String::new()
    };
    emit(format!(
        "{{\"paso\":\"{step}\"{num},\"error\":{}}}",
        json_str(msg)
    ));
}

fn write_ppm(prefix: &str, n: usize, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let mut f = BufWriter::new(File::create(format!("{prefix}_p{n}.ppm"))?);
    write!(f, "P6\n{w} {h}\n255\n")?;
    let mut row = Vec::with_capacity(w as usize * 3);
    for y in 0..h as usize {
        row.clear();
        for px in rgba[y * w as usize * 4..(y + 1) * w as usize * 4].chunks_exact(4) {
            row.extend_from_slice(&px[..3]);
        }
        f.write_all(&row)?;
    }
    f.flush()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!(
            "usage: {} <FILE.pdf> <SIDE_PX> <PREFIX> <PAGE> [PAGE...]",
            args[0]
        );
        std::process::exit(2);
    }
    let path = &args[1];
    let side: u32 = match args[2].parse() {
        Ok(l) if l > 0 && l <= 16384 => l,
        _ => {
            eprintln!("reader-core: SIDE_PX must be 1..=16384");
            std::process::exit(2);
        }
    };
    let prefix = &args[3];
    let version = option_env!("READER_CORE_COMMIT").unwrap_or(env!("CARGO_PKG_VERSION"));

    emit(format!(
        "{{\"paso\":\"motor\",\"nombre\":\"reader-core\",\"version\":{}}}",
        json_str(version)
    ));

    let t_open = Instant::now();
    let mut doc = match EngineDoc::open(Path::new(path)) {
        Ok(d) => d.with_system_fonts(),
        Err(e) => {
            emit_error("abrir", 0, &e.to_string());
            std::process::exit(1);
        }
    };
    let pages = doc.page_count();
    emit(format!(
        "{{\"paso\":\"abrir\",\"s\":{:.6},\"paginas\":{pages}}}",
        t_open.elapsed().as_secs_f64()
    ));

    let mut errors = 0usize;
    let mut session = doc.session();
    for arg in &args[4..] {
        let n: usize = arg.parse().unwrap_or(0);
        if n < 1 || n > pages {
            emit_error("pagina", n, "page out of range");
            errors += 1;
            continue;
        }
        let t_page = Instant::now();
        let (wpt, hpt) = match session.page_size(n - 1) {
            Ok(s) => s,
            Err(e) => {
                emit_error("pagina", n, &e.to_string());
                errors += 1;
                continue;
            }
        };
        let raster = match session.render_fit(n - 1, side) {
            Ok(r) => r,
            Err(e) => {
                emit_error("pagina", n, &e.to_string());
                errors += 1;
                continue;
            }
        };
        let elapsed = t_page.elapsed().as_secs_f64();
        if let Err(e) = write_ppm(prefix, n, raster.width, raster.height, &raster.rgba) {
            emit_error("pagina", n, &format!("ppm write failed: {e}"));
            errors += 1;
            continue;
        }
        emit(format!(
            "{{\"paso\":\"pagina\",\"n\":{n},\"s\":{elapsed:.6},\"pt\":[{wpt:.3},{hpt:.3}],\"px\":[{},{}]}}",
            raster.width, raster.height
        ));
    }

    std::process::exit(if errors > 0 { 1 } else { 0 });
}
