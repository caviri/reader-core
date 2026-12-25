# reader-core

PDFs should be dead by now. We have computers to make interactive experiences. Fuck PDFs. Buy zines.

`reader-core` is a pure-Rust PDF rendering engine and darkroom WebAssembly desk with no C toolchains.

![reader-core darkroom 2D grid displaying Whole Earth Catalog behind the translucent 1-bit Bayer dithered top bar](docs/reader.png)

## Usage

### Run the WebAssembly Demo

Build the optional WebAssembly package and serve `demo/` from any static HTTP server:

```bash
wasm-pack build --target web --out-dir demo/pkg --release --features wasm --locked
cp docs/Adobe-KR-LICENSE.txt docs/DejaVu-LICENSE.txt demo/pkg/
python3 -m http.server -d demo 8088
```

Then open `http://localhost:8088`, drop any PDF onto the page, or open the bundled *Whole Earth Catalog (1971)* specimen.

![reader-core 1-bit dithered controls manual showing mouse, keyboard, and touch interactions](docs/help-menu.png)

**Controls**

- **Click / double-click a page** (or **tap** on phones) to jump into single or double-page spread view — click or tap again to return to the 2D grid anchored to the exact point under your cursor.
- **Left drag** (or **1-finger drag**) to pan freely across the desk.
- **Hold right-click + wheel**, **`Ctrl` + wheel**, **double right-click** (persistent smooth zoom), **hold middle-click** (peek zoom while pressed), or **2-finger pinch** to zoom smoothly at the cursor.
- **`←` / `→` / `Space`** to turn slides, **`G` / `P` / `T` / `N`** for Grid, Paired spreads, Text select, and Paper/Darkroom theme, and **`?`** to open the controls manual anytime.

### Use as a Rust Library

```toml
[dependencies]
reader-core = { git = "https://github.com/caviri/reader-core" }
```

```rust
use reader_core::{EngineDoc, Result};

fn main() -> Result<()> {
    let mut doc = EngineDoc::open("book.pdf")?;
    println!("{} pages, PDF {:?}", doc.page_count(), doc.pdf_version());
    let count = doc.page_count().min(5);
    let mut session = doc.session();
    for i in 0..count {
        let label = session.page_label(i)?;
        let page = session.render_fit(i, 1600)?;
        println!("{label} ({} × {} pixels)", page.width, page.height);
    }
    Ok(())
}
```

Use `EngineDoc::from_bytes(bytes)` for an owned buffer on either target. Page indices start at zero. `page_size` returns rotated dimensions in points and `render_fit` returns RGBA8 with the longer edge in pixels. Keep a session across page turns to reuse rendering resources. Native files larger than 128 MiB use the streaming reader first.

For maps or plans with zoom-dependent layers, call `doc.set_layer_zoom(1.75)?` before borrowing a session. This means 175% viewer magnification. Raster density is independent. The default is 1.0.

For unembedded CJK fonts, load a local face with `reader_core::CjkFont::new(font_bytes, 0)?` and keep the returned document with `let mut doc = doc.with_cjk_font(&font);`. The second argument selects a face in a collection. The library never downloads fonts.

On native targets, `let mut doc = doc.with_system_fonts();` draws fonts that a PDF names but does not carry with the installed face of that very name, such as Arial or Impact. The result then depends on the computer. The command line adapter uses it. The library does not unless you ask.

The default `unicode-fallback` feature adds offline shaping for generated form text, vertical alternates for supplied faces and missing glyphs from six bundled DejaVu faces. The reader loads each compressed face on first use. For CJK text, supply a font with the required regional coverage. Set `default-features = false` for a smaller build with reduced font support.

### Use the WebAssembly API

After initializing the web package, open a `Uint8Array` with `new WasmDoc(bytes)`. The optional local font has the same ownership rules as in Rust.

```js
import init, { CjkFont, WasmDoc } from "./pkg/reader_core.js";
await init();

function openDocument(bytes, fontBytes) {
    if (!fontBytes) return new WasmDoc(bytes);
    const font = new CjkFont(fontBytes, 0);
    try {
        return WasmDoc.openWithCjkFont(bytes, font);
    } finally {
        font.free();
    }
}

const doc = openDocument(pdfBytes, localFontBytes);
try {
    doc.setLayerZoom(1.75);
    const edge = 1600;
    const lines = JSON.parse(doc.pageTextAtSize(0, edge));
    console.log(doc.pdfVersion(), doc.pageLabel(0), lines);
    const page = doc.renderPage(0, edge);
    try {
        const rgba = page.takeData();
        console.log(page.width, page.height, rgba.byteLength);
    } finally {
        page.free();
    }
} finally {
    doc.free();
}
```

For a selection overlay, pass the same page index and edge to `pageTextAtSize` and `renderPage`. Each line has `text` and a rectangle (`x`, `y`, `w`, `h`) normalized to the rendered page, with the origin at the top left. This keeps fixed-size annotations aligned as the page scales. Use `pageText(index)` for a size-independent text query.

The web bindings clamp the requested edge to 32–6400 px and limit the output to 32 million pixels. Always use the returned dimensions. `takeData()` transfers the pixels once. See [ISO 32000 coverage, resource limits and remaining gaps](docs/iso-compatibility.md).

### Check It Against `hayro`

Every accelerated path replaces `hayro::render` for the pages it takes. `difftest` renders the same pages both ways and says which renderer drew each one, how long each took, and where the two pictures disagree:

```bash
cargo run --release --example difftest -- --side 1000 --pages 5 path/to/pdfs
```

By default, it exits with status 1 when more than 5% of a page's pixels differ by over 48 levels in any channel, or if the engine refuses a file that `hayro` opens. Use `--fail-over` to set the percentage. Some differences are intentional, including generated appearances and calibrated colors. Check them against the document's semantics. Run `cargo test --locked --all-features` for synthetic controls and regression cases.

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).

Redistributions must also include applicable third-party notices for the [Adobe-KR mapping data](docs/Adobe-KR-LICENSE.txt) and, with the default features, [DejaVu fonts](docs/DejaVu-LICENSE.txt).
