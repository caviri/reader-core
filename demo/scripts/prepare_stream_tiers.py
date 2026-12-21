"""Extract viewport-first, zoom-adaptive streaming tiers directly from an Ultimate
ISO 32000-1 PDF (`whole-earth-1968-ultimate.pdf`) for GitHub Pages / static hosting:
  - `thumbs.bin`   : contiguous packed 512px /Thumb JPEGs (~2.94 MiB -> downloaded BEFORE opening Grid!)
  - `med/pNN.jpg`  : 1400px medium-resolution pages (~12 MiB total -> streamed on-demand for medium zoom)
  - `hi/pNN.jpg`   : full 350 DPI pages (~190 MiB total -> streamed on-demand for deep zoom)
  - `ocr.json`     : positioned normalized text lines so text selection works immediately while streaming!
  - `manifest.json`: page sizes, total PDF bytes, and tier URLs/offsets.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import sys
import time
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

MED_MAX_EDGE = 1440
MED_QUALITY = 82
HI_QUALITY = 86


def render_page_tiers(args: tuple[int, str, Path, Path]) -> tuple[int, list[dict], int, int]:
    idx, pdf_path, med_dir, hi_dir = args
    doc = fitz.open(pdf_path)
    page = doc[idx]

    # Reconstruct full 350 DPI scan directly from the page's embedded 1024x1024 tiles (or render at 350 DPI)
    pix = page.get_pixmap(dpi=350, alpha=False)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w, h = im.size

    # Full 350 DPI on-demand high-res JPEG
    hi_path = hi_dir / f"p{idx:02d}.jpg"
    im.save(hi_path, format="JPEG", quality=HI_QUALITY, subsampling=2, optimize=True, progressive=True)

    # Medium 1440px on-demand JPEG
    scale = min(1.0, MED_MAX_EDGE / max(w, h))
    mw, mh = max(1, round(w * scale)), max(1, round(h * scale))
    med_im = im.resize((mw, mh), Image.Resampling.LANCZOS)
    med_path = med_dir / f"p{idx:02d}.jpg"
    med_im.save(med_path, format="JPEG", quality=MED_QUALITY, subsampling=2, optimize=True, progressive=True)

    # Extract normalized [0..1] text lines matching WasmDoc::pageText schema
    pw, ph = page.rect.width, page.rect.height
    lines_out = []
    if pw > 0 and ph > 0:
        d = page.get_text("dict")
        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                if not text:
                    continue
                x0, y0, x1, y1 = line["bbox"]
                lines_out.append(
                    {
                        "text": text,
                        "x": round(x0 / pw, 5),
                        "y": round(y0 / ph, 5),
                        "w": round((x1 - x0) / pw, 5),
                        "h": round((y1 - y0) / ph, 5),
                    }
                )

    doc.close()
    return idx, lines_out, med_path.stat().st_size, hi_path.stat().st_size


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: prepare_stream_tiers.py <input.pdf> <out_dir>", file=sys.stderr)
        sys.exit(2)

    pdf_path = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    med_dir = out_dir / "med"
    hi_dir = out_dir / "hi"
    med_dir.mkdir(parents=True, exist_ok=True)
    hi_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    doc = fitz.open(str(pdf_path))
    n_pages = len(doc)
    sizes = []
    thumb_slices = []
    thumb_buf = bytearray()

    for i, page in enumerate(doc):
        sizes.append([round(page.rect.width, 2), round(page.rect.height, 2)])
        tk, tv = doc.xref_get_key(page.xref, "Thumb")
        if tk == "xref":
            tx = int(tv.split()[0])
            jpeg = doc.xref_stream_raw(tx)
        else:
            pix = page.get_pixmap(dpi=72, alpha=False)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            b = io.BytesIO()
            im.save(b, format="JPEG", quality=82, subsampling=2, optimize=True)
            jpeg = b.getvalue()
        off = len(thumb_buf)
        thumb_buf.extend(jpeg)
        thumb_slices.append([off, len(jpeg)])
    doc.close()

    thumbs_bin = out_dir / "thumbs.bin"
    thumbs_bin.write_bytes(bytes(thumb_buf))

    ocr_pages: list[list[dict]] = [[] for _ in range(n_pages)]
    med_bytes = 0
    hi_bytes = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [(i, str(pdf_path), med_dir, hi_dir) for i in range(n_pages)]
        for idx, lines, m_sz, h_sz in pool.map(render_page_tiers, tasks):
            ocr_pages[idx] = lines
            med_bytes += m_sz
            hi_bytes += h_sz

    ocr_path = out_dir / "ocr.json"
    ocr_path.write_text(json.dumps(ocr_pages, separators=(",", ":")), encoding="utf-8")

    manifest = {
        "version": 3,
        "pdfSize": pdf_path.stat().st_size,
        "pageCount": n_pages,
        "sizes": sizes,
        "thumbsUrl": "./samples/wec68-stream/thumbs.bin",
        "thumbsTotalBytes": len(thumb_buf),
        "thumbs": thumb_slices,
        "medUrlTemplate": "./samples/wec68-stream/med/p{page2}.jpg",
        "medMaxEdge": MED_MAX_EDGE,
        "hiUrlTemplate": "./samples/wec68-stream/hi/p{page2}.jpg",
        "hiMaxEdge": 4863,
        "ocrUrl": "./samples/wec68-stream/ocr.json",
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

    print(
        f"Prepared {n_pages} streaming pages in {time.time() - t0:.1f}s:\n"
        f"  thumbs.bin : {len(thumb_buf)/1024/1024:.2f} MiB\n"
        f"  med/*.jpg  : {med_bytes/1024/1024:.2f} MiB (avg {med_bytes/n_pages/1024:.0f} KiB/page)\n"
        f"  hi/*.jpg   : {hi_bytes/1024/1024:.2f} MiB (avg {hi_bytes/n_pages/1024:.0f} KiB/page)\n"
        f"  ocr.json   : {ocr_path.stat().st_size/1024:.0f} KiB"
    )


if __name__ == "__main__":
    main()
