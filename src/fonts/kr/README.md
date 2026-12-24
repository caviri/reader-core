# Adobe-KR-9 CMaps

The four `.br` files contain Adobe's original CMap resources. Brotli
compression preserves all headers and copyright notices. To reproduce each
file, obtain the linked source as raw bytes, verify its Git blob ID and
compress it with Brotli quality 11. No network access is needed at build
time or when opening a document.

| Source | Uncompressed Git blob ID |
| --- | --- |
| [UniAKR-UTF16-H](https://github.com/adobe-type-tools/cmap-resources/blob/f5cf3bca7fdfeaceb77aa82847e974f2306c20b4/Adobe-KR-9/CMap/UniAKR-UTF16-H) | `7f0904446ce2b16855e08f8bfe5752470923550e` |
| [UniAKR-UTF32-H](https://github.com/adobe-type-tools/cmap-resources/blob/f5cf3bca7fdfeaceb77aa82847e974f2306c20b4/Adobe-KR-9/CMap/UniAKR-UTF32-H) | `82b117b4f1846a88dc2cbb0364b8f5f643a53d4f` |
| [UniAKR-UTF8-H](https://github.com/adobe-type-tools/cmap-resources/blob/f5cf3bca7fdfeaceb77aa82847e974f2306c20b4/Adobe-KR-9/CMap/UniAKR-UTF8-H) | `0853d1182d2302b1b8a1f890ecff0a716de9df09` |
| [Adobe-KR-UCS2](https://github.com/adobe-type-tools/mapping-resources-pdf/blob/2dd5e53fb74a01718b9dfd448a0d1cce6fff2aa5/pdf2unicode/Adobe-KR-UCS2) | `05698686f0ec900ffa67c89349548dca0dc63fa5` |

See the [redistribution notices](../../../docs/Adobe-KR-LICENSE.txt).
