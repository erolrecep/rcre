# RCRE-Magick (`rcre-magick`)

Zero-dependency ISO C23 image processing engine, GraphicsMagick-flavored CLI, strip-streaming DAG executor, and **55.3 KB gzipped** WebAssembly SIMD128 browser studio built natively on **RCRE v2.7.0**.

> **Full Guide, Architecture, Benchmarks & Recipes:** See [**`../../rcre-magick-guideline.md`**](../../rcre-magick-guideline.md).
> **Problem-Solving Tutorial (8 Domains):** See [**`TUTORIAL.md`**](TUTORIAL.md).
> **Mini 6-Output GUI + C23 Tutorial App:** See [**`tutorial_app/`**](tutorial_app/).

## Quick Commands

```bash
make all             # Zero-dep native CLI -> bin/rcre-magick
make delegates       # With +libpng +libjpeg +libtiff +libwebp -> bin/rcre-magick-full
make test            # 11/11 unit tests + 8/8 GraphicsMagick 1.3.x conformance PSNR gates
make test-delegates  # 11/11 unit tests incl. 16-bit LZW TIFF & WebP round-trips
make san             # ASan + UBSan clean (0 leaks, 0 UB)
make bench           # 4K in-process kernel throughput + streaming vs eager comparison
make wasm            # Build web/rcre_magick.js + web/rcre_magick.wasm (55.3 KB gzip)
```

## Launch Browser Studio

```bash
python3 -m http.server 8080 --directory web
# Open http://localhost:8080/index.html
```
