# RCRE-Magick Tutorial App — Multi-Output Photo Pack Studio

A minimal, complete tutorial project demonstrating **one photo in → six distinct processed outputs out** using the **exact same C23 `rcre-magick` engine** in both:

1. **Interactive Browser GUI (`gui/`):** Powered by **`../../web/rcre_magick.wasm` (55.3 KB gzip, SIMD128)** — drag and drop any photo, tweak parameters live, inspect outputs side-by-side in a Before/After zoom modal, and download individual or all 6 PNGs without uploading anything to a server.
2. **Native ISO C23 App (`photo_pack.c`):** Uses `rcre_magick.h` + `RCRE_ThreadPool` directly to produce all 6 PNGs **plus** a combined 3×2 `00_contact_sheet.png` via `rm_op_montage()`.

## The 6 Generated Outputs

| # | Output | Engine Feature Demonstrated |
| :-: | :--- | :--- |
| 1 | `01_web_thumb_lanczos.png` | GM-exact continuous resampling (`Lanczos` / `Mitchell` / `Catrom` / `Triangle` / `Point` / `Sinc`) |
| 2 | `02_vivid_stream_grade.png` | Fused **Strip-Streaming DAG** (`modulate` → `gamma` → `contrast` → `3×3 SIMD sharpen`) |
| 3 | `03_editorial_bw_sharp.png` | BT.709 grayscale conversion + `3×3` RGBA-in-register SIMD sharpen |
| 4 | `04_emeans_palette_16.png` | Optimal $k$-color palette quantization via **RCRE `e-means`** + Floyd-Steinberg dither |
| 5 | `05_stylized_edges.png` | `3×3` SIMD Edge Detect / Emboss / O(r) Morphology Close |
| 6 | `06_retro_dither.png` | Serpentine Floyd-Steinberg halftone error diffusion |

## Run the Browser GUI

```bash
make gui
# Open http://localhost:8090/tutorial_app/gui/
```

Inside [`gui/app.js`](gui/app.js), the WASM interop follows 5 minimal steps:
1. Initialize the module: `const Mod = await createRCREMagick(); Mod._rm_wasm_init();`
2. Allocate input buffer in WASM linear memory: `const ptr = Mod._rm_wasm_alloc(rgba.length);`
3. Copy pixels from Canvas `ImageData`: `Mod.HEAPU8.set(rgba, ptr); Mod._rm_wasm_load_rgba8(ptr, w, h);`
4. Run any C23 op (`_rm_wasm_resize`, `_rm_wasm_run_pipeline`, `_rm_wasm_palette`, `_rm_wasm_dither`, …).
5. Read back the processed RGBA pointer into a `<canvas>` with `new ImageData(view.slice(), ow, oh)`.

## Run the Native C23 Companion App

```bash
make native        # Build bin/photo_pack (0 warnings)
make run-native    # Generate out_demo/00_contact_sheet.png + 01..06_*.png
make san           # Verify under AddressSanitizer + UBSan (0 leaks, 0 UB)

# Or run on your own photo:
./bin/photo_pack /path/to/photo.png my_pack/ -j 0
```

See [`../TUTORIAL.md`](../TUTORIAL.md) for the full 8-domain guide.
