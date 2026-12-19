/**
 * app.js — RCRE-Magick Multi-Output Photo Pack Studio (Tutorial Walkthrough)
 *
 * Demonstrates the 5-step WebAssembly SIMD128 interop loop with rcre_magick.wasm:
 *   Step 1: Initialize module via createRCREMagick()
 *   Step 2: Allocate RGBA input bytes via Mod._rm_wasm_alloc()
 *   Step 3: Upload Canvas ImageData into WASM via Mod.HEAPU8.set() + _rm_wasm_load_rgba8()
 *   Step 4: Run any C23 operator (resize, strip-stream pipeline, e-means, dither, ...)
 *   Step 5: Read processed pixels back from _rm_wasm_get_rgba_ptr() into a <canvas>
 */
(() => {
  'use strict';

  const OUTPUT_NAMES = [
    '01_web_thumb.png',
    '02_vivid_stream_grade.png',
    '03_editorial_bw_sharp.png',
    '04_emeans_palette.png',
    '05_stylized_filter.png',
    '06_retro_dither.png',
  ];
  const OUTPUT_TITLES = [
    '1. Web Thumbnail (GM 50% Continuous Resize)',
    '2. Vivid Color Grade (Fused Strip-Stream DAG)',
    '3. Editorial B&W (Grayscale + 3×3 SIMD Sharpen)',
    '4. Optimal Palette Poster (RCRE e-Means + FS Dither)',
    '5. Stylized Filter (3×3 SIMD Conv / Morphology)',
    '6. Retro Halftone Print (Serpentine Floyd-Steinberg)',
  ];

  let Mod = null;
  let sourceRGBA = null;
  let sourceW = 0;
  let sourceH = 0;

  const srcCanvas = document.getElementById('srcCanvas');
  const srcCtx = srcCanvas.getContext('2d');
  const outCanvases = Array.from({ length: 6 }, (_, i) => document.getElementById(`out${i}`));
  const outMeta = Array.from({ length: 6 }, (_, i) => document.getElementById(`meta${i}`));

  /** Step 2 & 3 helper: copy JS Uint8ClampedArray into WASM linear memory as active src. */
  function uploadSourceToWasm() {
    const ptr = Mod._rm_wasm_alloc(sourceRGBA.length);
    Mod.HEAPU8.set(sourceRGBA, ptr);
    const rc = Mod._rm_wasm_load_rgba8(ptr, sourceW, sourceH);
    Mod._rm_wasm_free(ptr);
    if (rc !== 0) throw new Error(`_rm_wasm_load_rgba8 failed: ${rc}`);
  }

  /** Step 5 helper: read processed RGBA buffer back into the card's <canvas>. */
  function renderSlot(slot, labelOverride) {
    const w = Mod._rm_wasm_get_width();
    const h = Mod._rm_wasm_get_height();
    const ptr = Mod._rm_wasm_get_rgba_ptr();
    const ms = Mod._rm_wasm_get_last_ms();
    const canvas = outCanvases[slot];
    canvas.width = w;
    canvas.height = h;
    const view = new Uint8ClampedArray(Mod.HEAPU8.buffer, ptr, w * h * 4);
    canvas.getContext('2d').putImageData(new ImageData(view.slice(), w, h), 0, 0);
    const mp = (w * h) / 1e6;
    const mps = ms > 0.001 ? `${(mp / (ms * 1e-3)).toFixed(1)} MP/s` : '—';
    outMeta[slot].innerHTML = `<strong>${w}×${h}</strong> · ${ms.toFixed(2)} ms · ${mps}${labelOverride ? ` · ${labelOverride}` : ''}`;
    return ms;
  }

  /** Step 4: execute all 6 distinct outputs sequentially against the loaded photo. */
  function runAllSixOutputs() {
    if (!Mod || !sourceRGBA) return;
    const t0 = performance.now();

    const filterId = +document.getElementById('selFilter').value;
    const bright = +document.getElementById('sBright').value;
    const sat = +document.getElementById('sSat').value;
    const gamma = +document.getElementById('sGamma').value;
    const palK = +document.getElementById('sPalK').value;
    const styleMode = document.getElementById('selStyle').value;
    const ditherLv = +document.getElementById('sDither').value;

    // Load original photo once into WASM src slot
    uploadSourceToWasm();

    // Output 1: 50% GM-exact continuous resize
    const tw = Math.max(16, Math.round(sourceW * 0.5));
    const th = Math.max(16, Math.round(sourceH * 0.5));
    Mod._rm_wasm_resize(tw, th, filterId);
    renderSlot(0);

    // Output 2: Vivid Color Grade via fused strip-streaming DAG pipeline
    Mod._rm_wasm_run_pipeline(bright, sat, 100.0, gamma, 0.0, 1);
    renderSlot(1);

    // Output 3: Editorial B&W (Grayscale -> commit -> 3x3 SIMD Sharpen)
    Mod._rm_wasm_grayscale();
    Mod._rm_wasm_commit_dst_as_src();
    const grayMs = Mod._rm_wasm_get_last_ms();
    Mod._rm_wasm_convolve3x3(0);
    renderSlot(2, `+${grayMs.toFixed(1)}ms gray`);

    // Restore original photo before outputs 4, 5, and 6
    uploadSourceToWasm();

    // Output 4: Optimal k-color palette via RCRE e-means + Floyd-Steinberg dither
    Mod._rm_wasm_palette(palK, 1);
    renderSlot(3, `k=${palK}`);

    // Output 5: Stylized filter (Edge Detect / Emboss / Morphology Close)
    if (styleMode === 'edge') Mod._rm_wasm_convolve3x3(2);
    else if (styleMode === 'emboss') Mod._rm_wasm_convolve3x3(1);
    else Mod._rm_wasm_morphology(3, 2);
    renderSlot(4);

    // Output 6: Serpentine Floyd-Steinberg halftone dither
    Mod._rm_wasm_dither(ditherLv);
    renderSlot(5, `${ditherLv} lv/ch`);

    const totalMs = performance.now() - t0;
    document.getElementById('mTotalMs').textContent = `${totalMs.toFixed(1)} ms`;
  }

  /** Set a new source RGBA buffer, update thumbnail preview, and trigger all 6 outputs. */
  function loadPhotoBuffer(rgba, w, h) {
    sourceRGBA = new Uint8ClampedArray(rgba);
    sourceW = w;
    sourceH = h;
    srcCanvas.width = w;
    srcCanvas.height = h;
    srcCtx.putImageData(new ImageData(sourceRGBA, w, h), 0, 0);
    document.getElementById('mSrcDims').textContent = `${w}×${h} (${((w * h) / 1e6).toFixed(2)} MP)`;
    runAllSixOutputs();
  }

  /** Built-in colorful sunset + zone-plate + checkerboard demo scene (matching photo_pack.c). */
  function generateDemoPhoto() {
    const w = 640, h = 426;
    const d = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const u = x / w, v = y / h;
        const dx = x - w * 0.5, dy = y - h * 0.45;
        const dist = Math.hypot(dx, dy);
        const maxR = Math.min(w, h) * 0.36;

        let r = 0.08 + 0.85 * (1 - v) * (0.4 + 0.6 * u);
        let g = 0.14 + 0.45 * (1 - Math.abs(v - 0.52) * 2);
        let b = 0.32 + 0.58 * v;

        if (dist < maxR * 0.55) {
          const norm = dist / (maxR * 0.55);
          const ring = 0.5 + 0.5 * Math.cos(norm * norm * 24.0);
          r = 0.98;
          g = 0.55 + 0.40 * ring;
          b = 0.12 + 0.35 * ring;
        }
        const ridge = 0.62 + 0.08 * Math.sin(u * 13.0) + 0.04 * Math.cos(u * 29.0);
        if (v > ridge && v < 0.78) {
          const shade = 0.12 + 0.18 * (v - ridge) * 4.0;
          r = shade * 0.85; g = shade * 1.10; b = shade * 1.65;
        }
        if (x < w / 6 && y > h - h / 4) {
          const on = (((x / 12) | 0) + ((y / 12) | 0)) & 1;
          r = g = b = on ? 0.95 : 0.08;
        }
        const i = (y * w + x) * 4;
        d[i] = Math.min(255, Math.max(0, Math.round(r * 255)));
        d[i + 1] = Math.min(255, Math.max(0, Math.round(g * 255)));
        d[i + 2] = Math.min(255, Math.max(0, Math.round(b * 255)));
        d[i + 3] = 255;
      }
    }
    loadPhotoBuffer(d, w, h);
  }

  /** Read a user-selected image File via HTMLImageElement -> Canvas ImageData (capped at 1280px). */
  function loadImageFile(file) {
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const maxDim = 1024;
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      const w = Math.max(16, Math.round(img.width * scale));
      const h = Math.max(16, Math.round(img.height * scale));
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      const ctx = c.getContext('2d');
      ctx.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      loadPhotoBuffer(ctx.getImageData(0, 0, w, h).data, w, h);
    };
    img.src = url;
  }

  function downloadCanvas(canvas, filename) {
    const a = document.createElement('a');
    a.download = filename;
    a.href = canvas.toDataURL('image/png');
    a.click();
  }

  /** Before/After Comparison Modal */
  const modalBackdrop = document.getElementById('modalBackdrop');
  const modalOut = document.getElementById('modalOut');
  const modalOrig = document.getElementById('modalOrig');
  const modalSplit = document.getElementById('modalSplit');

  function openModal(slot) {
    const target = outCanvases[slot];
    if (!target.width || !sourceRGBA) return;
    document.getElementById('modalTitle').textContent = OUTPUT_TITLES[slot];
    modalOut.width = target.width;
    modalOut.height = target.height;
    modalOut.getContext('2d').drawImage(target, 0, 0);

    modalOrig.width = sourceW;
    modalOrig.height = sourceH;
    modalOrig.getContext('2d').drawImage(srcCanvas, 0, 0);

    modalSplit.value = 50;
    modalOrig.style.clipPath = 'inset(0 50% 0 0)';
    modalBackdrop.classList.add('open');
  }

  modalSplit.addEventListener('input', () => {
    modalOrig.style.clipPath = `inset(0 ${100 - modalSplit.value}% 0 0)`;
  });
  document.getElementById('modalClose').onclick = () => modalBackdrop.classList.remove('open');
  modalBackdrop.addEventListener('click', (e) => {
    if (e.target === modalBackdrop) modalBackdrop.classList.remove('open');
  });

  // Wire slider readouts
  const bindVal = (id, vid, fmt) => {
    const el = document.getElementById(id);
    const out = document.getElementById(vid);
    el.addEventListener('input', () => { out.textContent = fmt ? fmt(el.value) : el.value; });
  };
  bindVal('sBright', 'vBright');
  bindVal('sSat', 'vSat');
  bindVal('sGamma', 'vGamma', (v) => Number(v).toFixed(2));
  bindVal('sPalK', 'vPalK');
  bindVal('sDither', 'vDither');

  // Wire buttons & drag-and-drop
  const fileInput = document.getElementById('fileInput');
  const dropzone = document.getElementById('dropzone');
  document.getElementById('btnPick').onclick = () => fileInput.click();
  dropzone.onclick = () => fileInput.click();
  fileInput.onchange = (e) => loadImageFile(e.target.files[0]);
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('drag'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag');
    loadImageFile(e.dataTransfer.files[0]);
  });

  document.getElementById('btnDemo').onclick = generateDemoPhoto;
  document.getElementById('btnRunAll').onclick = runAllSixOutputs;
  document.getElementById('btnDownloadAll').onclick = () => {
    outCanvases.forEach((c, i) => setTimeout(() => downloadCanvas(c, OUTPUT_NAMES[i]), i * 160));
  };
  document.querySelectorAll('[data-dl]').forEach((btn) => {
    btn.onclick = (e) => {
      e.stopPropagation();
      const idx = +btn.dataset.dl;
      downloadCanvas(outCanvases[idx], OUTPUT_NAMES[idx]);
    };
  });
  document.querySelectorAll('.out-card .canvas-box').forEach((box) => {
    box.onclick = () => openModal(+box.closest('.out-card').dataset.slot);
  });

  /** Step 1: Boot WASM SIMD128 module and immediately process the demo photo. */
  createRCREMagick().then((instance) => {
    Mod = instance;
    Mod._rm_wasm_init();
    const isSimd = Mod._rm_wasm_is_simd() === 1;
    const badge = document.getElementById('simdBadge');
    badge.textContent = isSimd ? 'WASM SIMD128 Active' : 'Scalar WASM';
    badge.classList.add('ok');
    document.getElementById('mRuntime').textContent = isSimd
      ? 'rcre_magick.wasm (55.3 KB gzip · SIMD128)'
      : 'rcre_magick.wasm (Scalar)';
    generateDemoPhoto();
  }).catch((err) => {
    document.getElementById('simdBadge').textContent = 'WASM Load Failed';
    document.getElementById('mRuntime').textContent = String(err);
    console.error(err);
  });
})();
