/**
 * RCRE Text-to-Image Web Worker (WASM SIMD128)
 *
 * Runs 100% client-side inside a dedicated Worker so the main browser UI thread
 * remains 60fps responsive while streaming every DDIM denoising step live to <canvas>.
 */

/* global importScripts, createRCRET2I */

let wasmMod = null;
let loadedTierId = null;
let currentTierMeta = null;
let currentVocab = null;
let currentMaxTokens = 16;
let cancelToken = 0;

function encodePrompt(prompt, vocab, maxTokens) {
  const out = new Uint32Array(maxTokens);
  const words = (prompt || '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  const matched = [];
  const unknown = [];
  let pos = 0;
  for (const w of words) {
    if (Object.prototype.hasOwnProperty.call(vocab, w)) {
      if (pos < maxTokens) {
        out[pos++] = vocab[w];
      }
      matched.push(w);
    } else {
      unknown.push(w);
    }
  }
  return { ids: out, matched, unknown };
}

async function fetchWithProgress(url, label, basePct, spanPct) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
  const total = Number(resp.headers.get('content-length') || 0);
  if (!resp.body || !total) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    self.postMessage({ type: 'progress', label, pct: Math.round(basePct + spanPct), bytes: buf.byteLength });
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const pct = Math.min(100, Math.round(basePct + (received / total) * spanPct));
    self.postMessage({ type: 'progress', label, pct, bytes: received, total });
  }
  const merged = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  return merged;
}

async function ensureWasm() {
  if (wasmMod) return wasmMod;
  self.postMessage({ type: 'progress', label: 'Initializing rcre_t2i.wasm (SIMD128)...', pct: 5 });
  importScripts('./rcre_t2i.js');
  wasmMod = await createRCRET2I({
    locateFile: (path) => `./${path}`,
  });
  const rc = wasmMod._t2i_init();
  if (rc !== 0) throw new Error(`t2i_init failed (${rc})`);
  return wasmMod;
}

function loadRgq1IntoWasm(mod, bytes, loaderFn) {
  const ptr = mod._t2i_alloc_buf(bytes.byteLength);
  if (!ptr) throw new Error('WASM OOM allocating RGQ1 staging buffer');
  try {
    mod.HEAPU8.set(bytes, ptr);
    const rc = loaderFn(ptr, bytes.byteLength);
    if (rc !== 0) throw new Error(`RGQ1 load failed (rc=${rc})`);
  } finally {
    mod._t2i_free_buf(ptr);
  }
}

async function loadTier(tierId, tierMeta, schedSteps, baseUrl) {
  const mod = await ensureWasm();
  if (loadedTierId === tierId) {
    self.postMessage({
      type: 'tier_ready',
      tierId,
      params: mod._t2i_get_param_count(),
      simd: mod._t2i_is_wasm_simd() === 1,
      outW: mod._t2i_get_out_width(),
      outH: mod._t2i_get_out_height(),
      latW: mod._t2i_get_latent_width(),
      latH: mod._t2i_get_latent_height(),
    });
    return;
  }

  const dc = tierMeta.dit_cfg;
  const useVae = tierMeta.kind === 'latent_dit' ? 1 : 0;
  const vc = tierMeta.vae_cfg || { height: 0, width: 0, base_channels: 0, latent_channels: 0, latent_scale: 1.0 };

  const rcCfg = mod._t2i_configure(
    dc.in_channels, dc.height, dc.width, dc.patch_size,
    dc.embed_dim, dc.num_heads, dc.num_layers, dc.mlp_dim,
    dc.vocab_size, dc.max_tokens, schedSteps,
    useVae, vc.height, vc.width, vc.base_channels, vc.latent_channels, vc.latent_scale
  );
  if (rcCfg !== 0) throw new Error(`t2i_configure failed (${rcCfg})`);

  let totalBytes = 0;
  if (useVae) {
    const vaeBytes = await fetchWithProgress(`${baseUrl}/${tierMeta.vae_file}`, 'Downloading SpatialVAE (RGQ1 Q8_0)...', 10, 20);
    totalBytes += vaeBytes.byteLength;
    loadRgq1IntoWasm(mod, vaeBytes, (p, n) => mod._t2i_load_vae_rgq1(p, n));

    const ditBytes = await fetchWithProgress(`${baseUrl}/${tierMeta.dit_file}`, 'Downloading Latent TextDiT (RGQ1 Q8_0)...', 30, 65);
    totalBytes += ditBytes.byteLength;
    loadRgq1IntoWasm(mod, ditBytes, (p, n) => mod._t2i_load_dit_rgq1(p, n));
  } else {
    const ditBytes = await fetchWithProgress(`${baseUrl}/${tierMeta.dit_file}`, 'Downloading TextDiT weights (RGQ1 Q8_0)...', 10, 85);
    totalBytes += ditBytes.byteLength;
    loadRgq1IntoWasm(mod, ditBytes, (p, n) => mod._t2i_load_dit_rgq1(p, n));
  }

  loadedTierId = tierId;
  currentTierMeta = tierMeta;
  currentVocab = tierMeta.vocab;
  currentMaxTokens = dc.max_tokens;

  self.postMessage({
    type: 'tier_ready',
    tierId,
    params: mod._t2i_get_param_count(),
    weightBytes: totalBytes,
    simd: mod._t2i_is_wasm_simd() === 1,
    outW: mod._t2i_get_out_width(),
    outH: mod._t2i_get_out_height(),
    latW: mod._t2i_get_latent_width(),
    latH: mod._t2i_get_latent_height(),
  });
}

function copyWasmRgba(mod, ptr, w, h) {
  const len = w * h * 4;
  const copy = new Uint8ClampedArray(len);
  copy.set(mod.HEAPU8.subarray(ptr, ptr + len));
  return copy;
}

async function generate(req) {
  const myToken = ++cancelToken;
  const mod = await ensureWasm();
  if (!loadedTierId || !currentTierMeta) {
    throw new Error('Model tier not loaded yet');
  }

  const { ids, matched, unknown } = encodePrompt(req.prompt, currentVocab, currentMaxTokens);
  const tokPtr = mod._t2i_alloc_buf(ids.byteLength);
  if (!tokPtr) throw new Error('WASM OOM allocating token buffer');
  let beginRc = -1;
  try {
    mod.HEAPU32.set(ids, tokPtr >>> 2);
    beginRc = mod._t2i_begin(
      tokPtr,
      ids.length,
      req.steps,
      req.guidance,
      req.eta || 0.0,
      currentTierMeta.clip_limit || 1.0,
      req.seed >>> 0
    );
  } finally {
    mod._t2i_free_buf(tokPtr);
  }
  if (beginRc !== 0) throw new Error(`t2i_begin failed (${beginRc})`);

  const outW = mod._t2i_get_out_width();
  const outH = mod._t2i_get_out_height();
  const latW = mod._t2i_get_latent_width();
  const latH = mod._t2i_get_latent_height();

  const postFrame = (stepIdx, totalSteps, stepMs, totalMs, done) => {
    const rgba = copyWasmRgba(mod, mod._t2i_get_rgba_ptr(), outW, outH);
    const transfers = [rgba.buffer];
    let latent = null;
    if (latW > 0 && latH > 0) {
      latent = copyWasmRgba(mod, mod._t2i_get_latent_rgba_ptr(), latW, latH);
      transfers.push(latent.buffer);
    }
    self.postMessage(
      {
        type: done ? 'done' : 'frame',
        step: stepIdx,
        totalSteps,
        stepMs,
        totalMs,
        outW,
        outH,
        rgba,
        latW,
        latH,
        latent,
        matched,
        unknown,
      },
      transfers
    );
  };

  // Emit initial Gaussian noise frame (step 0)
  postFrame(0, req.steps, 0, 0, false);

  const tStart = performance.now();
  for (let s = 1; s <= req.steps; s++) {
    if (myToken !== cancelToken) return; // superseded by newer request
    const t0 = performance.now();
    const rem = mod._t2i_step();
    const stepMs = performance.now() - t0;
    if (rem < 0) throw new Error(`t2i_step failed (${rem})`);
    const totalMs = performance.now() - tStart;
    postFrame(s, req.steps, stepMs, totalMs, rem === 0 || s === req.steps);
    if (rem === 0) break;
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'load_tier') {
      await loadTier(msg.tierId, msg.tierMeta, msg.schedSteps || 200, msg.baseUrl);
    } else if (msg.type === 'generate') {
      await generate(msg);
    } else if (msg.type === 'cancel') {
      cancelToken++;
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err && err.message ? err.message : String(err) });
  }
};
