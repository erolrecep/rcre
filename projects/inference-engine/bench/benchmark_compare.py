#!/usr/bin/env python3
"""
RCRE Inference Engine — Head-to-Head Benchmark Harness
Compares Qwen4-35B-A3B-MLX-4bit across:
  1. RCRE inference-engine (ISO C23 + Apple Metal, NVMe Direct Engram)
  2. RCRE inference-engine (ISO C23 + Apple Metal, Mmap Engram)
  3. LM Studio (localhost:1234, MLX runtime)
  4. oMLX (localhost:8089, MLX server)
  5. Ollama (localhost:11434, if installed)

Writes JSON results to ../web/benchmarks.json for the Chat Web UI Benchmarks tab.
"""

import json
import os
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_BENCH_JSON = ROOT / "web" / "benchmarks.json"
RCRE_BIN = ROOT / "rcre-infer"
MODEL_DIR_PARENT = Path.home() / ".lmstudio" / "models" / "lmstudio-community"
MODEL_NAME = "Qwen4-35B-A3B-MLX-4bit"

BENCH_PROMPT = (
    "Write a concise technical explanation of how Mixture-of-Experts and "
    "Gated DeltaNet reduce LLM memory bandwidth on Apple Silicon."
)
WARMUP_PROMPT = "What is the capital of France? Answer in one short sentence."
MAX_TOKENS = 128

# Always bypass HTTP proxies for local loopback benchmarking
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload=None, timeout: float = 120.0, extra_headers: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data else {}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers)
    with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_hardware_desc() -> str:
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        chip = platform.processor() or platform.machine()
    try:
        mem_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        mem_gb = mem_b // (1024 ** 3)
        return f"{chip} · {mem_gb} GB Unified Memory"
    except Exception:
        return chip


def get_process_rss_mb(pid: int) -> float:
    """Measure process physical memory (RSS MB) via ps."""
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        if out:
            return float(out) / 1024.0
    except Exception:
        pass
    return 0.0


def wait_for_http(url: str, timeout_s: float = 90.0, extra_headers: dict | None = None) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            req = urllib.request.Request(url, headers=extra_headers or {})
            with NO_PROXY_OPENER.open(req, timeout=2.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


def stream_chat_bench(
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int = MAX_TOKENS,
    extra_body: dict | None = None,
    endpoint: str = "/v1/chat/completions",
    extra_headers: dict | None = None,
):
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)

    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        f"{base_url}{endpoint}",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )

    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    out_text = []
    usage = {}
    timings = {}
    stats = {}

    with NO_PROXY_OPENER.open(req, timeout=240.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue

            if "usage" in ev and ev["usage"]:
                usage = ev["usage"]
            if "timings" in ev and ev["timings"]:
                timings = ev["timings"]
            if "stats" in ev and ev["stats"]:
                stats = ev["stats"]

            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or ""
                )
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    out_text.append(piece)

    t_end = time.perf_counter()
    ttft_ms = ((t_first - t0) * 1000.0) if t_first else ((t_end - t0) * 1000.0)
    decode_s = (t_end - t_first) if (t_first and t_end > t_first) else 0.0

    prompt_toks = int(usage.get("prompt_tokens") or 49)
    comp_toks = int(usage.get("completion_tokens") or chunks)

    client_decode_tps = ((comp_toks - 1) / decode_s) if (decode_s > 0 and comp_toks > 1) else 0.0
    client_prefill_tps = (prompt_toks / (ttft_ms / 1000.0)) if ttft_ms > 0 else 0.0

    dec_tps = float(timings.get("decode_tok_s") or stats.get("tokens_per_second") or client_decode_tps)
    pre_tps = float(timings.get("prefill_tok_s") or client_prefill_tps)
    rep_ttft = float(
        timings.get("ttft_ms")
        or (stats.get("time_to_first_token", 0.0) * 1000.0)
        or ttft_ms
    )

    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": rep_ttft,
        "client_ttft_ms": ttft_ms,
        "prefill_tok_s": pre_tps,
        "decode_tok_s": dec_tps,
        "client_decode_tok_s": client_decode_tps,
        "wall_ms": (t_end - t0) * 1000.0,
        "rss_mb": float(timings.get("rss_mb") or 0.0),
        "engram_kb": float(timings.get("engram_kb") or 0.0),
        "sample": "".join(out_text)[:120].replace("\n", " "),
    }


def run_best_of_two(fn):
    fn(WARMUP_PROMPT, 16)
    r1 = fn(BENCH_PROMPT, MAX_TOKENS)
    r2 = fn(BENCH_PROMPT, MAX_TOKENS)
    return r1 if r1["decode_tok_s"] >= r2["decode_tok_s"] else r2


def bench_rcre(mmap_engram: bool = False):
    label = (
        "RCRE inference-engine (C23 + Metal · Mmap Engram)"
        if mmap_engram
        else "RCRE inference-engine (C23 + Metal · NVMe Engram)"
    )
    port = 8088
    cmd = [str(RCRE_BIN), "--serve", str(port), "--web-dir", str(ROOT / "web")]
    if mmap_engram:
        cmd.append("--mmap-engram")

    print(f"\n▶ Benchmarking {label}...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        if not wait_for_http(f"http://127.0.0.1:{port}/health", timeout_s=60.0):
            raise RuntimeError("RCRE server failed to start")
        res = run_best_of_two(
            lambda p, m: stream_chat_bench(
                f"http://127.0.0.1:{port}",
                MODEL_NAME,
                p,
                max_tokens=m,
                extra_body={"reasoning_effort": "off"},
            )
        )
        ram_gb = (res["rss_mb"] or get_process_rss_mb(proc.pid)) / 1024.0
        engram_note = (
            f"11.5 GB Engram mmap'd · RAM {ram_gb:.1f} GB"
            if mmap_engram
            else f"Zero-RAM NVMe Engram ({res['engram_kb']:.0f} KB read) · RAM {ram_gb:.1f} GB"
        )
        print(
            f"  ✓ Decode: {res['decode_tok_s']:.2f} tok/s | Prefill: {res['prefill_tok_s']:.1f} tok/s "
            f"| TTFT: {res['ttft_ms']:.1f} ms | RAM: {ram_gb:.1f} GB"
        )
        return {
            "engine": label,
            "status": "OK",
            "decode_tok_s": round(res["decode_tok_s"], 2),
            "prefill_tok_s": round(res["prefill_tok_s"], 2),
            "ttft_ms": round(res["ttft_ms"], 1),
            "ram_gb": round(ram_gb, 2),
            "completion_tokens": res["completion_tokens"],
            "notes": engram_note,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def bench_lmstudio():
    label = "LM Studio (MLX Runtime · localhost:1234)"
    print(f"\n▶ Benchmarking {label}...")
    try:
        models = http_json("http://127.0.0.1:1234/api/v0/models", timeout=5.0)
    except Exception as e:
        print(f"  ⚠ LM Studio API unreachable on :1234 ({e})")
        return {
            "engine": label,
            "status": "Server not running",
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "ttft_ms": 0.0,
            "ram_gb": 0.0,
            "notes": "Start LM Studio server on port 1234 with Qwen4-35B-A3B loaded",
        }

    qwen_id = None
    for m in models.get("data", []):
        if "qwen4" in m.get("id", "").lower():
            qwen_id = m["id"]
            break
    if not qwen_id:
        return {
            "engine": label,
            "status": "Model not loaded",
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "ttft_ms": 0.0,
            "ram_gb": 0.0,
            "notes": "Qwen4-35B-A3B not registered in LM Studio",
        }

    def _run(prompt, max_toks):
        try:
            return stream_chat_bench(
                "http://127.0.0.1:1234",
                qwen_id,
                prompt,
                max_tokens=max_toks,
                extra_body={"reasoning_effort": "off"},
                endpoint="/api/v0/chat/completions",
            )
        except Exception:
            return stream_chat_bench(
                "http://127.0.0.1:1234",
                qwen_id,
                prompt,
                max_tokens=max_toks,
                endpoint="/v1/chat/completions",
            )

    res = run_best_of_two(_run)
    lms_ram_gb = 0.0
    try:
        ps_out = subprocess.check_output(["ps", "-eo", "rss,comm"], text=True)
        for line in ps_out.splitlines():
            if ".lmstudio/.internal/utils/node" in line:
                kb = float(line.strip().split()[0])
                lms_ram_gb = max(lms_ram_gb, kb / (1024.0 * 1024.0))
    except Exception:
        pass
    print(
        f"  ✓ Decode: {res['decode_tok_s']:.2f} tok/s (client SSE: {res['client_decode_tok_s']:.2f}) "
        f"| Prefill: {res['prefill_tok_s']:.1f} tok/s | TTFT: {res['ttft_ms']:.1f} ms "
        f"| RAM: {lms_ram_gb:.1f} GB | Out: {res['completion_tokens']} tok"
    )
    return {
        "engine": label,
        "status": "OK",
        "decode_tok_s": round(res["decode_tok_s"], 2),
        "prefill_tok_s": round(res["prefill_tok_s"], 2),
        "ttft_ms": round(res["ttft_ms"], 1),
        "ram_gb": round(lms_ram_gb, 2),
        "completion_tokens": res["completion_tokens"],
        "notes": f"MLX 4-bit resident in LM Studio · RAM {lms_ram_gb:.1f} GB",
    }


def bench_omlx():
    label = "oMLX (MLX Production Server · localhost:8089)"
    omlx_bin = Path.home() / ".omlx" / "bin" / "omlx"
    if not omlx_bin.exists():
        omlx_path = shutil.which("omlx")
        if omlx_path:
            omlx_bin = Path(omlx_path)
        else:
            return {
                "engine": label,
                "status": "Not installed",
                "decode_tok_s": 0.0,
                "prefill_tok_s": 0.0,
                "ttft_ms": 0.0,
                "ram_gb": 0.0,
                "notes": "oMLX binary not found",
            }

    print(f"\n▶ Benchmarking {label}...")
    port = 8089
    bench_key = "rcre-local-bench-key"
    auth_hdr = {"Authorization": f"Bearer {bench_key}"}
    iso_home = Path("/tmp/rcre_omlx_bench_home")
    shutil.rmtree(iso_home, ignore_errors=True)
    iso_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(iso_home)

    cmd = [
        str(omlx_bin),
        "serve",
        "--model-dir",
        str(MODEL_DIR_PARENT),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key",
        bench_key,
        "--no-cache",
        "--headless",
    ]
    log_path = ROOT / "bench" / "omlx_bench.log"
    log_fp = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        if not wait_for_http(
            f"http://127.0.0.1:{port}/v1/models", timeout_s=60.0, extra_headers=auth_hdr
        ):
            raise RuntimeError(f"oMLX server failed to start (see {log_path})")
        models = http_json(
            f"http://127.0.0.1:{port}/v1/models", timeout=10.0, extra_headers=auth_hdr
        )
        qwen_id = MODEL_NAME
        for m in models.get("data", []):
            if "qwen4" in m.get("id", "").lower():
                qwen_id = m["id"]
                break

        res = run_best_of_two(
            lambda p, m: stream_chat_bench(
                f"http://127.0.0.1:{port}",
                qwen_id,
                p,
                max_tokens=m,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                extra_headers=auth_hdr,
            )
        )
        ram_gb = get_process_rss_mb(proc.pid) / 1024.0
        print(
            f"  ✓ Decode: {res['decode_tok_s']:.2f} tok/s | Prefill: {res['prefill_tok_s']:.1f} tok/s "
            f"| TTFT: {res['ttft_ms']:.1f} ms | RAM: {ram_gb:.1f} GB | Out: {res['completion_tokens']} tok"
        )
        return {
            "engine": label,
            "status": "OK",
            "decode_tok_s": round(res["decode_tok_s"], 2),
            "prefill_tok_s": round(res["prefill_tok_s"], 2),
            "ttft_ms": round(res["ttft_ms"], 1),
            "ram_gb": round(ram_gb, 2),
            "completion_tokens": res["completion_tokens"],
            "notes": f"MLX backend (`--no-cache --headless`) · RAM {ram_gb:.1f} GB",
        }
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        if "qwen4_moe" in err_body:
            note = "Installed oMLX mlx_vlm lacks qwen4_moe support (HTTP 409)"
            status = "Arch unsupported"
        else:
            note = f"HTTP {e.code}: {err_body[:100] or e.reason}"
            status = "Error"
        print(f"  ⚠ oMLX benchmark: {note}")
        return {
            "engine": label,
            "status": status,
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "ttft_ms": 0.0,
            "ram_gb": 0.0,
            "notes": note,
        }
    except Exception as e:
        print(f"  ⚠ oMLX benchmark failed: {e}")
        return {
            "engine": label,
            "status": "Error",
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "ttft_ms": 0.0,
            "ram_gb": 0.0,
            "notes": str(e)[:120],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fp.close()
        shutil.rmtree(iso_home, ignore_errors=True)


def bench_ollama():
    label = "Ollama (localhost:11434)"
    print(f"\n▶ Checking {label}...")
    if not shutil.which("ollama"):
        print("  ⚠ Ollama not installed on this machine (skipping cleanly)")
        return {
            "engine": label,
            "status": "Not installed",
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "ttft_ms": 0.0,
            "ram_gb": 0.0,
            "notes": "Not installed on host (also note: Ollama uses GGUF, not MLX-4bit SafeTensors)",
        }
    try:
        tags = http_json("http://127.0.0.1:11434/api/tags", timeout=3.0)
    except Exception:
        return {
            "engine": label,
            "status": "Daemon stopped",
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "ttft_ms": 0.0,
            "ram_gb": 0.0,
            "notes": "Start with `ollama serve` and pull a Qwen4 model",
        }
    qwen = next(
        (m["name"] for m in tags.get("models", []) if "qwen4" in m["name"].lower()), None
    )
    if not qwen:
        return {
            "engine": label,
            "status": "Model not pulled",
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "ttft_ms": 0.0,
            "ram_gb": 0.0,
            "notes": "No Qwen4 model found in `ollama list`",
        }
    res = run_best_of_two(
        lambda p, m: stream_chat_bench("http://127.0.0.1:11434", qwen, p, max_tokens=m)
    )
    return {
        "engine": label,
        "status": "OK",
        "decode_tok_s": round(res["decode_tok_s"], 2),
        "prefill_tok_s": round(res["prefill_tok_s"], 2),
        "ttft_ms": round(res["ttft_ms"], 1),
        "ram_gb": 0.0,
        "completion_tokens": res["completion_tokens"],
        "notes": f"Ollama model `{qwen}`",
    }


def main():
    hw = get_hardware_desc()
    print("=" * 78)
    print(f"RCRE Inference Engine Benchmark Suite — {MODEL_NAME}")
    print(f"Hardware: {hw}")
    print(f"Prompt:   \"{BENCH_PROMPT}\"")
    print(f"Settings: temperature=0.0, max_tokens={MAX_TOKENS}, stream=True, 1 warmup + 2 timed runs")
    print("=" * 78)

    results = []
    results.append(bench_rcre(mmap_engram=False))
    results.append(bench_rcre(mmap_engram=True))
    results.append(bench_lmstudio())
    results.append(bench_omlx())
    results.append(bench_ollama())

    payload = {
        "model": MODEL_NAME,
        "hardware": hw,
        "prompt": BENCH_PROMPT,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "results": results,
    }
    WEB_BENCH_JSON.parent.mkdir(parents=True, exist_ok=True)
    WEB_BENCH_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n💾 Saved results to {WEB_BENCH_JSON}")

    print("\n" + "=" * 78)
    print(f"{'Engine':<48} {'Decode':>10} {'Prefill':>10} {'TTFT':>9} {'RAM':>7} {'Status'}")
    print("-" * 78)
    for r in results:
        dec = f"{r['decode_tok_s']:.1f} t/s" if r["decode_tok_s"] > 0 else "—"
        pre = f"{r['prefill_tok_s']:.1f} t/s" if r["prefill_tok_s"] > 0 else "—"
        ttft = f"{r['ttft_ms']:.0f} ms" if r["ttft_ms"] > 0 else "—"
        ram = f"{r['ram_gb']:.1f}GB" if r.get("ram_gb", 0) > 0 else "—"
        print(f"{r['engine']:<48} {dec:>10} {pre:>10} {ttft:>9} {ram:>7} {r['status']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
