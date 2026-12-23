#!/usr/bin/env python3
"""Lightweight regression checker for RCRE multi-architecture benchmarks.

Pure stdlib Python 3. Validates bench_regression JSON output against CI absolute
floors (--floors) and/or a recorded reference baseline (--baseline), emitting a
Markdown summary table (and optionally appending to GITHUB_STEP_SUMMARY).
"""

import argparse
import json
import os
import sys


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check RCRE benchmark results for regressions.")
    parser.add_argument("--current", required=True, help="Path to current bench_regression JSON.")
    parser.add_argument("--floors", help="Path to CI floors JSON keyed by host.profile_key.")
    parser.add_argument("--baseline", help="Path to baseline bench_regression JSON.")
    parser.add_argument("--max-regression-pct", type=float, default=15.0,
                        help="Max allowed median latency regression %% vs baseline (default: 15.0).")
    parser.add_argument("--max-p99-regression-pct", type=float, default=30.0,
                        help="Max allowed p99 latency regression %% vs baseline (default: 30.0).")
    parser.add_argument("--summary-out", help="Optional path to write Markdown summary table.")
    args = parser.parse_args()

    if not args.floors and not args.baseline:
        parser.error("At least one of --floors or --baseline must be provided.")

    current = load_json(args.current)
    host = current.get("host", {})
    cur_benches = current.get("benchmarks", {})
    profile_key = host.get("profile_key", "generic_scalar")

    floor_profile = None
    selected_profile_name = profile_key
    if args.floors:
        floors = load_json(args.floors)
        if profile_key in floors:
            floor_profile = floors[profile_key]
        elif "generic_scalar" in floors:
            floor_profile = floors["generic_scalar"]
            selected_profile_name = "generic_scalar"
        else:
            print(f"ERROR: No floor profile for '{profile_key}' or 'generic_scalar' in {args.floors}",
                  file=sys.stderr)
            return 1

    base_benches = None
    if args.baseline:
        baseline = load_json(args.baseline)
        base_benches = baseline.get("benchmarks", {})

    # Preserve order from current, then append any missing expected keys.
    names = list(cur_benches.keys())
    if floor_profile:
        for k in floor_profile.keys():
            if k not in names:
                names.append(k)
    if base_benches:
        for k in base_benches.keys():
            if k not in names:
                names.append(k)

    lines = []
    lines.append(f"### RCRE Benchmark Regression Check (`{host.get('os', '?')}/{host.get('arch', '?')}`, "
                 f"`{host.get('backend', '?')}`, profile `{selected_profile_name}`)")
    lines.append("")
    lines.append(f"CPU: `{host.get('cpu', 'unknown')}` | Compiler: `{host.get('compiler', 'unknown')}` | "
                 f"Cores: `{host.get('logical_cores', '?')}` | Samples: `{host.get('samples', '?')}`")
    lines.append("")
    lines.append("| Benchmark | Median (ms) | p99 (ms) | p99/med | Throughput | Floor/Baseline | Status |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :--- | :--- |")

    failures = []
    warnings = []

    for name in names:
        cur = cur_benches.get(name)
        if cur is None:
            failures.append(f"{name}: missing from current results")
            lines.append(f"| `{name}` | — | — | — | — | missing | FAIL |")
            continue

        med = float(cur["median_ms"])
        p99 = float(cur["p99_ms"])
        tput = float(cur["throughput"])
        unit = cur.get("unit", "")
        ratio = (p99 / med) if med > 0.0 else 0.0

        ref_parts = []
        status = "PASS"
        reasons = []

        if floor_profile and name in floor_profile:
            spec = floor_profile[name]
            if "min_throughput" in spec:
                min_t = float(spec["min_throughput"])
                ref_parts.append(f">={min_t:.2f} {unit}")
                if tput < min_t:
                    status = "FAIL"
                    reasons.append(f"throughput {tput:.2f} < floor {min_t:.2f} {unit}")
            if "max_median_ms" in spec:
                max_m = float(spec["max_median_ms"])
                ref_parts.append(f"med<={max_m:.3f}ms")
                if med > max_m:
                    status = "FAIL"
                    reasons.append(f"median {med:.3f}ms > floor {max_m:.3f}ms")
            if "max_p99_ms" in spec:
                max_p = float(spec["max_p99_ms"])
                ref_parts.append(f"p99<={max_p:.3f}ms")
                if p99 > max_p:
                    status = "FAIL"
                    reasons.append(f"p99 {p99:.3f}ms > floor {max_p:.3f}ms")
            if "warn_p99_ratio" in spec:
                warn_r = float(spec["warn_p99_ratio"])
                if med > 0.0 and ratio > warn_r:
                    if status == "PASS":
                        status = "WARN"
                    warnings.append(f"{name}: p99/median ratio {ratio:.2f}x > {warn_r:.2f}x")

        if base_benches and name in base_benches:
            b = base_benches[name]
            b_med = float(b["median_ms"])
            b_p99 = float(b["p99_ms"])
            med_pct = ((med - b_med) / b_med * 100.0) if b_med > 0.0 else 0.0
            p99_pct = ((p99 - b_p99) / b_p99 * 100.0) if b_p99 > 0.0 else 0.0
            ref_parts.append(f"base {b_med:.3f}/{b_p99:.3f}ms ({med_pct:+.1f}%/{p99_pct:+.1f}%)")
            if b_med > 0.0 and med_pct > args.max_regression_pct:
                status = "FAIL"
                reasons.append(f"median regressed {med_pct:+.1f}% > +{args.max_regression_pct:.1f}%")
            if b_p99 > 0.0 and p99_pct > args.max_p99_regression_pct:
                status = "FAIL"
                reasons.append(f"p99 regressed {p99_pct:+.1f}% > +{args.max_p99_regression_pct:.1f}%")

        if status == "FAIL":
            failures.extend([f"{name}: {r}" for r in reasons])

        ref_str = "; ".join(ref_parts) if ref_parts else "—"
        lines.append(
            f"| `{name}` | {med:.3f} | {p99:.3f} | {ratio:.2f}x | {tput:.2f} {unit} | {ref_str} | {status} |"
        )

    lines.append("")
    if warnings:
        lines.append("Warnings:")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")
    if failures:
        lines.append("Failures:")
        for f in failures:
            lines.append(f"- {f}")
        lines.append("")
        lines.append(f"**Result: FAIL** ({len(failures)} failure(s), {len(warnings)} warning(s))")
    else:
        lines.append(f"**Result: PASS** ({len(warnings)} warning(s))")

    report = "\n".join(lines) + "\n"
    sys.stdout.write(report)

    if args.summary_out:
        out_dir = os.path.dirname(args.summary_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.summary_out, "w", encoding="utf-8") as fh:
            fh.write(report)

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as fh:
            fh.write(report + "\n")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
