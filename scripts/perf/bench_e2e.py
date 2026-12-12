#!/usr/bin/env python3
"""Run `zcash-praxis prod-e2e` with the phase profiler and print a breakdown.

Usage: scripts/perf/bench_e2e.py [--tier small|medium|main] [--compact] [--metric NAME] [--out FILE]
                                 [--encrypt-memory LEVEL] [--decrypt-memory LEVEL]

Metrics (printed as the last line, a bare number of seconds, for hill-climb checks):
  total            setup + encrypt + decrypt wall time
  encrypt          encrypt wall time
  decrypt          decrypt wall time (incl. the discrete-log search)
  det              total minus the discrete-log search (deterministic part; low noise)
  dlog             discrete-log search only
Exits non-zero if the secret is not recovered exactly.
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="small")
    ap.add_argument(
        "--metric", default="total", choices=["total", "encrypt", "decrypt", "det", "dlog"]
    )
    ap.add_argument("--bin", default=os.path.join(ROOT, "target/release/zcash-praxis"))
    ap.add_argument("--out", help="write the raw JSON report here")
    ap.add_argument("--compact", action="store_true", help="ZCPX v3 (prod-e2e --compact)")
    ap.add_argument("--quiet", action="store_true")
    levels = ["low", "medium", "high"]
    ap.add_argument(
        "--encrypt-memory",
        choices=levels,
        help="size of the fixed-base encryption tables (default: high)",
    )
    ap.add_argument(
        "--decrypt-memory",
        choices=levels,
        help="cap on the discrete-log table: none, 1 GiB, 4 GiB (default: low)",
    )
    a = ap.parse_args()

    cmd = [a.bin, "prod-e2e", "--tier", a.tier, "--json", "--profile"]
    if a.compact:
        cmd.append("--compact")
    if a.encrypt_memory:
        cmd += ["--encrypt-memory", a.encrypt_memory]
    if a.decrypt_memory:
        cmd += ["--decrypt-memory", a.decrypt_memory]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        return proc.returncode
    text = proc.stdout
    reports = json.loads(text[text.index("[") :])
    if a.out:
        with open(a.out, "w") as f:
            json.dump(reports, f, indent=2)

    score = 0.0
    for r in reports:
        if not r["recovered_exact_msg"]:
            print(f"{r['tier']}: secret NOT recovered", file=sys.stderr)
            return 1
        prof = {e["name"]: e for e in r["profile"]}
        dlog = prof.get("dec.dlog", {}).get("total_ms", 0.0)
        total = r["setup_ms"] + r["encrypt_ms"] + r["decrypt_ms"]
        metrics = {
            "total": total,
            "encrypt": r["encrypt_ms"],
            "decrypt": r["decrypt_ms"],
            "det": total - dlog,
            "dlog": dlog,
        }
        score += metrics[a.metric] / 1000.0
        if a.quiet:
            continue
        par = lambda cpu, ms: cpu / (ms / 1000.0) if ms else 0.0
        print(
            f"== {r['tier']}  N={r['n_vars']} wire={r['wire_bytes'] / 2**20:.1f} MiB "
            f"threads={r['threads']} peak_rss={r['peak_rss_mib']:.0f} MiB"
        )
        print(
            f"   setup {r['setup_ms'] / 1e3:.2f}s | enc {r['encrypt_ms'] / 1e3:.2f}s "
            f"({par(r['encrypt_cpu_s'], r['encrypt_ms']):.1f}x par) | dec {r['decrypt_ms'] / 1e3:.2f}s "
            f"({par(r['decrypt_cpu_s'], r['decrypt_ms']):.1f}x par) | dlog {dlog / 1e3:.2f}s"
        )
        phase = {"setup": r["setup_ms"], "enc": r["encrypt_ms"], "dec": r["decrypt_ms"]}
        for e in sorted(r["profile"], key=lambda e: e["name"]):
            base = phase.get(e["name"].split(".")[0], r["encrypt_ms"] + r["decrypt_ms"])
            pct = 100.0 * e["total_ms"] / base if base else 0.0
            print(f"   {e['name']:<40} {e['total_ms'] / 1e3:>9.3f}s {pct:>6.1f}%  x{e['count']}")
    print(f"{score:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
