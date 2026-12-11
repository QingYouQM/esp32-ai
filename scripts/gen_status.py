"""Live status for the synth_acp corpus generation run.

Two sources of truth, cross-checked:
  - data/zh/raw/synth_chat_acp.jsonl      items actually accepted on disk
  - the opencode shell log (.out)         the generator's own progress lines
                                          (rate, eta, failures, batch errors)

    python scripts/gen_status.py             # refresh every 10 s
    python scripts/gen_status.py --once      # single snapshot (pipe-friendly)
    python scripts/gen_status.py --log PATH  # pin the log file
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_JSONL = ROOT / "data" / "zh" / "raw" / "synth_chat_acp.jsonl"
SHELL_DIR = Path.home() / ".local" / "share" / "opencode" / "shell"
PROG = re.compile(
    r"(\d+)/(\d+) accepted=(\d+) failed=(\d+) \(([\d.]+)/s, eta (\d+) min\)")


def find_log():
    """Newest .out under the opencode shell dir that looks like a gen run."""
    best, best_mtime = None, 0
    if not SHELL_DIR.exists():
        return None
    for p in SHELL_DIR.rglob("*.out"):
        try:
            if time.time() - p.stat().st_mtime > 7200:
                continue                     # stale: not the running job
            if "accepted=" in p.read_text(encoding="utf-8", errors="replace")[-4000:]:
                m = p.stat().st_mtime
                if m > best_mtime:
                    best, best_mtime = p, m
        except OSError:
            continue
    return best


def snapshot(log_path, prev):
    """(line_count, kinds, log_tail, parsed progress or None)."""
    kinds = Counter()
    if OUT_JSONL.exists():
        with open(OUT_JSONL, encoding="utf-8") as f:
            for line in f:
                try:
                    kinds[json.loads(line).get("kind")] += 1
                except json.JSONDecodeError:
                    pass
    tail, prog = [], None
    if log_path and log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        tail = [l for l in text.splitlines() if l.strip()][-3:]
        for m in PROG.finditer(text):
            prog = m
    done_prev = prev.get("count", 0)
    return kinds, tail, prog, done_prev


def render(kinds, tail, prog, log_path, err_recent):
    total_items = sum(kinds.values())
    lines = []
    bar_w = 30
    if prog:
        done, total, acc, failed, rate, eta = (
            int(prog[1]), int(prog[2]), int(prog[3]), int(prog[4]),
            float(prog[5]), int(prog[6]))
        pct = done / max(1, total)
        bar = "#" * int(bar_w * pct) + "-" * (bar_w - int(bar_w * pct))
        lines.append(f"batch progress {done:,}/{total:,} ({pct:5.1%})  [{bar}]")
        lines.append(f"this session  accepted {acc:,}  failed {failed:,}  "
                     f"rate {rate:.2f}/s  eta ~{eta} min")
    else:
        lines.append("generator progress line not found (between checkpoints?)")
    lines.append(f"on disk      {total_items:,} pairs  "
                 f"(chat {kinds.get('chat', 0):,} | qa {kinds.get('qa', 0):,} | "
                 f"story {kinds.get('story', 0):,})")
    if err_recent:
        lines.append(f"recent errors (retrying, non-fatal): {err_recent}")
    if tail:
        lines.append("log tail:")
        lines += [f"  {t}" for t in tail]
    lines.append(f"log: {log_path}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--log", default="")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    prev = {"count": 0, "mtime": 0}
    while True:
        log_path = Path(args.log) if args.log else find_log()
        kinds, tail, prog, _ = snapshot(log_path, prev)
        # count the error lines in the recent log window (all non-fatal:
        # every error path requeues its items for single-item retry)
        err_recent = ""
        if log_path and log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            recent = text[-6000:]
            n_err = recent.count("rpc error")
            if n_err:
                err_recent = f"{n_err} in recent log window"
        out = render(kinds, tail, prog, log_path, err_recent)
        if args.once:
            print(out)
            return
        print("\x1b[2J\x1b[H" + out, flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
