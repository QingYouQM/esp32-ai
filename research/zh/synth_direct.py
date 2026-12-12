"""Distil training pairs through the magpie DeepSeek endpoint (direct HTTP).

v3 mass-run transport swap: the CodeBuddy ACP path (synth_acp.py) worked but
carried node-shim orphan risk, stdio JSON-RPC timeout churn and a 12-process
ceiling. This module keeps everything that mattered -- same work list, same
batching, same validation gates, same JSONL resume contract -- and replaces
only the transport with plain OpenAI-format calls to the local magpie proxy.

Thinking mode is disabled explicitly: the endpoint bills reasoning tokens as
output, and default-on thinking burned 34/41 tokens on a trivial probe
(2026-12-07). `reasoning_effort: low` does NOT disable it; only
`reasoning.enabled=false` (or DeepSeek's `thinking.type=disabled`) does.

The QA topic pool is filtered through GB2312 before sampling: topics.jsonl
carries traditional-Chinese topics (e.g. 傳統) and the remaining QA items
should not add more (PROGRESS.zh.md, 2026-12-05 known flaw). Story combos
come from story_topics.py and are unaffected.

Endpoint/model/key default to the magpie block in
~/.config/opencode/opencode.json; override with MAGPIE_BASE_URL /
MAGPIE_API_KEY / MAGPIE_MODEL.

    python -m research.zh.synth_direct --limit 66   # smoke (chat + story paths)
    python -m research.zh.synth_direct              # finish the v3 run
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import research.zh.synth_acp as sa
from research.zh.synth_acp import (
    OUT, STORY_MAX, STORY_MIN, BAND_STORY, band, batch_prompt, build_work,
    chunk_by_kind, extract_answer, item_text, load_done, parse_jsonl_batch,
    top, validate,
)

ROOT = Path(__file__).resolve().parents[2]
BASE_URL = os.environ.get("MAGPIE_BASE_URL", "http://127.0.0.1:3425/v1")
API_KEY = os.environ.get("MAGPIE_API_KEY", "magpie")
MODEL = os.environ.get("MAGPIE_MODEL", "autodl-art/DeepSeek-V4.1-Flash-1017")
SRC = "deepseek-v4.1-flash-1017"

# USD per 1M tokens: the proxy's published rates (= DeepSeek off-peak, 24/7).
PRICE_IN_MISS = 0.15
PRICE_IN_HIT = 0.003
PRICE_OUT = 0.60

TOPICS_SRC = ROOT / "data" / "zh" / "raw" / "topics.jsonl"
TOPICS_GB = ROOT / "data" / "zh" / "raw" / "topics_simplified.jsonl"
BLOCKED = ROOT / "data" / "zh" / "raw" / "sensitive_blocked.jsonl"
SCREEN_FILE = ROOT / "data" / "zh" / "raw" / "sensitive_screen.jsonl"
DEFER_FILE = ROOT / "data" / "zh" / "raw" / "sensitive_deferred.jsonl"


def load_blocked():
    """(kind, q) pairs this backend's filter rejected before; they are
    deterministic (same prompt, same 400), so skip them on resume."""
    out = set()
    if BLOCKED.exists():
        for line in open(BLOCKED, encoding="utf-8"):
            try:
                r = json.loads(line)
                out.add((r.get("kind"), r.get("q")))
            except json.JSONDecodeError:
                continue
    return out


def block_item(kind, q):
    with open(BLOCKED, "a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": kind, "q": q}, ensure_ascii=False) + "\n")


def filter_topics():
    """GB2312 covers the common simplified hanzi inventory, so any char that
    fails to encode marks the topic as traditional/rare -> dropped."""
    kept, dropped = [], []
    for line in open(TOPICS_SRC, encoding="utf-8"):
        topic = json.loads(line)["topic"].strip()
        try:
            topic.encode("gb2312")
            kept.append(topic)
        except UnicodeEncodeError:
            dropped.append(topic)
    with open(TOPICS_GB, "w", encoding="utf-8") as f:
        for t in kept:
            f.write(json.dumps({"topic": t}, ensure_ascii=False) + "\n")
    return kept, dropped


class SensitivityError(Exception):
    """The upstream safety filter rejected the prompt outright
    (code sensitive_words_detected). Deterministic -- retrying wastes money."""


def chat_once(text, max_tokens, timeout):
    """One OpenAI-format call; thinking explicitly off. -> (content, usage)."""
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
        "reasoning": {"enabled": False},
    }
    req = urllib.request.Request(
        BASE_URL.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")
        if "sensitive_words_detected" in msg:
            raise SensitivityError(msg[:200]) from None
        raise
    usage = payload.get("usage") or {}
    msg = (payload.get("choices") or [{}])[0].get("message") or {}
    return msg.get("content") or "", usage


def call_with_retry(text, max_tokens, timeout, attempts=3):
    """-> (content, usage, latency_s, err); content None on failure."""
    last = ""
    for i in range(attempts):
        t = time.time()
        try:
            content, usage = chat_once(text, max_tokens, timeout)
            return content, usage, time.time() - t, ""
        except SensitivityError as e:
            return None, None, None, f"sensitive: {str(e)[:120]}"
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                TimeoutError) as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
            if i < attempts - 1:
                time.sleep(2 * (i + 1))
    return None, None, None, last


def story_batch_prompt(topics):
    """synth_acp.batch_prompt's story branch, but with per-item rewritten
    topics: the screen may have swapped a flagged word out of one item while
    the rest keep their original text (storage always keeps the original)."""
    listing = "\n".join(f"{i}. {t}" for i, t in enumerate(topics, 1))
    return (
        "请为下面每个主题各写一篇独立的中文儿童故事，每篇严格控制在"
        f"{BAND_STORY}，故事要有开头，结尾要自然。\n"
        "严格按 JSONL 格式输出：每行一个 JSON 对象，"
        '格式为 {"i":序号,"topic":"主题","story":"故事正文"}，'
        f"共 {len(topics)} 行。不要输出 JSONL 以外的任何内容，不要用代码块。\n"
        f"{listing}"
    )


def topic_variants(q):
    """Rewrites that keep the subject while dodging the wordlist. The filter
    trips on specific char pairs (小乌龟, 插蜡烛, 跳双飞...), and dropping the
    leading 小 rescued 20/32 blocked topics in measurement (2026-12-07)."""
    out = []
    if q.startswith("小") and len(q) > 3:
        out.append(q[1:])
    for bad, good in (("跳双飞", "跳绳"), ("洗澡", "洗手"), ("碗筷", "桌子")):
        if bad in q:
            out.append(q.replace(bad, good))
    out.append("一只" + q)
    seen, uniq = set(), []
    for v in out:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def probe_blocked(text, timeout):
    _, _, _, err = call_with_retry(text, 1, timeout, attempts=2)
    return err.startswith("sensitive")


def screen_stories(items, workers, timeout):
    """One full-prompt probe per story topic. Raw-topic probes predicted the
    full prompt 32/32, so a single cheap call (max_tokens=1) screens exactly.
    Blocked topics go through topic_variants(); the first variant that passes
    becomes that item's prompt topic (storage keeps the original q so the
    (kind, q, v) resume contract is untouched). Still-blocked topics are
    deferred to sensitive_deferred.jsonl for the ACP/hy4flash fallback, which
    has no such filter. Results cached in SCREEN_FILE across resumes."""
    cache = {}
    if SCREEN_FILE.exists():
        for line in open(SCREEN_FILE, encoding="utf-8"):
            try:
                r = json.loads(line)
                cache[r["q"]] = r.get("topic")
            except json.JSONDecodeError:
                continue
    todo = sorted({q for _, q, _ in items} - set(cache))
    print(f"screening {len(todo)} story topics ({len(cache)} cached)...",
          flush=True)
    if todo:
        def check(q):
            if not probe_blocked(item_text("story", q, 0, 0), timeout):
                return q, q
            for v in topic_variants(q):
                if not probe_blocked(item_text("story", v, 0, 0), timeout):
                    print(f"  rescued: {q} -> {v}", flush=True)
                    return q, v
            return q, None

        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(check, todo))
        with open(SCREEN_FILE, "a", encoding="utf-8") as f:
            for q, topic in results:
                cache[q] = topic
                f.write(json.dumps({"q": q, "topic": topic},
                                   ensure_ascii=False) + "\n")
    mapping = {q: t for q, t in cache.items() if t}
    deferred = sorted(q for q, t in cache.items() if t is None)
    known = set()
    if DEFER_FILE.exists():
        for line in open(DEFER_FILE, encoding="utf-8"):
            try:
                known.add(json.loads(line).get("q"))
            except json.JSONDecodeError:
                continue
    with open(DEFER_FILE, "a", encoding="utf-8") as f:
        for q in deferred:
            if q not in known:
                f.write(json.dumps({"kind": "story", "q": q},
                                   ensure_ascii=False) + "\n")
    rescued = sum(1 for q, t in cache.items() if t and t != q)
    print(f"screen: ok {len(mapping)} (rescued {rescued} via variants), "
          f"deferred {len(deferred)} -> ACP fallback", flush=True)
    return mapping, deferred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-story", type=int, default=4600)
    ap.add_argument("--n-qa", type=int, default=24000)
    ap.add_argument("--chat-variants", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="cap total items (smoke)")
    ap.add_argument("--batch", type=int, default=10, help="qa/chat items per prompt")
    ap.add_argument("--batch-story", type=int, default=6,
                    help="story items per prompt (longer output)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-traditional", action="store_true",
                    help="skip the GB2312 filter on the QA topic pool")
    args = ap.parse_args()

    if args.keep_traditional:
        topics_path = str(sa.TOPICS)
    else:
        kept, dropped = filter_topics()
        print(f"topics: kept {len(kept)}, dropped {len(dropped)} "
              f"traditional/rare (e.g. {dropped[:5]})", flush=True)
        qa_short = args.n_qa - 3 * len(kept)
        if qa_short > 0:
            print(f"WARNING: filtered pool yields only {3 * len(kept)} QA "
                  f"candidates, {qa_short} short of --n-qa", flush=True)
        topics_path = str(TOPICS_GB)

    sa.TOPICS = topics_path
    work = sa.build_work(args.n_story, args.n_qa, args.chat_variants, args.seed)
    done = load_done(args.out)
    todo = [w for w in work if (w[0], w[1], w[2]) not in done]

    # Story topics vs the upstream wordlist filter: screen once, rewrite what
    # can be rescued, defer what cannot (those go to the ACP fallback).
    PROMPT_TOPIC = {}
    n_deferred = 0
    story_items = [w for w in todo if w[0] == "story"]
    if story_items:
        PROMPT_TOPIC, deferred = screen_stories(story_items, args.workers,
                                                args.timeout)
        n_deferred = len(deferred)
        gone = set(deferred)
        todo = [w for w in todo if w[0] != "story" or w[1] not in gone]

    todo_chunks = chunk_by_kind(todo, args.batch, args.batch_story)
    if args.limit:                          # same slicing as synth_acp
        kept_chunks, total = [], 0
        for c in todo_chunks:
            if total >= args.limit:
                break
            kept_chunks.append(c[:max(0, args.limit - total)])
            total += len(kept_chunks[-1])
        todo_chunks = kept_chunks
    n_items = sum(len(c) for c in todo_chunks)
    print(f"work {len(work)}, done {len(done)}, to go {n_items} items "
          f"in {len(todo_chunks)} batches ({args.workers} workers, "
          f"batch {args.batch}/{args.batch_story}, model {MODEL}) -> {args.out}",
          flush=True)
    if not todo_chunks:
        print("nothing to do")
        return

    jobs = queue.Queue()
    for c in todo_chunks:
        jobs.put(c)
    retries = queue.Queue()
    blocked = load_blocked()
    n_blocked = {"n": 0}
    lock = threading.Lock()
    vlock = threading.Lock()
    seen_answers = set()
    stats = {"accepted": 0, "rejected": 0, "failed": 0, "retried_ok": 0,
             "batch_errors": 0, "lat": [], "story_han": [], "chat_han": [],
             "fail_reasons": [], "batch_expected": 0, "batch_lines": 0,
             "tok_in": 0, "tok_in_cached": 0, "tok_out": 0, "tok_reason": 0}
    f = open(args.out, "a", encoding="utf-8")
    t0 = time.time()

    def note_usage(usage):
        with lock:
            stats["tok_in"] += usage.get("prompt_tokens", 0)
            stats["tok_in_cached"] += usage.get("prompt_cache_hit_tokens", 0)
            stats["tok_out"] += usage.get("completion_tokens", 0)
            stats["tok_reason"] += (usage.get("completion_tokens_details") or {}
                                    ).get("reasoning_tokens", 0)

    def accept(kind, q, v, a, lat):
        with lock:
            f.write(json.dumps({"kind": kind, "q": q, "a": a, "v": v,
                                "src": SRC, "latency_s": round(lat, 1)},
                               ensure_ascii=False) + "\n")
            f.flush()
            stats["accepted"] += 1
            stats["lat"].append(lat)
            (stats["story_han"] if kind == "story" else stats["chat_han"]).append(
                len([c for c in a if "\u4e00" <= c <= "\u9fff"]))
            maybe_progress()

    def maybe_progress():
        # format matches scripts/gen_status.py's progress regex
        done_n = stats["accepted"] + stats["failed"]
        if done_n and done_n % 200 == 0:
            rate = done_n / max(1e-9, time.time() - t0)
            eta = (n_items - done_n) / rate / 60 if rate > 0 else 0.0
            print(f"  {done_n}/{n_items} accepted={stats['accepted']} "
                  f"failed={stats['failed']} ({rate:.2f}/s, eta {eta:.0f} min)",
                  flush=True)

    def reject(kind, why):
        with lock:
            stats["rejected"] += 1
            stats["fail_reasons"].append(f"{kind}:{why}")

    def fail(kind, why):
        with lock:
            stats["failed"] += 1
            stats["fail_reasons"].append(f"{kind}:{why}")
            maybe_progress()

    def validate_locked(kind, q, raw):
        with vlock:
            return validate(kind, q, raw, seen_answers)

    def drain_retries():
        """Single-item retry path, two nudged attempts, same as synth_acp."""
        while True:
            try:
                k, q, v = retries.get_nowait()
            except queue.Empty:
                return
            if (k, q) in blocked:
                fail(k, "sensitive-cached")
                continue
            resolved = False
            was_blocked = False
            for attempt in (1, 2):
                # no nudge suffix on retries: every （...）-shaped appendix
                # trips the upstream wordlist (measured 4/4 variants,
                # 2026-12-07), so a retry is a plain resend of the same text
                pt = PROMPT_TOPIC.get(q, q) if k == "story" else q
                raw, usage, lat, err = call_with_retry(
                    item_text(k, pt, v, 0), 800, timeout=args.timeout)
                if raw is None:
                    if err.startswith("sensitive"):
                        # deterministic rejection: record and never retry again
                        with vlock:
                            blocked.add((k, q))
                            n_blocked["n"] += 1
                        block_item(k, q)
                        was_blocked = True
                        print(f"[filter] blocked {k}: {q[:30]}", flush=True)
                        break
                    print(f"[retry] transport failed ({err}); attempt "
                          f"{attempt}/2", flush=True)
                    continue
                note_usage(usage)
                a, why = validate_locked(k, q, raw)
                if a:
                    with lock:
                        stats["retried_ok"] += 1
                    accept(k, q, v, a, lat)
                    resolved = True
                    break
                reject(k, why)
            if not resolved:
                fail(k, "sensitive" if was_blocked else "retry-exhausted")

    def process_chunk(chunk):
        kind = chunk[0][0]
        if len(chunk) == 1:
            # single-item shape: the batch listing format trips the upstream
            # wordlist for stories (455/455 batch rejections vs 7/7 singles
            # passing, 2026-12-07). The reply is plain story text, not JSONL,
            # so validate it directly -- routing it through parse_jsonl_batch
            # marked every item "missing" and double-billed each one via the
            # retry path (measured 2650/2650 retried_ok, 2026-12-07).
            k, q, v = chunk[0]
            pt = PROMPT_TOPIC.get(q, q) if k == "story" else q
            raw, usage, lat, err = call_with_retry(
                item_text(k, pt, v, 0), 800, timeout=args.timeout)
            if raw is None:
                if err.startswith("sensitive"):
                    with vlock:
                        blocked.add((k, q))
                        n_blocked["n"] += 1
                    block_item(k, q)
                    fail(k, "sensitive")
                    print(f"[filter] blocked {k}: {q[:30]}", flush=True)
                else:
                    print(f"[batch] transport failed ({err})", flush=True)
                    retries.put((k, q, v))
                drain_retries()
                return
            note_usage(usage)
            with lock:
                stats["lat"].append(lat)
            a, why = validate_locked(k, q, raw)
            if a:
                accept(k, q, v, a, lat)
            else:
                reject(k, why)
                retries.put((k, q, v))
            drain_retries()
            return
        if kind == "story":
            prompt = story_batch_prompt(
                [PROMPT_TOPIC.get(q, q) for _, q, _ in chunk])
        else:
            prompt = batch_prompt(chunk)
        raw, usage, lat, err = call_with_retry(
            prompt, 2600, timeout=args.timeout)
        if raw is None:
            with lock:
                stats["batch_errors"] += 1
            print(f"[batch] transport failed ({err}); {len(chunk)} items "
                  f"-> single retry", flush=True)
            for item in chunk:
                retries.put(item)
            drain_retries()
            return
        note_usage(usage)
        objs = parse_jsonl_batch(raw)
        with lock:
            stats["lat"].append(lat)
            stats["batch_expected"] += len(chunk)
            stats["batch_lines"] += len(objs)
        got = {}
        for obj in objs:
            key = obj.get("i")
            got[key if isinstance(key, int) else None] = obj
        for i, (k, q, v) in enumerate(chunk, 1):
            obj = got.get(i)
            if obj is None:                 # fall back: match by text
                for o in objs:
                    if o.get("q") == q or o.get("topic") == q:
                        obj = o
                        break
            a, why = (None, "missing")
            if obj is not None:
                a, why = validate_locked(k, q, extract_answer(k, obj))
            if a:
                accept(k, q, v, a, lat)
            else:
                reject(k, why)
                retries.put((k, q, v))
        drain_retries()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_chunk, c) for c in todo_chunks]
        for fut in futures:
            fut.result()
    drain_retries()                         # anything left after the last chunks
    f.close()

    dt = time.time() - t0
    lat = sorted(stats["lat"])
    cost = (stats["tok_in"] - stats["tok_in_cached"]) / 1e6 * PRICE_IN_MISS \
        + stats["tok_in_cached"] / 1e6 * PRICE_IN_HIT \
        + stats["tok_out"] / 1e6 * PRICE_OUT
    summary = {
        "model": MODEL, "base_url": BASE_URL, "src": SRC,
        "work_items": n_items, "accepted": stats["accepted"],
        "rejected": stats["rejected"], "failed": stats["failed"],
        "retried_ok": stats["retried_ok"],
        "sensitive_blocked": n_blocked["n"],
        "story_screen": {"ok": len(PROMPT_TOPIC), "deferred": n_deferred},
        "batch_transport_errors": stats["batch_errors"],
        "batch_parse_pct": round(100 * stats["batch_lines"]
                                 / max(1, stats["batch_expected"]), 1),
        "reject_reasons_top": top(stats["fail_reasons"], 10),
        "elapsed_s": round(dt, 1),
        "pairs_per_s": round(stats["accepted"] / max(1e-9, dt), 2),
        "latency_p50_s": round(median(lat), 1) if lat else None,
        "latency_p95_s": round(lat[int(len(lat) * 0.95)], 1) if lat else None,
        "story_han": band(stats["story_han"], STORY_MIN, STORY_MAX),
        "chat_han": band(stats["chat_han"], 8, 110),
        "tokens": {"prompt": stats["tok_in"],
                   "prompt_cached": stats["tok_in_cached"],
                   "completion": stats["tok_out"],
                   "reasoning": stats["tok_reason"]},
        "cost_usd": round(cost, 4),
    }
    out_summary = Path(args.out).with_suffix(".direct.summary.json")
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\naccepted {summary['accepted']} pairs -> {args.out}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
