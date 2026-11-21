"""Exercise the board's phrase router through its OpenAI endpoint.

    python scripts/test_router.py --host 192.168.4.1
    python scripts/test_router.py --host 192.168.4.1 --slow   # also two stories

The quick set should come back in well under a second each: those asks are
answered by router.h and never touch the model. --slow adds two story asks,
which take about 35 s each; while one is running every other request gets 503.
"""
import argparse
import json
import time
import urllib.error
import urllib.request

QUICK = [
    # expected: milliseconds, short fixed reply
    "几点了",
    "现在什么时间",
    "3 加 5",
    "十减四",
    "6乘以7",
    "8 除以 0",
    "开灯",
    "关灯",
    "太黑了",
    "我什么都看不见",
    "你会什么",
    "能做什么",
    # expected: refusal line
    "为什么天是蓝的",
    "帮我写代码",
    # expected: clarify ("你是想听故事，还是想问时间？")
    "讲个故事，现在几点",
    # expected: still goes to the model (story continuation)
    "一天，下雨了",
]

SLOW = [
    "讲个关于小猫找妈妈的故事",
    "帮我写个故事",
]


def ask(host, text, timeout):
    payload = json.dumps({
        "model": "esp32-zh-story4",
        "messages": [{"role": "user", "content": text}],
        "stream": False,
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"http://{host}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return time.time() - t0, data["choices"][0]["message"]["content"], None
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        return time.time() - t0, "", f"HTTP {e.code}: {body[:80]}"
    except Exception as e:  # timeouts, connection refused, DNS
        return time.time() - t0, "", str(e)[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.4.1",
                    help="board IP; AP mode is 192.168.4.1, or use the STA address")
    ap.add_argument("--port", type=int, default=80)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--slow", action="store_true",
                    help="also run the two story asks (~35 s each)")
    args = ap.parse_args()
    host = f"{args.host}:{args.port}" if args.port != 80 else args.host

    cases = QUICK + (SLOW if args.slow else [])
    print(f"target http://{host}/v1/chat/completions  ({len(cases)} asks)")
    print()
    slowest = 0.0
    errors = 0
    for text in cases:
        dt, out, err = ask(host, text, args.timeout)
        slowest = max(slowest, dt)
        if err:
            errors += 1
        show = (err or out).replace("\n", " ")[:64]
        print(f"{dt:6.2f}s  {text:<24} -> {show}")

    print()
    print(f"slowest: {slowest:.2f}s   errors: {errors}/{len(cases)}")
    if not args.slow:
        print("story asks skipped; rerun with --slow to include them")


if __name__ == "__main__":
    main()
