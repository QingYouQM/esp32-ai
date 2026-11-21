"""Build a tiny instruction-following probe set from the story corpus.

Not a training corpus: 200 pairs is enough to see whether the 3M dense core can
learn "instruction -> story about that instruction" at all. If it cannot after
a few epochs, more data will not save it.

    python -m research.zh.make_probe --n 200 --val 20
    python -m research.zh.make_probe --n 200 --val 20 \
        --marker '故事：' --out data/zh-probe2/vocab-16384
"""
import argparse
import json
import random
import re
import shutil
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "zh" / "raw" / "synth_story.jsonl"
TOK = ROOT / "data" / "zh" / "vocab-16384" / "tokenizer.json"
EOT = "<|endoftext|>"

TEMPLATES = [
    "讲一个关于{topic}的故事。",
    "写一个{topic}的故事。",
    "{topic}的故事。",
    "我想听{topic}的故事。",
    "给我讲个{topic}的故事。",
    "说个{topic}的故事吧。",
    "来一个关于{topic}的故事。",
    "{topic}，讲个故事。",
]

HAN = re.compile(r"[\u4e00-\u9fff]+")
# Two-character chunks that say nothing about the story's subject.
STOP = {
    "一个", "一份", "一只", "一条", "一场", "一次", "一天", "我的", "你的", "他的",
    "她的", "这个", "那个", "什么", "怎么", "可以", "我们", "他们", "自己", "时候",
    "故事", "关于", "收到", "到了", "来了", "发生", "第一", "最后", "之后", "以后",
}


def chunks(topic):
    out = set()
    for run in HAN.findall(topic):
        for i in range(len(run) - 1):
            piece = run[i:i + 2]
            if piece not in STOP:
                out.add(piece)
    return out


def related(topic, text):
    return any(piece in text for piece in chunks(topic))


def chunks3(topic):
    out = set()
    for run in HAN.findall(topic):
        for i in range(len(run) - 2):
            out.add(run[i:i + 3])
    return out


def related_strict(topic, text, window=150):
    """Stricter than related(): a three-character chunk of the topic must show
    up in the first `window` chars. Two-character chunks match far too often
    ("礼物" in any story with a gift), and pairs whose subject only appears
    somewhere at the end teach the model nothing about following the ask."""
    head = text[:window]
    pieces = chunks3(topic)
    if pieces:
        return any(piece in head for piece in pieces)
    return related(topic, head)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--val", type=int, default=20)
    ap.add_argument("--min-chars", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--marker", default="",
                    help="fixed separator before the story, e.g. 故事：")
    ap.add_argument("--out", default=str(ROOT / "data" / "zh-probe" / "vocab-16384"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows, seen = [], 0
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            seen += 1
            d = json.loads(line)
            topic, text = (d.get("topic") or "").strip(), (d.get("text") or "").strip()
            if len(topic) < 2 or len(text) < args.min_chars:
                continue
            if related(topic, text):
                rows.append((topic, text))
    rng.shuffle(rows)

    want = args.n
    rows = rows[:want]
    if len(rows) < want:
        raise SystemExit(f"only {len(rows)} related samples; lower --n")
    print(f"scanned {seen:,} stories, kept {len(rows)} whose topic appears in the text")

    tok = Tokenizer.from_file(str(TOK))
    eot = tok.token_to_id(EOT)

    def encode(topic, text, i):
        head = TEMPLATES[i % len(TEMPLATES)].format(topic=topic)
        body = head + "\n" + (args.marker + "\n" if args.marker else "") + text
        return tok.encode(body).ids + [eot]

    split = len(rows) - args.val
    train_ids, val_ids = [], []
    for i, (topic, text) in enumerate(rows[:split]):
        train_ids.extend(encode(topic, text, i))
    for i, (topic, text) in enumerate(rows[split:]):
        val_ids.extend(encode(topic, text, i + split))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TOK, out / "tokenizer.json")
    np.array(train_ids, dtype=np.uint16).tofile(out / "train.bin")
    np.array(val_ids, dtype=np.uint16).tofile(out / "val.bin")

    head_len = len(tok.encode(TEMPLATES[0].format(topic=rows[0][0])).ids)
    print(f"train {len(train_ids):,} tokens / val {len(val_ids):,} tokens")
    print(f"instruction costs {head_len} tokens for that topic")
    print("first sample:", tok.decode(train_ids[:60]))


if __name__ == "__main__":
    main()
