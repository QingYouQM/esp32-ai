"""Build the mixed instruction + pure-story corpus for the real fine-tune.

The probe showed the 3M core can bind a topic to a story once it sees enough
pairs, but only for subjects the corpus already knows. This script turns that
into a full training set: every strictly related (topic, text) pair becomes an
instruction sample, and a share of the stories stays plain so the model does
not forget how to continue an opening.

Short topics (<= --short-chars) are repeated --short-weight times: they are the
ones that used to answer EOT, because a bare scene name looks like a finished
sentence to a model trained on full stories.

Three files per split:
  *.bin        uint16 token ids
  *.mask.bin   uint8, 0 on instruction tokens, 1 on the story (ignore index)
  *.starts.bin int32, token offset of every sample

The starts file matters as much as the mask: a random 512-token window almost
never begins at an instruction, so without it the "ask -> first story token"
transition is rare and the model learns to answer asks with EOT.

    python -m research.zh.make_instruct --pure-ratio 0.6 --short-weight 2
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.zh.make_probe import (ROOT, SRC, TOK, EOT, TEMPLATES,
                                    related_strict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pure-ratio", type=float, default=0.6,
                    help="share of samples kept as plain story continuations")
    ap.add_argument("--val-ratio", type=float, default=0.01)
    ap.add_argument("--min-chars", type=int, default=80)
    ap.add_argument("--window", type=int, default=150,
                    help="chars at the start of the story the topic must appear in")
    ap.add_argument("--short-chars", type=int, default=8)
    ap.add_argument("--short-weight", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "zh-instruct" / "vocab-16384"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            topic, text = (d.get("topic") or "").strip(), (d.get("text") or "").strip()
            if len(topic) < 2 or len(text) < args.min_chars:
                continue
            if related_strict(topic, text, args.window):
                rows.append((topic, text))
    rng.shuffle(rows)

    base = len(rows)
    expanded = []
    for row in rows:
        expanded.append(row)
        if len(row[0]) <= args.short_chars:
            expanded.extend([row] * (args.short_weight - 1))
    rows = expanded
    if args.limit:
        rows = rows[: args.limit]
    print(f"strictly related samples: {base:,} -> {len(rows):,} after "
          f"x{args.short_weight} short topics")

    split = max(1, int(len(rows) * args.val_ratio))
    val_rows, train_rows = rows[:split], rows[split:]

    tok = Tokenizer.from_file(str(TOK))
    eot = tok.token_to_id(EOT)

    def encode(topic, text, i, plain):
        if plain:
            ids = tok.encode(text).ids + [eot]
            return ids, [1] * len(ids)
        head = TEMPLATES[i % len(TEMPLATES)].format(topic=topic) + "\n"
        enc = tok.encode(head + text)
        ids = enc.ids + [eot]
        # offsets are character positions in `head + text`; anything that
        # starts before the story does not contribute to the loss.
        mask = [1 if off[0] >= len(head) else 0 for off in enc.offsets] + [1]
        assert len(mask) == len(ids)
        return ids, mask

    def corpus(items, base):
        ids, mask, starts = [], [], []
        instructions = 0
        for i, (topic, text) in enumerate(items):
            plain = rng.random() < args.pure_ratio
            if not plain:
                instructions += 1
            starts.append(len(ids))
            a, b = encode(topic, text, base + i, plain)
            ids.extend(a)
            mask.extend(b)
        return ids, mask, starts, instructions

    train_ids, train_mask, train_starts, train_instr = corpus(train_rows, 0)
    val_ids, val_mask, val_starts, val_instr = corpus(val_rows, len(train_rows))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TOK, out / "tokenizer.json")
    np.array(train_ids, dtype=np.uint16).tofile(out / "train.bin")
    np.array(train_mask, dtype=np.uint8).tofile(out / "train.mask.bin")
    np.array(train_starts, dtype=np.int32).tofile(out / "train.starts.bin")
    np.array(val_ids, dtype=np.uint16).tofile(out / "val.bin")
    np.array(val_mask, dtype=np.uint8).tofile(out / "val.mask.bin")
    np.array(val_starts, dtype=np.int32).tofile(out / "val.starts.bin")

    print(f"train {len(train_ids):,} tokens ({train_instr:,} instruction / "
          f"{len(train_rows) - train_instr:,} plain), loss on "
          f"{sum(train_mask):,} tokens, {len(train_starts):,} sample starts")
    print(f"val   {len(val_ids):,} tokens ({val_instr:,} instruction / "
          f"{len(val_rows) - val_instr:,} plain)")


if __name__ == "__main__":
    main()
