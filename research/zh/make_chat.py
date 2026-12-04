"""Pack the mixed story + chat corpus and train its 16,384 BPE.

The chat model trains from scratch, so it gets its own tokenizer: training the
BPE on the mixed text lets 问：/答： merge into single tokens, which the
firmware's byte-level encoder then reproduces at run time. Keeping the story
text in the mix is what stops the chat model from forgetting the board's main
job -- on demand stories.

Three kinds of document go into the bins:

  story  a plain story, loss on every token: the continuation register the
         story button and OPENERS rely on
  ask    问：{template}\n答：{story}  -- loss on the story only. make_instruct's
         masking, promoted: the ask is the product here, not a probe
  chat   问：{q}\n答：{a}  -- teacher pairs from synth_chat.py, repeated
         --teacher-repeat times so answering behaviour is not drowned by the
         7M-token story side

Same contract as prepare_zh / make_instruct: uint16 bins, uint8 mask
(1 = contributes to the loss), int32 starts (token offset of every sample).
The starts file matters as much as the mask: without batches that begin at a
question, the 问→答 transition stays rare and the model answers questions with
story text.

    python -m research.zh.make_chat --ask-pairs 5000 --teacher-repeat 3
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from research.zh.make_probe import TEMPLATES, related_strict
from research.zh.prepare_zh import TOK_TRAIN_BYTES, clean_doc

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "zh"
STORY_JSONL = DATA / "raw" / "synth_story.jsonl"
CORPUS = DATA / "raw" / "corpus.txt"
CHAT_JSONL = DATA / "raw" / "synth_chat.jsonl"
EOT = "<|endoftext|>"  # the literal separator prepare_zh writes between documents


def variant_dir(vocab_size):
    return ROOT / "data" / "zh-chat" / f"vocab-{vocab_size}"


def load_story_docs():
    """The cleaned story corpus prepare_zh already built, one doc per story."""
    text = CORPUS.read_text(encoding="utf-8")
    docs = [d.strip() for d in text.split(EOT) if d.strip()]
    if not docs:
        raise SystemExit(f"{CORPUS} has no documents; run prepare_zh first")
    return docs


def load_ask_pairs(args, rng):
    """(topic, cleaned story) pairs whose story really is about the topic.

    Same strictness as make_instruct: a three-character chunk of the topic must
    show up in the first 150 characters, otherwise the pair teaches the model
    that any ask deserves any story.
    """
    stats = Counter()
    rows = []
    with open(STORY_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            topic, text = (d.get("topic") or "").strip(), (d.get("text") or "").strip()
            if len(topic) < 2 or len(text) < args.min_chars:
                continue
            if not related_strict(topic, text, 150):
                continue
            text = clean_doc(text, stats)
            if not text:
                continue
            rows.append((topic, text))
    rng.shuffle(rows)
    dropped = sum(stats[k] for k in ("leak", "latin", "repeat", "sent_repeat"))
    print(f"ask pairs: {len(rows):,} strict matches ({dropped:,} docs cleaned out)")
    return rows[: args.ask_pairs]


def load_chat_pairs():
    if not CHAT_JSONL.exists():
        raise SystemExit(
            f"{CHAT_JSONL} missing. Generate the teacher pairs first:\n"
            f"  python -m research.zh.synth_chat --stage write --batch-size 128")
    rows = [json.loads(l) for l in open(CHAT_JSONL, encoding="utf-8")]
    print(f"chat pairs: {len(rows):,} from the teacher")
    return rows


def build_docs(args, rng):
    """One shuffled list of (text, prefix_chars) documents.

    prefix_chars is the length of the 问：…\n答： shell; loss starts there. A
    plain story has prefix 0 (loss on everything).
    """
    docs = []
    for text in load_story_docs():
        docs.append((text, 0))
    n_story = len(docs)

    asks = load_ask_pairs(args, rng)
    for i, (topic, text) in enumerate(asks):
        head = TEMPLATES[i % len(TEMPLATES)].format(topic=topic)
        docs.append((f"问：{head}\n答：{text}", len(f"问：{head}\n答：")))

    chats = load_chat_pairs()
    for _ in range(args.teacher_repeat):
        for d in chats:
            text = f"问：{d['q']}\n答：{d['a']}"
            docs.append((text, len(f"问：{d['q']}\n答：")))

    rng.shuffle(docs)
    print(f"docs: {len(docs):,} total ({n_story:,} story, {len(asks):,} ask, "
          f"{len(chats):,}x{args.teacher_repeat} chat)")
    return docs


def train_tokenizer(text, vocab_size):
    path = variant_dir(vocab_size) / "tokenizer.json"
    if path.exists():
        print(f"already have {path}")
        return Tokenizer.from_file(str(path))
    print(f"training BPE vocab={vocab_size} on "
          f"{min(len(text), TOK_TRAIN_BYTES) / 1e6:.0f}MB...")
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator([text[:TOK_TRAIN_BYTES]], trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return tok


def pack(docs, tok, eot):
    """Encode every document; loss only past the ask shell."""
    ids, mask, starts = [], [], []
    for i in range(0, len(docs), 2000):
        chunk = docs[i: i + 2000]
        for (text, prefix), enc in zip(chunk, tok.encode_batch([t for t, _ in chunk])):
            starts.append(len(ids))
            doc_ids = enc.ids
            if prefix:
                doc_mask = [1 if off[0] >= prefix else 0 for off in enc.offsets]
            else:
                doc_mask = [1] * len(doc_ids)
            doc_ids = doc_ids + [eot]
            doc_mask = doc_mask + [1]
            ids.extend(doc_ids)
            mask.extend(doc_mask)
    return ids, mask, starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--ask-pairs", type=int, default=5000)
    ap.add_argument("--teacher-repeat", type=int, default=3)
    ap.add_argument("--min-chars", type=int, default=80)
    ap.add_argument("--val-ratio", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not 0 < args.vocab <= 65536:
        raise SystemExit("--vocab must be 1..65536; the bins are uint16")

    rng = random.Random(args.seed)
    docs = build_docs(args, rng)
    split = max(1, int(len(docs) * args.val_ratio))
    val_docs, train_docs = docs[:split], docs[split:]

    joined = f"\n{EOT}\n".join(t for t, _ in docs) + f"\n{EOT}\n"
    tok = train_tokenizer(joined, args.vocab)
    eot = tok.token_to_id(EOT)
    print(f"eot id = {eot}")

    train_ids, train_mask, train_starts = pack(train_docs, tok, eot)
    val_ids, val_mask, val_starts = pack(val_docs, tok, eot)

    arr = np.array(train_ids + val_ids, dtype=np.uint16)
    assert arr.max() < args.vocab, f"token id {arr.max()} >= vocab {args.vocab}"

    out = variant_dir(args.vocab)
    out.mkdir(parents=True, exist_ok=True)
    np.array(train_ids, dtype=np.uint16).tofile(out / "train.bin")
    np.array(train_mask, dtype=np.uint8).tofile(out / "train.mask.bin")
    np.array(train_starts, dtype=np.int32).tofile(out / "train.starts.bin")
    np.array(val_ids, dtype=np.uint16).tofile(out / "val.bin")
    np.array(val_mask, dtype=np.uint8).tofile(out / "val.mask.bin")
    np.array(val_starts, dtype=np.int32).tofile(out / "val.starts.bin")

    chat_tokens = sum(
        len(tok.encode(f"问：{d['q']}\n答：{d['a']}").ids) + 1
        for d in load_chat_pairs()) * args.teacher_repeat
    total = len(train_ids) + len(val_ids)
    print(f"train {len(train_ids):,} tokens / val {len(val_ids):,} tokens "
          f"({len(train_docs):,}/{len(val_docs):,} docs)")
    print(f"loss on {sum(train_mask):,} train tokens; chat docs are "
          f"{chat_tokens / total:.1%} of the stream")
    print(f"compression: {sum(len(t) for t, _ in docs) / total:.2f} chars/token")


if __name__ == "__main__":
    sys.exit(main())
