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


# v3: the CodeBuddy ACP teacher's output (research/zh/synth_acp.py). chat/qa
# rows join the chat bin; story rows join the story bin as plain docs and as
# ask pairs -- they are the 140~165-hanzi band the board story length wants.
ACP_JSONL = DATA / "raw" / "synth_chat_acp.jsonl"
ACP_PILOT_JSONL = DATA / "raw" / "synth_chat_acp_pilot.jsonl"


def acp_rows():
    for p in (ACP_JSONL, ACP_PILOT_JSONL):
        if p.exists():
            for line in open(p, encoding="utf-8"):
                try:
                    yield json.loads(line), p.name
                except json.JSONDecodeError:
                    continue


def load_chat_pairs():
    rows = []
    if CHAT_JSONL.exists():
        rows += [json.loads(l) for l in open(CHAT_JSONL, encoding="utf-8")]
        print(f"chat pairs: {len(rows):,} from the v2 teacher")
    n0 = len(rows)
    for d, src in acp_rows():
        if d.get("kind") in ("chat", "qa"):
            rows.append({"q": d["q"], "a": d["a"]})
    if len(rows) > n0:
        print(f"chat pairs: +{len(rows) - n0:,} from the ACP teacher")
    if not rows:
        raise SystemExit(
            "no chat pairs anywhere. Generate the teacher pairs first:\n"
            "  python -m research.zh.synth_chat --stage write --batch-size 128\n"
            "  python -m research.zh.synth_acp")
    print(f"chat pairs: {len(rows):,} total")
    return rows


def load_acp_stories(args, rng):
    """(topic, cleaned story) from the ACP teacher, same strictness as the
    old corpus: the topic must really name the story."""
    stats = Counter()
    rows = []
    for d, src in acp_rows():
        if d.get("kind") != "story":
            continue
        topic, text = (d.get("q") or "").strip(), (d.get("a") or "").strip()
        if len(topic) < 2 or len(text) < args.min_chars:
            continue
        if not related_strict(topic, text, 150):
            continue
        text = clean_doc(text, stats)
        if text:
            rows.append((topic, text))
    rng.shuffle(rows)
    print(f"acp stories: {len(rows):,} strict matches "
          f"(plain doc + every other one as an ask pair)")
    return rows


def load_story_docs(args, rng):
    """The cleaned story corpus prepare_zh already built, one doc per story.

    --max-stories subsamples the 150~200-hanzi band: with the v3 chat corpus
    being much larger, the old stories are the flexible side of the mixture.
    """
    text = CORPUS.read_text(encoding="utf-8")
    docs = [d.strip() for d in text.split(EOT) if d.strip()]
    if not docs:
        raise SystemExit(f"{CORPUS} has no documents; run prepare_zh first")
    if args.max_stories and len(docs) > args.max_stories:
        rng.shuffle(docs)
        docs = docs[: args.max_stories]
        print(f"stories: subsampled to {args.max_stories:,} (--max-stories)")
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


def build_docs(args, rng):
    """One shuffled list of (text, prefix_chars) documents.

    prefix_chars is the length of the 问：…\n答： shell; loss starts there. A
    plain story has prefix 0 (loss on everything).
    """
    docs = []
    for text in load_story_docs(args, rng):
        docs.append((text, 0))
    n_story = len(docs)

    acp = load_acp_stories(args, rng)
    for i, (topic, text) in enumerate(acp):
        docs.append((text, 0))
        if i % 2 == 0:             # half of them also as an ask pair
            head = TEMPLATES[i % len(TEMPLATES)].format(topic=topic)
            docs.append((f"问：{head}\n答：{text}", len(f"问：{head}\n答：")))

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
    print(f"docs: {len(docs):,} total ({n_story:,} story, "
          f"{len(acp):,} acp story, {len(asks):,} ask, "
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
    ap.add_argument("--max-stories", type=int, default=0,
                    help="cap the old 150~200-hanzi story docs; the flexible "
                         "side of the chat/story token mixture (0 = all)")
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
