"""Distil training pairs through the CodeBuddy CLI's ACP server (--acp).

Alternative teacher for the chat/story corpus: instead of the local
Qwen3.5-2B, a CodeBuddy CLI process speaks ACP (JSON-RPC over stdio NDJSON,
same protocol Zed uses) and its backend model writes the replies. The pilot
(500 pairs, 2026-12-05) measured the free `hy4flash-free` model at x0.00
credits with story coherence clearly above the 2B local teacher, so this
became the v3 primary teacher.

Shape: N worker threads, each owning one persistent `codebuddy --acp`
process. Work is issued in BATCHES of same-kind items; the model answers
with one JSONL object per line and every line is validated independently
with the same clean()/LEAK/han_count gates as synth_chat. Lines that fail
(or never come back) fall back to single-item retry prompts. Every item
gets a FRESH session, so each pair stays single-turn -- the contract the
firmware relies on.

Resume contract: an item is (kind, q, v); items already present in the
output file are skipped on restart, so interruption at any point is safe.

    python -m research.zh.synth_acp                 # full v3 run
    python -m research.zh.synth_acp --limit 100     # batch-parsing pilot
"""

import argparse
import json
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median

from research.zh.prepare_zh import LEAK
from research.zh.synth import clean, han_count
from research.zh.synth_chat import CHAT_POOL, QA_TEMPLATES, SYSTEM
from research.zh.story_topics import CHARACTERS, SITUATIONS, load_used

ROOT = Path(__file__).resolve().parents[2]
TOPICS = ROOT / "data" / "zh" / "raw" / "topics.jsonl"
USED_STORIES = ROOT / "data" / "zh" / "raw" / "synth_story.jsonl"
OUT = ROOT / "data" / "zh" / "raw" / "synth_chat_acp.jsonl"
SCRATCH = Path(os.environ.get("TEMP", "/tmp")) / "opencode" / "acp-workers"

# Spawn the CLI's node entry directly: CreateProcess runs a .cmd through
# cmd.exe, and killing the cmd shim orphans the real node child (measured:
# the pilot left 43 node processes holding ~5 GB). node.exe + script path
# makes Popen.kill() actually terminate the CLI.
FNM_DIR = (r"C:\Users\QingYouQM\AppData\Roaming\fnm\node-versions\v26.13.1"
           r"\installation")
CLI = FNM_DIR + r"\node.exe"
CLI_SCRIPT = FNM_DIR + r"\node_modules\@tencent-ai\codebuddy-code\bin\codebuddy"
DEFAULT_MODEL = "hy4flash-free"

# Story prompts ask for the new band explicitly; the band is enforced by the
# hanzi counter below, the wording only nudges the hit rate. Wording dodges
# AutoDL Art's substring filter false-positives: "小故事" and "波折和自然"
# each trip `sensitive_words_detected` on their own (2026-12-07), while
# "儿童故事" and "自然的结尾" pass -- so no 小 before 故事, and the arc is
# spelled out instead of using 波折.
STORY_PROMPTS = [
    "请写一篇 140 到 165 字的中文短篇故事，讲的是{topic}的故事。"
    "要有开头，过程要完整，结尾要自然。只输出故事正文，不要标题，不要分点，不要任何说明。",
    "请围绕「{topic}」写一个 140 到 165 字的温馨儿童故事，结尾自然收束。只输出故事正文。",
    "请以「{topic}」为题材写一个 140 到 165 字的中文故事，要有画面感和细节。只输出故事正文。",
]
STORY_MIN, STORY_MAX = 125, 180   # acceptance band around the 140~165 target
STORY_MIN_SENTS = 2               # a 125+ hanzi story is never one sentence

BAND_STORY = "140到165个汉字"
BAND_CHAT = "30到80个汉字"
RETRY_NUDGE = "\n（严格控制字数：{band}）"
CHAT_FRAME = (SYSTEM + "\n现在请直接以「小故事机」的口吻回答下面这句话，"
              "只输出回答正文这一段话，不要任何解释或前缀：\n{q}")

# v3 chat-pool expansion: the v2 acceptance flagged emotional replies as the
# weakest register, and 146 utterances x2 variants was the thinnest part of
# the corpus. Same child-voice style as CHAT_POOL, sections mirrored.
EXTRA_CHAT = [
    # 情感
    "我今天有点不开心。", "我心里闷闷的。", "我有点害怕一个人睡。", "我担心明天的比赛。",
    "我紧张得手心出汗了。", "我有点嫉妒同桌。", "我觉得好委屈。", "我有点后悔。",
    "我很想念我养的仓鼠。", "我有点孤独。", "我考试得了100分！", "我学会游泳啦！",
    "我画的画得奖了！", "我的牙掉了第二颗！", "我今天很勇敢，打针没哭！",
    "我有点舍不得幼儿园老师。", "我跟最好的朋友和好了。", "我帮了爷爷一个忙。",
    "我今天很沮丧，什么都没做好。", "我好期待周末呀！", "我有点害怕剪头发。",
    "我不小心说谎了，怎么办？", "我偷偷吃了糖，心里有点不安。", "我被蚊子咬了好多个包，好烦。",
    "我的气球飞走了，我好难过。", "今天是我妈妈的生日！", "我弟弟出生啦！",
    "我有点想我原来的学校。", "我上台唱歌忘词了，好丢脸。", "我收到一份神秘礼物！",
    "我种的向日葵开花了！", "我第一次坐飞机，好兴奋！", "我有点害怕打雷，睡不着。",
    "我觉得自己长得太慢了。", "我做了一个特别好的梦。",
    # 日常与校园
    "今天体育课自由活动！", "我们班赢了拔河比赛！", "我的新铅笔盒丢了。",
    "老师让我当领操员。", "今天有美术课，我最喜欢画画。", "妈妈给我报了游泳班。",
    "我的同桌转学了。", "今天食堂有糖醋排骨。", "我忘带红领巾了。",
    "我们学校今天开运动会。", "我的书包带断了。", "我考了全班第一，妈妈奖励我看电影。",
    "爸爸周末带我去钓鱼。", "我家来了一只小猫。", "我在楼下捡到五块钱。",
    "我的橡皮被同学借走没还。", "老师今天教我们写毛笔字。", "我参加了学校的合唱团。",
    "今天爸爸来接我放学，好少见。", "我的水壶漏了，书包湿了。",
    "我们小组的作业得了优。", "今天的作业好多呀。", "我把教室的花浇好了。",
    "奶奶给我做了新棉袄。", "爷爷带我去菜园摘黄瓜。", "我家的多肉长出新芽了。",
    "妈妈说我长高了！", "我们搬家了，我有自己的房间了。", "今晚停电，我们点了蜡烛。",
    "我帮妈妈择菜了。", "爸爸教我骑两轮自行车。", "我昨天梦到自己会飞。",
    "我们全家周末去野餐。", "我的新鞋子会发光！",
    # 玩耍与好奇
    "我们一起踢毽子吧。", "你会玩翻花绳吗？", "我给你猜个谜语：什么门永远关不上？",
    "我们比赛谁先跑到那棵树！", "给我讲个恐龙的故事吧。", "星星上面冷不冷呀？",
    "雪人是怎么不化的呀？", "蚂蚁搬家是要下雨了吗？", "为什么冰箱会嗡嗡响？",
    "电视里的人是怎么进去的呀？", "月亮上真的有兔子吗？", "我的影子为什么比我高？",
    "飞机在天上不会迷路吗？", "彩虹出来的时候能摸到吗？", "鱼睁着眼睛睡觉吗？",
    "长颈鹿的脖子为什么那么长？", "萤火虫的灯会不会没电？", "大风车为什么会转？",
    "你最喜欢哪个季节呀？", "你有没有最喜欢的玩具？", "我们玩木头人吧！",
    "我学会折纸青蛙了。", "荡秋千好高好高呀！", "滑滑梯的时候风好大！",
    "吹泡泡能吹多大呀？", "我搭了一座很高的积木塔！", "我给你变个魔术吧！",
    "我们来玩石头剪刀布！", "捉迷藏你找不到我哦。", "我给你唱首新学的歌吧。",
    "下雨前的蚂蚁排队好好玩。", "我跟影子赛跑总是输。", "晚上星星为什么越来越多？",
    "冬天嘴里为什么冒白气？",
]


def parse_story(raw):
    """Story gate: same cleaning as the story pipeline, then the band."""
    a = clean(raw)
    if not a or LEAK.search(a):
        return None, "clean/leak"
    n = han_count(a)
    if not STORY_MIN <= n <= STORY_MAX:
        return None, f"len {n}"
    if sum(a.count(c) for c in "。！？") < STORY_MIN_SENTS:
        return None, "1-sentence"
    return a, f"len {n}"


def parse_chat(raw):
    """Chat gate: byte-for-byte the synth_chat contract."""
    a = clean(raw)
    if not a or LEAK.search(a):
        return None, "clean/leak"
    n = han_count(a)
    if not 8 <= n <= 110:
        return None, f"len {n}"
    return a, f"len {n}"


def parse_jsonl_batch(raw):
    """Model turn -> list of JSON objects, tolerating fences and numbering."""
    t = re.sub(r"```[a-zA-Z]*", "", raw)
    out = []
    for line in t.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.search(r"\{.*\}", line)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def item_text(kind, q, v, attempt):
    """The prompt for one item: batch form comes separately."""
    if kind == "story":
        text = STORY_PROMPTS[v % len(STORY_PROMPTS)].format(topic=q)
        if attempt:
            text += RETRY_NUDGE.format(band=BAND_STORY)
        return text
    text = CHAT_FRAME.format(q=q)
    if attempt:
        text += RETRY_NUDGE.format(band=BAND_CHAT)
    return text


def batch_prompt(items):
    """One JSONL prompt covering up to N same-kind items."""
    kind = items[0][0]
    lines = []
    for i, (_, q, _) in enumerate(items, 1):
        lines.append(f"{i}. {q if kind != 'story' else q}")
    listing = "\n".join(lines)
    if kind == "story":
        return (
            "请为下面每个主题各写一篇独立的中文儿童故事，每篇严格控制在"
            f"{BAND_STORY}，故事要有开头，结尾要自然。\n"
            "严格按 JSONL 格式输出：每行一个 JSON 对象，"
            '格式为 {"i":序号,"topic":"主题","story":"故事正文"}，'
            f"共 {len(items)} 行。不要输出 JSONL 以外的任何内容，不要用代码块。\n"
            f"{listing}"
        )
    return (
        SYSTEM + "\n现在请以「小故事机」的口吻，分别回答下面每一句话，"
        f"每个回答严格控制在{BAND_CHAT}，只输出回答正文。\n"
        "严格按 JSONL 格式输出：每行一个 JSON 对象，"
        '格式为 {"i":序号,"q":"原话","a":"你的回答"}，'
        f"共 {len(items)} 行。不要输出 JSONL 以外的任何内容，不要用代码块。\n"
        f"{listing}"
    )


def extract_answer(kind, obj):
    """A parsed batch line -> (text, ok) for validation, keyed per kind."""
    if kind == "story":
        return obj.get("story")
    return obj.get("a")


# Punctuation stripped before the duplicate check; curly quotes are written
# as \u escapes because literal ones keep getting mangled in transit.
DEDUPE_STRIP = re.compile("[，。！？、；：\u201c\u201d\u2018\u2019（）\\s…—]")


def validate(kind, q, raw, seen_answers):
    """Shared gate; returns (answer, why). Dedupes exact normalized answers."""
    parse = parse_story if kind == "story" else parse_chat
    a, why = parse(raw or "")
    if a:
        norm = DEDUPE_STRIP.sub("", a)
        if (q, norm) in seen_answers:
            return None, "duplicate"
        seen_answers.add((q, norm))
    return a, why


class AcpProc:
    """One `codebuddy --acp` process; one RPC in flight at a time."""

    def __init__(self, cwd, model="", timeout=240, log=lambda s: None):
        self.cwd, self.timeout, self.log = str(cwd), timeout, log
        self.proc = None
        self.msgs = queue.Queue()
        self.rid = 0
        self.chunks = []
        self.active_model = None
        self.models_json = None
        self._spawn(model)

    def _spawn(self, model):
        Path(self.cwd).mkdir(parents=True, exist_ok=True)
        cmd = [CLI, CLI_SCRIPT, "--acp"]
        if model:
            cmd += ["--model", model]
        self.proc = subprocess.Popen(
            cmd, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            try:
                self.msgs.put(json.loads(line))
            except json.JSONDecodeError:
                self.log(f"non-json line: {line[:120]!r}")
        self.msgs.put(None)                     # EOF marker

    def _rpc(self, method, params, timeout=None):
        self.rid += 1
        rid = self.rid
        deadline = time.time() + (timeout or self.timeout)
        self.proc.stdin.write(json.dumps(
            {"jsonrpc": "2.0", "id": rid, "method": method, "params": params},
            ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"process died (exit {self.proc.returncode})")
            try:
                msg = self.msgs.get(timeout=1)
            except queue.Empty:
                continue
            if msg is None:
                raise RuntimeError("stdout EOF")
            upd = (msg.get("params") or {}).get("update") or {}
            if upd.get("sessionUpdate") == "agent_message_chunk":
                c = upd.get("content") or {}
                if c.get("type") == "text":
                    self.chunks.append(c.get("text", ""))
            if msg.get("id") == rid and ("result" in msg or "error" in msg):
                if "error" in msg:
                    raise RuntimeError(f"{method}: {json.dumps(msg['error'])[:200]}")
                return msg["result"]
        raise TimeoutError(f"{method} timed out after {timeout or self.timeout}s")

    def handshake(self):
        self._rpc("initialize", {"protocolVersion": 1,
                                 "clientCapabilities": {
                                     "fs": {"readTextFile": False,
                                            "writeTextFile": False}}})

    def prompt(self, text):
        """Fresh session per prompt: keeps every pair single-turn."""
        self.chunks = []
        res = self._rpc("session/new", {"cwd": self.cwd, "mcpServers": []},
                        timeout=30)
        sid = res["sessionId"]
        if self.models_json is None:
            self.models_json = res.get("models")
            self.active_model = self._find_active(res)
        self._rpc("session/prompt",
                  {"sessionId": sid, "prompt": [{"type": "text", "text": text}]})
        return "".join(self.chunks)

    @staticmethod
    def _find_active(session_new_result):
        models = session_new_result.get("models") or {}
        cur = models.get("currentModelId")
        return cur if isinstance(cur, str) else None

    def kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                               capture_output=True)


def build_work(n_story, n_qa, chat_variants, seed):
    """Deterministic work list of (kind, q, v); v = variant index."""
    rng = random.Random(seed)
    used = load_used(USED_STORIES)
    combos = [f"{c}{s}" for c in CHARACTERS for s in SITUATIONS
              if f"{c}{s}" not in used]
    rng.shuffle(combos)
    topics = [json.loads(l)["topic"] for l in open(TOPICS, encoding="utf-8")]
    rng.shuffle(topics)

    work = [("story", t, 0) for t in combos[:n_story]]

    # QA: three passes over the topic pool with rotated templates give 3x as
    # many unique (topic, template) combos as one pass.
    qa = []
    for r in range(3):
        for i, t in enumerate(topics):
            qa.append(("qa", QA_TEMPLATES[(i + r) % len(QA_TEMPLATES)].format(topic=t), 0))
    rng.shuffle(qa)
    work += qa[:n_qa]

    pool = CHAT_POOL + [u for u in EXTRA_CHAT if u not in CHAT_POOL]
    chat = [("chat", u, v) for v in range(chat_variants) for u in pool]
    rng.shuffle(chat)
    work += chat
    return work


def load_done(path):
    """(kind, q, v) keys already on disk -> skip them on resume."""
    done = set()
    if not os.path.exists(path):
        return done
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        done.add((r.get("kind"), r.get("q"), r.get("v", 0)))
    return done


def chunk_by_kind(items, chat_size, story_size):
    """Same-kind chunks (the JSONL schema is per-kind), round-robined so a
    partial run always carries both registers. Stories get smaller chunks:
    ten 150-hanzi stories per prompt ran 92s+ with timeout churn."""
    chunks, cur, cur_kind = [], [], None
    for it in items:
        size = story_size if it[0] == "story" else chat_size
        if it[0] != cur_kind and cur:
            chunks.append(cur)
            cur, cur_kind = [], None
        if it[0] != cur_kind:
            cur, cur_kind = [], it[0]
        cur.append(it)
        if len(cur) >= size:
            chunks.append(cur)
            cur, cur_kind = [], None
    if cur:
        chunks.append(cur)

    story = [c for c in chunks if c[0][0] == "story"]
    chat = [c for c in chunks if c[0][0] != "story"]
    rng = random.Random(0)
    rng.shuffle(story)
    rng.shuffle(chat)
    out, si, ci = [], 0, 0
    while si < len(story) or ci < len(chat):
        # ~1 story chunk per 6 chat chunks mirrors the production mixture
        for _ in range(6):
            if ci < len(chat):
                out.append(chat[ci]); ci += 1
        if si < len(story):
            out.append(story[si]); si += 1
    return out


def top(seq, n):
    from collections import Counter
    return Counter(seq).most_common(n)


def band(vals, lo, hi):
    if not vals:
        return None
    s = sorted(vals)
    return {
        "n": len(s), "min": s[0], "p50": int(median(s)),
        "p90": s[int(len(s) * 0.9)], "max": s[-1],
        "in_band_pct": round(100 * sum(lo <= v <= hi for v in s) / len(s), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-story", type=int, default=4600)
    ap.add_argument("--n-qa", type=int, default=24000)
    ap.add_argument("--chat-variants", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="cap total items (pilot)")
    ap.add_argument("--batch", type=int, default=10,
                    help="items per prompt for qa/chat")
    ap.add_argument("--batch-story", type=int, default=6,
                    help="items per prompt for stories (longer output, "
                         "smaller batches to stay clear of the timeout)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="teacher model, or a comma list to spread workers "
                         "across backends (round-robin by worker id), e.g. "
                         "hy4flash,glm-5.3-flash,deepseek-v4.1-flash")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    models = [m.strip() for m in args.model.split(",") if m.strip()]
    if not models:
        raise SystemExit("--model resolved to an empty list")

    work = build_work(args.n_story, args.n_qa, args.chat_variants, args.seed)
    done = load_done(args.out)
    todo = [w for w in work if (w[0], w[1], w[2]) not in done]
    if args.limit:
        kept, total = [], 0
        for c in chunk_by_kind(todo, args.batch, args.batch_story):
            if total >= args.limit:
                break
            kept.append(c[: max(0, args.limit - total)])
            total += len(kept[-1])
        todo_chunks = kept
    else:
        todo_chunks = chunk_by_kind(todo, args.batch, args.batch_story)
    n_items = sum(len(c) for c in todo_chunks)
    print(f"work {len(work)}, done {len(done)}, to go {n_items} items "
          f"in {len(todo_chunks)} batches ({args.workers} workers, "
          f"batch {args.batch}/{args.batch_story}, models {models})")
    if not todo_chunks:
        print("nothing to do")
        return

    SCRATCH.mkdir(parents=True, exist_ok=True)
    jobs = queue.Queue()
    for c in todo_chunks:
        jobs.put(c)
    retries = queue.Queue()
    lock = threading.Lock()
    f = open(args.out, "a", encoding="utf-8")
    stats = {"accepted": 0, "rejected": 0, "failed": 0, "retried_ok": 0,
             "lat": [], "story_han": [], "chat_han": [], "fail_reasons": [],
             "batch_lines": 0, "batch_expected": 0, "models_used": set(),
             "fallback": False}
    seen_answers = set()
    t0 = time.time()

    def accept(kind, q, v, a, lat, model):
        with lock:
            f.write(json.dumps({"kind": kind, "q": q, "a": a, "v": v,
                                "src": f"acp-{model}",
                                "latency_s": round(lat, 1)},
                               ensure_ascii=False) + "\n")
            f.flush()
            stats["accepted"] += 1
            stats["lat"].append(lat)
            (stats["story_han"] if kind == "story" else stats["chat_han"]).append(
                han_count(a))
            done_n = stats["accepted"] + stats["failed"]
            if done_n % 200 == 0:
                rate = done_n / max(1e-9, time.time() - t0)
                eta = (n_items - done_n) / rate / 60 if rate > 0 else 0
                print(f"  {done_n}/{n_items} accepted={stats['accepted']} "
                      f"failed={stats['failed']} ({rate:.2f}/s, "
                      f"eta {eta:.0f} min)", flush=True)

    def reject(kind, why):
        with lock:
            stats["rejected"] += 1
            stats["fail_reasons"].append(f"{kind}:{why}")

    def fail(kind, why):
        with lock:
            stats["failed"] += 1
            stats["fail_reasons"].append(f"{kind}:{why}")

    def spawn_worker(wid, with_model=True):
        model = models[wid % len(models)] if with_model else ""
        p = AcpProc(SCRATCH / f"w{wid}", model=model,
                    timeout=args.timeout, log=lambda s: print(f"[w{wid}] {s}"))
        p.handshake()
        with lock:
            stats["models_used"].add(p.active_model or model or "unknown")
            if with_model and p.active_model and p.active_model not in models:
                stats["fallback"] = True
        return p

    def run_item(p, kind, q, v, attempt):
        """Single-item turn (retry path). Returns True if resolved."""
        text = item_text(kind, q, v, attempt)
        try:
            t = time.time()
            raw = p.prompt(text)
            lat = time.time() - t
        except Exception as e:
            raise TransportError(e)
        a, why = validate(kind, q, raw, seen_answers)
        if a:
            accept(kind, q, v, a, lat, p.active_model)
            with lock:
                if attempt:
                    stats["retried_ok"] += 1
            return True
        reject(kind, why)
        return False

    class TransportError(Exception):
        pass

    def drain_retries(p, wid):
        """Single-item retry path; runs inside workers and once at the end."""
        while True:
            try:
                k, q, v = retries.get_nowait()
            except queue.Empty:
                return
            resolved = False
            for attempt in (1, 2):
                try:
                    resolved = run_item(p, k, q, v, attempt)
                except Exception as e:
                    print(f"[w{wid}] retry rpc error: {e}; respawning")
                    p.kill()
                    try:
                        p = spawn_worker(wid)
                        continue
                    except Exception as e2:
                        print(f"[w{wid}] respawn failed: {e2}")
                        break
                if resolved:
                    break
            if not resolved:
                fail(k, "retry-exhausted")

    def worker(wid):
        try:
            p = spawn_worker(wid)
        except Exception as e:
            if args.model:
                try:
                    print(f"[w{wid}] spawn with --model failed ({e}); bare retry")
                    with lock:
                        stats["fallback"] = True
                    p = spawn_worker(wid, with_model=False)
                except Exception as e2:
                    print(f"[w{wid}] cannot start CLI: {e2}")
                    return
            else:
                print(f"[w{wid}] cannot start CLI: {e}")
                return
        consecutive_broken = 0
        while True:
            try:
                chunk = jobs.get_nowait()
            except queue.Empty:
                chunk = None
            if chunk is None:
                break
            kind = chunk[0][0]
            try:
                t = time.time()
                raw = p.prompt(batch_prompt(chunk))
                lat = time.time() - t
                objs = parse_jsonl_batch(raw)
                with lock:
                    stats["batch_expected"] += len(chunk)
                    stats["batch_lines"] += len(objs)
                got = {}
                for obj in objs:
                    key = obj.get("i")
                    got[key if isinstance(key, int) else None] = obj
                for i, (k, q, v) in enumerate(chunk, 1):
                    obj = got.get(i)
                    if obj is None:            # fall back: match by q text
                        for o in objs:
                            if o.get("q") == q or o.get("topic") == q:
                                obj = o
                                break
                    a, why = (None, "missing")
                    if obj is not None:
                        a, why = validate(kind, q, extract_answer(kind, obj),
                                          seen_answers)
                    if a:
                        accept(kind, q, v, a, lat, p.active_model)
                    else:
                        reject(kind, why)
                        retries.put((k, q, v))
                consecutive_broken = 0
            except Exception as e:
                print(f"[w{wid}] batch rpc error: {e}; respawning")
                consecutive_broken += 1
                p.kill()
                # The batch produced nothing usable: every item gets its
                # single-item retry, nothing is silently dropped.
                for (k, q, v) in chunk:
                    retries.put((k, q, v))
                if consecutive_broken >= 5:
                    print(f"[w{wid}] too many consecutive failures, retiring")
                    break
                try:
                    p = spawn_worker(wid)
                except Exception as e2:
                    print(f"[w{wid}] respawn failed: {e2}")
                    for (k, q, v) in chunk:
                        retries.put((k, q, v))
                    break
            # opportunistically drain the retry queue, one item at a time
            drain_retries(p, wid)
        p.kill()

    threads = [threading.Thread(target=worker, args=(i,), daemon=True)
               for i in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # The job queue emptying is what stops the workers, so retries enqueued
    # by the final batches need one dedicated pass to be honoured.
    if not retries.empty():
        try:
            p_last = spawn_worker(99)
            drain_retries(p_last, 99)
            p_last.kill()
        except Exception as e:
            print(f"final retry drain failed: {e} "
                  f"(resume re-run will recover the items)")
    f.close()

    dt = time.time() - t0
    lat = sorted(stats.pop("lat"))
    summary = {
        "models": sorted(stats.pop("models_used")),
        "spawn_fallback": stats.pop("fallback"),
        "requested_models": models,
        "work_items": n_items, "accepted": stats["accepted"],
        "rejected": stats["rejected"], "failed": stats["failed"],
        "retried_ok": stats["retried_ok"],
        "batch_parse_pct": round(100 * stats["batch_lines"]
                                 / max(1, stats["batch_expected"]), 1),
        "reject_reasons_top": top(stats["fail_reasons"], 10),
        "elapsed_s": round(dt, 1),
        "pairs_per_s": round(stats["accepted"] / max(1e-9, dt), 2),
        "latency_p50_s": round(median(lat), 1) if lat else None,
        "latency_p95_s": round(lat[int(len(lat) * 0.95)], 1) if lat else None,
        "story_han": band(stats.pop("story_han"), STORY_MIN, STORY_MAX),
        "chat_han": band(stats.pop("chat_han"), 8, 110),
    }
    Path(args.out).with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\naccepted {summary['accepted']} pairs -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
