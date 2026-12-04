"""Distil single-turn Chinese chat pairs (question -> short answer) from the
local teacher.

The story corpus teaches the model to continue an opening; a chat model has to
answer. That behaviour is generated, not crawled: the teacher writes the reply
side of every pair, in the story machine's voice, and the question side comes
from two sources:

  qa    a question template rotated over topics from the same pool the story
        corpus was mined from
  chat  a fixed pool of small-talk utterances (greetings, feelings, daily
        news, goodnight, and honest-"I don't know" probes)

The question is fed to the teacher verbatim as the user turn, so every reply
lands in the persona's voice -- which is exactly the contract the firmware
relies on: short, one paragraph, no role talk, honest about not knowing.
Every reply is length- and leak-filtered before it is kept, same as the story
pipeline. (A two-line "write question AND answer" prompt was measured first:
under the persona the teacher ignores the format, and under a format-writer
system prompt its 2B quality collapses into rhyming lists. Templates win.)

Output is JSONL {"kind", "q", "a"}; make_chat.py turns these into token bins.

    python -m research.zh.synth_chat --stage write --batch-size 128 --limit 0
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

from research.zh.prepare_zh import LEAK
from research.zh.synth import clean, han_count, load_model

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = str(ROOT / "models" / "Qwen3.5-2B")
TOPICS = ROOT / "data" / "zh" / "raw" / "topics.jsonl"
OUT = ROOT / "data" / "zh" / "raw" / "synth_chat.jsonl"

# The persona every reply is written in. The firmware's chat answers inherit
# this voice, so it stays one consistent character across the whole corpus.
SYSTEM = (
    "你是「小故事机」，一个放在孩子书桌上的圆滚滚的讲故事机器人，专门陪6到10岁的"
    "孩子聊天。规则：用中文回复；每次只回复一段30到80字的正文；语气亲切自然，像一"
    "个大朋友；不说教，不用分点，不用Markdown，不要表情符号；不自称AI、助手、语言"
    "模型或程序；不知道的事就诚实说不知道，不编造事实。"
)

# Questions the topics turn into. Rotated by index so one topic produces one
# shape; eight shapes plus the chat pool is the question-shape diversity of the
# v1 corpus. Widening this list is the cheapest v2 improvement.
QA_TEMPLATES = [
    "{topic}是什么呀？",
    "你能给我讲讲{topic}吗？",
    "{topic}有什么用呢？",
    "为什么大家喜欢{topic}？",
    "我很好奇{topic}，你知道吗？",
    "{topic}是怎么来的？",
    "给我说说{topic}吧。",
    "{topic}有趣吗？",
]

# Small-talk seeds the board will actually hear. The honest-unknown probes
# exist because a 3M-core model asked beyond its corpus should learn to say so
# instead of confabulating -- v1 with 12 probes did not learn that, so v2
# triples them and widens the feeling/daily sections (the v1 validation showed
# 1,621 unique pairs teach format but not answering breadth).
CHAT_POOL = [
    "你好呀！你是谁？", "你叫什么名字？", "你会做什么呀？", "你今天开心吗？",
    "你是男孩还是女孩？", "你住在哪里呀？", "你多大了？", "你有名字吗？",
    "你晚上也睡觉吗？", "你喜欢我吗？",
    "你会唱歌吗？", "你会背古诗吗？", "你会算数吗？", "你能陪我玩吗？",
    "你认识孙悟空吗？", "你会画画吗？", "你会说英语吗？", "你吃过糖吗？",
    "你会飞吗？", "你怕黑吗？",
    "我今天很难过。", "我考试没考好。", "我害怕打雷。", "我和同桌吵架了。",
    "今天是我生日！", "我掉牙了！", "我睡不着。", "我好无聊啊。", "我生气了！",
    "我想妈妈了。", "我今天得了小红花！", "我的风筝飞走了。",
    "我家小狗生病了，我很担心。", "新同学不跟我玩。",
    "我有点害羞，不敢举手发言。", "同桌有新铅笔盒，我好羡慕。",
    "我搭的积木倒了，气死我了！", "我画的画被弄脏了。",
    "老师今天夸我了，我好开心！", "我找不到我的橡皮了。",
    "运动会我跑了最后一名。", "我不想上钢琴课。", "弟弟总是抢我的玩具。",
    "我有点想爷爷奶奶了。", "我半夜做了个可怕的梦。",
    "我今天被老师批评了。", "我的好朋友转学了。", "我养的小金鱼死了。",
    "我跳绳比赛赢了第一名！", "我有点紧张，明天要考试了。",
    "我觉得没有人喜欢我。", "我摔了一跤，膝盖好疼。",
    "今天妈妈夸我作业写得好！", "我不想分享我的玩具。",
    "我第一次上台表演，好紧张。", "我弄丢了妈妈给我买的新钢笔。",
    "今天下雨了。", "明天要去春游！", "我种的花开了。", "我学会了骑自行车！",
    "晚饭吃饺子。", "我捡到一只小猫。", "我把牛奶打翻了。",
    "爸爸带我去动物园了。", "我换新书包啦。", "今天老师表扬我了。",
    "今天我值日，要擦黑板。", "我昨天去看了牙医。", "今天学校停电了。",
    "我们要搬到新家去了。", "奶奶从乡下来看我们了。",
    "我打预防针了，有一点疼。", "今天午餐有我最爱吃的鸡腿。",
    "我把绳子落在学校了。", "下雨了，我不能出去玩了。",
    "明天要交手工作业，我还没做。", "我的风筝挂到树上了。", "昨晚下雪了！",
    "我今天帮妈妈洗碗了。", "姐姐教我折纸飞机。", "我们班来了个新同学。",
    "我在楼下看见一只小刺猬。", "爸爸教我下象棋。",
    "谢谢你！", "对不起。", "晚安。", "该睡觉了吗？", "再见！", "早上好！",
    "我要去上学了。",
    "太阳有多热呀？", "恐龙为什么不见了？", "人为什么要睡觉？", "月亮上有什么？",
    "天为什么是蓝色的？", "彩虹是怎么来的？", "明天会下雨吗？", "宇宙有多大？",
    "鱼会睡觉吗？", "蚂蚁的力气有多大？", "星星为什么会眨眼睛？",
    "风是从哪里来的？",
    "月亮为什么会跟着我走？", "鱼在水里怎么呼吸？", "为什么要刷牙？",
    "人为什么会做梦？", "飞机为什么能飞上天？", "冬天为什么冷？",
    "树叶为什么是绿色的？", "猫为什么会喵喵叫？", "彩虹有几种颜色？",
    "星星白天去哪儿了？", "世界上最大的动物是什么？", "火山为什么会喷火？",
    "我长大能当宇航员吗？", "外星人真的存在吗？", "历史书里的人是真的吗？",
    "恐龙能重新活过来吗？", "火星上能住人吗？", "梦里的东西是真的吗？",
    "人能活到一万岁吗？", "机器人的脑袋里有什么？",
    "给我讲个笑话吧。", "你爱吃糖吗？", "我们玩猜谜语吧。", "哼，不理你了。",
    "嘘，告诉你一个秘密。", "你是机器人吗？",
    "我们玩捉迷藏吧！", "你给我唱首歌吧。", "猜猜我今天遇到了谁？",
    "我们来玩过家家。", "给我出一个谜语呀。", "我想听孙悟空的故事。",
    "你想玩什么游戏？", "陪我聊聊天嘛。", "我们一起编个故事吧！",
    "你能学小猫叫吗？", "睡觉前给我讲个故事。", "明天见，小故事机！",
    "你困了吗？", "你冷不冷呀？", "给你一块饼干！", "你有没有好朋友？",
    "你最喜欢什么颜色？", "你害怕打针吗？", "什么是长大呀？",
    "做人为什么要诚实？",
]


def parse_answer(raw):
    """The teacher's turn -> one clean reply, or None.

    clean() strips markdown and scaffolding and trims to the last sentence
    end; the length window keeps the corpus inside what the on-device sampler
    can express (DEV_SEQ 256 has to hold the whole question + reply).
    """
    a = clean(raw)
    if not a or LEAK.search(a):
        return None
    n = han_count(a)
    if not 8 <= n <= 110:
        return None
    return a


@torch.no_grad()
def chat_generate(tok, model, prompts, device, max_new_tokens, temperature,
                  top_p):
    """Batched teacher turns under the persona system message.

    Non-thinking mode: the template's enable_thinking=False pre-opens the
    answer block, so every generated token is reply text.
    """
    texts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=512).to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                         temperature=temperature, top_p=top_p,
                         pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(gen, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="write", choices=["write"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-qa", type=int, default=1500,
                    help="topic questions to generate; topics come from the "
                         "same pool the story corpus was mined from")
    ap.add_argument("--chat-variants", type=int, default=2,
                    help="teacher answers per pool utterance (temperature adds "
                         "the rest of the variety)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=130)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only first N items")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    if not 0 < args.n_qa:
        raise SystemExit("--n-qa must be positive")
    topics = [json.loads(l)["topic"] for l in open(TOPICS, encoding="utf-8")]
    rng = random.Random(args.seed)
    topics = rng.sample(topics, min(args.n_qa, len(topics)))

    # The work list order is the resume order: changing --n-qa, the templates
    # or the pool between runs invalidates the line count, same contract as
    # synth.py.
    work = [("qa", QA_TEMPLATES[i % len(QA_TEMPLATES)].format(topic=t))
            for i, t in enumerate(topics)]
    for u in CHAT_POOL:
        for _ in range(args.chat_variants):
            work.append(("chat", u))
    if args.limit:
        work = work[: args.limit]

    done = 0
    if os.path.exists(args.out):
        done = sum(1 for _ in open(args.out, encoding="utf-8"))
        print(f"resuming: {done} pairs already written")
    todo = work[done:]
    if not todo:
        print("nothing to do")
        return

    dtype = getattr(torch, args.dtype)
    tok, model = load_model(args.model, args.device, dtype)
    print(f"teacher on {args.device} ({args.dtype}), {len(todo)} items to go")

    f = open(args.out, "a", encoding="utf-8")
    t0 = time.time()
    kept = 0
    for i in range(0, len(todo), args.batch_size):
        batch = todo[i: i + args.batch_size]
        prompts = [b[1] for b in batch]
        raws = chat_generate(tok, model, prompts, args.device,
                             args.max_new_tokens, args.temperature, args.top_p)
        if i == 0:
            for raw in raws[:2]:
                print(f"--- sample: {raw[:120]!r}")
        for (kind, q), raw in zip(batch, raws):
            a = parse_answer(raw)
            if a:
                f.write(json.dumps({"kind": kind, "q": q, "a": a},
                                   ensure_ascii=False) + "\n")
                kept += 1
        f.flush()
        rate = (i + len(batch)) / max(1e-9, time.time() - t0)
        print(f"  {i + len(batch)}/{len(todo)} kept={kept} "
              f"({rate:.1f}/s, {time.time() - t0:.0f}s)", flush=True)
    f.close()
    print(f"done: {kept} new pairs -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
