"""OpenAI-compatible chat endpoint backed by the local Qwen3.5-2B teacher model.

Unlike serve_openai.py (the 22.9M story model, pure continuation), this is a
real instruction-tuned chat model: the full message history -- system, user and
assistant turns -- goes through the model's chat template, so multi-turn
conversations and "who are you" style questions actually work.

    python scripts/serve_qwen.py --port 8000
    curl http://127.0.0.1:8000/v1/models

    from openai import OpenAI
    c = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
    r = c.chat.completions.create(model="qwen3.5-2b", messages=[
        {"role": "system", "content": "你是一个简洁友好的中文助手。"},
        {"role": "user", "content": "你好"},
    ])

Text-only on purpose: AutoTokenizer skips the image/video processor stack, so
torchvision is not needed. The model id reported to clients is a local name;
any model string in requests is accepted and mapped to the loaded weights.

Sampling defaults follow the model card's non-thinking text recommendations
(temperature 0.7 / top_p 0.8 / top_k 20). Requests may override temperature,
top_p, top_k, max_tokens and stop. --thinking enables the model's thinking
mode; replies then contain the raw <think>...</think> block (the OpenAI layer
does not strip it).

Binds 0.0.0.0 by default so any device on the same WiFi can use it; there is
no authentication, so keep it to a trusted network (--host 127.0.0.1 to
disable). About ~4 GB of VRAM at bf16; one generation at a time, others queue.
"""

import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")  # driver 531.97 + torch cu126 quirk

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, TextIteratorStreamer

ROOT = Path(__file__).resolve().parents[1]

# Served at "/" so a phone or tablet on the same WiFi needs nothing but a
# browser. Multi-turn chat: the page keeps the message list and replays it
# on every request, exactly like the SDK path.
PAGE = r'''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3.5-2B 本地对话</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;padding:18px 16px 90px;background:#0e0e14;color:#e8e8f2;
     font:16px/1.75 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
h1{font-size:19px;margin:0 0 4px}
.sub{color:#85859c;font-size:13px;margin-bottom:14px;line-height:1.6}
#sys{width:100%;background:#171722;color:#bbb;border:1px solid #2b2b3d;
     border-radius:10px;padding:9px 12px;font:inherit;font-size:14px}
#log{margin-top:14px}
.msg{white-space:pre-wrap;border-radius:12px;padding:11px 14px;margin:10px 0;
     max-width:92%;font-size:16px;line-height:1.9}
.user{background:#1d2a4d;margin-left:auto}
.bot{background:#171722;border:1px solid #23233a}
#bar{display:flex;gap:10px;position:fixed;left:0;right:0;bottom:0;
     padding:12px 16px;background:#0e0e14;border-top:1px solid #23233a}
#in{flex:1;background:#171722;color:#eee;border:1px solid #2b2b3d;
    border-radius:10px;padding:12px;font:inherit;resize:none;min-height:46px}
button{font:600 15px/1 system-ui;padding:12px 18px;border:0;border-radius:10px;
       background:#5073ff;color:#fff;cursor:pointer}
button:disabled{background:#2c2c3d;color:#777}
button.ghost{background:#22222f;color:#bbb}
#st{color:#8b8ba0;font-size:12px;margin:6px 0}
</style>
<h1>Qwen3.5-2B · 本地对话</h1>
<div class="sub">真·多轮对话：带历史上下文、能听指令、能答问题。模型跑在这台电脑的 GPU 上。</div>
<label>系统提示（对模型的人设/要求，可留空）</label>
<input id="sys" value="你是一个简洁友好的中文助手。">
<div id="st"></div>
<div id="log"></div>
<div id="bar">
  <textarea id="in" rows="1" placeholder="说点什么…（回车发送，Shift+回车换行）"></textarea>
  <button id="go">发送</button>
  <button id="clr" class="ghost">清空</button>
</div>
<script>
const $=id=>document.getElementById(id);
let busy=false;
const history=[];   // {role, content}，不含 system

function add(role,text){
  const d=document.createElement('div');
  d.className='msg '+(role==='user'?'user':'bot');
  d.textContent=text;
  $('log').appendChild(d);d.scrollIntoView({block:'end'});
  return d;
}

async function send(){
  if(busy)return;
  const t=$('in').value.trim();if(!t)return;
  busy=true;$('go').disabled=true;$('in').value='';
  add('user',t);history.push({role:'user',content:t});
  const box=add('bot','');
  $('st').textContent='思考中…';
  const t0=performance.now();
  try{
    const r=await fetch('/v1/chat/completions',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        model:'qwen3.5-2b',stream:true,
        messages:[{role:'system',content:$('sys').value.trim()},
                  ...history].filter(m=>m.content),
        max_tokens:1024,temperature:0.7,top_p:0.8
      })
    });
    if(!r.ok)throw new Error(await r.text());
    const rd=r.body.getReader(),dec=new TextDecoder();
    let buf='',full='',done=false;
    while(!done){
      const {value,done:d}=await rd.read();
      if(d)break;
      buf+=dec.decode(value,{stream:true});
      const parts=buf.split('\n\n');buf=parts.pop();
      for(const part of parts){
        const line=part.replace(/^data: /,'').trim();
        if(!line)continue;
        if(line==='[DONE]'){done=true;break;}
        const j=JSON.parse(line);
        const c=j.choices&&j.choices[0];
        const s=c&&c.delta&&c.delta.content;
        if(s){full+=s;box.textContent=full;box.scrollIntoView({block:'end'});}
        if(c&&c.finish_reason)done=true;
      }
    }
    history.push({role:'assistant',content:full});
    $('st').textContent='完成：'+full.length+' 字 / '+((performance.now()-t0)/1000).toFixed(1)+' 秒';
  }catch(e){
    history.pop();
    box.textContent=box.textContent||'（生成失败）';
    $('st').textContent='失败：'+String(e.message).slice(0,90);
  }finally{
    busy=false;$('go').disabled=false;$('in').focus();
  }
}

$('go').onclick=send;
$('in').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}
});
$('clr').onclick=()=>{history.length=0;$('log').innerHTML='';$('st').textContent='';};
$('in').focus();
</script>
'''


def pick_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


class State:
    def __init__(self, model, tokenizer, model_name, system_prompt,
                 max_tokens_cap, thinking):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.max_tokens_cap = max_tokens_cap
        self.thinking = thinking
        self.lock = threading.Lock()

    def flatten(self, content):
        """Accept the string form and the parts form [{"type":"text",...}]."""
        if isinstance(content, list):
            return "".join(
                p.get("text", "") for p in content
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
        return content if isinstance(content, str) else ""

    def messages(self, payload):
        turns = []
        for m in payload.get("messages") or []:
            if not isinstance(m, dict):
                continue
            text = self.flatten(m.get("content"))
            if isinstance(text, str) and text.strip():
                turns.append({"role": str(m.get("role") or "user"), "content": text.strip()})
        if not any(t["role"] == "system" for t in turns):
            if self.system_prompt:
                turns.insert(0, {"role": "system", "content": self.system_prompt})
        return turns

    def run(self, turns, max_tokens, temperature, top_k, top_p, stops, on_delta):
        """Blocking generation; the GPU holds one model, callers queue on the lock."""
        prompt = self.tokenizer.apply_chat_template(
            turns, add_generation_prompt=True, tokenize=False,
            **({"enable_thinking": True} if self.thinking else {}))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        budget = max(1, min(max_tokens, self.max_tokens_cap))

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True,
                                        skip_special_tokens=True)
        kwargs = dict(**inputs, max_new_tokens=budget, streamer=streamer,
                      do_sample=temperature > 0)
        if temperature > 0:
            kwargs.update(temperature=max(temperature, 1e-4), top_p=top_p,
                          top_k=top_k if top_k > 0 else 0)
        thread = threading.Thread(target=self.model.generate, kwargs=kwargs)
        thread.start()

        emitted = ""
        cut_hit = False
        with self.lock:
            for piece in streamer:
                emitted += piece
                for s in stops:
                    i = emitted.find(s)
                    if i >= 0:
                        emitted = emitted[:i]
                        cut_hit = True
                        break
                if cut_hit:
                    break
                on_delta(piece)
            thread.join()
        return emitted, "stop"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: State = None  # set by serve()

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # -- plumbing ------------------------------------------------------------
    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, message, kind="invalid_request_error"):
        self._send_json(code, {"error": {"message": message, "type": kind, "code": None}})

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError as e:
            raise ValueError(f"request body is not JSON: {e}")

    def _sse_open(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.close_connection = True

    def _sse_send(self, obj):
        data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- routes --------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send_html(PAGE)
        elif path in ("/v1/models", "/models"):
            self._send_json(200, {"object": "list", "data": [{
                "id": self.state.model_name, "object": "model",
                "created": int(time.time()), "owned_by": "local",
            }]})
        elif path == "/healthz":
            self._send_json(200, {"ok": True,
                                  "device": str(self.state.model.device)})
        else:
            self._error(404, f"no route {path}", "not_found")

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            payload = self._body()
        except ValueError as e:
            return self._error(400, str(e))
        if path == "/v1/chat/completions":
            self._chat(payload)
        elif path == "/v1/completions":
            # A raw completion has no roles: treat the prompt as one user turn.
            prompt = payload.get("prompt", "")
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
            self._chat({**payload, "messages": [{"role": "user", "content": prompt}]})
        else:
            self._error(404, f"no route {path}", "not_found")

    def _chat(self, payload):
        st = self.state
        turns = st.messages(payload)
        if not turns:
            return self._error(400, "messages must contain at least one non-empty turn")
        max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 512)
        temperature = float(payload.get("temperature", 0.7))
        top_k = int(payload.get("top_k") or 20)
        top_p = float(payload.get("top_p", 0.8))
        stop = payload.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stops = [s for s in stop if isinstance(s, str) and s]

        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        base = {"id": cid, "created": created, "model": st.model_name}

        t0 = time.time()
        if stream := bool(payload.get("stream")):
            self._sse_open()
            self._sse_send(dict(base, object="chat.completion.chunk", choices=[{
                "index": 0, "delta": {"role": "assistant", "content": ""},
                "finish_reason": None}]))
            on_delta = lambda s: self._sse_send(dict(base, object="chat.completion.chunk",
                                                     choices=[{"index": 0,
                                                               "delta": {"content": s},
                                                               "finish_reason": None}]))
            try:
                out, reason = st.run(turns, max_tokens, temperature, top_k, top_p,
                                     stops, on_delta)
            except (BrokenPipeError, ConnectionResetError):
                self.log_message("client went away mid-stream")
                return
            except Exception as e:
                self.log_message("generation failed: %s", e)
                self._sse_send(dict(base, object="chat.completion.chunk", choices=[{
                    "index": 0, "delta": {"content": f"\n[生成失败: {e}]"},
                    "finish_reason": "stop"}]))
                self._sse_send("[DONE]")
                return
            self._sse_send(dict(base, object="chat.completion.chunk", choices=[{
                "index": 0, "delta": {}, "finish_reason": reason}]))
            self._sse_send("[DONE]")
            dt = max(time.time() - t0, 1e-6)
            self.log_message("chat ~%d tokens in %.2fs (%.1f tok/s)",
                             len(out), dt, len(out) / dt)
            return

        try:
            out, reason = st.run(turns, max_tokens, temperature, top_k, top_p,
                                 stops, lambda s: None)
        except Exception as e:
            return self._error(503, f"generation failed: {e}", "backend_error")
        prompt_tokens = len(self.state.tokenizer.apply_chat_template(
            turns, tokenize=True, add_generation_prompt=True))
        self._send_json(200, dict(base, object="chat.completion", choices=[{
            "index": 0, "message": {"role": "assistant", "content": out},
            "logprobs": None, "finish_reason": reason}], usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(self.state.tokenizer.encode(out)),
                "total_tokens": prompt_tokens + len(self.state.tokenizer.encode(out)),
            }))
        dt = max(time.time() - t0, 1e-6)
        self.log_message("chat ~%d tokens in %.2fs (%.1f tok/s)", len(out), dt, len(out) / dt)


def lan_addresses():
    """Best-effort list of IPv4 addresses other devices on the WiFi can reach."""
    import socket
    addrs = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))      # routing lookup only; no packet is sent
        addrs.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in addrs:
                addrs.append(ip)
    except OSError:
        pass
    return addrs


def serve():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/Qwen3.5-2B"))
    ap.add_argument("--host", default="0.0.0.0",
                    help="0.0.0.0 = reachable from other devices; 127.0.0.1 = this PC only")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--name", default="qwen3.5-2b", help="model id reported to clients")
    ap.add_argument("--system", default="你是一个简洁友好的中文助手。",
                    help="system prompt used when the request carries none")
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="upper bound for a single reply")
    ap.add_argument("--thinking", action="store_true",
                    help="enable the model's thinking mode (replies keep the raw <think> block)")
    args = ap.parse_args()

    device = pick_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model.to(device).eval()

    state = State(model, tokenizer, args.name, args.system, args.max_tokens, args.thinking)
    Handler.state = state

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}  {n_params/1e9:.2f}B params  device={device}")
    if args.host in ("0.0.0.0", "::", ""):
        print(f"listening on all interfaces, port {args.port}  (model id: {args.name})")
        print("open this on any device on the same WiFi:")
        for ip in lan_addresses() or ["<this-pc-ip>"]:
            print(f"    http://{ip}:{args.port}/")
        print("no authentication: keep it to a trusted network "
              "(use --host 127.0.0.1 to close it off)")
    else:
        print(f"listening on http://{args.host}:{args.port}  (model id: {args.name})")
    print("one generation at a time: concurrent requests queue on a lock")

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    serve()
