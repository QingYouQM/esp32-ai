// Web page served from PROGMEM. Kept out of the .ino so the Arduino
// preprocessor's ctags pass does not mistake the JavaScript for function
// definitions (it scans raw strings too).
//
// Two ways to talk to the board: the story button primes a random opener and
// the model continues a story; the chat box sends the user's text to /chat,
// where the firmware wraps it in the 问：…\n答： shell the model was trained
// on. Both stream through the same /text poller.
#ifndef WEB_PAGE_H
#define WEB_PAGE_H

static const char PAGE[] PROGMEM = R"HTML(<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PLE TinyLM</title>
<style>
*{box-sizing:border-box}
body{margin:0;padding:18px 18px 40px;background:#111118;color:#e9e9f2;
     font:17px/1.75 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
h1{font-size:19px;margin:0 0 2px}
.sub{color:#8b8ba0;font-size:13px;margin-bottom:18px}
button{font:600 17px/1 system-ui;padding:13px 22px;border:0;border-radius:10px;
       background:#5073ff;color:#fff;cursor:pointer}
button:disabled{background:#333346;color:#777}
#st{margin-left:12px;color:#8b8ba0;font-size:13px}
#chat{display:flex;gap:8px;margin-top:16px}
#qin{flex:1;font:16px/1.4 system-ui,"PingFang SC","Microsoft YaHei";padding:12px 14px;
     border:1px solid #33334a;border-radius:10px;background:#1b1b26;color:#e9e9f2}
#ask{background:#2fae6c;padding:13px 18px}
#txt{white-space:pre-wrap;margin-top:20px;font-size:19px;line-height:1.95;min-height:45vh}
</style>
<h1>ESP32-S3 &middot; PLE TinyLM</h1>
<div class="sub">22.9M 参数 &middot; 会聊天也会讲故事 &middot; 板载 1.54" 屏同步显示 &middot; <a href="/wifi" style="color:#7f9bff">WiFi 设置</a></div>
<button id="go" onclick="run()">再来一篇</button><span id="st"></span>
<div id="chat"><input id="qin" placeholder="问点什么，比如：天为什么是蓝色的？" maxlength="60"><button id="ask" onclick="ask()">发送</button></div>
<div id="txt"></div>
<script>
let since=0,busy=false;
const go=document.getElementById('go'),st=document.getElementById('st'),
      txt=document.getElementById('txt'),qin=document.getElementById('qin'),
      askB=document.getElementById('ask');
function setBusy(b){busy=b;go.disabled=b;askB.disabled=b;}
async function run(){
  if(busy)return;setBusy(true);since=0;txt.textContent='';st.textContent='\u751f\u6210\u4e2d\u2026';
  try{
    const j=await(await fetch('/start')).json();
    if(!j.ok){setBusy(false);st.textContent='\u677f\u5b50\u6b63\u5fd9';return;}
    tick();
  }catch(e){setBusy(false);st.textContent='\u8fde\u63a5\u4e2d\u65ad';}
}
async function ask(){
  if(busy)return;const q=qin.value.trim();if(!q)return;
  setBusy(true);since=0;txt.textContent='';st.textContent='\u601d\u8003\u4e2d\u2026';
  try{
    const r=await fetch('/chat',{method:'POST',
      headers:{'Content-Type':'application/x-www-form-urlencoded'},
      body:'t='+encodeURIComponent(q)});
    const j=await r.json();
    if(!j.ok){setBusy(false);st.textContent=j.error||'\u677f\u5b50\u6b63\u5fd9';return;}
    tick();
  }catch(e){setBusy(false);st.textContent='\u8fde\u63a5\u4e2d\u65ad';}
}
async function tick(){
  try{
    const j=await(await fetch('/text?since='+since)).json();
    if(j.text){txt.textContent+=j.text;since=j.len;}
    if(j.done){st.textContent=j.tps>0?j.tps.toFixed(2)+' tok/s \u00b7 '+j.ms.toFixed(0)+' ms/token':'';
               setBusy(false);return;}
  }catch(e){}
  setTimeout(tick,400);
}
qin.addEventListener('keydown',e=>{if(e.key==='Enter')ask();});
</script>)HTML";

#endif
