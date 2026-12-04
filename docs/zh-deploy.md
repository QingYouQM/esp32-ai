# 中文模型烧录部署（esp32_tinystories + artifacts/zh-chat）

状态：**zh-chat2 对话模型**已就绪并通过全部 host gate（2026-12-04），按本文执行刷机。
前代 story4 续写模型的产物仍在 `artifacts/zh/`（分区表不同版本不兼容，见"已知边界"）。

v2 对话模型差异（相对 story4 部署文档）：
- 模型产物在 `artifacts/zh-chat/`（11.87MB，架构同 story4，分区表不变）
- `PROMPT_IDS = {485, 319, 1472, 3132, 988, 264, 199, 564, 319}`
  （「问：给我讲个故事吧。\n答：」，zh-chat2 tokenizer——**所有入口统一聊天模式**：
  网页聊天框、`/start` 故事按钮、串口 `S`、无 prompt 兜底全部落在这个壳里）
- 交互：网页聊天输入框（`POST /chat`）、串口 `Q <text>`（板端自己包壳）、
  API 未知问题交给模型（不再拒绝）；`MIN_REPLY_TOKENS 10`（统一 EOT 门限，
  原 `MIN_STORY_TOKENS 70` 已删）
- `SERIAL_PROMPT_MAX` 32→64、`EOT_ID 0`
- 字库 4,839 字形 / 151KB（对话语料新增 825 字）；vocab.h 124KB；bpe_encode.h 16,127 merges
- PC 测试服务器 `scripts/serve_openai.py` 只有 `/v1/chat/completions`（自动包壳），
  无续写端点

## 产物清单

| 文件 | 用途 |
|---|---|
| `artifacts/zh-chat/model.bin` | int4 权重，烧进 flash `model` 分区（0x2D0000），11.87MB / 分区 13.13MB |
| `artifacts/zh-chat/tokenizer.json` | 导出时校验过的自训 BPE 16384（zh-chat2 语料指纹） |
| `artifacts/zh-chat/golden.txt` / `golden.npz` | PyTorch 4-bit 模型 last-pos logits 参考 |
| `artifacts/zh/verify.exe` / `staging_verify.exe` / `ppl_int8.exe` / `ppl_fp32.exe` | host gate 工具（与模型无关，w64devkit gcc 编译；ppl 需传 `data/zh-chat/vocab-16384/val.bin`） |

`firmware/esp32_tinystories/generated/`（vocab.h / bpe_encode.h / cjk_font.h）均已按
zh-chat2 重新生成并通过 BPE parity 10/10。该目录被 .gitignore 排除，新环境重新生成：
```
python firmware/esp32_tinystories/tools/generate_vocab.py --tokenizer artifacts/zh-chat/tokenizer.json
python firmware/esp32_tinystories/tools/generate_bpe_encode.py --tokenizer artifacts/zh-chat/tokenizer.json
python firmware/esp32_tinystories/tools/check_bpe_parity.py --tokenizer artifacts/zh-chat/tokenizer.json --gcc <gcc路径>
python research/zh/gen_cjk_font.py
```

## 已通过的验收记录（zh-chat2 对话模型，2026-12-04）

- verify.c：C int4 路径 vs PyTorch golden，max|diff|=1e-5，top-1 一致 → PASS
- staging_verify.c：int8 驻留 == int4、钩子分发 57/57、头部校验全绿 → PASS (0 failures)
- ppl（`data/zh-chat/vocab-16384/val.bin`）：fp32 = int8 = 3.6448（int8 激活代价 0.0000 nats；
  训练 fp32 val 3.3897 / ppl 29.66）
- PC 采样验收（temperature 0.7 / top-k 20 / 惩罚 1.30，即板端模式）：
  - 对话格式全对：`问：…\n答：` 壳 + EOT 自停，无一串轮
  - 身份问答达标（"我会把故事讲给你听！"）；闲聊比 v1 明显改善，偶有词不达意
  - 故事请求成篇（~160 字完整故事弧）；纯故事续写 register 完好
- 验收命令（PC 端，与板端同参）：
  ```
  python -m research.tinystories.sample --run runs/ple-zh-chat2-s0.pt \
    --tokenizer data/zh-chat/vocab-16384/tokenizer.json \
    --prompt "问：你好呀，你是谁？\n答：" --tokens 120 --temperature 0.7 \
    --repetition-penalty 1.3 --samples 3
  ```

## 已做的中文适配

- `PROMPT_IDS = {524, 258}`（「一天，」，story4 新 tokenizer；旧 story3 的 {484,259} 已作废）
- `USE_DISPLAY 1`：1.54" ST7789 240x240（扩展板 8 针座），16x16 汉字点阵（见下节）
- `N_GENERATE = 230`（新语料压缩率 1.70 字/token，200 字 ≈ 118 token，230 是兜底）
- `DEV_SEQ 256`：KV cache 按 256 分配（fp32 下 3.15MB，否则 PSRAM 爆）
- `STAGE_HEAD_INT8 0`：head 不驻留 int8（省 3.15MB，走 flash int4 直读）
- `REPETITION_PENALTY_PCT 130`：CTRL 式重复惩罚（位图去重，argmax 前施压），
  与 `sample.py --repetition-penalty 1.30` 公式逐位一致，保证验收对齐；100=关闭
- EOT(id 0) 停止判断已存在

PSRAM 终账：core int8 3.0MB + KV 3.15MB + logits 0.06MB ≈ 6.2MB / 8MB，余 ~1.6MB。

## 屏幕（1.54" ST7789 240x240，扩展板 8 针座）

引脚来自厂商接线说明与 2.5.2 源码的 `bread-compact-wifi-lcd/config.h`，两边一致：

| 信号 | GPIO | 备注 |
|---|---:|---|
| SCL (SCK) | 21 | |
| SDA (MOSI) | 47 | |
| RES (RST) | 45 | |
| DC | 40 | |
| CS | 41 | 1.3" 的 7 针座没有这根 |
| BLK | 42 | **必须拉高**，否则屏全黑 |

- 原 display.h 的 TFT 分支写的是 10/7/6/12/11，其中 **7 是喇叭 DOUT、6 是数字麦克风 DIN**，
  直接开会把 I2S 带死；已全部改成上表
- IPS 面板需要 `invertDisplay(true)`，否则黑白颠倒
- 字库：Adafruit 内置字体仅 ASCII，中文走 `generated/cjk_font.h`
  （16x16 1bpp，4,014 字形，125KB flash）。语料或词表变了要重烤：
  ```
  uv run --no-project --with pillow python research/zh/gen_cjk_font.py
  ```
- 排版：240/16 = 15 字 × 15 行 = 225 字，200 字故事单屏装得下；超屏清屏重画
- BPE token 会切断 UTF-8，`display_puts()` 把残缺序列留到下一次调用续接

## 烧录步骤（板子到手后）

需要：Arduino CLI + esp32 core（或 Arduino IDE），esptool（Arduino 工具链自带）。

1. **编译固件**（先编译后刷模型，顺序不能反——部署脚本的设计原则）：
   - Arduino CLI 示例：
     ```
     arduino-cli compile --fqbn esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,\
     PartitionScheme=custom ... firmware/esp32_tinystories
     ```
   - 注意：必须选用 `firmware/esp32_tinystories/partitions.csv` 的自定义分区
     （app 2.75MB / model 13.13MB @0x2D0000 / coredump）。
2. **烧模型分区**：
   ```
   esptool --chip esp32s3 --port <COM口> --baud 921600 write_flash 0x2D0000 artifacts/zh-chat/model.bin
   ```
3. **烧固件**：
   ```
   arduino-cli upload --fqbn <同编译> -p <COM口> firmware/esp32_tinystories
   ```
4. **串口验收**（115200）：
   - 开机应打印 `model: Vin=16384 Vout=16384 D=192 L=8 H=4 F=265 P=128 (mapped 13.8 MB)`
   - `build: bytes=11867236 fp=312e0f85 sram=49260B psram=6.03MB`
   - 无 `FATAL:` 行；出现即内存分配失败，把 DEV_SEQ 降到 192 重编
   - `>>> ` 后应直接流出中文故事；实测 **2.91 tok/s（339.1 ms/token）**，
     head 从 flash int4 直读占 244ms（72%），102 token / 35s / 173 汉字后 EOT 自停
5. **网页验收**（连板子自带热点）：
   - 手机/电脑连 `PLE-TinyLM`（密码 `tinystory`），浏览器开 `http://192.168.4.1/`
   - 点「再来一篇」→ 网页和屏幕同时逐字出故事，约 35 秒后停在末尾，网页显示 tok/s
   - 串口应打印 `wifi : AP "PLE-TinyLM" / "tinystory"  ip 192.168.4.1`
   - 实测一遍约 203 字符 / 102 token / 34.6 秒 / 2.84 tok/s

5. **网页验收**（连板子自带热点）：
   - 手机/电脑连 `PLE-TinyLM`（密码 `tinystory`），浏览器开 `http://192.168.4.1/`
   - 聊天输入框发一句（如 `你好呀，你是谁？`）→ 网页和屏幕逐字出回复（约 10~30s，回答 20~80 字）
   - 点「再来一篇」→ 逐字出故事，约 35 秒后 EOT 自停，网页显示 tok/s
   - 串口应打印 `wifi : AP "PLE-TinyLM" / "tinystory"  ip 192.168.4.1`
6. **串口验收**（115200，API 帧模式）：`Q 天为什么是蓝色的？` → `<<<BEGIN` … 回复 … `<<<END`；
   `S` 仍是故事模式；`P <ids>` 为主机预编码入口（host 侧包壳）

## 已知边界（zh-chat2）

- 闲聊语义：短回复偶有词不达意（3M 参数天花板，v2 已比 v1 明显改善）
- 诚实性：问语料域外的事实性问题会顺着聊而不是承认不知道（v1/v2 均未学会，需 v3 数据）
- 故事质量：同 story4 的天花板（偶发语义小跳跃、他/她混用）
- int4 组量化 + int8 激活会让板端与 PC fp32 基线在低置信度位置分叉；
  对话验收看「格式正确（答：壳 + EOT 自停）+ 人设一致 + 语义大体贴题」，
  不要逐字对账
- `runtime/bpe_tokenizer.h`（host 侧 ASCII-only 那份）与板端无关：板端编码走
  生成的 `bpe_encode.h`（byte-level UTF-8，parity 10/10）
- 旧 story4 模型（`artifacts/zh/`）与本版共用分区表，可随时互相重刷
