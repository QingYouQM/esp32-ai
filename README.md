# 在 ESP32-S3 上运行 22.9M 参数的中文对话模型

![PLE TinyLM 在 ESP32-S3 上逐字生成（原项目演示）](media/esp32-ple-demo.gif)

这是 [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) 的中文改造版：一块
**小智 AI ESP32-S3-N16R8** 开发板（8MB PSRAM / 16MB flash）上，离线运行一个
**22.9M 参数的中文单轮对话模型**。所有推理都在芯片上完成，不连任何云端；模型以
「小故事机」的人设回答问题、陪聊、按主题讲故事，并在板载 1.54" 屏上逐字刷出。

它塞得下的原因与原项目相同：大部分参数住在 flash 里，用 Google Gemma 3n 的
**Per-Layer Embeddings（PLE）**思想，每 token 只稀疏读几行。原项目的英文
TinyStories 续写模型与果蝇连接组移植在本仓库中完整保留（见
[原项目能力](#原项目能力保留)）。

## 数字

|  |  |
| --- | --- |
| 参数 | 22.9M 存参（其中 16.8M 是 flash 稀疏读查找表） |
| 芯片 | ESP32-S3-N16R8，512KB SRAM / 8MB PSRAM / 16MB flash + XZ-AI 扩展板（1.54" ST7789 屏） |
| 速度 | 2.9 tok/s（339 ms/token；输出头从 flash int4 直读占 72%） |
| 模型大小 | 11.87MB（int4 组 128 量化） |
| 交互 | 单轮问答：板子自建 WiFi 网页聊天框、OpenAI 兼容 API、串口；全部走「问：…\n答：」聊天模板 |
| 云依赖 | 无。WiFi 只用来访问板子自己，不把任何字发出去 |

## 它能做什么，不能做什么

**会**：以稳定的人设回答身份与日常问题（「你是谁」「你会做什么」）；接住情绪类
消息并安慰；按要求讲一个 150~200 字、有完整故事弧的故事；训练语料里保留下来的
故事续写能力。

**不会**：多轮记忆（单轮设计，每条消息独立）；语料域外的事实性问答——模型会
顺着聊而不是承认不知道（3M dense core 的天花板，列入 v3 待办）；写代码、精确
计算（板子上由规则路由兜底的算数/报时除外）。

这个限制来自模型里做推理的那 3M 参数，内存技巧不改变它。有意思的是架构——怎么
把一个「手机级」的大模型塞进单片机——而不是 22.9M 参数能说出多聪明的话。

## 为什么塞得下

单片机的快速内存极少。ESP32-S3 只有 512KB SRAM，只有每 token 被反复读写的数据
才配住在里面。本模型按「读取频率」分层：

```
  SRAM  (快，极小)    激活值与 norm 权重——每 token 触碰多次
  PSRAM (中，8MB)     int8 驻留的 dense core + KV cache——每位置读一次
  FLASH (大，慢)      16.8M 参数 PLE 查找表——每 token 稀疏读约 6 行（~450B）
```

输出头（tied，16384×192）不驻留，直接从 flash int4 行读——这是速度瓶颈，但省
下的 3.15MB PSRAM 是中文模型能跑起来的前提。逐层拆解与实测账本见
[`docs/zh-deploy.md`](docs/zh-deploy.md)，方法与消融实验见
[`RESULTS.md`](RESULTS.md)。

## 在电脑上先试（不需要板子）

训练好的 checkpoint 用 GPU 直接跑，约 29 tok/s：

```powershell
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONPATH='src'; $env:CUDA_MODULE_LOADING='LAZY'
.venv\Scripts\python.exe scripts\serve_openai.py --port 8000
```

- **网页**：浏览器开 `http://127.0.0.1:8000/`，输入框里问什么都会以聊天模式回答
  （要故事就说「讲一个关于小猫的故事」）
- **API**：OpenAI 兼容，只有 `POST /v1/chat/completions` 一个生成端点，SDK 直连：

  ```python
  from openai import OpenAI
  c = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
  r = c.chat.completions.create(model="esp32-zh-chat1",
      messages=[{"role": "user", "content": "你好呀，你是谁？"}])
  print(r.choices[0].message.content)
  ```

`CUDA_MODULE_LOADING=LAZY` 是 531.97 驱动 + torch cu126 的必需变通。

## 刷到板子

完整步骤、分区表、引脚与验收标准都在
[`docs/zh-deploy.md`](docs/zh-deploy.md)。要点：

1. 编译固件（Arduino IDE / CLI，自定义分区：app 2.75MB / model 13.13MB @0x2D0000）
2. `esptool write_flash 0x2D0000 artifacts/zh-chat/model.bin`
3. 烧固件，开机自检后即可用

板子到手后：手机/电脑连板子热点 **`PLE-TinyLM`**（密码 `tinystory`）→ 开
`http://192.168.4.1/` → 聊天框发消息，屏与网页同步逐字出字。也可以在网页里把
板子接入家庭路由（凭据存 NVS，不写进固件），之后走局域网 IP 访问同一套 API。
日常使用、故障排查见 [`docs/zh-usage.md`](docs/zh-usage.md)。

## 复现训练管线

| 步骤 | 脚本 | 产物 |
| --- | --- | --- |
| 对话蒸馏 | `research/zh/synth_chat.py` | 4,405 对问答/闲聊（本地 Qwen3.5-2B 教师，人设提示 + 模板问题） |
| 语料打包 | `research/zh/make_chat.py` | 77,982 文档混合语料（故事 + 故事请求 + 对话）、重训 16384 BPE、loss mask/样本起点 |
| 训练 | `research/tinystories/train.py` | 5000 步，val 3.3897（`runs/ple-zh-chat2-s0.pt`） |
| 导出 + 验证 | `research/tinystories/export.py` + 三道 host gate | `artifacts/zh-chat/model.bin` 11.87MB，verify/staging/ppl 全绿 |

每一步的完整命令、踩过的坑与实测数据都在
[`PROGRESS.zh.md`](PROGRESS.zh.md)（滚动实验日志）和
[`NEXT.zh.md`](NEXT.zh.md)（路线图）里。训练器、导出器与 C 推理运行时是上游
通用件，英文/中文语料共用。

## 原项目能力（保留）

- **英文 TinyStories 模型（28.9M）**：`scripts/fetch_model.sh` +
  `scripts/deploy.sh` 的官方模型流程仍可用。注意本仓库分区表已为中文模型 +
  WiFi 重排（app 2.75MB / model 13.13MB @0x2D0000），14.9MB 的英文模型
  需要回退分区表才能刷，见 `PROGRESS.zh.md`。
- **果蝇连接组移植**：48,311 个神经元、9.46M 连接的雄果蝇中枢神经系统
  （MaleCNS v1.0），固件在 `firmware/esp32_fly/`，未做改动，屏上逃蜘蛛演示
  的全部细节见 [`docs/fly-connectome/README.md`](docs/fly-connectome/README.md)。

## 仓库结构

```
research/zh/             中文管线：蒸馏、打包、字库、部署前工具
research/tinystories/    训练器、导出器、采样器（上游通用，语料无关）
runtime/                 llm.h —— 与 PyTorch 逐位对齐的 C 推理（上游）
firmware/esp32_tinystories/  本模型固件：聊天网页、OpenAI API、串口、屏
firmware/esp32_fly/      果蝇连接组固件（原项目，未改动）
scripts/                 PC 测试服务器、串口桥、部署脚本
docs/                    部署、使用、飞脑连接组文档
```

## 致谢

本仓库站立在 [**slvDev/esp32-ai**](https://github.com/slvDev/esp32-ai)
（Viacheslav Sierbov，MIT）的肩膀上：PLE 架构与内存分层、C 推理运行时
`llm.h`、量化/导出/验证工具链、固件骨架、飞脑连接组移植与绝大多数工程判断
都来自该项目。本仓库的贡献是中文语料管线、对话蒸馏与交互层。原项目的演示
视频与英文模型（[Barista](https://huggingface.co/slvDev/esp32-ai-barista) /
[TinyStories](https://huggingface.co/slvDev/esp32-ai-tinystories) /
[Fly](https://huggingface.co/slvDev/esp32-ai-fly)）值得一看。

- **TinyStories** 是训练小模型也能写出连贯文本的数据集思路（Ronen Eldan 与
  Yuanzhi Li，Microsoft Research，[arXiv:2305.07759](https://arxiv.org/abs/2305.07759)）。
- **Per-Layer Embeddings** 来自 Google 的
  [Gemma 3n](https://ai.google.dev/gemma/docs/gemma-3n)，是把大模型塞进小设备的关键。
- [Andrej Karpathy 的 llama2.c](https://github.com/karpathy/llama2.c) 是训练小
  语言模型并用纯 C 推理的参照。
- 对话数据由本地部署的 **Qwen3.5-2B** 教师蒸馏生成。
- 本仓库从语料管线、对话蒸馏到固件交互层的部分修改与改进由两个 AI 编码智能体
  协助完成：[**OpenCode**](https://opencode.ai) 与
  [**CodeBuddy**](https://copilot.tencent.com)（腾讯云国内版）。
- 果蝇连接组图来自 HHMI Janelia FlyEM Project 等机构的 MaleCNS v1.0
  （CC BY 4.0），选取与修改说明见
  [`docs/fly-connectome/ATTRIBUTION.md`](docs/fly-connectome/ATTRIBUTION.md)。

## License

MIT（继承自原项目，见 [LICENSE](LICENSE)）。
