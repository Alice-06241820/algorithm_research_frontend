# SpeechShield 语音隐私保护复现草稿

本项目基于[课程平台](https://github.com/lym-lab/algorithm_research_frontend)复现 [SpeechShield](https://doi.org/10.1145/3769102.3770609) 的音频处理流程。使用 Whisper-Tiny 转写、BiLSTM 标记实体，按时间戳用白噪声替换敏感片段，再合并本地实体与 Large-v3 的识别结果。

入口包括[前端配置](public/methods/speechshield.json)、[算法实现](speechshield/speechshield.py)、[服务接口](speechshield/server.py)、[实验说明](repro/README.md)、[原音](public/samples/speechshield_date_original.wav)和[掩码试听](public/samples/speechshield_date_masked.wav)。

网页在同一台服务器上模拟端云协作，上传原音并额外生成原音转写对照。请用公开样例测试。以下保留平台的通用使用说明，实验所用的模型准备和启动方式以[实验说明](repro/README.md)为准。

## 算法研究平台

面向内容水印与主动防御算法的统一前端。平台把“方法说明、输入素材、参数表单、样例展示、算法调用、结果预览与下载”放在同一套界面里，便于研究小组把论文复现或算法原型做成可体验成果。

当前仓库包含：

- React + Vite 前端，入口为 `src/main.jsx`。
- 浏览器内置样例：图像可见水印、图像负片转换、音频可听标记。
- HTTP 算法接入框架：方法配置写在 `public/methods/*.json`，前端按配置生成页面并调用算法服务。
- SpeechShield 参考实现：`speechshield/`、`ss.sh`、`launch.sh`，已通过 `public/methods/speechshield.json` 接入前端。
- Automatic Speech Recognition：由 `ss.sh --asr --audio <音频文件>` 驱动，通过 `public/methods/asr.json` 和 `POST /asr/process` 接入前端。

**小组提交流程：Fork 本仓库 -> 在本组仓库完成接入并重写根目录 README -> 发起 PR。** PR 标题格式为 `第XX组-选题名称`，XX 填写本组实际组号，选题填写本组实际选题。提交后保持打开，用于集中查看与反馈，默认不合并。

## 文档导航

| 你要做什么 | 阅读文档 |
| --- | --- |
| 使用平台、上传素材、下载结果 | [使用说明](docs/使用说明.md) |
| 定义方法配置、样例和 HTTP 接口 | [算法接入规范](docs/算法接入规范.md) |
| Fork 仓库、编写小组 README、提交 PR | [算法提交指南](docs/算法提交指南.md) |
| 准备本组成果说明与附加文档入口 | [小组 README 模板](docs/小组README模板.md) |
| 提交前检查方法是否可运行 | [接入自查清单](docs/接入自查清单.md) |
| 查看 SpeechShield 复现细节 | [SpeechShield README](speechshield/README.md) |

## 快速启动前端

需要 Node.js 22 或更新的 LTS 版本。

```bash
git clone https://github.com/lym-lab/algorithm_research_frontend.git
cd algorithm_research_frontend
npm install
npm run dev
```

打开终端中 Vite 打印的地址，通常是 `http://127.0.0.1:5173/`。

常用命令：

```bash
npm test
npm run build
npm run preview
npm run samples
```

- `npm test` 运行方法配置契约、浏览器处理逻辑和 HTTP 调用测试。
- `npm run build` 生成生产构建到 `dist/`。
- `npm run samples` 重新生成 `public/samples/` 中的内置样例素材。

## 当前内置方法

| 方法 | 类型 | 运行方式 | 说明 |
| --- | --- | --- | --- |
| 图像可见水印 | 内容水印 | 浏览器 | 在上传图像上绘制文字水印，导出 PNG。 |
| Convert an Image | 主动防御 | 浏览器 | 按 resize rate 缩放图像并导出 RGB 负片。 |
| 音频可听标记 | 内容水印 | 浏览器 | 给音频叠加周期提示音，导出 WAV。 |
| SpeechShield 敏感语音过滤 | 主动防御 | Python 服务 | 定位语音敏感实体，用噪声掩码后再交给云侧 ASR。 |
| Automatic Speech Recognition | 语音识别 | Python 服务 | 用 Whisper 转写音频；文本在页面直接显示，并下载为 transcript.txt。 |

浏览器样例不需要后端服务。SpeechShield 需要先准备 Python 依赖、Whisper 模型和 NER checkpoint。

## SpeechShield 一键运行

`launch.sh` 会同时启动前端和 SpeechShield 适配服务。首次运行前先准备依赖、模型、音频和 NER checkpoint：

```bash
python3 -m venv speechshield/.venv
speechshield/.venv/bin/python -m pip install -r speechshield/requirements.txt
speechshield/.venv/bin/python -m spacy download en_core_web_lg

./ss.sh --download-models
./ss.sh --download-audio
./ss.sh --train
./launch.sh
```

`launch.sh` 和 `ss.sh` 会自动使用 `speechshield/.venv`、`.venv` 或 `venv` 中的 Python；也可以用 `PYTHON=/path/to/python ./launch.sh` 显式指定。若没有虚拟环境，则回退到系统 `python3`。

`launch.sh` 启动前会检查 `fastapi`、`torch`、`uvicorn` 和 `whisper` 是否可导入。若报 `No module named uvicorn` 之类的错误，说明选中的 Python 没有安装依赖：按上面的命令把依赖装进 `speechshield/.venv`，或用 `PYTHON=...` 指向已安装依赖的解释器。

`launch.sh` 常用参数（不带参数或使用 `./launch.sh --help` 会打印帮助）：

| 参数 | 说明 |
| --- | --- |
| `--checkpoint PATH` | NER checkpoint，默认 `ckpt/ner.pt` |
| `--model-dir DIR` | Whisper 模型目录，默认 `/tmp/whisper-models` |
| `--host HOST` | 后端适配服务监听地址，默认 `127.0.0.1` |
| `--speech-port PORT` | SpeechShield 端口，默认 `8010` |
| `--web-host HOST` | 前端监听地址；后台模式默认 `0.0.0.0`，前台模式默认 `127.0.0.1` |
| `--web-port PORT` | 前端端口，默认 `5173` |
| `--no-speechshield` | 只启动前端 |

### 后台启动、停止与重启（外部访问）

把服务放到后台运行，脚本退出后网页仍可访问；前端默认监听 `0.0.0.0`，外部用户可通过 `http://<服务器IP>:5173/` 打开：

```bash
./launch.sh --start                 # 后台启动前端 + 适配服务
./launch.sh --stop                  # 停止后台服务
./launch.sh --restart               # 停止后立即重新启动
./launch.sh --start --web-port 8080 # 自定义外部访问端口
./launch.sh --start --no-speechshield # 只启动网页，不需要 ASR / SpeechShield
./launch.sh --web-port 5173         # 不带 action 时在前台启动，Ctrl-C 停止
```

后台进程的 PID 写入 `.launch.pid`（已加入 `.gitignore`），日志写入 `.launch_web.log` 与 `.launch_service.log`。`--stop` 只停止由 `--start` / `--restart` 启动的进程，不会误杀复用的已有服务。不带任何参数时只打印帮助；提供选项但不带 action 时仍在前台运行，Ctrl-C 会停止全部服务。

启动后：

- 前端：查看 Vite 打印的地址，通常为 `http://127.0.0.1:5173/`
- SpeechShield 接口：本机直连 `http://127.0.0.1:8010/process`；前端使用同源路径 `/speechshield/process`
- 前端方法页：选择 **SpeechShield 敏感语音过滤**

SpeechShield 方法页的**方法参数**区共有五个输入框：`edge_threshold`、`ner_threshold`、`mask_buffer_ms`、`noise_rms_factor` 和 `beam_size`。这些值会作为 `parameters` JSON 提交给 `/speechshield/process_stream`，并真正参与推理；FastAPI 交互控制台（`/docs`）也提供同名的独立表单字段。`beam_size=1` 为默认贪心解码，`5` 为论文设置。

处理过程中，结果页的 **运行输出 · ss.sh output** 窗口会实时显示与 `./ss.sh --speechshield` 相同的输出；处理完成后窗口保留完整内容（处理日志，以及 Local ASR、Cloud ASR、Recovered transcript、Masked cloud transcript 和 Report summary 各段），并可通过“下载输出”保存为 `ss_output.log`。

运行 SpeechShield 还需要系统可执行的 `ffmpeg`：

```bash
sudo apt-get install ffmpeg
```

如果模型放在其他目录：

```bash
./ss.sh --download-models --model-dir /tmp/whisper-models
./ss.sh --train --model-dir /tmp/whisper-models
./launch.sh --model-dir /tmp/whisper-models
```

`ss.sh` 默认模型目录是 `./whisper_models`，`launch.sh` 默认模型目录是 `/tmp/whisper-models`，两者都支持 `--model-dir` 覆盖。运行时会查找 `tiny.pt` 和 `large-v3.pt`；已有本地模型时会复用，不会重复下载。

默认生成文件：

```text
data/train.jsonl   SpeechShield 伪标注
ckpt/ner.pt        BiLSTM NER checkpoint
```

`./ss.sh --train` 会复用已有训练输出：如果 `data/train.jsonl` 已存在，或 `ckpt/ner.pt` 已存在且非空，脚本会跳过重新训练。需要重训时先删除对应文件。

常用 SpeechShield 命令：

```bash
# 下载或复用 Whisper tiny.pt 和 large-v3.pt
./ss.sh --download-models

# 下载样例训练音频和测试音频
./ss.sh --download-audio

# 训练 NER checkpoint
./ss.sh --train --epochs 10 --batch 4

# 快速 smoke test
./ss.sh --train --epochs 1 --batch 1

# 对比本地 ASR、云侧 ASR 与 SpeechShield 输出。
# 默认使用贪心解码（--beam-size 1）；无论是否带 --with-baseline，都会用
# Large-v3 转写原始音频以给出云侧对照，SpeechShield 本身仍按置信度决定是否
# 调用云侧模型。Large-v3 在 CPU 上默认做 int8 动态量化（权重约 1.6 GB）；
# 如需完全 fp32 复现可设置 SPEECHSHIELD_QUANTIZE=0（约 6 GB 内存且明显更慢）。
./ss.sh --speechshield --audio ./audio/test_jfk.flac

# 完整论文对照：强制 SpeechShield 走云侧流程、使用 beam=5。
# --with-baseline 仅为兼容旧命令保留，现在默认即会转写原始音频。
./ss.sh --speechshield --audio ./audio/test_jfk.flac \
  --edge-threshold 0.99 --beam-size 5

# 直接做 ASR 转写
./ss.sh --asr --audio ./audio/test_jfk.flac --output transcript.txt
```

`--speechshield` 的方法参数与前端一一对应：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--edge-threshold` | `0.8` | 平均置信度不低于该值时完全走本地快速路径，不调用云端。论文推荐范围 0.8–0.9；设为 0.99 可强制走完整云侧流程。 |
| `--ner-threshold` | `0.5` | BiLSTM 实体判定阈值，越高越保守。 |
| `--mask-buffer-ms` | `100` | 实体片段前后额外掩码的毫秒数。 |
| `--noise-rms-factor` | `1` | 白噪声 RMS 相对原始语音 RMS 的倍数。 |
| `--beam-size` | `1` | Whisper 解码束宽；`1` 为贪心搜索（最快），`5` 为论文设置（CPU 上约慢 4 倍）。 |
| `--with-baseline` | 关闭 | 兼容旧命令用；`--speechshield` 现在总会用 Large-v3 转写原始音频并输出云侧对照，该开关已无实际作用。 |

也可以手动启动 SpeechShield 服务：

```bash
export SPEECHSHIELD_NER_CHECKPOINT="$PWD/ckpt/ner.pt"
export SPEECHSHIELD_WHISPER_MODEL_DIR="$PWD/whisper_models"
speechshield/.venv/bin/python -m uvicorn speechshield.server:app --host 127.0.0.1 --port 8010
```

没有虚拟环境时，把 `speechshield/.venv/bin/python` 换成已安装 `speechshield/requirements.txt` 的任意 Python。

服务提供 `/process` 和 `/process_stream`，前端对 SpeechShield 默认使用流式接口显示进度。两个接口都接受 `parameters` JSON 或同名的独立表单字段，并返回恢复后的转写、`report.json`、本地与云端转写对照、差异文本和处理日志。无论 `edge_threshold` 是否让 SpeechShield 跳过自己的云侧掩码流程，服务都会用 Large-v3 转写原始音频作为云端对照，因此结果页的**Cloud transcript - Whisper-Large-v3**不会为空。流式接口在 worker 线程中复用已缓存的 Whisper/NER 引擎，不会为每个请求重新启动 `ss.sh` 或重复加载 Large-v3 权重。如果 `SPEECHSHIELD_NER_CHECKPOINT` 未设置或文件不存在，服务会拒绝处理请求。

SpeechShield 服务支持的环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `SPEECHSHIELD_NER_CHECKPOINT` | 无（必填） | NER checkpoint 路径 |
| `SPEECHSHIELD_WHISPER_MODEL_DIR` | `./whisper_models` | Whisper 模型目录 |
| `SPEECHSHIELD_OUTPUT_DIR` | `/tmp/speechshield_results` | 结果文件输出目录 |
| `SPEECHSHIELD_MAX_UPLOAD_MB` | `100` | 上传音频大小上限（MB） |
| `SPEECHSHIELD_NUM_THREADS` | `min(4, CPU 核数)` | 推理使用的 CPU 线程数；并行处理多个请求时可适当调小 |
| `SPEECHSHIELD_QUANTIZE` | `auto` | CPU 上的 int8 动态量化。`auto` 只量化 Large 模型；`1` 强制量化；`0` 关闭并使用 fp32（约 6 GB 内存，速度明显更慢） |
| `PYTHON` | 自动探测 | `launch.sh` / `ss.sh` 使用的 Python |

性能说明：在本地 4 核 CPU、`testaudio/test_jfk.mp3`（约 11 秒）上，旧版 `--speechshield` 会重复运行 Tiny 两次、Large-v3 两次并使用 beam=5，耗时约 15 分钟；加载 Large-v3 的 fp32 权重本身约需 2 分钟、峰值内存约 7 GB。现在默认路径解码一次 Tiny、一次 Large-v3（原始音频云侧对照），SpeechShield 自身的云侧流程仍按 0.8 置信度阈值按需触发；配合贪心解码，实测约 45 秒（强制云侧流程约 1 分钟）。CPU 上的 Large-v3 默认做 int8 动态量化：加载约 20 秒，权重约 1.6 GB，推理内存约 3 GB；可用 `SPEECHSHIELD_QUANTIZE=0` 关闭量化做 fp32 复现。

## Automatic Speech Recognition

网页方法 **Automatic Speech Recognition** 直接包装仓库里已有的命令行能力：`ss.sh --asr --audio AUDIOFILE`。上传音频后，适配服务调用该命令进行转写，只返回本次输入的真实结果：转写文本既在结果面板中直接显示，也写成 `transcript.txt` 供下载。

```bash
# 命令行使用（网页方法内部调用的就是这条命令，可加 --model / --output）
./ss.sh --asr --audio ./audio/test_jfk.flac --output transcript.txt

# 启动前端 + SpeechShield/ASR 适配服务；ASR 不依赖 NER checkpoint
./launch.sh
```

前端方法页选择 **Automatic Speech Recognition**，上传语音，模型选择 `tiny`（默认，快速、占内存小）或 `large-v3`（准确、较慢，CPU 推理约需 3 GB 内存），点击“开始处理”。处理过程中页面会实时显示模型加载和转写进度（每 10% 帧更新一次，等待期间每 10 秒发送一次心跳）。样例音频为公开的 JFK 演讲片段，`output` 样例是对应的 Whisper 转写文本。

处理过程中，**运行输出 · ss.sh output** 窗口会实时显示 `./ss.sh --asr` 打印的加载和转写进度；处理完成后窗口保留完整内容（stderr 输出、stdout 输出和最终转写文本），并可通过“下载输出”保存为 `ss_output.log`。

网页默认调用同源的流式接口 `POST /asr/process_stream`，接收 `multipart/form-data`：`audio` 文件、`method_id=asr`、`parameters` JSON（例如 `{"model":"tiny"}`）。它返回 NDJSON 事件流：`{"type":"log","line":"..."}` 为进度，`{"type":"result","result":{...}}` 为最终结果，`{"type":"error","error":"..."}` 为失败原因。非流式接口 `POST /asr/process` 保留兼容，参数相同并直接返回下面的 JSON：

```json
{
  "message": "Automatic speech recognition completed with Whisper-tiny.",
  "artifacts": [
    {
      "kind": "text",
      "label": "转写文本 / transcript",
      "filename": "transcript.txt",
      "url": "/results/<run_id>/transcript.txt",
      "content": "And so my fellow Americans ask not what your country can do for you ask what you can do for your country."
    }
  ]
}
```

`artifacts[].content` 让网页直接显示文本，`url` 指向可下载的文本文件。服务新增环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `SPEECHSHIELD_WHISPER_MODEL_DIR` | `./whisper_models` | Whisper checkpoint 目录，同时供 `ss.sh` 与 ASR 接口使用 |
| `SPEECHSHIELD_ASR_TIMEOUT` | `1800` | 单次转写超时秒数 |
| `SPEECHSHIELD_OUTPUT_DIR` | `/tmp/speechshield_results` | 结果文件（含 `transcript.txt`）输出目录 |
| `SPEECHSHIELD_MAX_UPLOAD_MB` | `100` | 上传音频大小上限（MB） |

模型缺失时接口会返回明确错误，按 `./ss.sh --download-models` 准备即可。若服务器只部署前端，需要把 `/asr/` 也反向代理到 8010 端口。

## HTTPS 部署（nginx + systemd）

本机已配置 nginx 作为 HTTPS 入口：前端静态文件由 nginx 提供，SpeechShield 由 systemd 常驻运行。

- 访问地址：`https://139.9.137.125/`，HTTP 会自动 301 跳转到 HTTPS
- 前端静态文件：`/var/www/speechshield`（由 `dist/` 发布）
- 证书：`/etc/ssl/speechshield/fullchain.pem` 与 `privkey.pem`。这是自签名证书，SAN 包含 `139.9.137.125`、`192.168.0.120`、`127.0.0.1`、`localhost`；浏览器首次访问需要手动信任
- 反向代理：`/speechshield/`、`/asr/` 与 `/results/` → `http://127.0.0.1:8010`，其余路径返回 `index.html`
- 服务单元：`/etc/systemd/system/speechshield.service`
- nginx 站点配置：`/etc/nginx/sites-available/speechshield`

常用维护命令：

```bash
# 重新构建并发布前端
npm run build
sudo rsync -a --delete dist/ /var/www/speechshield/

# 后端服务
sudo systemctl status speechshield
sudo systemctl restart speechshield
journalctl -u speechshield -f

# nginx
sudo nginx -t && sudo systemctl reload nginx
```

前端 manifest 使用同源接口路径 `/speechshield/process` 与 `/asr/process`，`vite.config.js` 和 nginx 都会把它们转发到 8010 端口。因此本地 `./launch.sh`（Vite 开发服务器）和线上 nginx 两种方式都能工作；`launch.sh` 检测到 8010 已有健康服务时会直接复用，不会重复启动。

公网访问还需要在云平台安全组放行入站 `80` 与 `443` 端口。当前 `139.9.137.125` 的 443 已验证可从外部访问。

### 升级为受信任证书

自签名证书只适合测试。域名解析到本机、且 80/443 可从公网访问后，把 nginx 配置中的 `server_name _;` 改成实际域名，然后执行：

```bash
sudo certbot --nginx -d your-domain.example.com
```

certbot 会签发 Let's Encrypt 证书并自动改写 nginx 配置；`/var/www/certbot` 已预留 ACME HTTP-01 校验目录。

## 使用流程

1. 在“方法集合”搜索或筛选方法。
2. 进入方法详情页，查看输入、参数、样例和效果说明。
3. 上传自己的图像、音频或视频素材。
4. 调整方法参数，点击“开始处理”。
5. 预览结果，下载结果文件和本次参数记录。

方法页面统一使用 `#/methods/方法ID` 路径。例如 SpeechShield 为 `#/methods/speechshield`。

## 接入自己的算法

每个方法由一份 JSON manifest 描述。前端根据 manifest 生成详情页和参数表单。

最小接入步骤：

1. 在“接入算法”页面填写方法信息、素材输入、参数、样例和 HTTP 接口。
2. 点击“登记到本机预览”，在当前浏览器内测试方法页。
3. 点击“导出配置”，保存为 `public/methods/你的方法ID.json`。
4. 把配置文件名加入 `public/methods/index.json`。
5. 把输入/输出样例放入 `public/samples/`，并确保 manifest 中的路径能访问。
6. 在本组 Fork 中重写根目录 `README.md`，说明本组实际完成内容、运行方式和效果。
7. 运行 `npm test` 与必要的算法服务测试后提交 PR。

HTTP 算法接口需要接收 `multipart/form-data`：

- 每个上传素材按 manifest 中的 `inputs[].name` 作为字段名。
- `method_id` 为方法 ID。
- `parameters` 为 JSON 字符串。

接口返回 JSON：

```json
{
  "message": "算法处理完成。",
  "artifacts": [
    {
      "kind": "image",
      "url": "https://your-server.example/files/result.png",
      "filename": "result.png",
      "label": "处理结果"
    }
  ]
}
```

`artifacts[].kind` 支持 `image`、`audio`、`video`、`json`、`text`。接口需要允许前端来源跨域访问，不要在公开 manifest 中写入密码、Token 或私有密钥。

## 目录结构

```text
public/methods/      方法配置与目录索引
public/samples/      前端展示用输入、输出样例
public/templates/    方法配置模板
src/components/      素材预览、参数表单、处理工作区
src/pages/           方法集合、详情、接入和指南页面
src/services/        浏览器样例处理与 HTTP 调用
src/lib/             manifest 校验、目录加载和本机登记
docs/                使用、接入和提交文档
tests/               Node 测试
speechshield/        SpeechShield 训练、推理和服务适配
whisper_models/      Whisper tiny.pt 与 large-v3.pt 本地模型
audio/               SpeechShield 样例或训练音频
data/                训练标签等生成数据
ckpt/                NER checkpoint 等训练输出
testaudio/           手工测试音频
```

技术栈为 React、Vite、JavaScript、CSS；SpeechShield 使用 Python、Whisper、PyTorch、spaCy 和 FastAPI/Uvicorn。
