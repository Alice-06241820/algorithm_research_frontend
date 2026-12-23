# SpeechShield 语音隐私保护

## 1. 安装环境

在 Ubuntu 24.04 下使用 Python 3.12、Node.js 22 和 npm。以下命令在同一个终端执行。

```bash
sudo apt update
sudo apt install -y git curl ffmpeg python3-venv
git clone -b speechshield-submission-draft https://github.com/Alice-06241820/algorithm_research_frontend.git
cd algorithm_research_frontend
npm ci
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r speechshield/requirements.txt
```

## 2. 准备模型

下载 Whisper-Tiny 和 Whisper-Large-v3 到 `whisper_models/`。

```bash
bash ss.sh --download-models --model-dir whisper_models
```

将训练好的 NER 权重放在 `repro/spacy/ner_large_spacy.pt`。如果没有权重，先按[训练步骤](repro/README.md#训练-ner)生成。

## 3. 启动网页和算法服务

```bash
bash launch.sh --checkpoint repro/spacy/ner_large_spacy.pt --model-dir whisper_models
```

打开 [SpeechShield 页面](http://127.0.0.1:5173/#/methods/speechshield)，点击「用样例试一试」或上传英文音频，再点击「开始处理」。完成后可在「处理结果」中下载转写文本和过滤报告。

按 `Ctrl+C` 停止服务。下次运行时，在仓库根目录执行第 3 步即可。

[运行 Table 5 对照实验](repro/README.md#运行-table-5-对照实验)
