# 第A125组-SpeechShield：基于端云协同的语音隐私保护

SpeechShield 在本地定位语音中的敏感实体，用白噪声掩码对应片段，再借助云端语音识别恢复完整转写。

## 小组与选题

- 组号：A125
- 选题名称：SpeechShield：基于端云协同的语音隐私保护
- 成员与 GitHub 用户名：吴洵（学号 1120241149，睿信 2424 班，[@Alice-06241820](https://github.com/Alice-06241820)）
- 分工：独立完成华为云服务器租用与部署、论文复现、算法服务与前端接入、实验分析和项目展示
- 方法 ID：`speechshield`

## 成果入口

- 成果仓库：<https://github.com/Alice-06241820/algorithm_research_frontend>
- 当前提交分支：[`speechshield-submission-draft`](https://github.com/Alice-06241820/algorithm_research_frontend/tree/speechshield-submission-draft)
- 根目录运行说明：[`README.md`](https://github.com/Alice-06241820/algorithm_research_frontend/blob/speechshield-submission-draft/README.md)
- 方法配置：[`public/methods/speechshield.json`](public/methods/speechshield.json)，并已登记到 `public/methods/index.json`
- 算法实现：[SpeechShield 核心代码](speechshield/speechshield.py)、[HTTP 服务](speechshield/server.py)、[训练与评估代码](speechshield/train.py)
- 实验流程：[SLURP 复现说明](repro/README.md)
- 附加文档：[平台使用说明](docs/使用说明.md)、[算法接入规范](docs/算法接入规范.md)、[提交指南](docs/算法提交指南.md)、[小组 README 模板](docs/小组README模板.md)、[接入自查清单](docs/接入自查清单.md)、[SpeechShield 说明](speechshield/README.md)
- 样例音频：[输入原音](public/samples/speechshield_date_original.wav)、[掩码试听](public/samples/speechshield_date_masked.wav)

## 本组完成了什么

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| Whisper-Tiny 本地转写、词级时间戳 | 已完成 | `speechshield/speechshield.py`，真实音频处理验证 |
| BiLSTM NER 实体分类 | 已完成 | `speechshield/train.py`、`speechshield/speechshield.py` |
| 实体音频白噪声掩码 | 已完成 | 按时间戳掩码，默认前后各 100 ms |
| Whisper-Large-v3 云端识别及文本恢复 | 已完成 | `speechshield/speechshield.py`、`speechshield/server.py` |
| 前端上传、配置、结果预览和下载 | 已接入 | `public/methods/speechshield.json`、`src/` |
| SLURP 子集实验 | 已运行 | 1,000 条 NER 训练池、1,000 条独立端到端测试，见 `repro/README.md` |

## 输入、输出和参数

输入为单个英文音频文件，配置接受 `audio/*`，单文件上限 100 MB。处理结果包含最终恢复文本、过滤报告 JSON、本地 Tiny 转写、原音 Large-v3 对照转写及运行日志。

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| `edge_threshold` | 0.8 | 本地平均置信度达到阈值时采用本地转写；否则进入掩码后的云端流程 |
| `ner_threshold` | 0.5 | BiLSTM 实体概率判定阈值 |
| `mask_buffer_ms` | 100 | 在实体时间边界前后额外掩码的毫秒数 |
| `noise_rms_factor` | 1.0 | 白噪声 RMS 相对原语音 RMS 的倍数 |
| `beam_size` | 1 | Whisper 解码束宽，1 为贪心搜索 |

## 环境与安装

已验证环境为 Ubuntu 24.04、4 vCPU、8 GiB 内存、40 GiB 系统盘，无 GPU。Large-v3 使用 CPU 动态 INT8 量化。Windows、macOS 和 GPU 环境未单独验证。

需要 Python 3.12、Node.js 22、npm 和 FFmpeg。在仓库根目录执行：

```bash
sudo apt update
sudo apt install -y git curl ffmpeg python3-venv
npm ci
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r speechshield/requirements.txt
bash ss.sh --download-models --model-dir whisper_models
```

NER 检查点需放在 `repro/spacy/ner_large_spacy.pt`。模型权重和 SLURP 数据集不包含在 Git 仓库中。

## 启动与运行

```bash
bash launch.sh --checkpoint repro/spacy/ner_large_spacy.pt --model-dir whisper_models
```

打开 <http://127.0.0.1:5173/#/methods/speechshield>，点击“用样例试一试”或上传英文音频，再点击“开始处理”。处理完成后可预览并下载转写文本和过滤报告。按 `Ctrl+C` 关闭前后端服务。

样例来自 SLURP 真人录音，语句为 “During the timeframe of February 1 and March 16, what meetings occurred?”。掩码试听按一次运行报告的区间重建，白噪声随机细节与在线运行不同。

## 实验复现

NER 训练标签由 Large-v3 转写后使用 spaCy `en_core_web_lg` 生成。1,000 条训练池按 800 条训练、200 条验证划分，端到端测试另用 1,000 条音频。Whisper-Tiny LoRA 使用 SLURP 参考文本训练。数据集按其[官方仓库](https://github.com/pswietojanski/slurp)和[Zenodo 记录](https://zenodo.org/records/4274930)准备，并遵守原数据集许可。

准备好 SLURP 标注和录音后，在已激活的 Python 环境中运行：

```bash
python repro/prepare_slurp.py
python repro/spacy/spacy_labels.py --split train --limit 1000
python speechshield/train.py ner --jsonl repro/spacy/train_large_spacy.jsonl --out repro/spacy/ner_large_spacy.pt --epochs 10 --batch 4 --val-split 0.2
python repro/train_lora_fixed.py
python repro/spacy/spacy_labels.py --split test
python repro/spacy/run_eval.py --variant zeroshot
python repro/spacy/run_eval.py --variant finetuned --adapter repro/checkpoints/lora_tiny_slurp
python repro/spacy/summarize.py
```

脚本完成后会在服务器的 `repro/spacy/` 目录生成实验输出文件。这些文件不纳入本仓库。

## 提交自查

- [ ] 标题包含实际组号与明确选题，每组复用同一个成果 PR。
- [x] 已重写本组提交分支根目录的 `README.md`，不是平台模板或 baseline README 的原样副本。
- [x] README 写明本组实现内容、输入输出、参数、环境与可操作的运行步骤。
- [x] 所有附加文档都在根目录 README 中有可点击入口。
- [x] 方法 JSON、索引新增项、样例和代码/版本入口完整。
- [x] 已说明真实完成情况、接口可用性、测试结果和已知限制。
- [x] 未提交模型权重、环境压缩包、用户任务文件或服务凭据。
