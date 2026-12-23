# 第A125组-SpeechShield：基于端云协同的语音隐私保护

SpeechShield 在本地识别并定位语音中的敏感实体，以白噪声遮盖相应音频片段，再调用云端语音识别模型处理掩码音频，最后恢复转写文本。

## 1. 小组与项目

| 项目 | 内容 |
| --- | --- |
| 组号 | A125 |
| 选题 | SpeechShield：基于端云协同的语音隐私保护 |
| 成员 | 吴洵（GitHub：[@Alice-06241820](https://github.com/Alice-06241820)） |
| 班级 | 睿信 2424 班 |
| 分工 | 独立完成服务器租用与部署、论文复现、算法服务和前端接入、实验分析及项目展示 |
| 方法 ID | `speechshield` |
| 当前分支 | `speechshield-submission-draft` |

## 2. 论文与实现来源

- 论文：Afsara Benazir、Felix Xiaozhu Lin，*Safeguarding Privacy in Edge Speech Understanding with Tiny Foundation Models*，SEC 2025，[DOI](https://doi.org/10.1145/3769102.3770609)。
- 数据集：[SLURP](https://github.com/pswietojanski/slurp)，真人录音来自 [Zenodo 记录 4274930](https://zenodo.org/records/4274930)。使用前请遵守数据集原有许可。
- 实现代码：[`speechshield/`](speechshield/)，服务入口为 [`speechshield/server.py`](speechshield/server.py)，前端配置为 [`public/methods/speechshield.json`](public/methods/speechshield.json)。

## 3. 本组实现

| 功能 | 状态 | 位置与验证 |
| --- | --- | --- |
| Whisper-Tiny 词级转写与时间定位 | 已实现 | `speechshield/speechshield.py`，服务真实音频验证 |
| BiLSTM NER 实体预测 | 已实现 | `speechshield/speechshield.py`、`speechshield/train.py` |
| 实体音频白噪声掩码 | 已实现 | `speechshield/speechshield.py`，掩码缓冲默认前后各 100 ms |
| Whisper-Large-v3 云侧转写与恢复 | 已实现 | `speechshield/speechshield.py`、`speechshield/server.py` |
| 前端上传、参数输入、结果预览与下载 | 已接入 | `public/methods/speechshield.json`、`src/` |
| SLURP 子集对照实验 | 已运行 | `repro/`、`Exp_results/spacy/Table5.md` |

当前样例使用 SLURP 真人短句 “During the timeframe of February 1 and March 16, what meetings occurred?”。页面展示原音与按一次运行区间重建的掩码试听。在线处理会重新生成白噪声，随机噪声细节与试听文件不同。

## 4. 输入、参数与输出

输入为单个英文音频文件，前端配置允许 `audio/*`，单文件上限 100 MB。方法参数如下。

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| 本地置信度阈值 `edge_threshold` | 0.8 | 平均置信度达到阈值时采用本地转写；否则进入掩码云端流程 |
| 敏感词阈值 `ner_threshold` | 0.5 | BiLSTM 实体概率判定阈值 |
| 掩码缓冲 `mask_buffer_ms` | 100 | 在实体时间边界前后各扩展的毫秒数 |
| 噪声强度 `noise_rms_factor` | 1.0 | 白噪声 RMS 相对原始语音 RMS 的倍数 |
| 解码束宽 `beam_size` | 1 | Whisper 解码束宽，1 为贪心搜索 |

服务返回恢复后的转写、过滤报告 JSON、本地 Tiny 转写、原音 Large-v3 对照转写及运行日志，页面支持预览与下载。

## 5. 环境与运行

已验证环境为 Ubuntu 24.04、4 vCPU、8 GiB 内存、40 GiB 系统盘，无 GPU。Large-v3 在 CPU 上使用动态 INT8 量化。Windows、macOS 和 GPU 环境尚未单独验证。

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

NER 权重默认应位于 `ckpt/ner.pt`。使用本组 spaCy 版训练权重时，将其准备为 `repro/spacy/ner_large_spacy.pt`，再启动：

```bash
bash launch.sh --checkpoint repro/spacy/ner_large_spacy.pt --model-dir whisper_models
```

打开 `http://127.0.0.1:5173/#/methods/speechshield`，点击“用样例试一试”或上传英文音频，再点击“开始处理”。查看“处理结果”，可下载转写和过滤报告。前端运行时调用 `/speechshield/process` 接口。

## 6. 实验复现

NER 标签由 Large-v3 转写后使用 spaCy `en_core_web_lg` 自动生成。NER 训练池为 1,000 条，按 800 条训练、200 条验证划分。端到端测试使用独立的 1,000 条音频。Whisper-Tiny LoRA 使用 SLURP 参考文本训练。

在已准备好 SLURP 数据和模型的环境中，按顺序运行：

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

实验结果保存在 `repro/spacy/Table5.md` 和 `repro/spacy/summary.json`。端到端结果是 1,000 条子集实验，不等同于论文全量 SLURP-clean 评估。

## 7. 验证与已知限制

- `npm test`：9 项测试通过。
- `npm run build`：构建通过。
- 服务健康检查与真实音频处理已验证。
- 当前服务器使用 CPU，Large-v3 推理和批量标注耗时较长。
- NER 使用 1,000 条伪标注样本训练，验证集最佳 F1 为 0.7352；实体可能漏检或误检。
- 历史 Table 5 结果产生于词元对齐修复之前。之后修复了时间戳词与 Whisper 词元的映射，但尚未据此重跑完整 Table 5。
- 网页处理会上传原音至本机算法服务，并额外运行原音 Large-v3 对照识别；不要上传不适合传输的私人录音。
- 接口当前生成的运行结果文件保存在服务器结果目录，清理由服务端运行配置管理。
