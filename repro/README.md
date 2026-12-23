# SLURP 子集复现

在仓库根目录执行。实验环境为 Ubuntu 24.04、4 vCPU、8 GiB 内存，Large-v3 在 CPU 上动态量化。需要 Python 3.12、FFmpeg、Node.js 22 和 npm。请按[SLURP 官方说明](https://github.com/pswietojanski/slurp)准备标注和[真人录音](https://zenodo.org/records/4274930)。标注位于 datasets/slurp/dataset/slurp/，录音位于 datasets/slurp/audio/slurp_real/。请遵守原数据集许可。示例来自 SLURP 的 audio-1501152313-headset.flac，试听版根据历史掩码区间重建。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r speechshield/requirements.txt
python -m spacy download en_core_web_lg
python -c "import whisper; [whisper._download(whisper._MODELS[n], 'whisper_models', False) for n in ('tiny','large-v3')]"
python repro/prepare_slurp.py
python repro/spacy/spacy_labels.py --split train --limit 1000
python speechshield/train.py ner --jsonl repro/spacy/train_large_spacy.jsonl --out repro/spacy/ner_large_spacy.pt --epochs 10 --batch 4 --val-split 0.2
npm ci
bash launch.sh --checkpoint repro/spacy/ner_large_spacy.pt --model-dir whisper_models
```

打开 http://127.0.0.1:5173/#/methods/speechshield ，选择日期样例并运行。查看转写及过滤报告。首次运行要加载模型，CPU 上批量任务可能持续数小时。网页未加载微调适配器。

## Table 5 对照

在已激活的 Python 环境下执行。LoRA 使用训练集参考文本，NER 用 800 条伪标注样本训练、200 条验证。两个版本评估同一批 1,000 条独立样本。

```bash
python repro/train_lora_fixed.py
python repro/spacy/spacy_labels.py --split test
python repro/spacy/run_eval.py --variant zeroshot
python repro/spacy/run_eval.py --variant finetuned --adapter repro/checkpoints/lora_tiny_slurp
python repro/spacy/summarize.py
```

结果保存在 repro/spacy/。切换权重或代码前请归档旧结果，避免续跑时混用记录。历史统计早于词元对齐修复。当前实现仍需核对前导空格编码，恢复逻辑只使用本地实体与云端转写。无实体句计为完全过滤，整体均值可能偏高。另一路早期实验使用 SLURP 自带标注，入口为 run_threshold_experiment.py，需单独训练对应权重。
