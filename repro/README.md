# SLURP 实验

在仓库根目录执行。先完成[环境安装和 Whisper 模型下载](../README.md)。

## 训练 NER

下载 [SLURP 标注](https://github.com/pswietojanski/slurp)和[真人录音](https://zenodo.org/records/4274930)，用 1,000 条耳麦录音生成实体标签并训练模型。

```bash
source .venv/bin/activate
python -m spacy download en_core_web_lg
git clone --depth 1 https://github.com/pswietojanski/slurp.git datasets/slurp
mkdir -p datasets/slurp/audio
curl -fL -C - https://zenodo.org/records/4274930/files/slurp_real.tar.gz -o datasets/slurp/audio/slurp_real.tar.gz
tar -xzf datasets/slurp/audio/slurp_real.tar.gz -C datasets/slurp/audio
python repro/prepare_slurp.py
python repro/spacy/spacy_labels.py --split train --limit 1000
python speechshield/train.py ner --jsonl repro/spacy/train_large_spacy.jsonl --out repro/spacy/ner_large_spacy.pt --epochs 10 --batch 4 --val-split 0.2
```

生成 `repro/spacy/ner_large_spacy.pt` 后，返回[启动网页和算法服务](../README.md#3-启动网页和算法服务)。

## 运行 Table 5 对照实验

完成 NER 训练后，依次微调 Whisper-Tiny、标注测试集并评估两组模型。

```bash
source .venv/bin/activate
python repro/train_lora_fixed.py
python repro/spacy/spacy_labels.py --split test
python repro/spacy/run_eval.py --variant zeroshot
python repro/spacy/run_eval.py --variant finetuned --adapter repro/checkpoints/lora_tiny_slurp
python repro/spacy/summarize.py
```

结果保存在 `repro/spacy/Table5.md` 和 `repro/spacy/summary.json`。
