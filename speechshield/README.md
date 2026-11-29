# SpeechShield 参考实现

论文: *Safeguarding Privacy in Edge Speech Understanding with Tiny Foundation Models* (Benazir & Lin, SEC'25)
官方代码: https://github.com/afsara-ben/whisper-ner （较乱，本实现以论文为准重新组织）

## 复现步骤

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_lg

# 可选：如果 Whisper 自动下载经常因网络/SSL 失败，先准备本地模型目录。
# 运行时需要 tiny.pt（端侧）和 large-v3.pt（云侧）。
export SPEECHSHIELD_WHISPER_MODEL_DIR=/absolute/path/to/whisper-models

# 1. 先准备一批训练音频（wav/mp3/flac/m4a），然后生成伪标注。
#    data/train.jsonl 不随仓库提供，必须由这一步生成。
python train.py labels --audio-dir /path/to/training-audio --out data/train.jsonl --model-dir "$SPEECHSHIELD_WHISPER_MODEL_DIR"

# 2. （实验性）LoRA 微调 Whisper-Tiny，rank=32
#    注意：当前推理路径还不加载 LoRA adapter；主流程依赖 NER checkpoint。
python train.py finetune --jsonl data/train.jsonl --out ckpt/lora_tiny

# 3. 训练 BiLSTM 实体分类器（6.9M 参数）
#    数据量足够时默认按 80/20 切分，并按 validation F1 保存 checkpoint。
python train.py ner --jsonl data/train.jsonl --out ckpt/ner.pt

# 4. 评估 NER 与端到端阈值表现
python eval.py --jsonl data/train.jsonl --ner ckpt/ner.pt --model-dir "$SPEECHSHIELD_WHISPER_MODEL_DIR"

# 5. 端到端推理（--beam-size 1 为默认贪心解码，最快）
python speechshield.py --audio input.wav --ner ckpt/ner.pt --edge-threshold 0.9

# 根目录脚本提供同样的方法参数；--with-baseline 会额外转写原始音频做对照。
./ss.sh --speechshield --audio input.wav --edge-threshold 0.9 \
  --ner-threshold 0.5 --mask-buffer-ms 100 --noise-rms-factor 1 \
  --beam-size 1 --with-baseline
```

本地模型查找顺序为：`SPEECHSHIELD_WHISPER_MODEL_DIR` / `--model-dir`、
仓库 `models/`、仓库 `whisper-models/`、仓库根目录。只要这些位置已有
`tiny.pt` 与 `large-v3.pt`，脚本和运行时都会直接复用本地文件，不会重新下载。

## 接入前端

本目录提供 `server.py`，用于适配根目录前端的 multipart/form-data 算法接口：

```bash
export SPEECHSHIELD_NER_CHECKPOINT=/absolute/path/to/ckpt/ner.pt
export SPEECHSHIELD_WHISPER_MODEL_DIR=/absolute/path/to/whisper-models
python -m uvicorn speechshield.server:app --host 127.0.0.1 --port 8010
```

启动根目录前端后，目录中会出现 **SpeechShield 敏感语音过滤** 方法。前端上传字段为
`audio`，参数为 `edge_threshold`、`ner_threshold`、`mask_buffer_ms`、
`noise_rms_factor` 和 `beam_size`。`edge_threshold` 默认取论文推荐范围下沿 0.8，
使高置信度音频直接走本地快速路径。结果页始终会用 Whisper-Large-v3 转写原始音频，
作为与恢复结果对照的云端转写；`edge_threshold` 只决定 SpeechShield 自身的云侧
掩码流程是否触发，不再影响云端对照是否出现。服务返回 `transcript.txt` 与
`report.json` 两个结果文件，以及本地/云端转写对照和过滤日志。

两种方法调用方式都接受这些参数：前端提交 `parameters` JSON，FastAPI
交互控制台（`/docs`）可直接填写同名的独立表单字段。服务会缓存已加载的
Whisper/NER 模型，并在流式请求中复用同一个引擎，不再为每个请求重新启动
`ss.sh` 并重新读取 Whisper-Large-v3 权重。`beam_size=1`（默认）使用
贪心解码，比论文的 `beam_size=5` 在 CPU 上快约 4 倍。CPU 上的 Large 模型默认做
int8 动态量化（`SPEECHSHIELD_QUANTIZE=auto`），加载约 20 秒、权重约 1.6 GB；
需要完全 fp32 复现时设置 `SPEECHSHIELD_QUANTIZE=0`。如果
`SPEECHSHIELD_NER_CHECKPOINT` 未设置或文件不存在，`/process` 会直接返回错误，
而不会使用随机初始化的 NER。

注意：当前运行路径按论文设置使用 Whisper-Tiny 作为端侧模型，并使用
Whisper-Large-v3 作为云侧掩码音频 ASR。`train.py labels` 仍默认使用 Whisper-Tiny
生成本地伪标注；如需完全复现论文的伪标注策略，可单独扩展 label 生成模型。

## 论文关键超参数（已内置于代码）

| 组件 | 设置 |
|---|---|
| 端上模型 | Whisper-Tiny, 39M 参数, 冻结 |
| 云侧模型 | Whisper-Large-v3，用于掩码音频转写 |
| NER 分类器 | Embedding(51865->128) + 3 层 BiLSTM(128) + FC，6.9M 参数 |
| NER 训练 | AdamW lr=1e-3, batch=4, 10 epochs, BCEWithLogitsLoss, 阈值 0.5 |
| 训练数据 | 必须实体句+非实体句混合（论文 Table 4：混训 0.91 vs 纯实体 0.68） |
| LoRA 微调 | rank=32, dropout=0.05, lr=1e-3, batch=16, 5 epochs, 混合精度 |
| 掩码 | 白噪声，实体前后各 100ms 缓冲（静音会导致云端幻觉并提前停止） |
| 恢复 | 置信度对齐合并；本地实体段无条件保留；delta 偏向本地 |
| 边缘阈值 | 平均置信度 >= 0.8~0.9 时完全本地处理，不上传 |

## 预期指标（SLURP-clean, 论文 Sec.7）

- 实体过滤率 ~0.83（token-based）
- 端到端 WER ~0.11（finetuned + 阈值 0.9）
- 内存 < 100MB，RTF ~2.3（树莓派 4B）

## 注意事项

- `speechshield.py` 中的 `transcribe_words` 同时返回词序列和 token 分组；
  NER 推理按 token 打标，再按词聚合（任一个 token 为实体则该词为实体）。
- `train.py labels` 会把每个词对应的 Whisper token IDs 写入 `data/train.jsonl`；
  旧版 JSONL 没有该字段时，`train.py ner` 会回退到按词重新 tokenize。
- 评估时记得先对文本做归一化（`whisper.normalizers.EnglishTextNormalizer`），
  否则 WER 会因标点/大小写差异被高估。
- 隐私指标应基于**云端返回的原始转录**（恢复前）计算泄露；`eval.py`
  使用 `report["cloud_transcript"]` 计算 token-based filter rate。
