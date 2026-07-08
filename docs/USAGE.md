# Usage (training & ablation)

Train a model (requires tokenizer/model access or local checkpoint):

```bash
export HTTP_PROXY=... # if needed
export HTTPS_PROXY=...
PYTHONPATH=. python -m track1.train \
  --train-data outputs/track1/train.jsonl \
  --val-data outputs/track1/val.jsonl \
  --model-name microsoft/deberta-v3-base \
  --fusion hmef \
  --output-dir outputs/track1/model_hmef \
  --batch-size 8 --epochs 3 --max-length 512
```

Run fusion ablation (MeanFusion):

```bash
PYTHONPATH=. python -m track1.train --train-data outputs/track1/train.jsonl --val-data outputs/track1/val.jsonl --fusion mean --output-dir outputs/track1/model_mean
```

Notes:
- The training script computes pooled embeddings via the specified HF encoder and passes them to the `EvidenceFusionModel`.
- The best model weights are saved to `output-dir/model.pt` and a small config `config.json`.
