# EXPERIMENT PLAN (Ablations & Baselines)

Planned experiments for EvidenceFusion:

1. Baselines
   - Text-only with DeBERTa-v3-base
   - SciBERT text-only

2. Modality ablations (using HMEF as fusion)
   - Text only
   - Text + Table captions
   - Text + Figure captions
   - Text + Table + Figure

3. Fusion ablations (Text + Table + Figure)
   - MeanFusion
   - AttentionFusion
   - HMEFFusion (ours)

4. Encoder ablations
   - DeBERTa-v3-base
   - DeBERTa-v3-large (if GPU memory permits)
   - ModernBERT / SciBERT

5. Evaluation metrics
   - Track1 Macro-F1 + PEM (use `offline_eval`)
   - Per-label precision/recall

Notes: run each ablation with 3 seeds and report mean/std.
