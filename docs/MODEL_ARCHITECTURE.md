# MODEL ARCHITECTURE

EvidenceFusion core components:

1. `backbone.py` — encoder wrapper for pretrained encoders (DeBERTa/ModernBERT/SciBERT). Provides pooled token embeddings.
2. `evidence_encoder.py` — modality-specific encoders that map text/table/figure inputs to fixed-size vectors.
3. `fusion.py` — fusion strategies (Mean, Attention, HMEF). HMEF performs modality-level self-attention followed by cross-attention with the claim.
4. `classifier.py` — MLP head producing logits for the 5-class classification.
5. `model.py` — high-level `EvidenceFusionModel` that composes encoder, fusion and classifier.

Design principles:

- Modular and pluggable: encoders and fusion strategies are swappable via configuration.
- Keep encoder loading separate from the model graph so offline development and unit tests do not require downloading HF weights.
- Provide clear interfaces for ablation: replace `fusion` with `MeanFusion` or `AttentionFusion` for controlled comparisons.
