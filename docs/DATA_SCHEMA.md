# Track1 DATA SCHEMA

This document describes the canonical dataset schema used by EvidenceFusion.

Fields (per record):

- `id` (str): unique record identifier.
- `claim_text` (str) or `claim_sentence` (str): full claim paragraph or single sentence.
- `sentences` (list[str]): optional list of sentences extracted from the claim paragraph. If not present, `claim_sentence` or `claim_text` will be used.
- `text_evidence` (list[str]): textual evidence items (paragraphs, snippets).
- `table_caption` (list[str]): captions or textual summaries of tables.
- `figure_caption` (list[str]): captions or textual summaries of figures.
- `evidence_bundle` (list[dict]): legacy field (backward compatibility). The pipeline will extract text captions from this field when present.
- `labels` (list[str] or str): per-sentence label(s), one of the standard Track1 labels.

Notes:
- The pipeline accepts both the legacy `evidence_bundle` and the new modality-specific fields. `build_dataset.py` and `Track1SentenceDataset` will normalize records into examples with the keys `input_text`, `claim_sentence`, and `evidence_text`.
