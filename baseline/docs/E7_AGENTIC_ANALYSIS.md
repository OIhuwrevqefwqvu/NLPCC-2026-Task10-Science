# E7 Agentic Experiment Analysis

> dev300 全量 · 2026-07-04 · 对比 E5

## 0. Official metrics (offline_eval)

| 系统 | Score | Macro-F1 | PEM | 句准确率 |
|------|-------|----------|-----|----------|
| E5 | **0.493** | 0.285 | **0.700** | **0.937** |
| E7 | 0.129 | 0.206 | 0.053 | 0.609 |
| Δ | **−0.364** | −0.079 | **−0.647** | −0.328 |

## 1. Trigger & throughput
- total sentences: 1538
- flat_direct (= E5 path): 872 (56.7%)
- verify triggered: 666 (43.3%)
  - suspected_negative: 24
  - decompose_verify: 642
- overrides (flat→final): 605
- atomic claims parsed (sum): 1887

## 2. Sentence-level accuracy (multi-label gold)
- flat accuracy: 93.63% (1440/1538)
- agentic final accuracy: 60.92% (937/1538)
- delta final−flat: -32.70 pp

## 3. Verify utility (non-flat_direct only)
- corrected (flat wrong → final right): 31
- worsened (flat right → final wrong): 534
- unchanged: 101
- net utility: -503

## 4. Flat→Final transitions (top overrides)
- Supported → Unsupported Entity: 301
- Supported → Contradiction: 272
- Contradiction → Supported: 14
- Supported → Unsupported Causal Mechanistic: 11
- Supported → Scope Overgeneralization: 7

## 5. vs E5 predictions
- E5 sentence accuracy: 93.69%
- agentic fixes E5 errors: 32
- agentic breaks E5 hits: 536
- net vs E5: -504

## 6. Paper note
- Report official Score/Macro-F1/PEM via `offline_eval/evaluate.py`.
- This report is for ablation / error analysis subsection.
