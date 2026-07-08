# E10 GRACE Experiment Analysis

> decisions=1548 pred=dev300_grace.jsonl

## 1. Trigger distribution

- `probe_override`: 708 (45.7%)
- `probes_all_clear`: 697 (45.0%)
- `router_empty`: 125 (8.1%)
- `flat_negative_confirmed`: 18 (1.2%)

## 2. Probe activation

- `ENT`: 749
- `SCO`: 570
- `CON`: 337
- `CAU`: 233

## 3. Override & witness

- overrides: 717
- witness rejected (violated→insufficient): 72

## 4. Sentence-level accuracy (multi-label gold)

- flat correct: 1449/1548
- final correct: 889/1548
- verify help (flat wrong→final right): 71
- verify hurt (flat right→final wrong): 631
- net utility: -560

## 5. Top flat→final transitions

- Supported → Unsupported Entity: 467
- Supported → Unsupported Causal Mechanistic: 118
- Supported → Scope Overgeneralization: 114
- Supported → Contradiction: 9
- Contradiction → Supported: 6
- Contradiction → Scope Overgeneralization: 2

## 6. vs E5

- grace fixes E5 errors: 70
- grace breaks E5 hits: 631
- net vs E5: -561
