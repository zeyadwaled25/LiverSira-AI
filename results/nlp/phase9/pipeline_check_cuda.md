# Phase 9 pipeline check (Validation, cuda)

Written by `scripts/nlp/pipeline_check.py` at commit `6e8b703`. 1389 Validation studies; Test and Challenge-B were not opened. Aggregates only.

| Check | Equal | n |
|---|---|---|
| Liver-only text of the full report = stored liver-only text | 1389 | 1389 |
| C3 seed 42, all four fields = stored 6.2 Validation predictions | 1389 | 1389 |
| C3 count | 1389 | 1389 |
| C3 segments | 1389 | 1389 |
| C3 attenuation | 1389 | 1389 |
| C3 diameter_cm | 1389 | 1389 |
| Pipeline count = H from parser v1.2 + stored C3 | 1389 | 1389 |

**Passed.**

## Descriptive (decides nothing)

- Count source: C3 740, None 20, parser_v1_2 629
- Review flags: count_abstained 20
- Reports flagged for review: 20 of 1389
- P1 positive: 220 of 1389
- Device `cuda`; checks 2 and 3 took 13.9 s
