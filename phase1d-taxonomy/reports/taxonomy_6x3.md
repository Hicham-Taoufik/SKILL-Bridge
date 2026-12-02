# Phase 1d — 6×3 predicted-label taxonomy

Denominator = multiset of predicted essential∪optional labels after normalisation. First match wins: a→f.

| Bucket | LM Phase1b test | kNN-1 | LM train sample |
|--------|----------------:|------:|----------------:|
| (a) exact gold | 24.92% (10973) | 18.03% (8668) | 34.35% (11369) |
| (b) field swap | 6.52% (2870) | 0.00% (0) | 6.90% (2283) |
| (c) same-occ uncapped | 1.63% (719) | 0.82% (396) | 1.63% (539) |
| (d) other-occ ESCO | 56.34% (24814) | 81.15% (39019) | 48.24% (15965) |
| (e) alt / near | 0.17% (74) | 0.00% (0) | 0.21% (71) |
| (f) not ESCO | 10.42% (4590) | 0.00% (0) | 8.67% (2869) |

| **Total tokens** | 44040 | 48083 | 33096 |

## Exact F1 (recomputed; locked Phase1b/1c unchanged)

| System | P | R | F1 | F1 if (c) as TP |
|--------|--:|--:|---:|----------------:|
| LM Phase1b test | 0.314 | 0.291 | 0.302 | 0.315 |
| kNN-1 | 0.180 | 0.182 | 0.181 | 0.189 |
| LM train sample | 0.412 | 0.367 | 0.388 | 0.401 |

## Scoring notes

- Bucket (b) treated as TP under essential∪optional F1: **yes** — Essential∪optional exact F1 is field-agnostic: a gold label predicted in the opposite essential/optional field is still a TP (bucket b).
- Multiset vs set: Taxonomy denominator counts every predicted essential∪optional token after normalisation (multiset). Exact F1 scorer uses sets per row (duplicates collapse).
