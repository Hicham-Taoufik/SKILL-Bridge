# Phase 1b error + near-miss taxonomy (Phase 1c)

Rows: **1287** | Locked exact F1 reference: **0.302** | Soft (alt/edit) F1: **0.305**

## Predicted labels

| Bucket | Count | % |
|--------|------:|--:|
| a_exact_gold | 13536 | 28.87 |
| b_field_swap | 2864 | 6.11 |
| c_same_occupation_capped | 1017 | 2.17 |
| d_other_occupation_esco | 24681 | 52.64 |
| e_alt_or_edit_near | 195 | 0.42 |
| f_not_esco | 4590 | 9.79 |

Field-swap rows: **872**

## Missed gold

```json
{
  "missed_in_same_occ_set": 33231,
  "missed_other": 511,
  "missed_soft_near_pred": 133
}
```
