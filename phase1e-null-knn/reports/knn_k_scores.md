# Soft kNN-k baselines (length-matched)

Embedder: `intfloat/multilingual-e5-base`
Length policy: Per-row N = |LM predicted skill set| on that test row (rp=1.12); fallback median=35 if empty pred.
n_test=1287, n_train=7341, median LM set size=35

| k | P | R | micro-F1 | (a)% | (d)% |
|--:|--:|--:|---------:|-----:|-----:|
| 5 | 0.176 | 0.178 | 0.177 | 17.60 | 81.63 |
| 10 | 0.194 | 0.197 | 0.196 | 19.43 | 79.68 |
| 20 | 0.198 | 0.200 | 0.199 | 19.77 | 79.31 |

Locked LM Phase1b test F1 (reference): **0.302**

## Full 6-bucket % by k

### k=5

| Bucket | % | n |
|--------|--:|--:|
| a_exact_gold | 17.60 | 8478 |
| b_field_swap | 0.00 | 0 |
| c_same_occupation_capped | 0.78 | 375 |
| d_other_occupation_esco | 81.63 | 39331 |
| e_alt_or_edit_near | 0.00 | 0 |
| f_not_esco | 0.00 | 0 |

### k=10

| Bucket | % | n |
|--------|--:|--:|
| a_exact_gold | 19.43 | 9364 |
| b_field_swap | 0.00 | 0 |
| c_same_occupation_capped | 0.88 | 425 |
| d_other_occupation_esco | 79.68 | 38395 |
| e_alt_or_edit_near | 0.00 | 0 |
| f_not_esco | 0.00 | 0 |

### k=20

| Bucket | % | n |
|--------|--:|--:|
| a_exact_gold | 19.77 | 9527 |
| b_field_swap | 0.00 | 0 |
| c_same_occupation_capped | 0.92 | 443 |
| d_other_occupation_esco | 79.31 | 38214 |
| e_alt_or_edit_near | 0.00 | 0 |
| f_not_esco | 0.00 | 0 |
