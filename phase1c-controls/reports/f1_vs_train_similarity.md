# F1 vs nearest-train-concept similarity

Similarity = max cosine (multilingual-e5-base) between test query and mean train-concept embedding.

| Bin | sim range | n | micro-F1 | mean sim |
|-----|-----------|--:|---------:|---------:|
| 0 | [0.870, 0.902] | 258 | 0.312 | 0.894 |
| 1 | [0.902, 0.909] | 257 | 0.318 | 0.906 |
| 2 | [0.909, 0.914] | 257 | 0.317 | 0.912 |
| 3 | [0.914, 0.921] | 257 | 0.316 | 0.917 |
| 4 | [0.921, 0.940] | 258 | 0.236 | 0.926 |

Overall n=1287, overall F1=0.302
