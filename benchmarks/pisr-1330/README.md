# PISR benchmark data

The 1,330 tasks include 978 from physics formula collections and 352 from the cross-domain collection. The core physics comparison uses 797 of the 978. The separate AI Feynman comparison is outside this dataset.

Each gzip-compressed JSON Lines file has one record per problem in the same order. Join records using `law_id`. Column arrays at a common offset form one observation.

| File | Contents and use |
|---|---|
| [Fitting and ranking inputs](inputs/fit_rank.jsonl.gz) | Target, predictor names, source collection and column arrays. Fit candidate constants on `fit` and select candidates on `rank`. |
| [Scoring observations](assessment/score.jsonl.gz) | Evaluate the selected equation on `score`. |
| [Reference equations](assessment/reference_register.jsonl.gz) | Source expressions, evaluation references and task-specific interpretation notes for structural assessment. |

For a blind run, give the model only the fitting and ranking inputs. Open the scoring observations and references after selection. Some tasks have constant targets or repeated observations; retain all tasks and consult the manuscript for scoring conventions.

```python
import gzip
import json

with gzip.open("benchmarks/pisr-1330/inputs/fit_rank.jsonl.gz", "rt", encoding="utf-8") as stream:
    first = json.loads(next(stream))
print(first["law_id"], first["target"], first["predictors"])
```
