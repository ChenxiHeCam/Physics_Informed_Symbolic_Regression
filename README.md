# PISR: Physics-Informed Symbolic Regression

PISR learns representations of numerical datasets and symbolic expressions. At inference it generates candidate expressions, fits their constants, and selects an expression using prediction error and complexity. The trained weights are reused across datasets. Physics and mathematics expression records supply the synthetic training data; this implementation applies no conservation-law or dimensional-consistency filter.

## Recovering equations and their physical approximations from observations

Chenxi He and Jingqiu Chen

[Download the fixed benchmark inputs, scoring observations and reference equations](benchmarks/pisr-1330). The benchmark comprises 978 problems from physical-formula sources and 352 cross-domain problems. The 797 core physics problems form a subset of the 978. AI Feynman (120 problems) is reported separately. Inference seeds are 11, 23 and 37.

### Reproduce the reported recovery counts

From the repository root, with Python 3:

```sh
python scripts/reproduce_recovery.py
```

The script groups [18,552 per-run outcomes](results/run-outcomes.csv) and checks every denominator and count in [the published comparison tables](results/benchmark-recovery.csv). Numerical recovery requires held-out R² above 0.99, with exact prediction credited for constant targets in the PISR analysis. Structural recovery includes direct structural matches and accepted mathematical approximations under the sampled conditions. Joint recovery requires both outcomes for the same candidate. Each method, problem and inference seed contributes at most one count per metric. For PISR the recorded outcomes include follow-up generation. Structural decisions in the CSV are the archived reviews.

PISR recovered both the numerical response and the structure in 1,883 of 3,990 benchmark runs. On the core physics subset, PISR achieved 1,117 joint recoveries in 2,391 runs, PSE achieved 1,273 and PySR achieved 1,525. The [external evaluation](results/external-conditions.csv) reports held-out scores for four methods under 21 conditions. The [worked formula examples](results/worked-formula-examples.json) accompany the supplementary comparisons.

## Entry points

| Task | Files |
|---|---|
| Generate equation–dataset pairs and a training cache | [code/data/README.md](code/data/README.md) maps the generators, inputs, outputs and cache builder. |
| Train the paired encoders and base decoder | code/train/train_manifold.py |
| Train the conditional flow | code/train/train_flow.py |
| Train the conditioned equation decoder | code/train/train_dec7.py |
| Build the retrieval index | code/train/build_zf_index_cache.py |
| Run inference | code/train/eval_dec7.py |

Earlier experiments also remain in code/. The entry points above identify the released stages.

## Inference assets

The [Zenodo record](https://doi.org/10.5281/zenodo.21618861) contains the released checkpoints and index. Use the local filenames below for inference. Match downloaded artifacts to the SHA-256 digests in [the asset manifest](code/model-assets.sha256) and rename them locally. Inference requires these five files under weights/:

```text
weights/manifold.pt
weights/flow.pt
weights/dec7.pt
weights/zf_index.npy
weights/zf_raw.npy
```

The public Zenodo file list checked on 11 December 2026 included the first four files. Its archived code/data bundle was previously checked and also lacked zf_raw.npy. The complete asset set must be deposited before this public release supports standalone inference. zf_meta.jsonl is additionally required when using a pointer-enabled decoder; the archived decoder has pointer copying disabled.

## One-task inference check

After obtaining all five assets, run from the repository root:

```bash
python -m pip install torch numpy scipy sympy scikit-learn requests
python code/train/eval_dec7.py \
  --base weights/manifold.pt \
  --flow weights/flow.pt \
  --dec weights/dec7.pt \
  --index weights/zf \
  --real benchmarks/feynman.jsonl \
  --n 1 --K 1 --D 1 --dump smoke_result.json
```

The index argument is a prefix, without _index.npy: the evaluator reads both _index.npy and _raw.npy. Explicit base and flow paths avoid reliance on the training machine's stored path and ensure that the supplied flow checkpoint is loaded. For token-conditioned checkpoints, the flow receives the data-token sequence.

This small check exercises inference; it is not a benchmark result. K and D control decoder samples per round and the number of rounds. Constants are fitted after decoding. Performance comparisons require the same task population, input split, time budget, candidate selection and scoring rule. Historical baseline_outputs/ do not by themselves establish such a comparison.

## Data and training provenance

The generators read prepared formula records and semantic tags. The raw master/augmentation corpus, semantic-tag file and executed July cache are absent from the public code/data ZIP. The [data guide](code/data/README.md) identifies the required inputs and commands for constructing a new cache from supplied sources.

The original cache's accepted-expression list, pair-shard hashes, inherited sampling settings and sampled training-row IDs have not been recovered. Archived weights can be evaluated once the required inference assets are available; exact reconstruction of their training data is not currently supported. Upstream expression counts are not counts of confirmed training examples. A newly sampled dataset also does not establish that its equation was absent from training.

## Repository contents

- benchmarks/: the released physics-expression, cross-domain and Feynman task JSONL files.
- baseline_outputs/: historical per-task predictions.
- case_studies/: source-data access and extraction notes.
- figures/ and historical plotting scripts: materials from earlier experiments. The current numerical comparisons are in results/.

## License and citation

Source code is MIT licensed. Project-created data and model weights are CC-BY-4.0; third-party data retain their providers' terms. Cite the accompanying paper and [Zenodo release](https://doi.org/10.5281/zenodo.21618861).
