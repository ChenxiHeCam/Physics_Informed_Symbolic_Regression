# Data construction entry points

This directory contains processing code. gen_dataside.py and gen_numeric.py read prepared formula records; they do not retrieve equations from original publications. build_cache.py converts their accepted outputs into arrays for training.

| Stage | Input | Output |
|---|---|---|
| gen_dataside.py | Master and augmented formula records, with output-variable hints where available | Compressed equation–dataset pairs; algebraic forward evaluation is used when an output can be isolated. |
| gen_numeric.py | The same source record formats | Additional pairs produced through numerical solution. |
| build_cache.py | An explicit comma-separated list of compressed pair shards | Flat numerical data, row offsets, shapes, expression tokens/constants, dimensions and exprs.txt. |

Shared variable-class ranges, validity checks and noise logic are in gen_data_pairs.py. AST conversion is in ast_grammar.py. The cache builder reorders variable slots to match input columns followed by the target.

## Required source files

The defaults refer to data/master_nodes.jsonl, data/data/augmented/round1_ds_dedup_*.jsonl and data/symbol_semantic_tags_20260522.jsonl relative to the repository root. These inputs are not in the public code/data archive checked on 15 November 2026. Supply the intended master and augmentation files and semantic tags before constructing a new dataset. Missing tags can change sampling or dimension metadata, because the source helpers permit fallback behavior.

## Constructing a new cache

Run from the repository root on the intended compute/storage host. The example uses four generator workers; it is not a reconstruction of the original July run. Choose fresh output directories and record the chosen parameters.

```bash
python code/data/gen_dataside.py \
  --master /path/to/master_nodes.jsonl \
  --aug-glob '/path/to/augmented/*.jsonl' \
  --out-prefix /path/to/new_pairs/dataside/pairs \
  --workers 4 --shard 300000 --limit 0

python code/data/gen_numeric.py \
  --master /path/to/master_nodes.jsonl \
  --aug-glob '/path/to/augmented/*.jsonl' \
  --out-prefix /path/to/new_pairs/dataside_num/pairs \
  --workers 4 --shard 200000 --limit 0
```

Then enumerate the actual shards in their intended order and pass that explicit list to the builder. --pairs accepts comma-separated filenames, not a shell wildcard. For example:

```bash
python code/data/build_cache.py \
  --pairs /path/to/new_pairs/dataside/pairs_000000.jsonl.gz,/path/to/new_pairs/dataside_num/pairs_000000.jsonl.gz \
  --out /path/to/new_cache --max-points 400 --max-seq 80 --limit 0
```

The two-shard command illustrates the input syntax. For a full build, enumerate every intended shard; omitting shards changes the training population. Existing benchmark files under benchmarks/ are evaluation inputs, not substitutes for the master/augmentation training sources.

The cache contains flat.f32, ptr.npy, npts.npy, nv.npy, seq.npy, slen.npy, consts.npy, dimensional metadata and exprs.txt. The point cap above is an explicit new-build choice, not evidence of the original cache setting. Record source hashes and ordering, all generated shard hashes, script versions, worker settings, randomization and the final accepted-expression list. Preserve rejected-row accounting and the equation/family exclusion rules used for evaluation.

## Sampling settings

SR_VAR_RANGES can select a variable-range file. SR_RANGE_JITTER changes how ranges are perturbed. Record their actual values, or explicitly record that they are unset. The released shared helper sets NOISE_REL=0.02; accepted clouds can receive independent multiplicative target noise with a per-cloud scale drawn between zero and that cap. Historical generator settings and the exact accepted v13 rows cannot be inferred from these source defaults.

## Training entry points

train_manifold.py, train_flow.py and train_dec7.py under code/train/ implement the base, flow and final-decoder stages. Their required cache is the generated training cache, not a benchmark task file. The known v13 launch record is incomplete as a reconstruction recipe because its original cache and source hashes are missing. No cache build or training is launched by reading this guide.
