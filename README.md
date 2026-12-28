# BGP Community Classification — Code and Datasets

Research code and datasets for classifying the semantics of BGP communities from
AS-path observations. For each community (`AS:value`) the pipeline compares the
AS paths that carry it ("on" paths) with those that do not ("off" paths) and
assigns a label such as `action` / `info` or a finer category.

The pipeline supports two independent BGP data sources — **RouteViews** and
**RIPE RIS** — which are extracted, trained and evaluated separately, so that
results can be reported side by side for both vantage-point networks.

![Pipeline](pipeline.png)

## Repository layout

| Path | Contents |
|---|---|
| `code/model/` | PyTorch model: hybrid global + origin-aware pairwise branches |
| `code/baseline_models/` | Traditional ML baselines (logistic regression, random forest, XGBoost, MLP) |
| `dataset/Dataset/` | `D1`–`D4`: communities with paths, labels, train/test splits, predictions |
| `dataset/Ext-Dataset/` | `Ext-D1`–`Ext-D4`: CAIDA / RouteViews / RIPE RIS inputs and external ground truth |

## Code entry points

| Script | Purpose |
|---|---|
| `code/model/training/main.py` | Train and evaluate a single configuration |
| `code/model/training/ablation_runner.py` | Run the ablation study (`--dry-run` to preview) |
| `code/model/training/auto_tuner_multi.py` | Optuna hyper-parameter search |
| `code/model/evaluation/predict.py` | Classify unlabeled community data with a trained checkpoint |
| `code/model/analysis/` | Downstream analysis and plotting |
| `code/baseline_models/run_pipeline.py` | `train` / `test` / `ablate` for the non-deep-learning baselines |

Shared foundation: `code/model/core/config.py` (all hyper-parameters and ablation
switches), `core/data_utils.py` (parsing and feature construction), `core/model.py`
(model definition).

## Quick start

```bash
pip install -r requirements.txt
```

Place the five input files in `code/model/data/` (`caida_as_rel.txt`, `asns.jsonl`,
`train.csv`, `test.csv`, `label.csv`), then run:

```bash
cd code/model
python training/main.py
```

`Config.data_path` defaults to `./data/` and is resolved against the working
directory, so run the scripts from `code/model/`. A trained run writes a
checkpoint together with `<name>_config.json` and `<name>_label_map.json`;
`evaluation/predict.py` loads all three automatically.

For the baselines:

```bash
python code/baseline_models/run_pipeline.py train \
  --community-data dataset/Dataset/D3/train_sample.csv \
  --as-relationship dataset/Ext-Dataset/Ext-D2_caida_as_rel_2022603.txt \
  --metadata dataset/Dataset/D2/riperis/label_routeviews.csv \
  --task-type binary --output-dir ./trained_models
```

## Data

`dataset/Dataset/` holds the sample files directly. Every stage keeps the two
sources apart — `routeviews/` and `riperis/` are sibling directories under `D1`,
`D2`, `D3` and `D4`, and the same code runs on either one.

The full archives (AS-path collections, label dumps, train/test splits) are
hosted externally because of their size; `dataset/EXTERNAL_DOWNLOAD.md` lists the
download link and where each archive should be extracted.

## Notes

- Input paths may carry `{...}` noise; each path is stored as a `|`-separated
  list of AS numbers with a space-separated AS sequence inside.
- Raw paths are suffixes ending at the origin AS; the loader reverses them so
  that position 0 is the origin, which the pairwise branch relies on.

## License

The [MIT License](LICENSE) applies only to the original source code in `code/`.

Datasets in `dataset/` and externally hosted archives are excluded from this
license. See [Sources and terms](dataset/EXTERNAL_DOWNLOAD.md#sources-and-terms)
for information about data providers and redistribution. Third-party materials
remain subject to their respective licenses and terms of use.
