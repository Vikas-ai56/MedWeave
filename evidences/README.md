# MedWeave evidence

Every number the report or the paper states should trace back to a row here. The chain is:

```
manifest.csv (claim) -> experiments/registry.csv (run, revision, config)
                     -> raw/ (records as produced, SHA256SUMS; redactions listed in collection_log.md)
                     -> scripts/analyze (raw -> processed/*.csv)
                     -> scripts/plot (processed -> figures/*.pdf + .png)
```

`metrics_registry.csv` lists every metric the evaluation needs, with what has been measured so far and
what has not. `collection_log.md` records each import: when, from where, and what was left out.

## Layout

| Folder | Holds |
|---|---|
| `raw/aws/<run>` | AWS run records as fetched from the hospital buckets, plus the stage's plan, apply and destroy logs |
| `raw/training`, `raw/consensus` | local results: suite logs, T2.1, T5.3–T5.5, etcd probes and the five-voter cluster runs (C1, C2) |
| `raw/networking`, `raw/inference`, `raw/fault_tolerance`, `raw/security`, `raw/cost` | filled as those campaigns run |
| `processed/` | tables derived by `scripts/analyze`, one folder per run |
| `figures/<topic>` | vector PDF for LaTeX and a 300 dpi PNG of every figure |
| `tables/`, `reports/` | LaTeX-ready tables; written analyses such as the G2 exit-criteria map |
| `experiments/` | one row per run, planned or done: environment, revision, configuration, status |
| `sources/`, `screenshots/` | literature notes and UI captures |

## Rebuilding

From the repository root, with the project venv:

```
python evidences/scripts/collect/import_local.py
python evidences/scripts/collect/import_aws_run.py --run-id g3-1216 ...   # see its docstring
PYTHONPATH=. python evidences/scripts/analyze/aws_g3.py
python evidences/scripts/analyze/t21_original.py
python evidences/scripts/plot/aws_g3.py
python evidences/scripts/plot/t21_original.py
```

Collectors never overwrite an existing destination. Re-importing means deleting that folder first, which
leaves a visible diff.

## What never goes in here

No patient data or data shards (`.npz`), model tensors (`.pt`), certificates, private keys, etcd member
directories, credentials, contact addresses or SSM script bodies (the witness install scripts carry key
bundles). The collectors filter these out, and every import is scanned for `PRIVATE KEY` before it is
recorded. The reference update in `reference.json` is kept as its SHA-256 only.

The repository is public. The AWS account id becomes `<account>`, host public addresses become
`<public>`, and local paths under `AppData` become `<appdata>`.

## Negative and open results

Kept as they came out. The original T2.1 comparison (synchronous Backbone averaging 9.93 points below
sequential training, mean of three seeds) is in `raw/training/t2.1-sync-avg-original`. Any rerun goes
next to it under a new name and does not replace it.
