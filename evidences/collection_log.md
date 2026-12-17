# Collection log

Newest last. Each entry: what was collected, from where, what was filtered out, and how it was checked.

## 2026-12-17 — g3-1216 AWS run

- `scripts/collect/import_aws_run.py`: copied `.medweave_local/aws/g3-1216` → `raw/aws/g3-1216` (3.8 MB).
  The stage's `full-4r.plan.txt`, `full-4r.apply.log`, `full-4r.destroy.log` and `preflight-full-4r.json`
  went to `stage/`.
- Left out: certificates, etcd PKI, key and model files, data shards, the tofu plan binary, and the bundle
  and staging directories. In `reference.json` the reference tensor was replaced by its SHA-256. The
  `script` field was dropped from `ssm.jsonl` (the witness install scripts embed key bundles).
- The repository is public. The AWS account id (124 occurrences in the stage logs and inventory: ARNs,
  owner ids) became `<account>`, and the destroyed hosts' `public_ip` / `public_dns` values became
  `<public>`. Files without either were copied byte for byte.
- Checked: no `PRIVATE KEY`, `BEGIN CERTIFICATE`, account id, public address or alert-address match;
  0 `"script"` fields remain; `SHA256SUMS` written. Re-deriving the processed tables from the scrubbed
  copy gave the same values.
- Derived: `processed/aws/g3-1216/*.csv` (10 tables) and five figures under `figures/training` and
  `figures/networking`.

## 2026-12-17 — local results from before `evidences/` existed

- `scripts/collect/import_local.py`:
  - `.medweave_local/logs` → `raw/training/local-suite-logs` (86 suite logs);
  - `c1`, `c2` → `raw/consensus` (7 and 9 files);
  - `t53`, `t54`, `t55` → `raw/training/t5.3`, `t5.4`, `t5.5` (87, 88 and 93 files);
  - `experiments/results/sync_backbone_avg` → `raw/training/t2.1-sync-avg-original` (7 files, unchanged);
  - `experiments/results/etcd_probe`, `etcd_cluster` → `raw/consensus`.
- Only `.json .jsonl .log .stdout .txt .csv` were kept. Left out: `certs/`, `data/`, etcd member, WAL and
  snapshot directories, and the Python and etcd toolchains that sat inside `c1/` (a first pass picked up
  their `site-packages` metadata; that import was deleted and redone with the filter).
- Redacted: 12 suite and run logs had paths under the operator's `AppData` (a PATH dump, editor and temp
  directories). Those paths became `<appdata>`; nothing else in the files changed. The T2.1 and etcd
  result files were copied byte for byte.
- Checked: no file contains `PRIVATE KEY`; no personal address and no local tool directory names remain;
  `SHA256SUMS` per folder (of the redacted copies).
- Derived: `processed/training/t2.1-original/{evaluations,learning_rates,summary}.csv` and two figures.
  The script stops if the two arms' learning rates differ; they do not.

## Not yet collected

- G1 link campaign: planned, not yet approved (see `experiments/registry.csv`).
- Inference benchmarks run by the serving owner on the 12 Dec instances: the results are on those hosts
  and in their buckets. Not imported here until the owner agrees.
- Cost Explorer figures for `g3-1216`.
