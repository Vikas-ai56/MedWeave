# G2 exit criteria and their evidence

G2 (durable coordination) in `docs/medweave-distributed-training-plan.md` §6 has four exit criteria. Each
row names the test or run that shows it and the commit that added it. The in-memory variants of the
session tests run in every CI suite. Their etcd variants need a local etcd binary (`NEEDS_ETCD`) and were
run in the full suite with live etcd: 745 passed for T4.2 and 757 for C5, 0 skipped (PROGRESS rows T4.2
and C5). The AWS row refers to the archived run records.

| # | Criterion (plan wording) | Evidence | Where | Commit |
|---|---|---|---|---|
| 1 | Five-member local cluster runs one short full session | Two-round session (8 versions) on the five-voter loopback etcd cluster, with all 5 voters running, over per-site mutual TLS. Bit-identical to the same tasks chained in process: Backbone, all four private checkpoints, cursors | `tests/unit/session/test_session_driver.py::test_an_uninterrupted_session_matches_the_in_process_reference` (etcd variant); cluster harness `tests/unit/experiments/test_etcd_cluster.py`; `raw/consensus/c2` | `79b249f`, `4ac2ad4` |
| 2a | ...then survives leader death **before** commit | Coordinator killed as its own OS process after admitting r2-inst-2/1, before publication. The successor is refused until the lease lapses, then takes epoch 2 (2.41 s after the kill). It adopts the admitted contribution and publishes v6. The old leader's delayed publication is `StaleLeader` and leaves the snapshot unchanged | `tests/unit/session/test_coordinator_death.py::test_coordinator_killed_after_admission_before_publication`; `tests/unit/session/test_recovery.py::test_before_commit_the_successor_adopts_the_admitted_contribution` | `14066de` |
| 2b | ...and **after** commit | Coordinator killed after etcd accepted v6, before settlement. The successor finds v6, promotes the staged checkpoint and resumes at r2-inst-3, with no second attempt or publication. Running recovery twice writes nothing | `tests/unit/session/test_coordinator_death.py::test_coordinator_killed_after_publication_before_settlement`; `tests/unit/session/test_recovery.py::test_after_commit_the_successor_promotes_and_continues_with_the_next_task` | `14066de` |
| 3 | One model transition, no owner checkpoint ahead of the recorded outcome | Exactly one transition per committed task. At every admission the owner's cursor and committed checkpoint are unchanged and the outcome is unknown. An owner lost after reporting comes back behind the store and is promoted, never ahead | `tests/unit/session/test_session_driver.py::test_admission_alone_leaves_the_cursor_and_the_private_checkpoint_unchanged`, `::test_an_owner_lost_after_reporting_is_published_and_promotes_when_it_returns`; C5 tests above | `79b249f`, `14066de` |
| 4 | Four AWS sites plus W boot from repeatable deployment | Run `g3-1216`: the OpenTofu stage `full-4r` (plan, apply and destroy logs) and the SSM runbook installed four hospitals and the Seoul witness. The five-voter etcd cluster formed with mTLS and carried 1 + 5 complete publications | `raw/aws/g3-1216/stage/full-4r.{plan.txt,apply.log,destroy.log}`, `raw/aws/g3-1216/install.out`, `processed/aws/g3-1216/etcd.csv` | `bf715de` (run revision) |

Restore into a fresh cluster generation (C6) goes beyond the gate. It is recorded in PROGRESS and is not
needed for any row above.

## Kept separate, not part of the gate

- Docker Compose harness for the five-member cluster (the gate was met with the loopback harness).
- Coordinator death combined with etcd voter loss (C2 covers voter loss alone and C5 covers coordinator
  death alone).
- The three unexplained intermittent failures in the first C6 full-suite run (WORKLOG C6); the rerun was clean.
