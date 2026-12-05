"""T5.3: four hospitals in four OS processes plus a coordinator process, on localhost.

    python -m experiments.distributed.four_process --data-dir <provisioned> --certs <certs> --out <dir>

Process layout (one machine):

- a five-voter etcd cluster (C2 harness, five `etcd` processes);
- four hospital processes (`hospital_main`): each holds one `Hospital`, its own state directory
  (private checkpoints, staged candidates, optimizer state), its own site certificate and mutual-TLS
  split-step port, and its own control-store connection for outcomes;
- one coordinator process (`coordinator_main`): the MedWeave leader (etcd-leased fence), the etcd slot
  ledger, the durable aggregation window and publication;
- the launcher process (`harness`): starts the others, calibrates their clocks, reads their traces and
  computes the same-work reference.

Coordinator-to-hospital calls go through `bridge` (authenticated loopback `multiprocessing.connection`,
pickled calls), a harness for driving separate processes, not a production control protocol. The
training data path is hospital-to-hospital gRPC over mutual TLS, as in production. Artifact regions are
local directories, one per hospital.
"""
