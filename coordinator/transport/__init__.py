"""Direct owner-provider transport for phase 4 training (gRPC, `medweave.splitstep.v1`).

`split_step_pb2*` are generated from `protos/coordinator/transport/split_step.proto`; never
edit them by hand (regeneration: `protos/README.md`). `contract` builds and reads the messages;
`server` serves them on the compute provider (checks, deduplication, step order); `client` sends them
from the data owner (one channel per provider, bounded resends of one built request); `tls` holds the
per-site mutual TLS that binds both ends of a channel to the assignment; `owner` runs the owner's turn
over the client; `faults` is the opt-in, seeded fault injector for tests (`start_server(faults=...)`).
"""
