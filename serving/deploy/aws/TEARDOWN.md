# Inference deployment inventory

Inference reuses four existing hospital EC2 nodes and their existing shared/private S3 buckets. It does
not create an inference EC2 node or artifact bucket. The Seoul witness is not an inference node.

## Changes managed by `regional-access.yaml`

The per-region stack attaches a read-only IAM policy to an existing instance role and adds TCP 443
security-group ingress from the other three inference-node private IPs. Deleting that stack removes the
policy and those peer-ingress rules. Preserve any pre-existing hospital-client ingress and training rules.

## S3 artifacts

Release files live under `medweave/inference/models/<model>/<release-id>/` in the existing regional
shared buckets and site-private buckets. Do not delete the buckets as part of inference teardown; they
also hold training artifacts. Remove only the inference prefix after withdrawing and expiring releases,
checking rollback/audit requirements, and coordinating across all four regions. Versioned bucket objects
and delete markers require explicit cleanup.

## Regional SSM parameters

Each of the four inference regions has its own parameters:

- `/medweave/serving/manifest` — active/outgoing releases
- `/medweave/serving/deny-list` — blocked inference device certificate fingerprints
- `/medweave/serving/worker-key` — node-to-local-worker shared key

The EC2 role reads these parameters. It cannot write the serving manifest; the release operator owns
manifest updates. Remove regional parameters only after the nodes are stopped and the project owner
confirms they are no longer needed.

## Local files

- `/opt/medweave/releases/<release-id>/` — shared Backbone release cache on each regional node
- `/etc/medweave/serving/secrets.env` — root-owned worker key environment file
- `/etc/medweave/serving/pki/` — inference CA, gateway and peer certificates/keys
- `~/.medweave/serving/plugs/<release-id>/` — a hospital client's verified local plug cache

Remove private keys and caches according to each hospital's retention policy.
