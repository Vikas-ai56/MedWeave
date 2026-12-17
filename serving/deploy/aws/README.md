# Inference deployment on the existing four hospital nodes

**No AWS resources have been changed by this work.** This plan reuses the four hospital EC2 instances and
their existing shared/private S3 buckets from the 12 December 2026 infrastructure handoff. It does not
create another EC2 instance or another artifact bucket. The Seoul witness is excluded from inference.

The inventory is in [`regional-nodes.json`](regional-nodes.json). It records the handoff's site IDs, private
IPs, regions and bucket names. Confirm those values against AWS before using them; the handoff itself says
it was not a live inventory query.

## What runs where

| Existing node | Inference role | Neighbor addresses |
|---|---|---|
| `inst-1`, Mumbai (`ap-south-1`) | Regional gateway + Backbone worker | Singapore, Tokyo, Sydney |
| `inst-2`, Singapore (`ap-southeast-1`) | Regional gateway + Backbone worker | Mumbai, Tokyo, Sydney |
| `inst-3`, Tokyo (`ap-northeast-1`) | Regional gateway + Backbone worker | Mumbai, Singapore, Sydney |
| `inst-4`, Sydney (`ap-southeast-2`) | Regional gateway + Backbone worker | Mumbai, Singapore, Tokyo |
| `witness-w`, Seoul | No inference process | None |

The hospital-side client process runs that site's private Head and Tail. It sends only the cut activation to
its first regional gateway. That gateway runs the shared Backbone locally when it can. If it is unavailable,
busy, or an urgent request can finish sooner elsewhere, it relays the cut activation to a configured peer.
The peer rechecks the request and runs its local copy of the same Backbone release. Forwarding is one hop;
it never forwards the request again. Peers use mTLS certificates and the existing private VPC peering.

The routing implementation is in `serving/node`; the installer now supplies all three peer addresses from
the regional inventory. `regional-access.yaml` adds only TCP 443 ingress from the other three peer IPs and
read permissions to the existing buckets. It attaches to an existing instance role and security group; it
does not create an EC2 instance. Existing route tables must already allow those private IPs to communicate.

## Existing S3 bucket layout

There is no extra inference bucket. A release is published from one verified release folder to the existing
buckets using [`regional-artifacts.json`](regional-artifacts.json):

- Each region's **shared bucket** receives the release index, cards/contract and shared Backbone files.
- Each hospital's **private bucket** receives only that site's Head and Tail files.
- The index is written last in each shared bucket. Downloads verify the release ID and file hashes.
- Each regional worker downloads only the shared files from its local shared bucket. The hospital client
  combines those shared files with that hospital's plugs from its private bucket.

The S3 uploader requires write access to the four existing shared buckets and four private buckets. Each
regional EC2 role needs `GetObject` on its regional shared bucket and only its own private plug prefix.
Clients that bootstrap from S3 need corresponding read access; alternatively, install the verified release
through the hospital's managed software distribution. Confirm the buckets' default encryption and any
bucket-policy requirements first; `regional-artifacts.json` supports separate `shared_kms_key_id` and
`private_kms_key_id` values per region. No training data is put in these model artifact paths.

Publish a release from the operator workstation:

```bash
python -m serving.artifacts publish <release-folder> \
  --layout serving/deploy/aws/regional-artifacts.json
```

## Configure and install the four nodes

Before installing software, verify the instance private IPs, bucket names, attached instance roles/security
groups, and existing cross-region VPC peering routes in `regional-nodes.json` against AWS. The handoff
describes the peering, but the exact route-table and security-group IDs were not included.

For each regional node:

1. Apply `regional-access.yaml` in that node's AWS region, supplying its existing instance role/security
   group, its site ID, its shared/private bucket names, and the other three nodes' private IPs. Keep the
   existing hospital-client ingress rule. The template opens peer traffic only from the three `/32` IPs.
   If either bucket uses a customer-managed KMS key, also supply `SharedKmsKeyArn` and/or
   `PrivateKmsKeyArn`; the stack grants this node `kms:Decrypt` on only those keys. The key policies must
   also allow the node role to decrypt.
2. Using the inference-only CA, issue a server certificate whose SAN includes the node's private IP and a
   `peer` client certificate named for its node (`mumbai`, `singapore`, `tokyo`, or `sydney`). Install
   `ca.crt`, `gateway.crt`, `gateway.key`, `peer.crt`, and `peer.key` under
   `/etc/medweave/serving/pki/`. Do not reuse training certificates. To transfer them, make a five-file
   archive for one site on the operator Mac and put it in that site's **private** bucket:

   ```bash
   umask 077
   bundle_dir=$(mktemp -d)
   cp <inference-ca>/ca.crt "$bundle_dir/ca.crt"
   cp <inference-ca>/nodes/mumbai.crt "$bundle_dir/gateway.crt"
   cp <inference-ca>/nodes/mumbai.key "$bundle_dir/gateway.key"
   cp <inference-ca>/peers/mumbai.crt "$bundle_dir/peer.crt"
   cp <inference-ca>/peers/mumbai.key "$bundle_dir/peer.key"
   tar -czf "$bundle_dir.tar.gz" -C "$bundle_dir" .
   aws s3 cp "$bundle_dir.tar.gz" \
     s3://medweave-mumbai-bucket-private/medweave/inference/bootstrap/inst-1/pki.tar.gz \
     --region ap-south-1
   rm -rf "$bundle_dir" "$bundle_dir.tar.gz"
   ```

   Repeat with `singapore`/`inst-2`, `tokyo`/`inst-3`, and `sydney`/`inst-4`, using that site's private
   bucket and region. On the instance, connect with Session Manager, install `awscli` if needed, then run:

   ```bash
   sudo install -d -o root -g root -m 0700 /etc/medweave/serving/pki
   aws s3 cp s3://medweave-mumbai-bucket-private/medweave/inference/bootstrap/inst-1/pki.tar.gz /tmp/pki.tar.gz --region ap-south-1
   sudo tar -xzf /tmp/pki.tar.gz -C /etc/medweave/serving/pki
   rm -f /tmp/pki.tar.gz
   aws s3 rm s3://medweave-mumbai-bucket-private/medweave/inference/bootstrap/inst-1/pki.tar.gz --region ap-south-1
   ```

   The updated `regional-access.yaml` grants that node read access to only its own bootstrap prefix.
   Apply/update the stack first. The node installer then sets restrictive file permissions. Remove the
   temporary object after transfer; if the bucket is versioned, remove its stored object version too.
3. On the operator Mac, create the regional worker key and empty deny-list parameters. This script creates
   them only when absent; it leaves existing values unchanged. Use an AWS profile authorized to write SSM
   parameters in these four regions:

   ```bash
   export AWS_PROFILE=<operator-profile>
   python - <<'PY'
   import boto3
   import secrets

   regions = ("ap-south-1", "ap-southeast-1", "ap-northeast-1", "ap-southeast-2")
   for region in regions:
       ssm = boto3.client("ssm", region_name=region)
       for name, kind, value in (
           ("/medweave/serving/worker-key", "SecureString", secrets.token_hex(32)),
           ("/medweave/serving/deny-list", "String", "# No blocked device fingerprints yet"),
       ):
           try:
               ssm.get_parameter(Name=name)
               print(f"{region}: keeping existing {name}")
           except ssm.exceptions.ParameterNotFound:
               ssm.put_parameter(Name=name, Type=kind, Value=value, Overwrite=False)
               print(f"{region}: created {name}")
   PY
   ```

   The random worker key is generated in memory and is not printed. The installer retrieves it from the
   region's SecureString. Keep the deny-list value as comments or one SHA-256 fingerprint per line.
4. Copy the `serving/` source to the four regional shared buckets from the Mac. From the repository root:

   ```bash
   tar -czf /tmp/medweave-inference-serving.tar.gz serving
   aws s3 cp /tmp/medweave-inference-serving.tar.gz \
     s3://medweave-mumbai-bucket-shared/medweave/inference/bootstrap/source/serving.tar.gz --region ap-south-1
   aws s3 cp /tmp/medweave-inference-serving.tar.gz \
     s3://medweave-singapore-bucket-shared/medweave/inference/bootstrap/source/serving.tar.gz --region ap-southeast-1
   aws s3 cp /tmp/medweave-inference-serving.tar.gz \
     s3://medweave-tokyo-bucket-shared/medweave/inference/bootstrap/source/serving.tar.gz --region ap-northeast-1
   aws s3 cp /tmp/medweave-inference-serving.tar.gz \
     s3://medweave-sydney-bucket-shared/medweave/inference/bootstrap/source/serving.tar.gz --region ap-southeast-2
   ```

   The operator identity needs `s3:PutObject` on this source prefix. Each EC2 role gets `s3:GetObject`
   there through `regional-access.yaml`.

   On each instance, connect with Session Manager, install `awscli` first if it is missing, then download
   and unpack that region's copy:

   ```bash
   mkdir -p /tmp/medweave-inference-source
   aws s3 cp s3://<this-region-shared-bucket>/medweave/inference/bootstrap/source/serving.tar.gz \
     /tmp/serving.tar.gz --region <aws-region>
   tar -xzf /tmp/serving.tar.gz -C /tmp/medweave-inference-source
   ```

   The installer uses `apt-get` and requires Ubuntu 24.04 or newer (Python 3.12+), systemd, and outbound
   access to the Ubuntu package mirrors and Python package index. The existing SSM agent must be online.
   Run on the instance:

   ```bash
   bash /tmp/medweave-inference-source/serving/deploy/aws/install_gateway.sh \
     /tmp/medweave-inference-source <aws-region>
   ```

   The script reads that region's identity and all three peers from `regional-nodes.json`; it does not
   create an instance. It configures the regional node on port 443 and the local Backbone worker on
   `127.0.0.1:8100`. It installs `python3`, `python3-venv`, `python3-pip`, and `awscli` through Ubuntu's
   package manager.

   Remove the temporary source archive from the four shared buckets after rollout.

## Install and activate a model release

Run on each of the four nodes after publishing the release:

```bash
bash serving/deploy/aws/install_release.sh <model-name> <release-id> <aws-region>
```

This downloads the Backbone from that region's existing shared bucket, starts the worker, and runs the
16 packaged smoke cases. The site's private Head/Tail files remain in its private bucket for the
hospital-side client.

SSM parameters are regional. Publish the same `ServingManifest` in each of the four regions using the
separate release-publisher identity, after the worker in that region passes smoke verification. Use an
SSM port-forward to verify each local worker; set `--worker-url http://127.0.0.1:8100` in that region's
manifest. The EC2 role reads SSM but does not write the manifest. The operator identity needs
`GetParameter`, `PutParameter`, `GetParameterHistory`, and SSM session permissions.

The hospital client connects to the four private regional endpoints in preferred order and bootstraps from
its regional shared bucket plus its own private bucket:

```bash
python -m serving.client --model <model-name> --site <site-id> \
  --node <local-private-ip>:443 --node <peer-private-ip>:443 \
  --authority ca.crt --cert device.crt --key device.key \
  --artifact-shared-bucket <this-region-shared-bucket> \
  --artifact-private-bucket <this-hospital-private-bucket> \
  --aws-region <aws-region> --inputs-npz named-inputs.npz
```

NPZ fields are named for the Head inputs; the first dimension is the sample dimension. Use repeated
`--input NAME=FILE.npy` arguments for one multi-input request.

## What is still required in AWS

- Verify the handoff's private IPs and bucket names against the live account.
- Verify the existing VPC peering routes in both directions. The installer configures application peers;
  it cannot create missing peering connections or routes without their IDs and route tables.
- Apply the per-region IAM/security-group policy to the four existing nodes.
- Install certificates and source, publish the release, and run the four regional smoke checks.
- Publish the regional SSM manifests and verify one hospital request end to end.

The code has not connected to AWS or made those changes.
