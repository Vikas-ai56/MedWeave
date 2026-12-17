# MedWeave console

A small web page for looking at the AWS deployment and, on the leader's host, starting a training run.
It is not the Observatory: the Observatory starts its own local lab, this console only talks to a
deployment that already runs.

```
browser ──443──▶ ALB (Mumbai, two public subnets) ──8090──▶ console on an existing hospital host
                                                                │ mutual TLS, read-only calls
                                                                ├──▶ every site agent: status and clock
                                                                └──▶ etcd: coordinator, epoch, published version
```

## What it does

| Screen part | Source |
|---|---|
| Hospitals table | each agent's `Clock` and `Describe`: up or not, round trip from this host, region |
| Coordinator line | etcd: the lease holder and epoch, and the published version |
| Training run | starts `coordinator.agent.coordinator_main` as a child process with the host's deployment and host records, and shows its `report.jsonl` |
| Inference | not connected (see below) |

A run can start only on the deployment's leader candidate (`deployment.leader`). On any other host the
button is disabled and the page says where the coordinator runs. Runs started here carry no clock
calibration, so they are demonstrations, not measurements for the paper.

## Safety

- **Login:** one shared password (scrypt hash in the environment), a signed `HttpOnly`, `Secure`,
  `SameSite=Strict` cookie, and five failed attempts per minute lock the login for a minute.
- **Read-only identity:** the console uses its host's hospital certificate, so `fleet.ReadOnlySite`
  exposes only `describe` and `clock`. The leader-only training and region-write calls are not reachable
  from it, and a test checks that.
- **Starting a run** needs `confirm: true` in the request; the page asks first, because a round moves
  about 9 GB between regions.
- **Load balancer:** only the networks in `allowed_cidrs` reach it, and there is no default. The ALB
  carries browser traffic only; hospital-to-hospital traffic keeps its mutual-TLS path.
- Nothing is stored except the run reports under the state directory.

## Running it

Settings come from the environment (`MEDWEAVE_CONSOLE_*`). Create the password hash and session secret
with `python -m console.passwd`.

| Variable | Meaning |
|---|---|
| `DEPLOYMENT`, `HOST` | the `deployment.json` and `host.json` the hospitals run under |
| `STATE` | directory for run reports and logs |
| `PASSWORD_HASH`, `SESSION_SECRET` | from `console.passwd`; keep in a mode-600 environment file |
| `PYTHON`, `LISTEN`, `PORT` | optional: interpreter for the coordinator child, bind address, port (8090) |

On a host: `console/deploy/install.sh` installs the systemd unit once the source is in
`/opt/medweave/app` and `/etc/medweave-console.env` exists.

## Putting it behind the load balancer

1. `infra/pki/make_console_cert.sh <dir>` writes a self-signed certificate and prints its fingerprint;
   `--import` puts it in ACM (an AWS change; needs approval).
2. Copy `infra/tofu/console/console.tfvars.example` to `console.auto.tfvars` (ignored by Git), fill it in,
   and `tofu plan`. The plan adds 16 resources and changes none; `apply` needs the project owner's yes.
3. The balancer's DNS name is the `console_url` output. The browser warns about the certificate: compare
   its SHA-256 fingerprint with the one the script printed, then accept.

The balancer bills every hour it exists. `expires_at` tags it for the same teardown inventory as the
runs; destroy it when the session is over.

## Not yet

- **Inference:** the nodes are the serving owner's, and they already start at boot on these hosts. The
  interface this page calls is agreed with them first.
- **Starting training on other hosts:** needs a narrow SSM permission on the Mumbai instance role. That
  changes an existing IAM role, so it waits for approval.
- A run started before the console restarted is not tracked.

Tests: `tests/unit/console/`.
