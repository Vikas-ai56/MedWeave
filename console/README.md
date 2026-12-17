# MedWeave console

Two things live here: a **login gate** that puts the control plane dashboard (`control_plane/`, built by the
inference team) on the internet safely, and a small read-only **fleet console** (phase 1, below).

## The control plane dashboard behind the gate

`control_plane.app` has no authentication of its own, and it can power hosts on or off, run shell commands
through SSM and issue client certificates. `console/gate.py` wraps it as ASGI middleware, so none of its
files change, and every route is refused without a valid session except `/api/healthz`, `/healthz` and
`/gate/*`: page requests get the login page, API calls get 401, and `/ws` is refused before it is
accepted. The response also gets `X-Frame-Options: DENY`, `nosniff` and `no-referrer`.

```
python -m console.dashboard        # port 8095; MEDWEAVE_CONSOLE_PASSWORD_HASH and _SESSION_SECRET from console.passwd
```

Before it works on the host: build the page (`cd control_plane/web && npm ci && npm run build`) and copy
`dist/` to `/opt/medweave/app/control_plane/web/dist` (the source archive leaves it out), and the Mumbai
instance role needs the policy in `control_plane/deploy/control-plane-access.yaml` (that edits an existing IAM
role, so it needs the project owner's approval). `console/deploy/install.sh dashboard` installs the service.

Behind the ALB the dashboard's own `wss://` and relative API calls work unchanged.

---

A small web page for looking at the AWS deployment and, on the leader's host, starting a training run.
It is not the Observatory: the Observatory starts its own local lab, this console only talks to a
deployment that already runs.

```
browser ──443──▶ ALB (Mumbai, two public subnets) ──8095 (dashboard) or 8090 (fleet console)──▶ existing hospital host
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

Phase 1's settings come from the environment (`MEDWEAVE_CONSOLE_*`). Create the password hash and session
secret with `python -m console.passwd`.

| Variable | Meaning |
|---|---|
| `DEPLOYMENT`, `HOST` | the `deployment.json` and `host.json` the hospitals run under |
| `STATE` | directory for run reports and logs |
| `PASSWORD_HASH`, `SESSION_SECRET` | from `console.passwd`; keep in a mode-600 environment file |
| `PYTHON`, `LISTEN`, `PORT` | optional: interpreter for the coordinator child, bind address, port (8090) |

On a host: `console/deploy/install.sh console` installs the systemd unit once the source is in
`/opt/medweave/app` and `/etc/medweave-console.env` exists.

## Putting it behind the load balancer

1. `infra/pki/make_console_cert.sh <dir>` writes a self-signed certificate and prints its fingerprint;
   `--import` puts it in ACM (an AWS change; needs approval).
2. Copy `infra/tofu/console/console.tfvars.example` to `console.auto.tfvars` (ignored by Git), fill it in
   (`console_port = 8095` and the default health path `/api/healthz` fit the dashboard; use 8090 and
   `/healthz` for the fleet console), and `tofu plan`. The plan adds 16 resources and changes none; `apply` needs the project owner's yes.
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
