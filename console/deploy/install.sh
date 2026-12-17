#!/usr/bin/env bash
# Install the console as a systemd service on a hospital host. Run on the host, as root, after the source is
# under /opt/medweave/app and /etc/medweave-console.env exists (see console/README.md). It starts no run and
# changes nothing else on the host. Idempotent.
set -euo pipefail

ENV_FILE=/etc/medweave-console.env
UNIT_SRC=/opt/medweave/app/console/deploy/medweave-console.service

[ "$(id -u)" -eq 0 ] || { echo "run as root" >&2; exit 1; }
[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE" >&2; exit 1; }
[ "$(stat -c %a "$ENV_FILE")" = "600" ] || { echo "$ENV_FILE must be mode 600 (it holds the password hash and session secret)" >&2; exit 1; }
for name in DEPLOYMENT HOST STATE PASSWORD_HASH SESSION_SECRET; do
  grep -q "^MEDWEAVE_CONSOLE_${name}=." "$ENV_FILE" || { echo "$ENV_FILE does not set MEDWEAVE_CONSOLE_${name}" >&2; exit 1; }
done

install -m 0644 "$UNIT_SRC" /etc/systemd/system/medweave-console.service
systemctl daemon-reload
systemctl enable --now medweave-console.service
sleep 2
curl -fsS http://127.0.0.1:8090/healthz && echo " console is up"
