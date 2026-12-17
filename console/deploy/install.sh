#!/usr/bin/env bash
# Install a console service on a hospital host. Run on the host, as root.
#
#   install.sh dashboard    the control plane dashboard behind the login gate, port 8095 (default)
#   install.sh console      the read-only fleet console, port 8090
#
# Needs the source under /opt/medweave/app, /etc/medweave-console.env (mode 600), and for the dashboard the
# built page at /opt/medweave/app/control_plane/web/dist. It starts no run and changes nothing else. Idempotent.
set -euo pipefail

which="${1:-dashboard}"
ENV_FILE=/etc/medweave-console.env
case "$which" in
  dashboard) unit=medweave-dashboard; port=8095; health=/api/healthz; required="PASSWORD_HASH SESSION_SECRET" ;;
  console)   unit=medweave-console;   port=8090; health=/healthz;     required="DEPLOYMENT HOST STATE PASSWORD_HASH SESSION_SECRET" ;;
  *) echo "usage: install.sh [dashboard|console]" >&2; exit 2 ;;
esac

[ "$(id -u)" -eq 0 ] || { echo "run as root" >&2; exit 1; }
[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE" >&2; exit 1; }
[ "$(stat -c %a "$ENV_FILE")" = "600" ] || { echo "$ENV_FILE must be mode 600 (it holds the password hash and session secret)" >&2; exit 1; }
for name in $required; do
  grep -q "^MEDWEAVE_CONSOLE_${name}=." "$ENV_FILE" || { echo "$ENV_FILE does not set MEDWEAVE_CONSOLE_${name}" >&2; exit 1; }
done
if [ "$which" = dashboard ]; then
  [ -f /opt/medweave/app/control_plane/web/dist/index.html ] || { echo "the built page is missing: copy control_plane/web/dist to the host" >&2; exit 1; }
fi

install -m 0644 "/opt/medweave/app/console/deploy/${unit}.service" "/etc/systemd/system/${unit}.service"
systemctl daemon-reload
systemctl enable --now "${unit}.service"
sleep 3
curl -fsS "http://127.0.0.1:${port}${health}" && echo " ${unit} is up"
