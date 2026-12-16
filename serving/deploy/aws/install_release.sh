#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "usage: install_release.sh <model-name> <release-id> <aws-region> [release-root]" >&2
    exit 2
fi

model_name=$1
release_id=$2
aws_region=$3
release_root=${4:-/opt/medweave/releases}
install_root=/opt/medweave

sudo "$install_root/venv/bin/python" -m serving.artifacts install \
    "$model_name" "$release_id" \
    --layout "$install_root/regional-artifacts.json" \
    --region-id "$aws_region" \
    --store-root "$release_root"

sudo chown -R root:medweave "$release_root/$release_id"
sudo chmod -R g+rX "$release_root/$release_id"
sudo systemctl restart medweave-inference-worker.service
sudo "$install_root/venv/bin/python" - <<'PY'
import subprocess
import time
import urllib.error
import urllib.request

for _ in range(30):
    if subprocess.run(["systemctl", "is-active", "--quiet", "medweave-inference-worker.service"]).returncode != 0:
        raise SystemExit("medweave-inference-worker.service failed to stay active")
    try:
        with urllib.request.urlopen("http://127.0.0.1:8100/healthz", timeout=1) as response:
            if response.status == 200:
                break
    except (urllib.error.URLError, OSError):
        time.sleep(0.5)
else:
    raise SystemExit("local worker did not start listening on 127.0.0.1:8100 in time")
PY
sudo bash -c 'set -a; source /etc/medweave/serving/secrets.env; set +a; exec /opt/medweave/venv/bin/python -m serving.release verify-worker "$1" http://127.0.0.1:8100' \
    _ "$release_root/$release_id"
echo "release $release_id Backbone installed from this region's shared bucket"
