#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: install_gateway.sh <repository-root> <aws-region>" >&2
    exit 2
fi

repo_root=$(cd "$1" && pwd)
aws_region=$2
inventory="$repo_root/serving/deploy/aws/regional-nodes.json"
mapfile -t node_config < <(python3 - "$inventory" "$aws_region" <<'PY'
import json
import sys

inventory = json.load(open(sys.argv[1], encoding="utf-8"))
region = sys.argv[2]
nodes = inventory["nodes"]
if region not in nodes:
    raise SystemExit(f"{region} is not one of the four inference regions")
local = nodes[region]
print(local["site_id"])
print(local["node_name"])
for peer_region, peer in nodes.items():
    if peer_region != region:
        print(peer["node_name"])
        print(f"{peer['node_name']}={peer['private_ip']}:443")
print(local["shared_bucket"])
print(local["private_bucket"])
PY
)
if [[ ${#node_config[@]} -ne 10 ]]; then
    echo "regional node inventory is incomplete for $aws_region" >&2
    exit 1
fi
site_id=${node_config[0]}
node_name=${node_config[1]}
shared_bucket=${node_config[8]}
private_bucket=${node_config[9]}
peer_args=()
for index in 3 5 7; do
    peer_args+=(--peer "${node_config[index]}")
done
install_root=/opt/medweave
release_root=$install_root/releases
config_root=/etc/medweave/serving
secret_file=$config_root/secrets.env
peer_certificate=$config_root/pki/peer.crt
peer_key=$config_root/pki/peer.key

sudo install -d -o root -g root -m 0755 "$install_root" "$release_root" "$config_root" "$config_root/pki"
if ! sudo test -r "$peer_certificate" || ! sudo test -r "$peer_key"; then
    echo "install this node's inference peer certificate and key at $peer_certificate and $peer_key" >&2
    exit 1
fi

if [[ ! -r /etc/os-release ]]; then
    echo "cannot identify the EC2 operating system; this installer requires Ubuntu" >&2
    exit 1
fi
source /etc/os-release
if [[ "${ID:-}" != ubuntu ]]; then
    echo "this installer supports Ubuntu; detected ${PRETTY_NAME:-unknown}" >&2
    exit 1
fi

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-venv python3-pip awscli
python3 - <<'PY'
import sys

if sys.version_info < (3, 12):
    raise SystemExit("MedWeave inference requires Python 3.12 or newer; use Ubuntu 24.04 or newer")
PY
command -v aws >/dev/null || { echo "AWS CLI installation failed" >&2; exit 1; }
sudo rm -rf "$install_root/serving"
sudo cp -a "$repo_root/serving" "$install_root/"
sudo install -o root -g root -m 0644 "$repo_root/serving/deploy/aws/regional-artifacts.json" "$install_root/regional-artifacts.json"
sudo python3 -m venv "$install_root/venv"
sudo "$install_root/venv/bin/python" -m pip install --disable-pip-version-check \
    -r "$install_root/serving/requirements/gateway.txt" \
    -r "$install_root/serving/requirements/worker.txt"
site_packages=$(sudo "$install_root/venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$install_root" | sudo tee "$site_packages/medweave.pth" >/dev/null

worker_key=$(aws ssm get-parameter --name /medweave/serving/worker-key --with-decryption --region "$aws_region" --query Parameter.Value --output text)
if [[ -z "$worker_key" || "$worker_key" == "None" ]]; then
    echo "worker key must exist in SSM before installing the inference node" >&2
    exit 1
fi
if [[ ! "$worker_key" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "worker key may contain only letters, digits, dot, underscore, and hyphen" >&2
    exit 1
fi
sudo install -o root -g root -m 0600 /dev/null "$secret_file"
printf 'MEDWEAVE_WORKER_KEY=%s\n' "$worker_key" | sudo tee "$secret_file" >/dev/null

if ! id medweave >/dev/null 2>&1; then
    sudo useradd --system --home-dir /nonexistent --shell /sbin/nologin medweave
fi

sudo tee /etc/systemd/system/medweave-inference-worker.service >/dev/null <<UNIT
[Unit]
Description=MedWeave local Backbone workers
After=network-online.target
Wants=network-online.target
ConditionPathExistsGlob=$release_root/*/release.json

[Service]
Type=simple
User=medweave
Group=medweave
WorkingDirectory=$install_root
EnvironmentFile=$secret_file
Environment=PYTHONDONTWRITEBYTECODE=1
ExecStart=$install_root/venv/bin/python -m serving.worker --release-store $release_root --host 127.0.0.1 --port 8100
Restart=on-failure
RestartSec=2
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadOnlyPaths=$install_root
ReadOnlyPaths=$release_root

[Install]
WantedBy=multi-user.target
UNIT

sudo tee /etc/systemd/system/medweave-inference.service >/dev/null <<UNIT
[Unit]
Description=MedWeave inference gateway
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=medweave
Group=medweave
WorkingDirectory=$install_root
AmbientCapabilities=CAP_NET_BIND_SERVICE
CapabilityBoundingSet=CAP_NET_BIND_SERVICE
Environment=PYTHONDONTWRITEBYTECODE=1
EnvironmentFile=$secret_file
ExecStart=$install_root/venv/bin/python -m serving.node --name $node_name --listen 0.0.0.0:443 --ssm-manifest --ssm-deny-list --aws-region $aws_region --authority $config_root/pki/ca.crt --cert $config_root/pki/gateway.crt --key $config_root/pki/gateway.key --peer-cert $peer_certificate --peer-key $peer_key ${peer_args[*]} --capacity 4 --max-queue 32 --reserve-critical-slots 1
Restart=on-failure
RestartSec=2
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadOnlyPaths=$install_root
ReadOnlyPaths=$config_root/pki

[Install]
WantedBy=multi-user.target
UNIT

sudo chown -R root:root "$install_root"
sudo chmod -R go-w "$install_root"
sudo chown -R root:medweave "$release_root"
sudo chmod -R g+rX "$release_root"
sudo chown -R root:medweave "$config_root/pki"
sudo chmod 0750 "$config_root/pki"
sudo chmod 0640 "$config_root/pki/ca.crt" "$config_root/pki/gateway.crt" "$peer_certificate"
sudo chmod 0640 "$config_root/pki/gateway.key" "$peer_key"
sudo systemctl daemon-reload
sudo systemctl enable medweave-inference-worker.service
sudo systemctl enable medweave-inference.service
if compgen -G "$release_root/*/release.json" >/dev/null; then
    sudo systemctl restart medweave-inference-worker.service
fi
echo "Regional inference services installed for $site_id ($aws_region). This node peers with the other three hospital nodes. Shared artifacts: s3://$shared_bucket; site plug artifacts: s3://$private_bucket. Install the CA, gateway certificate/key, and peer certificate/key under $config_root/pki, then start medweave-inference.service."
