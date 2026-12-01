#!/usr/bin/env bash
# The etcd PKI of a MedWeave deployment, separate from the split-step PKI (make_certs.sh):
#   ca.crt, ca.key                 the etcd CA (keep ca.key with the operator, never on a host)
#   members/<name>.crt|key         one per voter: serves the client API and authenticates to its peers;
#                                  its subject alternative names are every DNS name and IP it is reached at
#   clients/<name>.crt|key         one per hospital process that reads or writes control records
#
#   ./make_etcd_certs.sh <out-dir> --member <name>=<san>[,<san>...] ... --client <name> ...
#
# A <san> is an IP address or a DNS name, e.g. --member hospital-a=127.0.0.11,etcd-a.medweave.internal.
# A host receives ca.crt and its own pairs only. The witness gets ca.crt and members/witness-w.* only.
# Existing files are kept, so re-running adds what is missing; delete the directory to start over.
set -euo pipefail
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
USAGE="usage: make_etcd_certs.sh <out-dir> [--member <name>=<san>[,<san>...] ...] [--client <name> ...]"
OUT=${1:?$USAGE}
shift
MEMBERS=()
CLIENTS=()
while (($#)); do
  case $1 in
    --member) [[ $# -ge 2 && $2 == *=* ]] || { echo "$USAGE" >&2; exit 2; }; MEMBERS+=("$2"); shift 2 ;;
    --client) [[ $# -ge 2 ]] || { echo "$USAGE" >&2; exit 2; }; CLIENTS+=("$2"); shift 2 ;;
    *) echo "$USAGE" >&2; exit 2 ;;
  esac
done
label='^[a-z0-9]([a-z0-9-]*[a-z0-9])?$'
mkdir -p "$OUT/members" "$OUT/clients"
cd "$OUT"

if [[ ! -f ca.crt || ! -f ca.key ]]; then
  openssl req -x509 -newkey rsa:4096 -sha256 -days 365 -nodes -keyout ca.key -out ca.crt -subj "/CN=MedWeave etcd CA" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -addext "subjectKeyIdentifier=hash" 2>/dev/null
  rm -f members/* clients/*  # issued by the CA just replaced
  chmod 600 ca.key
  echo "etcd CA written to $OUT"
fi

issue() {  # issue <dir> <name> <extendedKeyUsage> <subjectAltName or empty>
  local dir=$1 name=$2 usage=$3 san=$4
  [[ -f $dir/$name.crt && -f $dir/$name.key ]] && { echo "$dir/$name already in $OUT"; return; }
  openssl req -newkey rsa:2048 -sha256 -nodes -keyout "$dir/$name.key" -out "$dir/$name.csr" -subj "/CN=$name" 2>/dev/null
  {
    [[ -n $san ]] && echo "subjectAltName=$san"
    printf "basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=%s\n" "$usage"
    printf "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n"
  } > "$dir/$name.ext"
  openssl x509 -req -in "$dir/$name.csr" -CA ca.crt -CAkey ca.key -CAcreateserial -days 365 -sha256 \
    -out "$dir/$name.crt" -extfile "$dir/$name.ext" 2>/dev/null
  rm -f "$dir/$name.csr" "$dir/$name.ext" ca.srl
  chmod 600 "$dir/$name.key"
  echo "$dir/$name written to $OUT"
}

for entry in ${MEMBERS[@]+"${MEMBERS[@]}"}; do
  name=${entry%%=*}
  [[ $name =~ $label ]] || { echo "member name '$name' must be a lowercase DNS label" >&2; exit 2; }
  san="DNS:$name"
  IFS=',' read -r -a names <<< "${entry#*=}"
  for item in "${names[@]}"; do
    if [[ $item =~ ^[0-9.]+$ || $item == *:* ]]; then san="$san,IP:$item"; else san="$san,DNS:$item"; fi
  done
  issue members "$name" "serverAuth,clientAuth" "$san"
done
for name in ${CLIENTS[@]+"${CLIENTS[@]}"}; do
  [[ $name =~ $label ]] || { echo "client name '$name' must be a lowercase DNS label" >&2; exit 2; }
  issue clients "$name" "clientAuth" "DNS:$name"
done
