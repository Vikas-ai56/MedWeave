#!/usr/bin/env bash
# Create the TLS files for a MedWeave deployment with openssl:
#   ca.crt, ca.key              a private certificate authority (keep ca.key on the coordinator only)
#   server.crt, server.key      the coordinator's certificate, used by the Flower SuperLink and the relay
#   sites/<id>.crt, <id>.key    one pair per --site: the site's identity on the phase 4 split-step channel,
#                               its server certificate when it provides compute and its client certificate
#                               when it owns a turn (the assignment decides which, per attempt)
#
#   ./make_certs.sh <out-dir> [--site <id> ...] [extra-name ...]
#
# The server certificate is valid for localhost and 127.0.0.1 plus every extra name: the coordinator
# laptop's LAN IP (e.g. 192.168.1.10) or a hostname (e.g. coordinator, for Docker). A site certificate
# names only its site id (a lowercase DNS label such as inst-1): peers check that name, not an address.
# Institutions get ca.crt, and each site its own pair. Existing files are kept, so re-running is safe and
# only adds what is missing; a new CA discards site pairs issued by the old one. Delete the directory to
# start over.
set -euo pipefail
# Git Bash and MSYS2 on Windows rewrite arguments that start with / (such as -subj) as paths; keep them.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
USAGE="usage: make_certs.sh <out-dir> [--site <id> ...] [extra-name ...]"
OUT=${1:?$USAGE}
shift
SITES=()
NAMES=()
while (($#)); do
  case $1 in
    --site)
      [[ $# -ge 2 ]] || { echo "$USAGE" >&2; exit 2; }
      [[ $2 =~ ^[a-z0-9]([a-z0-9-]*[a-z0-9])?$ ]] || { echo "site id '$2' must be a lowercase DNS label" >&2; exit 2; }
      SITES+=("$2")
      shift 2
      ;;
    *) NAMES+=("$1"); shift ;;
  esac
done
mkdir -p "$OUT"
cd "$OUT"

if [[ -f server.crt && -f server.key && -f ca.crt ]]; then
  echo "TLS files already in $OUT"
else
  SAN="DNS:localhost,IP:127.0.0.1"
  for name in ${NAMES[@]+"${NAMES[@]}"}; do
    case $name in
      *:* | *[0-9].*[0-9]) case $name in *[!0-9a-fA-F.:]*) SAN="$SAN,DNS:$name" ;; *) SAN="$SAN,IP:$name" ;; esac ;;
      *) SAN="$SAN,DNS:$name" ;;
    esac
  done

  openssl req -x509 -newkey rsa:4096 -sha256 -days 365 -nodes \
    -keyout ca.key -out ca.crt -subj "/CN=MedWeave CA" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -addext "subjectKeyIdentifier=hash" 2>/dev/null
  rm -rf sites  # issued by the CA just replaced
  openssl req -newkey rsa:4096 -sha256 -nodes -keyout server.key -out server.csr -subj "/CN=MedWeave coordinator" 2>/dev/null
  # A real file rather than <(...): a native Windows openssl cannot open /dev/fd paths.
  printf "subjectAltName=%s\nbasicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n" "$SAN" > server.ext
  openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 365 -sha256 -out server.crt \
    -extfile server.ext 2>/dev/null
  rm -f server.csr server.ext ca.srl
  chmod 600 ca.key server.key
  echo "TLS files written to $OUT (server certificate valid for $SAN)"
fi

for site in ${SITES[@]+"${SITES[@]}"}; do
  if [[ -f sites/$site.crt && -f sites/$site.key ]]; then
    echo "site certificate for $site already in $OUT/sites"
    continue
  fi
  [[ -f ca.key ]] || { echo "ca.key is needed to issue a site certificate" >&2; exit 1; }
  mkdir -p sites
  openssl req -newkey rsa:2048 -sha256 -nodes -keyout "sites/$site.key" -out "sites/$site.csr" -subj "/CN=$site" 2>/dev/null
  printf "subjectAltName=DNS:%s\nbasicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth,clientAuth\nsubjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n" "$site" > "sites/$site.ext"
  openssl x509 -req -in "sites/$site.csr" -CA ca.crt -CAkey ca.key -CAcreateserial -days 365 -sha256 \
    -out "sites/$site.crt" -extfile "sites/$site.ext" 2>/dev/null
  rm -f "sites/$site.csr" "sites/$site.ext" ca.srl
  chmod 600 "sites/$site.key"
  echo "site certificate for $site written to $OUT/sites"
done
