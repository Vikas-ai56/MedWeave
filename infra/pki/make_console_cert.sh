#!/usr/bin/env bash
# A self-signed certificate for the console's HTTPS listener, for use without a domain.
#
#   infra/pki/make_console_cert.sh <out-dir>                 write the key and certificate, print the fingerprint
#   infra/pki/make_console_cert.sh <out-dir> --import        also import them into ACM in ap-south-1 (needs AWS_PROFILE)
#
# The default only writes files. `--import` creates an ACM certificate (no charge, but it is an AWS change),
# so run it only with the project owner's approval. Browsers warn about a self-signed certificate: compare
# the SHA-256 fingerprint printed here with the one the browser shows, then accept it once. Delete the key
# after the import; ACM keeps its own copy.
set -euo pipefail

out="${1:?usage: make_console_cert.sh <out-dir> [--import]}"
mkdir -p "$out"
umask 077
MSYS_NO_PATHCONV=1 openssl req -x509 -newkey rsa:2048 -nodes -days 90 -subj "/CN=medweave-console" \
  -addext "subjectAltName=DNS:medweave-console" -keyout "$out/console.key" -out "$out/console.crt"
echo "SHA-256 fingerprint: $(openssl x509 -in "$out/console.crt" -noout -fingerprint -sha256 | cut -d= -f2)"
echo "written: $out/console.crt, $out/console.key (mode 600)"

if [ "${2:-}" = "--import" ]; then
  aws acm import-certificate --region ap-south-1 --certificate "fileb://$out/console.crt" --private-key "fileb://$out/console.key" \
    --query CertificateArn --output text
fi
