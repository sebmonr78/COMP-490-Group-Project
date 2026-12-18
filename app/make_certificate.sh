#!/usr/bin/env bash
# Makes the self-signed HTTPS certificate the website uses (start_server.sh).
#
#   bash app/make_certificate.sh           make it if there isn't one
#   bash app/make_certificate.sh --force   make a new one (e.g. the server's address changed)
#
# Writes app/certs/cert.pem (the certificate, public) and app/certs/key.pem
# (its private key: readable by you only, never commit it -- certs/ is in
# .gitignore). Valid for 825 days, for every name and address this server
# answers on: localhost, 127.0.0.1, its hostname, and each of its network
# addresses (hostname -I), so it works however people reach it.
#
# Self-signed means no outside authority vouches for it: each browser warns
# once ("Your connection is not private") and you click Advanced -> Proceed.
# The connection is still encrypted all the same. Browsers remember the
# choice for this certificate; making a new one means clicking through again.
set -euo pipefail

FOLDER="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/certs"
CERT="${FOLDER}/cert.pem"
KEY="${FOLDER}/key.pem"

if [ -f "${CERT}" ] && [ -f "${KEY}" ] && [ "${1:-}" != "--force" ]; then
    echo "Certificate already there: ${CERT} (use --force to make a new one)"
    exit 0
fi
if ! command -v openssl > /dev/null; then
    echo "openssl is missing: sudo apt install openssl" >&2
    exit 1
fi

names="DNS:localhost,IP:127.0.0.1,DNS:$(hostname)"
for address in $(hostname -I 2> /dev/null || true); do
    names="${names},IP:${address}"
done

mkdir -p "${FOLDER}"
chmod 700 "${FOLDER}"
umask 077
openssl req -x509 -newkey rsa:3072 -sha256 -nodes -days 825 \
    -keyout "${KEY}" -out "${CERT}" \
    -subj "/CN=DELTA $(hostname)" \
    -addext "subjectAltName=${names}" \
    -addext "keyUsage=digitalSignature,keyEncipherment" \
    -addext "extendedKeyUsage=serverAuth" 2> /dev/null
chmod 600 "${KEY}"
chmod 644 "${CERT}"

echo "Made ${CERT}"
echo "  for: ${names//,/ }"
echo "  SHA-256 fingerprint (to check the browser's warning is about this one):"
openssl x509 -in "${CERT}" -noout -fingerprint -sha256 | sed 's/^/  /'
