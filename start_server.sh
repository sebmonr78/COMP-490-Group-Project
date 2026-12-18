#!/usr/bin/env bash
# Starts the DELTA website on HTTPS.
#
#   bash start_server.sh            https://<this server>:8000, open to the network
#   bash start_server.sh --local    https://127.0.0.1:8000, this computer only
#   bash start_server.sh --http     plain HTTP, as before (not encrypted)
#   PORT=8443 bash start_server.sh  another port
#
# Run it from a terminal where `conda activate habitat` works, so the website
# can start simulations. The first time, it makes the self-signed certificate
# (app/make_certificate.sh); each browser then warns once -- click Advanced ->
# Proceed. Everything goes through this one port: the pages, the API, and
# the simulation window (app/viewer.py), all encrypted.
set -euo pipefail

PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PROJECT}/app/venv/bin/python"
[ -x "${PYTHON}" ] || PYTHON="$(command -v python3)"
HOST=0.0.0.0
PORT="${PORT:-8000}"
TLS=1

for argument in "$@"; do
    case "${argument}" in
        --local) HOST=127.0.0.1 ;;
        --http)  TLS=0 ;;
        *) echo "Unknown option ${argument} (use --local, --http)" >&2; exit 2 ;;
    esac
done

arguments=(-m uvicorn main:app --app-dir "${PROJECT}/app" --host "${HOST}" --port "${PORT}")

if [ "${TLS}" = 1 ]; then
    bash "${PROJECT}/app/make_certificate.sh"
    arguments+=(--ssl-certfile "${PROJECT}/app/certs/cert.pem" --ssl-keyfile "${PROJECT}/app/certs/key.pem")
    scheme=https
else
    echo "Warning: plain HTTP. Passwords and the simulation window cross the network unencrypted."
    scheme=http
fi

# Reset links in emails (and the terminal) should point at the address people use
if [ -z "${DELTA_BASE_URL:-}" ]; then
    address="127.0.0.1"
    [ "${HOST}" = 0.0.0.0 ] && address="$(hostname -I 2> /dev/null | awk '{print $1}')"
    export DELTA_BASE_URL="${scheme}://${address:-127.0.0.1}:${PORT}"
fi

echo "Starting DELTA on ${DELTA_BASE_URL}"
exec "${PYTHON}" "${arguments[@]}"
