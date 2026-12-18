#!/bin/bash
# DELTA on the desktop: two windows, side by side.
#
#     bash delta_desktop.sh          start (the server too, if it is not running)
#     bash delta_desktop.sh --stop   stop the server
#
#   DELTA Simulator  the world: pick a house, move its furniture, save the
#                    layout scans fly in, place the dock, look round in 3D
#   DELTA Home       the person's app: their scans, a new scan watched live
#                    from the drone's camera, find an object, compare scans
#
# Both are pages of web/serve.py (http://localhost:8777), opened as app
# windows of Microsoft Edge (no address bar, no tabs) in their own profile,
# so they open as windows of their own and keep their size.
set -uo pipefail
SIM="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # wherever the repository was cloned
PORT=8777
URL=http://localhost:${PORT}
LOG=/tmp/delta_desktop_server.log

if [ "${1:-}" = "--stop" ]; then
    pkill -f "web/serve.py --port ${PORT}" && echo "DELTA server stopped." || echo "DELTA server was not running."
    exit 0
fi

# The server: started once, left running after this script ends.
if ! curl -s -o /dev/null "${URL}/api/state"; then
    echo "Starting the DELTA server..."
    cd "${SIM}"
    setsid nohup python3 web/serve.py --port "${PORT}" > "${LOG}" 2>&1 < /dev/null &
    for _ in $(seq 1 30); do
        curl -s -o /dev/null "${URL}/api/state" && break
        sleep 0.3
    done
    if ! curl -s -o /dev/null "${URL}/api/state"; then
        echo "The server did not start; see ${LOG}" >&2
        exit 1
    fi
fi
echo "DELTA server on ${URL}"

EDGE="/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
[ -x "${EDGE}" ] || EDGE="/mnt/c/Program Files/Microsoft/Edge/Application/msedge.exe"

if [ ! -x "${EDGE}" ]; then
    echo "Microsoft Edge not found: open ${URL}/sim.html and ${URL}/home.html in any browser."
    exit 0
fi

# Its own profile, beside Windows' other app data.
APPDATA_WIN=$(cmd.exe /c "echo %LOCALAPPDATA%" 2> /dev/null | tr -d '\r')
PROFILE="${APPDATA_WIN}\\DELTA-desktop"

# Side by side on the main screen: the Simulator on the left, Home on the right.
read -r WIDE TALL < <(powershell.exe -NoProfile -Command \
    "Add-Type -AssemblyName System.Windows.Forms; \$a = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea; \"\$(\$a.Width) \$(\$a.Height)\"" \
    2> /dev/null | tr -d '\r')
WIDE=${WIDE:-1920}
TALL=${TALL:-1040}
LEFT=$(( WIDE * 45 / 100 ))

open_window() {   # url x width
    "${EDGE}" --user-data-dir="${PROFILE}" --no-first-run --app="$1" \
        --window-position="$2,0" --window-size="$3,${TALL}" > /dev/null 2>&1 &
}

open_window "${URL}/sim.html" 0 "${LEFT}"
sleep 4   # Edge swallows a second window asked for while it is still starting
open_window "${URL}/home.html" "${LEFT}" $(( WIDE - LEFT ))
echo "Opened DELTA Simulator and DELTA Home."
