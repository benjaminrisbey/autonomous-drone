#!/usr/bin/env bash
# Sets up the site on a laptop with Arch Linux, or brings it up to date. It can be run again at any time.
#
#   bash set-up.sh                      installs, starts the site, and puts "Air65" in the app menu
#   bash set-up.sh --sign-in FILE.json  the same, and connects Google Drive (once)
#
# It needs git, a C++ compiler, ffmpeg and uv, and says which of them is missing. It installs
# nothing outside the home folder and needs no password.
set -euo pipefail

code=${AIR65_CODE:-$HOME/autonomous-drone}
from=${AIR65_FROM:-https://github.com/benjaminrisbey/autonomous-drone}
units=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
apps=${XDG_DATA_HOME:-$HOME/.local/share}/applications
secret=${XDG_CONFIG_HOME:-$HOME/.config}/air65/drive.json

client=
if [[ ${1:-} == --sign-in ]]; then
    client=$(realpath -e "${2:?name the JSON file from Google}")
elif [[ $# -gt 0 ]]; then
    sed -n '2,8p' "$0"
    exit 2
fi

missing=()
for program in git g++ ffmpeg uv systemctl; do
    command -v "$program" >/dev/null || missing+=("$program")
done
if ((${#missing[@]})); then
    echo "Missing: ${missing[*]}. On Arch and Omarchy: sudo pacman -S --needed git gcc ffmpeg uv"
    exit 1
fi

station_open() { (exec 3<>/dev/tcp/127.0.0.1/8770) 2>/dev/null; }
if station_open; then
    echo "The ground station is open. Close it in Fly's settings first, then run this again."
    exit 1
fi

echo "== The code"
if [[ -d $code/.git ]]; then
    git -C "$code" pull --ff-only
else
    git clone "$from" "$code"
fi
cd "$code"
uv sync --group real

echo "== Google Drive"
if [[ -n $client ]]; then
    .venv/bin/air65 logbook --sign-in "$client"
fi

echo "== The programs that run in the background"
mkdir -p "$units" "$apps"
# KillMode=process: a flight goes on if the site is restarted, as the ground station is its child.
cat >"$units/air65-site.service" <<UNIT
[Unit]
Description=Air65 site on http://localhost:8780

[Service]
WorkingDirectory=$code
ExecStart=$code/.venv/bin/air65 dashboard
KillMode=process
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
UNIT
# --no-flights: flying each new pilot again is the training computer's work.
cat >"$units/air65-logbook.service" <<UNIT
[Unit]
Description=Files the flights made here and copies them to Google Drive

[Service]
WorkingDirectory=$code
ExecStart=$code/.venv/bin/air65 logbook --no-flights
Restart=on-failure
RestartSec=60

[Install]
WantedBy=default.target
UNIT
# Not while the ground station is open: nothing may change a pilot or load the laptop in a flight.
cat >"$units/air65-fetch.service" <<UNIT
[Unit]
Description=Brings new trainings and pilots from Google Drive
ConditionPathExists=$secret

[Service]
Type=oneshot
WorkingDirectory=$code
ExecCondition=/usr/bin/env bash -c '! (exec 3<>/dev/tcp/127.0.0.1/8770) 2>/dev/null'
ExecStart=$code/.venv/bin/air65 store --fetch
Nice=15
IOSchedulingClass=idle
UNIT
cat >"$units/air65-fetch.timer" <<UNIT
[Unit]
Description=Looks for new trainings and pilots soon after sign-in and every half an hour

[Timer]
OnStartupSec=30
OnUnitInactiveSec=30min

[Install]
WantedBy=timers.target
UNIT
cat >"$apps/air65.desktop" <<APP
[Desktop Entry]
Type=Application
Name=Air65
Comment=Training, Flights and Fly
Exec=xdg-open http://localhost:8780/
Icon=$code/src/air65/dashboard/page/icon-192.png
Categories=Utility;
APP
systemctl --user daemon-reload
systemctl --user enable air65-site.service air65-logbook.service air65-fetch.timer
systemctl --user restart air65-site.service air65-logbook.service air65-fetch.timer

echo "== Check"
for _ in $(seq 60); do
    curl -fsS -o /dev/null http://localhost:8780/ 2>/dev/null && up=1 && break
    sleep 1
done
if [[ -z ${up:-} ]]; then
    echo "The site doesn't answer. Look at: journalctl --user -u air65-site"
    exit 1
fi
echo "The site is at http://localhost:8780, and as \"Air65\" in the app menu."
.venv/bin/python -c 'import torch
print("Graphics card:", torch.cuda.get_device_name() if torch.cuda.is_available() else "torch cannot use one")'
if [[ -f $secret ]]; then
    echo "Google Drive is connected. The first fetch goes on in the background:"
    echo "  journalctl --user -fu air65-fetch"
else
    echo "Google Drive isn't connected yet: bash $0 --sign-in FILE.json"
fi
