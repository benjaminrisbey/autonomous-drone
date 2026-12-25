#!/usr/bin/env bash
# Sets up the site on a server with Docker, or renews its set-up:
#
#     sudo hosting/install.sh drone.example.com "ssh-ed25519 AAAA... "
#
# The key is that of the computer that sends the trainings and flights. It lets files into /srv/air65
# and does nothing else: no shell, and nothing can be read or deleted with it.
# Run it from a clone of this repository in /opt/air65. It touches no other program there.
set -euo pipefail
usage="usage: sudo hosting/install.sh NAME-ON-THE-INTERNET PUBLIC-SSH-KEY"
site=${1:?$usage} key=${2:?$usage}
case $key in ssh-ed25519\ *) ;; *) echo "That is no public ed25519 key" >&2; exit 1 ;; esac
[[ $key != *$'\n'* ]] || { echo "One key only" >&2; exit 1; }
cd "$(dirname "$0")/.."
[ "$PWD" = /opt/air65 ] || { echo "The clone has to be in /opt/air65" >&2; exit 1; }
command -v rrsync >/dev/null || { apt-get update -qq && apt-get install -qq -y rsync >/dev/null; }
id air65-files >/dev/null 2>&1 || useradd --system --create-home --home-dir /home/air65-files --shell /bin/sh air65-files
install -d -o air65-files -g air65-files /srv/air65 /srv/air65/runs /srv/air65/logs
install -d /home/air65-files/.ssh  # root's, so that nothing that comes in can change it
echo "command=\"$(command -v rrsync) -wo /srv/air65\",restrict $key" > /home/air65-files/.ssh/authorized_keys
chmod 644 /home/air65-files/.ssh/authorized_keys
echo "SITE=$site" > /etc/air65-site.env
docker network inspect sites >/dev/null 2>&1 || docker network create sites >/dev/null
cat > /etc/systemd/system/air65-site.service <<'UNIT'
[Unit]
Description=The newest commit of the drone's site
After=docker.service network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/opt/air65/hosting/update.sh
TimeoutStartSec=1h
UNIT
cat > /etc/systemd/system/air65-site.timer <<'UNIT'
[Unit]
Description=Looks for a newer commit of the drone's site

[Timer]
OnBootSec=5min
OnUnitInactiveSec=10min

[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now --quiet air65-site.timer
systemctl start air65-site.service
