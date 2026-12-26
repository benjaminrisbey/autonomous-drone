#!/usr/bin/env bash
# On the server: lets a key put files into a folder of /srv/air65, and do nothing else there.
#
#     sudo hosting/key.sh runs/machines/modal "ssh-ed25519 AAAA..."
#
# Each folder has one key: another one for the same folder takes the place of the first, and the keys
# of the others stay. "none" in place of the key takes it away. install.sh does this for the computer at
# home, whose folder is all of /srv/air65 (".").
set -euo pipefail
usage="usage: sudo hosting/key.sh FOLDER PUBLIC-SSH-KEY|none"
folder=${1:?$usage} key=${2:?$usage}
kept=${AIR65_FILES:-/srv/air65} keys=${AIR65_KEYS:-/home/air65-files/.ssh/authorized_keys}
[[ $key == none || $key =~ ^ssh-ed25519\ [A-Za-z0-9+/=]+(\ [A-Za-z0-9@._-]*)?$ ]] || { echo "That is no public ed25519 key" >&2; exit 1; }
[[ $folder == . || $folder =~ ^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*$ ]] || { echo "No folder of $kept: $folder" >&2; exit 1; }
into=$kept
# Only the computer at home may delete: the flights that it no longer shows. What another one sends can hold
# no link that leads out of its folder.
may="-wo"
[ "$folder" = . ] || { into=$kept/$folder; may="-wo -no-del -munge"; }

touch "$keys"
{
  grep -vF " $into\"" "$keys" || true
  [ "$key" = none ] || echo "command=\"$(command -v rrsync) $may $into\",restrict $key"
} > "$keys.new"
chmod 644 "$keys.new"
mv "$keys.new" "$keys"
# Every folder on the way is that user's too, as rsync needs it.
[ "$key" = none ] || [ -d "$into" ] || runuser -u air65-files -- mkdir -p "$into"
