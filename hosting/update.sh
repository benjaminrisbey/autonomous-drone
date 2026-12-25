#!/usr/bin/env bash
# On the server: makes the newest commit of main the live one, once GitHub's checks passed for it.
# air65-site.timer runs it every ten minutes. If the new one doesn't come up, the one before does.
set -euo pipefail
cd "$(dirname "$0")/.."
repository=benjaminrisbey/autonomous-drone
compose() { docker compose --env-file /etc/air65-site.env -f hosting/compose.yaml "$@"; }

exec 9> .git/update.lock
flock --nonblock 9 || exit 0
git fetch --quiet --depth 1 origin main
new=$(git rev-parse FETCH_HEAD)
live=$(docker image inspect --format '{{index .Config.Labels "commit"}}' air65-site 2>/dev/null || true)
[ "$new" != "$live" ] || exit 0
[ "$new" != "$(cat .git/failed 2>/dev/null)" ] || exit 0

passed=$(curl -fsS "https://api.github.com/repos/$repository/commits/$new/check-runs?check_name=checks" |
  python3 -c 'import json, sys; runs = json.load(sys.stdin)["check_runs"]; print(bool(runs) and runs[0]["conclusion"] == "success")')
[ "$passed" = True ] || { echo "$new has not passed its checks yet"; exit 0; }

git checkout --quiet --force "$new"
nice docker build --quiet -f hosting/Dockerfile --label "commit=$new" --label air65-site -t air65-site:new .
docker image inspect air65-site >/dev/null 2>&1 && docker tag air65-site air65-site:before
docker tag air65-site:new air65-site:latest
if compose up -d --wait --wait-timeout 300 --remove-orphans; then
  echo "live: $new"
else
  echo "$new did not come up" >&2
  echo "$new" > .git/failed
  if docker image inspect air65-site:before >/dev/null 2>&1; then
    git checkout --quiet --force "$(docker image inspect --format '{{index .Config.Labels "commit"}}' air65-site:before)"
    docker tag air65-site:before air65-site:latest
    compose up -d --wait --wait-timeout 300
    echo "the one before is live again" >&2
  fi
  exit 1
fi
docker image prune --force --filter label=air65-site >/dev/null  # its own only
