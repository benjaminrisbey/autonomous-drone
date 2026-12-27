#!/usr/bin/env bash
# On the server: makes the newest commit of main that passed GitHub's checks the live one.
# air65-site.timer runs it every ten minutes. If the new one doesn't come up, the one before does.
set -euo pipefail
cd "$(dirname "$0")/.."
repository=benjaminrisbey/autonomous-drone
# For a private repository: a token that may only read it. It is never in a command's words, for those can
# be seen by every program of the server.
token=/etc/air65-github
ask() {
  curl -fsSL --config <([ ! -s $token ] || printf 'header = "Authorization: Bearer %s"\n' "$(cat $token)") \
    "https://api.github.com/repos/$repository/$1"
}
login="!login() { echo username=x-access-token; echo password=\$(cat $token); }; login"
compose() { docker compose --env-file /etc/air65-site.env -f hosting/compose.yaml "$@"; }

exec 9> .git/update.lock
flock --nonblock 9 || exit 0
# Of all the commits of main the newest one that passed: a newer one may still be waiting for its checks.
# Only those pushed here: a pull request from elsewhere can come from a branch named main too.
new=$(ask "actions/workflows/checks.yml/runs?branch=main&event=push&status=success&per_page=1" |
  python3 -c 'import json, sys; runs = json.load(sys.stdin)["workflow_runs"]; print(runs[0]["head_sha"] if runs else "")')
[ -n "$new" ] || { echo "no commit has passed its checks"; exit 0; }
live=$(docker image inspect --format '{{index .Config.Labels "commit"}}' air65-site 2>/dev/null || true)
[ "$new" != "$live" ] || exit 0
[ "$new" != "$(cat .git/failed 2>/dev/null)" ] || exit 0

# One that was put there by hand can be newer than the newest that passed.
if [ -n "$live" ]; then
  stands=$(ask "compare/$live...$new?per_page=1" |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["status"])')
  [ "$stands" = ahead ] || exit 0
fi

git -c credential.helper="$login" fetch --quiet --depth 1 origin "$new"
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
