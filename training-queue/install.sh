#!/usr/bin/env bash
# Makes this computer a cluster of one, so that others can send trainings to its graphics card with
# `air65 cluster`. They wait in a queue, and one at a time gets the card:
#
#     sudo training-queue/install.sh "ssh-ed25519 AAAA... laptop"
#
# Each key belongs to a computer that may send trainings. Whoever has it can run commands here as you.
# Run it again with another key to let in one more. It is for Ubuntu, also in WSL, with systemd.
#
# Its ssh server only listens on this computer itself, on port 2222, and takes keys, no passwords. How
# to let your other computers reach it is told in the README ("On a computer of your own").
set -euo pipefail
usage='usage: sudo training-queue/install.sh "PUBLIC-SSH-KEY" ...'
[ $# -gt 0 ] || { echo "$usage" >&2; exit 2; }
user=${SUDO_USER:-}
if [ "$(id -u)" != 0 ] || [ -z "$user" ] || [ "$user" = root ]; then
    echo "Run it with sudo, as yourself. $usage" >&2
    exit 1
fi
[ -d /run/systemd/system ] || { echo "This needs systemd" >&2; exit 1; }
for key in "$@"; do
    ssh-keygen -l -f - <<< "$key" >/dev/null || { echo "This is no public key: $key" >&2; exit 1; }
done
code=$(cd "$(dirname "$0")/.." && pwd)
home=$(getent passwd "$user" | cut -d: -f6)
group=$(id -gn "$user")
ours="# Written by training-queue/install.sh"

# In WSL the card is /dev/dxg. Slurm wants a file for it, and leaves out a card without one.
card=${AIR65_CARD:-}
for file in /dev/nvidia0 /dev/dxg; do
    [ -n "$card" ] || { [ -e "$file" ] && card=$file; }
done
[ -n "$card" ] || { echo "There is no Nvidia graphics card here" >&2; exit 1; }
if [ -e /etc/slurm/slurm.conf ] && ! grep -qF "$ours" /etc/slurm/slurm.conf; then
    echo "This computer has a Slurm of its own already, in /etc/slurm" >&2
    exit 1
fi

# All settings come before the programs, as installing those starts them.
install -d /etc/ssh/sshd_config.d
cat > /etc/ssh/sshd_config.d/10-air65-queue.conf <<CONF
$ours
Port 2222
ListenAddress 127.0.0.1
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
AllowUsers $user
CONF
# Slurm for one waits a minute and a half for settings that aren't there.
name=$(hostname -s)
install -d /etc/slurm
cat > /etc/slurm/slurm.conf <<CONF
$ours
ClusterName=air65
SlurmctldHost=$name(127.0.0.1)
SlurmUser=slurm
StateSaveLocation=/var/lib/slurm/slurmctld
SlurmdSpoolDir=/var/lib/slurm/slurmd
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
MailProg=/bin/true
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SelectType=select/cons_tres
SelectTypeParameters=CR_CPU
# After a restart the computer is taken back, and the training that ran goes on.
ReturnToService=2
JobRequeue=1
SlurmdTimeout=60
KillWait=30
GresTypes=gpu
NodeName=$name NodeAddr=127.0.0.1 CPUs=$(nproc) Gres=gpu:1 State=UNKNOWN
PartitionName=main Nodes=ALL Default=YES MaxTime=UNLIMITED State=UP
CONF
echo "Name=gpu File=$card" > /etc/slurm/gres.conf
echo "CgroupPlugin=disabled" > /etc/slurm/cgroup.conf
export DEBIAN_FRONTEND=noninteractive
echo "Installing Slurm and the ssh server, which takes a few minutes. Leave this window open."
waiting=(-o DPkg::Lock::Timeout=600)  # Ubuntu may be installing updates by itself
apt-get "${waiting[@]}" update -qq
apt-get "${waiting[@]}" install -qq -y --no-install-recommends openssh-server rsync munge slurm-wlm >/dev/null
sshd -t
# A socket would listen in its place, on every address.
systemctl disable --now --quiet ssh.socket 2>/dev/null || true
systemctl enable --quiet ssh.service
systemctl restart ssh.service

install -d -m 700 -o "$user" -g "$group" "$home/.ssh"
own=$home/.ssh/air65-queue  # with which this computer fetches from its own queue, as others do
[ -e "$own" ] || sudo -u "$user" ssh-keygen -q -t ed25519 -N "" -C air65-queue -f "$own"
allowed=$home/.ssh/authorized_keys
[ -e "$allowed" ] || install -m 600 -o "$user" -g "$group" /dev/null "$allowed"
[ -z "$(tail -c 1 "$allowed")" ] || echo >> "$allowed"
for key in "$(cat "$own.pub")" "$@"; do
    grep -qF "$(cut -d' ' -f1,2 <<< "$key")" "$allowed" || echo "restrict $key" >> "$allowed"
done
config=$home/.ssh/config
if ! grep -qsx "Host air65-queue" "$config"; then
    [ -e "$config" ] || install -m 600 -o "$user" -g "$group" /dev/null "$config"
    cat >> "$config" <<CONF

Host air65-queue
    HostName 127.0.0.1
    Port 2222
    User $user
    IdentityFile $own
    IdentitiesOnly yes
    StrictHostKeyChecking accept-new
CONF
fi

install -d -o slurm -g slurm /var/lib/slurm/slurmctld /var/log/slurm
install -d /var/lib/slurm/slurmd
systemctl enable --quiet munge slurmctld slurmd
systemctl restart munge slurmctld slurmd
ready() {
    case "$(timeout 5 sinfo --noheader --format=%t 2>/dev/null)" in idle | mix | alloc) ;; *) return 1 ;; esac
}
for _ in $(seq 12); do
    ready && break
    sleep 2
done
ready || { echo "The queue doesn't answer. Look into /var/log/slurm" >&2; exit 1; }
sinfo --Node --format='%N: %t, %c processors, %G'

# So that the dashboard here shows the queue too, and what this computer sends on goes along.
settings=$code/my-queue.toml
[ -e "$settings" ] || install -o "$user" -g "$group" -m 644 "$code/training-queue/queue.example.toml" "$settings"
cat > /etc/systemd/system/air65-queue.service <<UNIT
[Unit]
Description=Brings what the training queue writes to the dashboard
After=ssh.service slurmctld.service

[Service]
User=$user
WorkingDirectory=$code
ExecStart=$code/.venv/bin/air65 cluster fetch my-queue.toml --every 60
Restart=always
RestartSec=60

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --quiet air65-queue.service
systemctl restart air65-queue.service
echo "The queue is ready. On another computer, copy training-queue/queue.example.toml to my-queue.toml."
