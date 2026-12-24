#!/bin/bash
# Makes this machine a cluster of one, with real Slurm, for test_real_slurm.py. It is for a machine
# that is thrown away afterwards, such as GitHub's: it needs root and writes to /etc/slurm. The
# graphics card that it says it has is /dev/null.
set -euo pipefail
name=$(hostname -s)
mkdir -p /etc/slurm /var/spool/slurmctld /var/spool/slurmd
cat > /etc/slurm/slurm.conf << EOF
ClusterName=test
SlurmctldHost=$name
SlurmUser=root
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldLogFile=/var/log/slurmctld.log
SlurmdLogFile=/var/log/slurmd.log
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SelectType=select/cons_tres
SelectTypeParameters=CR_Core
ReturnToService=2
KillWait=10
GresTypes=gpu
NodeName=$name CPUs=$(nproc) Gres=gpu:$(nproc) State=UNKNOWN
PartitionName=main Nodes=ALL Default=YES MaxTime=1:00:00 OverSubscribe=NO State=UP
EOF
for number in $(seq "$(nproc)"); do
    mknod -m 666 "/dev/no-card$number" c 1 3
done
echo "Name=gpu File=/dev/no-card[1-$(nproc)]" > /etc/slurm/gres.conf
echo "CgroupPlugin=disabled" > /etc/slurm/cgroup.conf
service munge restart
slurmctld
slurmd
for _ in $(seq 30); do
    if sinfo --noheader --states=idle | grep -q main; then
        sinfo --long --Node
        exit 0
    fi
    sleep 1
done
sinfo --long --Node
tail -n 30 /var/log/slurmctld.log /var/log/slurmd.log
exit 1
