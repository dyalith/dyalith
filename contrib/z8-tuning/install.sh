#!/usr/bin/env bash
set -euo pipefail

# Install z8 host OS/kernel tuning assets from contrib/z8-tuning/
# Usage: sudo ./install.sh /path/to/compiled/z8-perf-governor
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOV_BIN="${1:-}"

if [[ -z "$GOV_BIN" || ! -x "$GOV_BIN" ]]; then
  echo "Usage: sudo $0 /path/to/compiled/z8-perf-governor" >&2
  echo "Build on a host with rustc: rustc -O -D warnings contrib/z8-tuning/z8_perf_governor.rs -o /tmp/z8-perf-governor" >&2
  exit 1
fi

install -m 0644 "$DIR/99-volta-perf.conf" /etc/sysctl.d/99-volta-perf.conf
sysctl --load=/etc/sysctl.d/99-volta-perf.conf

install -m 0644 "$DIR/nvidia-perf.conf" /etc/modprobe.d/nvidia-perf.conf

mkdir -p /etc/systemd/system/nvidia-persistenced.service.d
install -m 0644 "$DIR/nvidia-persistenced-override.conf" \
  /etc/systemd/system/nvidia-persistenced.service.d/override.conf

install -m 0755 "$DIR/z8-volta-tune.sh" /usr/local/sbin/z8-volta-tune.sh
install -m 0755 "$GOV_BIN" /usr/local/sbin/z8-perf-governor

install -m 0644 "$DIR/z8-volta-tune.service" /etc/systemd/system/z8-volta-tune.service
install -m 0644 "$DIR/z8-perf-governor.service" /etc/systemd/system/z8-perf-governor.service

systemctl daemon-reload
systemctl enable --now z8-volta-tune.service
systemctl enable --now z8-perf-governor.service
systemctl restart nvidia-persistenced.service

echo "Installed z8-tuning services."
echo "Note: GRUB cmdline (intel_iommu=on iommu=pt nohz_full=1-47 rcu_nocbs=1-47 preempt=none mitigations=off),"
echo "update-initramfs -u, and /mnt/raid0 noatime in /etc/fstab are applied separately; see README.md."
