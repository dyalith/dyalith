#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-apply}"

pin_pci_irq() {
  local bdf="$1"
  local cpus="$2"
  local irq_file="/sys/bus/pci/devices/0000:${bdf}/irq"
  if [[ -r "$irq_file" ]]; then
    local irq
    irq="$(cat "$irq_file")"
    if [[ -n "$irq" && "$irq" != "0" && -w "/proc/irq/${irq}/smp_affinity_list" ]]; then
      echo "$cpus" > "/proc/irq/${irq}/smp_affinity_list"
    fi
  fi
}

detect_md0_slaves() {
  local slaves=()
  local p base
  for p in /sys/block/md0/slaves/*; do
    [[ -e "$p" ]] || continue
    base="$(basename "$p")"
    slaves+=("$base")
  done
  if [[ "${#slaves[@]}" -eq 0 ]]; then
    slaves=(nvme0n1 nvme2n1)
  fi
  printf '%s\n' "${slaves[@]}"
}

mapfile -t MD0_SLAVES < <(detect_md0_slaves)

if [[ "$MODE" == "revert" ]]; then
  echo madvise > /sys/kernel/mm/transparent_hugepage/enabled
  echo madvise > /sys/kernel/mm/transparent_hugepage/defrag
  blockdev --setra 4096 /dev/md0 2>/dev/null || true
  for d in "${MD0_SLAVES[@]}"; do
    blockdev --setra 256 "/dev/$d" 2>/dev/null || true
    [[ -w "/sys/block/$d/queue/rq_affinity" ]] && echo 1 > "/sys/block/$d/queue/rq_affinity"
    [[ -w "/sys/block/$d/queue/iostats" ]] && echo 1 > "/sys/block/$d/queue/iostats"
  done
  for d in 15:00.0 2d:00.0 8d:00.0 99:00.0; do
    setpci -s "0000:$d" CAP_EXP+0x08.w=2000:7000 2>/dev/null || true
  done
  for b in 14:00.0 2c:00.0 8c:00.0 98:00.0; do
    setpci -s "0000:$b" ECAP_ACS+0x06.w=001d:001d 2>/dev/null || true
  done
  pin_pci_irq 15:00.0 "0-23,48-71"
  pin_pci_irq 2d:00.0 "0-23,48-71"
  pin_pci_irq 8d:00.0 "24-47,72-95"
  pin_pci_irq 99:00.0 "24-47,72-95"
  pin_pci_irq a7:00.0 "24-47,72-95"
  sysctl -w \
    kernel.numa_balancing=1 \
    vm.swappiness=60 \
    vm.compaction_proactiveness=20 \
    vm.stat_interval=1 \
    kernel.sched_autogroup_enabled=1 >/dev/null
  echo "z8-volta-tune: reverted"
  exit 0
fi

# 2 MiB Transparent HugePages without synchronous compaction stalls
echo always > /sys/kernel/mm/transparent_hugepage/enabled
echo defer+madvise > /sys/kernel/mm/transparent_hugepage/defrag

# NVMe RAID0 read-ahead & queue tuning (md0 = 1024 KiB, slaves = 512 KiB)
blockdev --setra 2048 /dev/md0 2>/dev/null || true
for d in "${MD0_SLAVES[@]}"; do
  blockdev --setra 1024 "/dev/$d" 2>/dev/null || true
  [[ -w "/sys/block/$d/queue/rq_affinity" ]] && echo 2 > "/sys/block/$d/queue/rq_affinity"
  [[ -w "/sys/block/$d/queue/iostats" ]] && echo 0 > "/sys/block/$d/queue/iostats"
done

# Volta GPU PCIe MaxReadReq: 512 B -> 4096 B
for d in 15:00.0 2d:00.0 8d:00.0 99:00.0; do
  setpci -s "0000:$d" CAP_EXP+0x08.w=5000:7000 2>/dev/null || true
done

# Clear Root Port ACS redirect bits ONLY when iommu=pt is active (unlocks intra-socket P2P BAR1)
if grep -qw "iommu=pt" /proc/cmdline; then
  for b in 14:00.0 2c:00.0 8c:00.0 98:00.0; do
    setpci -s "0000:$b" ECAP_ACS+0x06.w=0001:001c 2>/dev/null || true
  done
fi

# Pin NVIDIA MSI IRQs strictly off all 43 AVX-512 compute cores and 4 GPU driver cores
pin_pci_irq 15:00.0 "0"
pin_pci_irq 2d:00.0 "48"
pin_pci_irq 8d:00.0 "72"
pin_pci_irq 99:00.0 "73"
pin_pci_irq a7:00.0 "95"

# Enable persistence mode (zero clock lock; GPUs still idle at P8 135 MHz)
nvidia-smi -pm 1 >/dev/null 2>&1 || true

echo "z8-volta-tune: applied"
