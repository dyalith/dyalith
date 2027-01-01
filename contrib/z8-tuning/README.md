# Reference Host Linux, Kernel, PCIe, and Dynamic Clock Tuning (`4× Volta` Dual-Xeon)

> **Reference Hardware Profile:** PCIe BDFs (`15:00.0`, `2d:00.0`, `8d:00.0`, `99:00.0`), IRQ core masks,
> and NVMe device names below are specific to the reference `4× Volta` dual-Xeon workstation (`z8`).
> Inspect `lspci` and `/sys/devices/system/node` and adapt BDFs/core lists before applying on another machine.

Host-level Linux and hardware tuning for the reference `4× Volta` workstation.
CPU and RAM: Dual Intel Xeon Gold 6240R (`48C/96T`), `640 GiB` DDR4-2400 ECC, `2× Samsung SM981` NVMe RAID0.
GPUs: `4× Volta GV100` (`2× PG500-216`, `2× V100S-PCIE-32GB`) and Quadro P400.
Software: Linux `7.0.0-48-generic` and NVIDIA `580.196.07`.

Zero Python, zero external Rust crates, and zero CUDA linkage.
`z8_perf_governor.rs` compiles with `rustc -O -D warnings` and links only `std` (`libc.so.6`).

## Architecture: Desktop Idle Efficiency and Instant Auto-Boost

1. **Always-on zero-idle-cost settings (`z8-volta-tune.service`, sysctl, modprobe, GRUB):**
   - **GRUB (`/etc/default/grub`):** `intel_iommu=on iommu=pt nohz_full=1-47 rcu_nocbs=1-47 preempt=none mitigations=off`.
     - Switches VT-d IOMMU from Translated `DMA-FQ` to `Passthrough` and keeps `x2apic` IRQ remapping on.
     - Moves timer ticks and RCU callbacks off physical cores `1..47` onto housekeeping cores (`0` and SMT `48..95`).
     - Removes software speculative-execution mitigations on this private single-user host.
   - **NVIDIA (`nvidia-perf.conf` and `nvidia-persistenced-override.conf`):**
     - `options nvidia NVreg_EnablePCIERelaxedOrderingMode=1`.
     - `nvidia-persistenced --persistence-mode` (GPUs idle at P8 `135 MHz` when unlocked).
     - Keep GV100 HBM2 **ECC ON** (dedicated sideband pins, `0%` BW penalty) and **SNC OFF**.
   - **PCIe and P2P BAR1 (`z8-volta-tune.sh`):**
     - All 4 Volta GPUs (`15:00.0`, `2d:00.0`, `8d:00.0`, `99:00.0`): sets `MaxReadReq` from `512 B` to `4096 B` (`CAP_EXP+0x08.w=5000:7000`, `DevCtl=5936`).
     - All 4 upstream Root Ports (`14:00.0`, `2c:00.0`, `8c:00.0`, `98:00.0`): clears `ACS` redirect bits (`ECAP_ACS+0x06.w=0001:001c`, `ACSCtl=0001`, keeps `SrcValid+`) when `iommu=pt` is active. This enables intra-socket P2P BAR1 posted writes (`GPU0↔GPU1`, `GPU2↔GPU3`).
   - **Memory, NUMA, and IRQs (`99-volta-perf.conf` and `z8-volta-tune.sh`):**
     - `kernel.numa_balancing = 0`, `vm.swappiness = 1`, `vm.compaction_proactiveness = 0`, `vm.stat_interval = 10`, `kernel.sched_autogroup_enabled = 0`.
     - THP `enabled = always` and `defrag = defer+madvise` raised `AnonHugePages` from `0 kB` to `138 GiB`.
     - Pins NVIDIA MSI IRQs off the 43 AVX-512 MoE cores and 4 GPU driver cores. Mappings: `15:00.0 -> CPU 0`, `2d:00.0 -> CPU 48`, `8d:00.0 -> CPU 72`, `99:00.0 -> CPU 73`, Quadro P400 `a7:00.0 -> CPU 95`.
   - **NVMe RAID0 (`/mnt/raid0`):**
     - `/etc/fstab`: `defaults,noatime`, `md0` RA `2048` (`1024 KiB`), auto-detected slaves (`nvme0n1` and `nvme2n1`) RA `1024` (`512 KiB`), `rq_affinity = 2`, `iostats = 0`.

2. **Dynamic Auto-Boost Daemon (`z8_perf_governor.rs`, `z8-perf-governor.service`):**
   - **DESKTOP IDLE (default, and 300s after last GPU work):**
     - Sets `powersave`, `EPP = balance_performance`, `EPB = 6`, Uncore `min_freq_khz = 1200000`, `C1E`/`C6` on. Unlocks Volta SM clocks (`-rgc`, idle P8 `135 MHz`).
   - **BOOST (triggers on `dyalith` / `volta-tc*` server requests or active CPU load, holds 300s):**
     - Reads optional Bearer key from `DYALITH_CONFIG`, `$HOME/.config/dyalith/config.json`, `$HOME/.config/volta-tc-nocuda/config.json`, or `/etc/dyalith/config.json`.
     - Opens `/dev/cpu_dma_latency` with `int32(2)` µs (blocks `C1E`/`C6`, allows `C1`).
     - Sets Uncore `min_freq_khz = 2400000` and `performance` governor. Sets `EPP = performance` and `EPB = 0`.
     - Locks Volta SM boost clocks in parallel (`PG500-216 -> 1380 MHz`, `V100S -> 1597 MHz`) and leaves Quadro P400 untouched.
   - To examine live status, use `cat /run/z8-perf-governor.state`.

## Measured A/B Effect on `z8` (`bad7b74`, `Maya-S IQ2_XXS`, `0` ECC)

| Workload | Metric | Before (stock Ubuntu) | After (Step 1+2 tuned) | Delta |
|---|---|---:|---:|---:|
| `EN-short` (50 tok) | TTFT | `280.9 ms` | **`179.9 ms`** | **`-36.0%`** |
| `EN-short` | Decode | `58.02 tok/s` | **`66.49–67.45 tok/s`** | **`+14.6%` to `+16.3%`** |
| `RU-sre` (53 tok) | TTFT | `225.5 ms` | **`181.6 ms`** | **`-19.5%`** |
| `RU-sre` | Decode | `73.71 tok/s` | **`78.32 tok/s`** | **`+6.3%`** |
| `Rust-code` (41 tok) | TTFT | `208.9 ms` | **`146.0–153.5 ms`** | **`-26.5%` to `-30.1%`** |
| `Rust-code` | Decode | `107.10 tok/s` | **`113.34–118.35 tok/s`** | **to `+10.5%`** |
| `Prefill-10.4K` (`10,433` tok) | TTFT | `5,046.1 ms` | **`4,702.4–4,737.4 ms`** | **`-6.8%` (`-344 ms`)** |
| `Prefill-10.4K` | **Prefill** | `2,067.4 tok/s` | **`2,202.4–2,218.8 tok/s`** | **`+7.3%` (`+151 tok/s`)** |
| Memory | `AnonHugePages` | `0 kB` | **`138 GiB`** | 2 MiB THP active |

## Compile and Install

```bash
rustc -O -D warnings contrib/z8-tuning/z8_perf_governor.rs -o /tmp/z8-perf-governor
sudo ./contrib/z8-tuning/install.sh /tmp/z8-perf-governor
```

## Full Rollback

```bash
sudo systemctl disable --now z8-perf-governor.service z8-volta-tune.service
sudo rm -f /etc/sysctl.d/99-volta-perf.conf /etc/modprobe.d/nvidia-perf.conf \
  /etc/systemd/system/nvidia-persistenced.service.d/override.conf \
  /etc/systemd/system/z8-volta-tune.service /etc/systemd/system/z8-perf-governor.service \
  /usr/local/sbin/z8-volta-tune.sh /usr/local/sbin/z8-perf-governor
sudo cp /etc/default/grub.bak-pre-volta-perf /etc/default/grub
sudo cp /etc/fstab.bak-pre-volta-perf /etc/fstab
sudo update-grub && sudo update-initramfs -u && sudo systemctl daemon-reload
```
