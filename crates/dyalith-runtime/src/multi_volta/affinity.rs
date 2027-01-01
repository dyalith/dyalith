// ============================================================================
// Linux CPU Affinity Pinning (NUMA 0 = GPUs 0,1; NUMA 1 = GPUs 2,3 on z8)
// ============================================================================

#[cfg(target_os = "linux")]
pub fn pin_thread_for_gpu(gpu_minor: usize) {
    // On Dual Xeon 6240R z8 (48c/96t): CPUs 0..23 = NUMA 0 (GPUs 0,1), CPUs 24..47 = NUMA 1 (GPUs 2,3)
    const SYS_SCHED_SETAFFINITY: i64 = 203;
    let base_cpu = if gpu_minor < 2 { 2 + gpu_minor * 2 } else { 26 + (gpu_minor - 2) * 2 };
    let mut mask = [0u64; 16]; // 1024-bit cpu_set_t
    if base_cpu < 1024 {
        mask[base_cpu / 64] |= 1u64 << (base_cpu % 64);
        unsafe {
            // Raw syscall via libc::syscall avoids any crate dependency!
            extern "C" {
                fn syscall(num: i64, ...) -> i64;
            }
            let _ = syscall(
                SYS_SCHED_SETAFFINITY,
                0i32,
                std::mem::size_of_val(&mask),
                mask.as_ptr(),
            );
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_thread_for_gpu(_gpu_minor: usize) {}

/// Pure deterministic `AsyncPromoPacker` core assignment (testable offline on any host!):
/// - When `avail_cpus >= 96` and `async_pack_smt == true` (PR #43 default): pins to SMT siblings `{50, 52, 74, 76}`
///   of the GPU driver cores `{2, 4, 26, 28}` — zero FMA contention with the 43 AVX-512 workers and zero
///   contention with reserved I/O core `0`/`48`!
/// - When `async_pack_smt == false` (`VOLTA_ASYNC_PACK_SMT=0`): legacy dedicated physical cores `{1, 3, 25, 27}`.
pub fn promo_pin_cpu_for_gpu(gpu_minor: usize, avail_cpus: usize, async_pack_smt: bool) -> Option<usize> {
    if avail_cpus < 96 {
        return None;
    }
    Some(if async_pack_smt {
        match gpu_minor {
            0 => 50,
            1 => 52,
            2 => 74,
            _ => 76,
        }
    } else {
        match gpu_minor {
            0 => 1,
            1 => 3,
            2 => 25,
            _ => 27,
        }
    })
}

/// Pin a rank's background `AsyncPromoPacker` thread (`VOLTA_ASYNC_PACK_SMT=1` -> SMT `{50, 52, 74, 76}`,
/// `=0` -> physical `{1, 3, 25, 27}`).
/// NOTE: MUST query `host_total_cpus()` rather than `std::thread::available_parallelism()`, because the child
/// thread inherits the parent rank thread's 1-CPU affinity mask (`available_parallelism() == 1`!).
#[cfg(target_os = "linux")]
pub fn pin_thread_for_gpu_promo(gpu_minor: usize) {
    let n_cpus = dyalith_cpu::cpu_moe_avx512::host_total_cpus();
    let async_pack_smt = dyalith_cpu::cpu_moe_avx512::resolve_async_pack_smt_enabled();
    let Some(target_cpu) = promo_pin_cpu_for_gpu(gpu_minor, n_cpus, async_pack_smt) else {
        return;
    };
    const SYS_SCHED_SETAFFINITY: i64 = 203;
    let mut mask = [0u64; 16];
    mask[target_cpu / 64] |= 1u64 << (target_cpu % 64);
    unsafe {
        extern "C" {
            fn syscall(num: i64, ...) -> i64;
        }
        let _ = syscall(
            SYS_SCHED_SETAFFINITY,
            0i32,
            std::mem::size_of_val(&mask),
            mask.as_ptr(),
        );
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_thread_for_gpu_promo(_gpu_minor: usize) {}

/// PR #43 Pillar 1: Pin HTTP / SSE / I/O threads onto the reserved physical I/O core + its SMT sibling
/// (`{0, 48}` by default on `z8` `avail >= 96`, opt-out `VOLTA_PIN_IO_CORE=0`), guaranteeing 0 interference
/// with the 43 spinning AVX-512 cold-MoE workers!
#[cfg(target_os = "linux")]
pub fn pin_thread_for_io() {
    if std::env::var("VOLTA_PIN_IO_CORE").map(|v| v == "0").unwrap_or(false) {
        return;
    }
    let n_cpus = dyalith_cpu::cpu_moe_avx512::host_total_cpus();
    if n_cpus < 96 {
        return;
    }
    let Some(io_core) = dyalith_cpu::cpu_moe_avx512::resolve_reserved_io_core() else {
        return;
    };
    const SYS_SCHED_SETAFFINITY: i64 = 203;
    let mut mask = [0u64; 16];
    mask[io_core / 64] |= 1u64 << (io_core % 64);
    let smt = io_core + 48;
    if smt < n_cpus && smt < 1024 {
        mask[smt / 64] |= 1u64 << (smt % 64);
    }
    unsafe {
        extern "C" {
            fn syscall(num: i64, ...) -> i64;
        }
        let _ = syscall(
            SYS_SCHED_SETAFFINITY,
            0i32,
            std::mem::size_of_val(&mask),
            mask.as_ptr(),
        );
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_thread_for_io() {}
