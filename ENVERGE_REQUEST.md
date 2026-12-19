# Request to Enverge: host memory settings for the DGX Spark (GB10) LXC `lofispark-vm-aea229dd3641`

## Problem

Decode on our GLM-5.3-Flash server has slow steps: in some steps every latency-bound GPU kernel takes 2-5x longer
(a 1.2 us elementwise kernel takes 5.9 us; our MoE gate-up kernel 4.5x), so a 150 ms decode step becomes 300-450 ms.
These steps coincide with the host kernel migrating pages (memory compaction). How often it happens varies between
boots, which moves our decode speed by 10-15% from one boot to the next. The settings that control this are host-wide
and read-only inside the LXC (sudo gets "Permission denied" on `/proc/sys/vm/*` and `/sys/kernel/mm/transparent_hugepage/*`).

## Evidence (2026-12-19)

- 100 ms sampling of `/proc/vmstat` alongside per-step decode timing (~750 steps per run, 3 runs): correlation between
  step time and pages migrated per second in the step's window 0.92, 0.68, 0.82. CPU load, SSD read rate, kswapd
  reclaim and page-cache refaults do not correlate (|r| < 0.03). GPU SM clock 2480-2550 MHz throughout, no throttle
  reason set.
- Most compaction is proactive (kcompactd), not allocation-driven: `compact_daemon_migrate_scanned` 25.9 billion of
  29.8 billion `compact_migrate_scanned`; `compact_daemon_wake` 2.37 million; `pgmigrate_success` 565 million,
  `pgmigrate_fail` 1.64 billion (pages repeatedly tried and failed).
- Current host values: `vm.compaction_proactiveness = 20`, `vm.watermark_boost_factor = 15000`,
  `vm.extfrag_threshold = 500`, `vm.compact_unevictable_allowed = 1`, THP `enabled = madvise`, `defrag = madvise`,
  `khugepaged/defrag = 1`, `vm.min_free_kbytes = 45166`.
- Our GPU-read expert pool (25.7 GB, CUDA host-mapped) is an ordinary shared-memory mapping with `VmPin: 0`, i.e.
  movable. Pinning it ourselves (io_uring buffer registration, FOLL_LONGTERM) fails with ENOMEM because
  `RLIMIT_MEMLOCK` is 8 MiB (soft and hard) inside the LXC and CAP_IPC_LOCK is not effective in the initial user
  namespace.

## Status after our own fix (2026-12-19 21:00Z)

We moved the expert pool from CUDA host-mapped memory to CUDA device memory (`NQ_UNIFIED=0`, now our default).
In a run with the same sampler, steps above 220 ms went from 202 of 733 (old placement, same day) to 0 of 726, and
the 41 steps that coincided with page migration were no longer slow; host compaction itself continues. So the
settings below are no longer needed for our default configuration. They still matter for any GPU workload on this
host that reads host-mapped (pinned or managed) memory, and they would let us pin instead of copying through
staging buffers.

## Requested settings (any one helps; the first two are the most important)

1. `vm.compaction_proactiveness = 0`: stops proactive background compaction, which is the bulk of the migration.
2. Raise the LXC's locked-memory limit (e.g. `lxc.prlimit.memlock = unlimited`, or at least 32 GiB): lets the server
   pin its expert pool (our `NQ_CPP_PIN_SLOTS=1`), so compaction can no longer move pages the GPU is reading.
3. `vm.watermark_boost_factor = 0`: avoids the reclaim/compaction bursts triggered by watermark boosting after
   fragmentation events (our SSD reads stream ~1.2-1.4 GB/s through the host page cache).
4. `vm.extfrag_threshold = 1000`: makes the kernel prefer reclaim over compaction for high-order allocations.
5. THP: `/sys/kernel/mm/transparent_hugepage/defrag = never` and `khugepaged/defrag = 0`: no synchronous compaction or
   khugepaged collapse on madvised regions.

We will measure the effect with the same per-step sampler and report back. No other workloads should be affected
beyond fewer background page moves.
