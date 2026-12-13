# Inference experiment evidence

The gzip-compressed workload and each measured condition preserve JSON for every
offered request, including failures and generated text. The workload hash is
identical across arms. The later 128-token run has a separate file and condition
name. The engine-log hashes in the request files refer to the startup snapshot
before appending later server activity. Exported logs retain activity and errors
with local absolute paths and terminal control formatting shortened.

- [Summary](summary.json) gives repeat ranges, percentiles, cohort outcomes, cache
  token hits, completeness and output sequence parity.
- [vLLM worker profile](profile-report.json) pairs with the unprefixed files in
  [traces](traces). The [scoped profile](profile-scoped-report.json) refers to
  files with the `scoped-` prefix. Both GPU workers and frontend traces are
  retained. The initial capture exposed the two-process trace layout.
- [Fused residual-add RMSNorm](fused-norm.json) retains raw eager and CUDA Graph
  timing samples for every measured tile/warp configuration.
- [Live shared-state faults](fault-results.json) records the final run after
  the Python 3.11 cancellation correction. The [initial run](fault-results-initial.json)
  is also retained.
- [Historical evidence index](historical-index.json) fingerprints the 105
  existing evidence files. The original release evidence remains at its
  versioned paths.

See [experiment findings](../../docs/v03-performance.md) and [reproduction](../../docs/v03-reproduce.md).
