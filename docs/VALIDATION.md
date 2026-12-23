# Validation performed

2026-11-14, existing RRT conda environment, Python 3.12 / PyTorch 2.5.1+cu124, CPU. No dependency installation.

Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v`

7 tests passed (29.624 s). Includes six MIL forward/backward subcases and six numerical replay-gradient comparisons (three students × two objectives), a full synthetic patient-split pipeline, checkpoint reload with identical predictions, sample-order identity, constant-target handling, and fixed-threshold metrics.

See `real_feature_smoke.json` for a bounded CPU test against one existing lung-cancer feature tensor. No patient IDs, real features, manifests, trained weights or private paths are published.

CUDA was unavailable. No full lung-cancer training, GPU memory benchmark, convergence test or predictive-performance validation has been performed. Teacher stages still use full bags. This repository establishes tested CPU execution and explicit scientific contracts, not a guarantee that arbitrary full datasets fit GPU memory.

2026-11-15 integrity/restart fix: 11 tests passed in 23.283 seconds. Simulated interruption after teacher epoch 0, restored model/optimizer/scheduler/torch RNG and finished epoch 1; final weights matched uninterrupted training bit-for-bit on CPU. A transient incorrect byte read recovers only after a valid checksum; persistent mismatch/NaN fails. GPU exact-restart parity has not yet been tested.

Attention target option: 15 CPU tests passed, including equality to RRTMIL/AttMIL final normalized pooling weights (single-patch and non-square bags), unchanged gradient targets, explicit unsupported-model rejection, full attention-supervised pipeline, and rejection of a stale gradient-label cache.

## Attention KL checks

The CPU suite passed 20 tests including KL value and gradient checks at 1, 513
and 122295 patches, full-graph versus streamed gradients, invalid supervision
settings, attention mass coverage, and an end-to-end synthetic RRTMIL run.
After a simulated student interruption, CPU checkpoint restoration reproduced
the uninterrupted model parameters, histories, CSV metrics and final report.
A separate RTX 3090 smoke test used the largest training bag (122295 × 1024),
ran a fresh teacher update, pooled attention, student KL backpropagation and
sampled classification. Peak allocated memory was approximately 11.14 GiB.
Preflight weights were discarded. These checks do not measure generalization.
