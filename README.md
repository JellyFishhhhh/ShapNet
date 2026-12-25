# ShapNet

Feature-based binary WSI classification and patch-importance distillation, refactored from RRT-MIL. Original files and datasets are not modified.

## Run

Use Python 3.12 with PyTorch, NumPy, SciPy, scikit-learn; RRTMIL/TransMIL additionally require timm/einops. The existing server `RRT` conda environment supplies these. No installation was performed during development.

From this repository directory:

```bash
python -m unittest discover -s tests -v
python -m shapnet --config configs/lung_cancer.json
# Reuse completed artifacts; never silently restart training:
python -m shapnet --config configs/lung_cancer.json --stages evaluate
```

Prepare `data/manifest.csv` with a header:

```csv
slide_id,patient_id,label,feature_path
slide001,patient001,0,/absolute/path/slide001.pt
slide002,patient002,1,/absolute/path/slide002.pt
```

Each `.pt` is a finite float tensor `[N,D]`. Provide real patient IDs explicitly, not guessed from slide names. Both classes and enough patients for stratified train/validation/test splits are required. Paths in configuration are relative to the current working directory; feature paths are relative to the manifest. Use a new output directory for each changed configuration. Edit `device` to `cpu` on CPU hosts.

Stages: `teacher,targets,student,evaluate`, always executed in that order. Later stages require earlier artifacts. Existing training artifacts are never overwritten. See the restart instructions below for epoch checkpoints. Teacher training uses one full WSI per update and can still OOM for very large bags; this release does not alter teacher context by silently subsampling it.

## Scientific contract

- Patient-disjoint persisted folds; a separate validation set is mandatory. Student validation uses that held-out patient set.
- Default importance uses **positive-class logit input-gradient L2 norm**. An optional mode uses attention weights. Neither computes exact Shapley values. Failures stop the run; samples are never silently discarded.
- Students: `patch_mlp`, `context_mlp`, `transformer`. LayerNorm replaces BatchNorm. Dropout is zero to permit exact deterministic recomputation.
- Full-bag mean is explicit context. Transformer attention is confined to deterministic contiguous blocks: **not equivalent to full-bag self-attention**. Block size is an experimental hyperparameter and identical during train/validation/inference.
- Two-pass backprop retains scalar predictions on CPU, then recomputes one block at a time. Global sampled pairwise comparisons cross block boundaries. Tests compare gradients with a reference retained-graph calculation.
- Losses: attention KL, MSE, Huber, pairwise logistic (including the alias `margin_pairwise_logistic`). Unsupported historical ranking losses are rejected. The low-level BCE helper is available, but CLI binary-target training is not supported.
- Each bag has one optimizer update; all patches contribute to regression, sampled global pairs to ranking. No hidden forward subsampling.
- Ranking metrics are computed per WSI then macro-averaged; undefined correlations are reported as null with valid-bag counts.
- Top-K preserves original relative order, including 100% retention. Removing patches still changes positional layouts for RRTMIL/TransMIL.
- Each inference mode calibrates its threshold on validation data only. Test labels are never used to choose thresholds.
- Teacher and feature SHA256 checks prevent stale target reuse. Config, environment, splits, histories and checkpoints are saved locally.

MIL models: AttMIL, RRTMIL, TransMIL, DSMIL, MeanMIL, MaxMIL. Selected upstream implementations are vendored with source hashes. CLAM, survival, legacy student weights, SHAP Kernel/Deep explainers, spatial visualization and efficiency benchmarking are not included in this first refactor. New students require retraining. `MILClassifier.load_legacy` supports strict upstream MIL state loading, but old checkpoints' provenance and split identities must be checked externally.

## Validation limits

CPU synthetic tests cover numerical gradient equivalence, all six MIL forward/backward paths, deterministic sampling and a complete train→targets→student→test→reload run. Passing tests does not establish GPU memory limits, convergence, classification performance, or clinical validity. Real-data manifests and weights are intentionally excluded from Git.

## Aligned hyperparameter run

`configs/lung_cancer_rrtmil_aligned.json` selects Fold 0 with RRTMIL region_num=16, Adam lr=2e-4 / weight_decay=1e-5 / cosine; student architecture and pairwise objective are unchanged. Student AdamW uses lr=1e-3 / weight_decay=1e-4 / cosine to 1e-5, noise augmentation, clip=5 and patience=10. Validation fraction is 0.1. The student remains context_mlp (128), with 4096 sampled global pairs, not the historical Transformer. Patient isolation and validation-only thresholds remain in force. A local full PT/H5 validation is required before this run.

## Runtime integrity and teacher restart

Optional manifest column `feature_sha256` pins every feature file to prevalidated bytes. Every read verifies and deserializes the same byte buffer; three bounded retries allow a transient bad read to recover, emitting a warning. Persistent corruption is never ignored or filled. Teacher `teacher_last.pt` now stores model, optimizer, scheduler, epoch, history and torch CPU/CUDA RNG state after every epoch. Use `--resume` with a teacher-stage run to continue from that checkpoint. Historical runs without this artifact cannot be resumed exactly. Student training writes student_last.pt with optimizer, schedule, early-stop state, target digest and RNG states. After an interrupted student epoch, use `--resume --stages student,evaluate` with the original configuration and artifacts. Omit any already completed stages when resuming.

## Attention-supervised comparison

Set `importance_method` to `attention` to generate labels from the teacher's
**final MIL softmax pooling weights**, one per original patch. RRTMIL/AttMIL
with attention pooling are supported; unsupported models fail explicitly.
The entire bag is evaluated at once in eval/no-grad mode. These weights are
shared across classes and are not signed class contributions or Shapley values.
The default remains `gradient`; cache method metadata is checked before training.
Use a new output directory and fresh targets/student, and copy the existing
teacher checkpoint and identical splits there. Run `--stages targets,student,evaluate`.
An optional `student_rng_checkpoint` can point to the original teacher_last.pt to
replay the CPU/CUDA RNG stream used immediately before the original student was
constructed. This preserves its initialization and initial sample-order stream
for a paired comparison without retraining the teacher. The existing log/minmax
normalization and pairwise objective are unchanged. Example configuration:
`configs/lung_cancer_rrtmil_attention.json` (edit manifest/output/RNG paths locally).

## Full fold with attention KL

```bash
python -m shapnet --config configs/lung_cancer_rrtmil_attention_kl.json
```

Run from the project root with a validated manifest. The new output directory starts with a freshly initialized teacher and student. Fold 0 uses one full slide per optimizer update, teacher validation AUC for selection and student macro validation Spearman for selection with patience 10. The teacher uses 16 regions per axis in regional attention and the upstream default 8 per axis in cross-region attention.

Set `student_loss=kl`, `importance_method=attention`, `normalization=none` and `temperature=1`. For each WSI the teacher supplies raw final pooling probabilities. The student concatenates block logits before a single full-slide log-softmax. The KL from teacher to student sums over patches, then epoch losses average equally over slides. No pair sampling or second softmax of teacher probabilities occurs. For KL, MAE compares probabilities, rank metrics use logits, and coverage sums raw attention over the student-selected patches. The top fraction and minimum selection count apply to both validation ranking and inference.

Open `fold_0/dashboard.html` locally for an offline view updated every 30 seconds. `progress.json` records current stage, slide count and running mean loss. Each epoch writes `teacher.csv` or `student.csv` and the corresponding JSON history. CSV, log and dashboard epochs start at 1. JSON histories and checkpoints use zero-based epochs. Teacher validation loss is classification cross-entropy. For pairwise controls validation uses fixed pairs. `metrics.json` compares full and sampled test classification with independent validation-only threshold calibration. Metrics are slide-level. Training outputs stay local.

## Inference with existing weights

From the repository root, point `run` to a completed experiment. Supply a
precomputed FP32 feature tensor [N,D]. This command only reads the saved
configuration, best model checkpoints, and (if present) calibrated thresholds.

```bash
run=runs/lung_cancer_attention_kl_fold0
python -m shapnet.inference --run "$run" --fold 0 --features /path/to/bag.pt --mode optimized
python -m shapnet.benchmark --run "$run" --fold 0 --out runs/inference_comparison
```

Single-bag modes are `full`, `streaming` (original sampling), and `optimized`.
On CUDA the optimized MLP sampler uploads the feature tensor once, computes
the mean on device, scores up to 16384 patches per call, and gathers the
top-scoring features in their original order on device. The evaluation stage
uses this path by default. For new runs, set `optimized_inference` to false to
use the old evaluation path or set `inference_block_size` to tune the MLP
chunk size. Training and student validation use the existing block operator.
Transformers retain their trained block boundaries. CPU inference and CUDA
allocation failures during selection use streaming. A teacher OOM is still
reported. No patches are discarded to make a failing operation fit.

An FP32 cutoff gap at or below 1e-5 triggers a recheck of blocks within 2e-5
of the cutoff using the original CPU mean and scoring block size. Stable sorting
resolves ties. The tolerances are empirical. Validate selection after changing
checkpoints, input distributions, GPUs or arithmetic precision.

The CUDA benchmark verifies ordered patch indices, class-1 probabilities
(absolute tolerance 1e-6) and calibrated classes for validation and test bags
before timing. It runs three counterbalanced passes, placing each method first
once per slide. Each pass contributes one synchronized model latency per mode.
Only the first mode includes a separately timed feature read in end-to-end
latency. Peak MiB counts PyTorch allocated memory with both models loaded.
Raw slides, feature extraction, model initialization and reporting are outside
the measurement. The benchmark uses the saved manifest, feature checks and
thresholds. Specify a fresh output directory. Keep the timing CSVs local.
