# CIC-YNU-IoTMal2026 — Baselines & Evaluation-Pitfall Experiments

Code to reproduce every experiment and table in the paper
***“\<PAPER TITLE\>”*** (\<AUTHORS\>, \<VENUE\>, 2026). <!-- TODO: fill in -->

The paper audits how IoT-malware detectors are commonly evaluated on the
[CIC-YNU-IoTMal2026 dataset](https://www.unb.ca/cic/datasets/ynu-iot-2026.html)
and quantifies four protocol pitfalls, then re-measures performance under a
leak-free protocol:

1. **Split leakage.** Each binary (sample `Hash`) produces tens to hundreds of
   network-traffic windows. A row-level random split places windows of the
   *same binary* in both train and test.
2. **Feature collisions.** Many identical feature vectors carry *both* Benign
   and Attack labels, imposing a hard lower bound on achievable error — and
   removing features can only merge more rows, never separate them.
3. **The `Unknown` family policy.** Whether unlabeled families count as
   attacks materially changes headline numbers.
4. **Window- vs. sample-level evaluation.** The deployment-relevant unit is
   the binary, not the individual traffic window.

Finally, it measures what the three shipped modalities (**pcap** network
windows, **sar** system metrics, **strace** syscall counts) contribute at the
sample level, including leave-one-architecture-out generalization across
ARM / MIPS / MIPSEL / x86.

## Repository contents

| File | Purpose |
|---|---|
| `binary_cnn_bilstm_attention_v3.py` | Window-level CNN–BiLSTM–Attention binary detector (TensorFlow/Keras). Supports row-random **or** group-by-`Hash` splits, validation-tuned decision thresholds, family exclusion, an identical-feature-vector collision audit, per-family recall, sample-level (per-`Hash`) metrics, recall @ fixed FPR, attention and permutation importances. |
| `feature_overlap_analysis.py` | Per-feature Benign/Attack separability (histogram-overlap coefficient, JS divergence, KS statistic, single-feature AUC) and the collision-based irreducible-error floor for the full feature set vs. top-*k* subsets. |
| `multimodal_sample_level.py` | Fuses pcap + sar + strace into **one row per binary**; Random-Forest stratified 5-fold CV per modality/fusion, plus leave-one-arch-out. |
| `make_paper_tables.py` | Collects all stage outputs into the six paper tables (CSV). |
| `run_paper_experiments.sh` | One-command pipeline (E0–E5 + tables) with resumable `.done` checkpoints and per-stage logs. |

## Requirements

* Python ≥ 3.9
* A GPU is strongly recommended for E1–E3 (TensorFlow/Keras training on the
  full window-level table, 20 epochs each). E4–E5 are CPU-only
  (scikit-learn). Plan for enough RAM to hold the merged pcap table in memory.

```bash
pip install -r requirements.txt
# or equivalently:
pip install numpy pandas pyarrow scipy scikit-learn matplotlib "tensorflow>=2.12"
```

## Data

Download **CIC-YNU-IoTMal2026** from the official page:
<https://www.unb.ca/cic/datasets/ynu-iot-2026.html>

You need the four architecture archives `arm.zip`, `mips.zip`, `mipsel.zip`,
`x86.zip`. Per architecture the dataset ships three modality tables keyed by
the sample `Hash` and labeled with `MalwareFamily`:
`pcap.parquet` (network-traffic windows), `sar.parquet` (1-second system
activity), `strace.parquet` (per-syscall counts). **No raw data is
redistributed in this repository.**

Expected layout (`BASE` is set in the config block at the top of
`run_paper_experiments.sh`):

```
BASE/
├── arm.zip  mips.zip  mipsel.zip  x86.zip     # as downloaded
├── processed/
│   └── YNU_2026_pcap_all_arch.parquet         # merged pcap table (see below)
├── arch_data/                                 # created automatically by stage E0
│   └── <arch>/**/pcap.parquet, sar.parquet, strace.parquet
└── paper_out/                                 # all experiment outputs
```

### Building the merged pcap table

Stages E1–E3 read a single parquet containing the window-level pcap features
of **all four architectures**. If you don't have it yet, build it after
unzipping (stage E0 unzips for you, or run `unzip arm.zip -d arch_data/arm`
etc. yourself):

```python
import glob
import pandas as pd

frames = []
for arch in ["arm", "mips", "mipsel", "x86"]:
    path = glob.glob(f"arch_data/{arch}/**/pcap.parquet", recursive=True)[0]
    df = pd.read_parquet(path)
    if "Arch" not in df.columns:
        df["Arch"] = arch          # keeps Table 1 per-architecture breakdowns
    frames.append(df)

pd.concat(frames, ignore_index=True).to_parquet(
    "processed/YNU_2026_pcap_all_arch.parquet", index=False
)
```

The merged table must keep `Hash` and `MalwareFamily` (and ideally `Arch`);
every remaining numeric column is treated as a feature.

## Reproducing everything

```bash
# 1. edit the path config block at the top of run_paper_experiments.sh
#    (BASE, MERGED, ARCH_ROOT, ZIP_DIR, OUT)
# 2. run:
bash run_paper_experiments.sh
```

Each stage writes a `.done` marker on success, so the pipeline is safe to
interrupt and re-run — completed stages are skipped. Delete
`paper_out/.<stage>.done` to force a rerun of a single stage. Stage stdout is
teed to `paper_out/<stage>.log`. All final tables land in
`paper_out/paper_tables/`.

## Stages → paper tables

| Stage | Script (simplified) | What it tests | Paper tables |
|---|---|---|---|
| E0 | `unzip` | extracts the four architecture archives | — |
| E1 | `binary_cnn_bilstm_attention_v3.py` | row-level random 80/20 split (the protocol used by prior work), with the feature-collision audit | 2, 3, 4 |
| E2 | `… --split_by_hash` | group split by `Hash` — no binary's windows cross the split — plus sample-level metrics | 4, 6 |
| E3a / E3b | `… --exclude_families Unknown` (row / hash split) | `Unknown`-family ablation under both protocols | 4 |
| E4 | `feature_overlap_analysis.py` | per-feature separability + collision error floor, on the merged table and per architecture | 3 |
| E5 | `multimodal_sample_level.py --cv_folds 5 --leave_one_arch_out` | modality ablation at sample level + cross-architecture generalization | 5 |
| T | `make_paper_tables.py` | assembles `paper_tables/table{1..6}_*.csv` | 1–6 |

All deep-model stages (E1–E3) share
`--balance_train_only --threshold_mode val_macro_f1 --class_weight_mode balanced --epochs 20 --max_rows 0`:
train on the full table, downsample **only the training split** to a balanced
ratio, and pick the decision threshold on a held-out validation split by
macro-F1.

Running one stage manually, e.g. E2:

```bash
python binary_cnn_bilstm_attention_v3.py \
  --data_path processed/YNU_2026_pcap_all_arch.parquet \
  --out_dir paper_out/E2_hashsplit \
  --balance_train_only --threshold_mode val_macro_f1 \
  --class_weight_mode balanced --epochs 20 --max_rows 0 \
  --split_by_hash --no_collision_audit
```

`python binary_cnn_bilstm_attention_v3.py -h` lists every option (loss and
threshold modes, model sizes, external-test mode, sampling caps, …).

## Output reference

**`E1_rowsplit/`, `E2_hashsplit/`, `E3*/`** (per run)

| File | Content |
|---|---|
| `results.json` | full config + metrics: accuracy, precision/recall/F1, macro-F1, MCC, PR-/ROC-AUC, attack recall @ FPR ∈ {10⁻³, 10⁻⁴, 10⁻⁵}, confusion matrix, collision-audit summary, sample-level metrics, training history |
| `predictions.csv` | per-window test predictions (prob., family, arch, hash, conflict flag) |
| `sample_predictions.csv` | per-`Hash` aggregates and decisions (hash-grouped runs): mean-probability rule and ≥ 30 %-of-windows rule |
| `per_family_recall.csv` | detection rate per malware family |
| `feature_collision_report.csv` | top identical-feature-vector patterns carrying both labels (E1) |
| `threshold_tuning.csv`, `confusion_matrix.{csv,png}`, `attention_weights.csv`, `permutation_importance.csv`, `model.keras` | threshold sweep, confusion matrix, interpretability exports, trained model |

**`E4_overlap_all/`, `E4_overlap_<arch>/`** — `per_feature_discrimination.csv`
(overlap / JS / KS / single-feature AUC for every feature) and
`collision_vs_feature_subset.csv` (error floor vs. top-*k* feature subsets).

**`E5_multimodal/`** — `fused_sample_features.parquet` (one row per binary),
`cv_results.csv` (per-modality and fusion 5-fold CV), `loao_results.csv`
(leave-one-arch-out), `misclassified_samples.csv`, plus per-arch aggregation
caches `agg_<arch>_<modality>.parquet`.

**`paper_tables/`** — `table1_dataset_anatomy.csv`, `table2_leakage.csv`,
`table3_collision.csv`, `table4_protocol_matrix.csv`,
`table5_modality_loao.csv`, `table6_per_family.csv`.

## Reproducibility notes

* Every script defaults to `--seed 42`. The E1 row-random split is re-derived
  deterministically inside `make_paper_tables.py` to quantify leakage
  (Table 2) without re-training.
* Class balancing downsamples the training split only; validation and test
  keep the natural class ratio. Thresholds are chosen on validation data,
  never on test.
* Sample-level decisions are reported under two aggregation rules per binary:
  mean attack probability ≥ threshold, and ≥ 30 % of windows flagged.
* E5 caches per-architecture aggregations; delete `agg_*.parquet` after
  changing the underlying data.
* Bit-exact GPU reproducibility is not guaranteed across TensorFlow / CUDA
  versions even with fixed seeds; expect metric variation in the third
  decimal place. CPU runs of E4/E5 are fully deterministic.

## Citation

If you use this code, please cite:

```bibtex
@article{TODO2026,
  title   = {<PAPER TITLE>},
  author  = {<AUTHORS>},
  journal = {<VENUE>},
  year    = {2026}
}
```

Please also cite the dataset (Dadkhah et al., *CIC-YNU-IoTMal: A
Comprehensive Multilayer Dataset for Static and Dynamic Analysis of IoT
Malware Behavior*, 2026 — see the
[dataset page](https://www.unb.ca/cic/datasets/ynu-iot-2026.html) for the
authoritative reference).

## License

<!-- TODO: choose a license (e.g. MIT) and add a LICENSE file. -->
