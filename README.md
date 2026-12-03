# BiGate-DRP

**Bidirectional Gating and Cross-Attention Fusion with Pretrained Molecular Priors for Drug Response Prediction**

Reference implementation, the exact data splits used, and the complete set of experimental results for this project.

The repository is meant to be usable on its own: clone it, read §4 to see what the model actually achieves, read §5 to see what is deliberately missing, and follow §6 to reproduce any number in the tables. Negative and non-significant results are included rather than filtered out — the ablation and cold-start sections contain several rows where the proposed model loses.

---

## 1. What is in this repository

| Path | Contents |
|---|---|
| `code/` | Training entry point, model definitions, data loaders, queue scripts |
| `splits/` | 15 `.npz` split files: 5 random-split seeds, 5 cell-cold-start, 5 drug-cold-start |
| `results/runs/` | `results.json` for each of the 161 base runs (metrics + full per-epoch history) |
| `results/ablation_fusion_norm/` | Fusion-normalisation ablation and long-budget baseline runs, 10 runs + aggregated tables + gate-weight and targeted-drug analyses |
| `results/cold_start_checks/` | Cold-drug runs, per-epoch validation curves for the long-budget cold-cell runs, per-seed paired tests against all seven baselines, and the data-provenance writeup |
| `results/supp/` | Aggregated workbook, markdown report, gate statistics, per-sample predictions, data provenance |
| `docs/` | Data provenance notes |

**Not included** (see §5 for the reasons): raw GDSC/CCLE matrices, pretrained backbone weights (Geneformer, MoLFormer, ESM-2), training checkpoints, and raw stdout logs. Every number printed by a training run is written to that run's `results.json`, so the logs are redundant for reproducing any table.

---

## 2. Model

`DualBranchModel` (`code/models/model.py`) has two branches and three mechanisms:

- **Graph branch** — drug and cell-line similarity graphs encoded by a graph-init encoder (`GraphInitEncoder`), with graph structure learning (`code/models/gsl.py`).
- **Pretrained branch** — cell-line omics embeddings and drug molecular representations produced by frozen foundation models (`code/models/pretrained_branch.py`).
- **Bidirectional gating** — a cell-side gate and a drug-side gate modulate the two branches before fusion. Ablating it to a single direction is the `unidirectional_fusion` variant.
- **Cross-attention fusion** — cross blocks with `num_cross_layers` layers (`code/models/fusion_v2.py`). Replacing it with concatenation is the `concat_fusion` variant.
- **Supervised contrastive loss** — `SupervisedContrastiveLoss` over `supcon_bins` IC50 bins, weight `supervised_contrastive`.
- **SWA** — top-5 stochastic weight averaging over the validation-best checkpoints.

Total parameters: **6.02 M** (5.70 M trainable; the difference comes from frozen layers of the pretrained branch).

---

## 3. Data

| Item | Value |
|---|---|
| Total drug–cell response records | 285,268 |
| GDSC contribution | 268,563 |
| CCLE contribution | 16,705 |
| Overlap between the two sources | 0 (verified by pair matching) |
| Label definition | `ln(IC50)` in µM; range −10.43733 … 11.41377, mean 1.90007 |
| Drugs mapped to targets | 222 / 222 |
| Targeted pathways | 23 |

The label scale is stated explicitly because MSE/MAE values in the tables are on **this raw log-IC50 scale**, not on a normalised scale. Numbers are therefore not comparable to work that reports on z-scored labels.

Split files are shared across all models and all baselines — every configuration in this repository consumes the *same* `.npz` file for a given seed, injected through the `DRP_SPLIT_NPZ` environment variable. This is what makes the paired tests in §4.3 and §10 legitimate.

Split file naming:

```
splits/split_seed{0,42,256,114514,3407}.npz          # random split
splits/cold_cell_seed{...}.npz                       # cell lines held out
splits/cold_drug_seed{...}.npz                       # drugs held out
```

---

## 4. Results

All numbers are **mean ± sample standard deviation (ddof = 1)** over 5 seeds `{0, 42, 256, 114514, 3407}`, taken from the `results.json` produced by reloading the validation-selected best checkpoint. Test sets are touched exactly once per run.

Statistical testing is a two-sided paired t-test on same-seed differences (n = 5, df = 4), and the reported 95 % CI is `mean ± t(0.975, 4) · sd / sqrt(5)`.

### 4.1 Main results (random split, in-distribution)

| Metric | Value |
|---|---|
| R² | **0.9717 ± 0.0013** |
| MSE | 0.1917 |
| PCC | 0.9858 |

### 4.2 Ablation (400 epochs, 5 seeds)

Δ is Ours − variant, so a **positive** Δ means removing the module *hurt* the model.

| Variant | R² | Δ R² | p | wins / losses |
|---|---|---|---|---|
| Ours (full) | 0.9717 ± 0.0013 | — | — | — |
| w/o graph branch | 0.9335 ± 0.0013 | +0.0382 | < 0.001 | 5 / 0 |
| w/o pretrained branch | 0.9668 ± 0.0015 | +0.0049 | 0.0010 | 5 / 0 |
| w/o bidirectional gating | 0.9682 ± 0.0013 | +0.0035 | 0.0005 | 5 / 0 |
| w/o SupCon loss | 0.9704 ± 0.0011 | +0.0013 | 0.176 | 4 / 1 |
| **w/o cross-attention** | **0.9744 ± 0.0009** | **−0.0027** | **0.0107** | **0 / 5** |

Two of these rows deserve to be read carefully rather than quoted as wins:

**The graph branch is load-bearing.** Removing it costs 3.82 R² points, an order of magnitude more than any other module.

**Cross-attention is not.** Replacing it with a normalised concatenation *improves* R² by 0.0027 with all five seeds agreeing (p = 0.0107). Two caveats apply: (i) the `concat` variant additionally carries a per-branch LayerNorm (`base_norm` in `model.py`) that the full model does not, so this is not a clean operator-only comparison — without that LayerNorm the variant does not converge within 400 epochs (validation R² stalls near 0.46); (ii) the effect size is 7.1 % of the graph-branch effect. The honest reading is *"cross-attention is an optional refinement, not a source of the gain"*, and §10 reports what happens when the LayerNorm is moved into the full model.

**SupCon has no significant effect in-distribution** (p = 0.176). It is retained because it is part of the architecture and because the cold-start protocol, not the in-distribution protocol, was the motivation for it.

### 4.3 Cold start (5 seeds)

| Scenario | Ours | MultiDRP | DRN-CDR | BANDRP |
|---|---|---|---|---|
| Cold-Cell | 0.9301 ± 0.0059 | 0.8917 ± 0.0074 | **0.9454 ± 0.0050** | 0.9384 ± 0.0041 |
| Cold-Drug | −0.0391 ± 0.3301 | −0.0591 ± 0.2073 | 0.0248 ± 0.1878 | **0.1389 ± 0.1499** |

Paired tests, Ours vs baseline:

| Scenario | Baseline | Δ R² | p | 95 % CI |
|---|---|---|---|---|
| Cold-Cell | DRN-CDR | −0.0153 | 0.0035 | [−0.0222, −0.0084] |
| Cold-Cell | BANDRP | −0.0083 | 0.0368 | [−0.0157, −0.0008] |
| Cold-Cell | MultiDRP | +0.0384 | 0.0015 | [0.0246, 0.0522] |
| Cold-Drug | BANDRP | −0.1780 | 0.151 | [−0.4565, 0.1006] |
| Cold-Drug | DRN-CDR | −0.0639 | 0.673 | [−0.4541, 0.3264] |
| Cold-Drug | MultiDRP | +0.0200 | 0.856 | [−0.2669, 0.3070] |

**Ours does not win either cold-start scenario.** In cell cold start it trails DRN-CDR by 1.53 points (significant) and BANDRP by 0.83 points (significant). In drug cold start the seed spread (sd = 0.33) exceeds every between-model difference, so no comparison reaches significance — the correct phrasing is *"the models are not statistically distinguishable"*, not *"Ours is comparable"*.

The proposed mechanism: the model's advantage is carried by the pretrained branch and the drug-side prior, and holding drugs out removes exactly that support. DRN-CDR, being a pure interaction model, degrades less.

### 4.4 Hyperparameter sensitivity (seed 42)

| Setting | R² | | Setting | R² |
|---|---|---|---|---|
| L = 1 | 0.9693 | | λ_sup = 0.00 | 0.9703 |
| **L = 2 (default)** | **0.9717** | | λ_sup = 0.01 | 0.9681 |
| L = 3 | 0.9707 | | **λ_sup = 0.05 (default)** | **0.9717** |
| K = 3 | 0.9704 | | λ_sup = 0.10 | 0.9682 |
| **K = 5 (default)** | **0.9717** | | λ_sup = 0.20 | 0.9699 |
| K = 10 | 0.9708 | | | |

The full grid spans 0.9681–0.9717, i.e. a range of 0.0036, and the defaults sit at the maximum. The model is not sensitive to these three hyperparameters.

### 4.5 Efficiency

Measured, not estimated. `s/epoch` for Ours is a 5-epoch timing run on the same GPU class; baseline figures are differenced from their own training logs.

| Model | Params | ×Ours | batch | s/epoch | Peak GPU |
|---|---|---|---|---|---|
| Ours | 6.02 M | 1.00 | 1024 | 19.6 | 1368 MB |
| MultiDRP | 16.15 M | 2.68 | 128 | 283.5 | 15674 MB |
| DRN-CDR | 27.76 M | 4.61 | 128 | 438.6 | 6498 MB |
| BANDRP | 6.32 M | 1.05 | 128 | 41.8 | 8884 MB |
| MMCL-CDR | 0.31 M | 0.05 | 128 | 154.2 | not sampled |
| PANCDR | 1.85 M | 0.31 | 128 | 105.0 | not sampled |
| RedCDR | 1.06 M | 0.18 | — | — | not sampled |
| DeepFusionCDR | 0.79 M | 0.13 | 128 | 204.9 | not sampled |

**Batch sizes were not unified.** Each baseline uses its own code's default (Ours 1024, baselines 128). Forcing a common batch size changes convergence behaviour and would have been the more misleading choice; the cost is that `s/epoch` is only a magnitude reference. RedCDR's "epoch" counter is a batch-iteration counter rather than a full pass, so its `s/epoch` is left blank and only its total wall time (275 s) is meaningful.

---

## 5. What is deliberately absent

| Excluded | Why |
|---|---|
| Raw GDSC / CCLE matrices | GDSC requires each user to accept its own terms and download from the source. Re-hosting them here would be redistribution. §6 gives the retrieval procedure instead. |
| Geneformer / MoLFormer / ESM-2 weights | Third-party licences. Download from their official releases. |
| Training checkpoints (148 GB total) | Size. The single best checkpoint for seed 42 is 75 MB and is attached to the release rather than committed. |
| Per-run stdout logs | Redundant: each run writes the same metrics to `results.json`. Keeping them would also bake cluster paths into the repository. |

---

## 6. Reproducing

### 6.1 Environment

```
python 3.10, torch 2.x, numpy, pandas, scipy, scikit-learn, rdkit, torch-geometric
```

### 6.2 Data acquisition

1. Download GDSC drug response (`GDSC2`) and CCLE from their official portals and accept the respective terms.
2. Download the cell-line omics tables (transcriptomics, proteomics, methylation, CRISPR) from the same portals.
3. Generate the frozen foundation-model embeddings with the official Geneformer / MoLFormer / ESM-2 checkpoints.
4. Place the results under `code/data/raw/` following the paths declared in `code/config.py`. That file is the authoritative list of expected filenames and array shapes.

The provenance of every field — including the label-scale determination and the zero-overlap check between GDSC and CCLE — is documented in `results/supp/task1_data_provenance.md`.

### 6.3 Training

```bash
export DRP_SPLIT_NPZ=/path/to/splits/split_seed42.npz
python -u code/scripts/train.py \
    --run_name repro_seed42 \
    --split-mode shared_random \
    --seed 42 \
    --epochs 400
```

For cold start, point `DRP_SPLIT_NPZ` at `cold_cell_seed42.npz` or `cold_drug_seed42.npz`.

Outputs land in `runs/<run_name>/`: `results.json` (final metrics + per-epoch history), `history.json`, `checkpoints/best.pth`, `checkpoints/swa_pool.pt`.

### 6.4 Aggregating

`results/supp/supplementary_experiments_summary.xlsx` and `results/supp/summary_report.md` were produced by a script that reads only `results.json` files and never hard-codes a number. A run counts as complete if and only if `runs/<name>/results.json` exists — a log line saying "training finished" is explicitly *not* treated as completion, because that message is printed before final evaluation.

---

## 7. Known issues

- **`torch.load` and `weights_only`.** Under PyTorch ≥ 2.6 the default flipped to `weights_only=True`, which fails on checkpoints containing `numpy` scalar types. `train.py` passes `weights_only=False` explicitly. If you use an older copy of the script, evaluation will crash *after* a full training run.
- **SWA pool persistence.** The top-5 SWA pool is written to `checkpoints/swa_pool.pt` and restored before final evaluation, so a crash late in training does not destroy it.
- **Frozen-branch scale mismatch.** The `pt` / `concat` / `mlp` baselines need per-branch LayerNorm to converge at all. This is disclosed in §4.2 because it affects how the cross-attention ablation should be interpreted.
- **GPU selection.** `CUDA_VISIBLE_DEVICES` is resolved under `CUDA_DEVICE_ORDER=FASTEST_FIRST` by default, so a numeric index does not reliably map to the `nvidia-smi` ordering on heterogeneous machines. Export the device UUID instead if the box has mixed GPU models.

---

## 8. Licence

Code: MIT (`LICENSE`). Data splits and result files: CC BY 4.0. The underlying GDSC and CCLE data remain under their original terms and are not redistributed here.

## 9. Citation

This repository accompanies a manuscript under double-blind review, so author information is withheld. If you need to cite the code or the result tables before the review is over, use:

```bibtex
@misc{bigate_drp_anon,
  title        = {BiGate-DRP: Bidirectional Gating and Cross-Attention Fusion
                  with Pretrained Molecular Priors for Drug Response Prediction},
  author       = {{Anonymous Authors}},
  year         = {2026},
  howpublished = {Anonymous repository; the review link is given in the manuscript},
  note         = {Code, data splits, and complete experimental results}
}
```

A machine-readable `CITATION.cff` is included at the repository root and carries the same anonymous entry.

---

## 10. Additional experiment batches

Two further batches of runs are stored alongside the base results. Both use the same five seeds (`0, 42, 256, 114514, 3407`), the raw log-IC50 (ln µM) scale, mean ± sample SD (`ddof=1`), and same-seed two-sided paired t-tests (n = 5, df = 4). The test set is evaluated exactly once, at the epoch with the best validation R².

### 10.1 Fusion-normalisation ablation (`results/ablation_fusion_norm/`)

§4.2 shows that the `concat_fusion` variant beats the full model, but that variant carries an extra per-branch LayerNorm. To separate "fusion operator" from "normalisation", `fusion.use_base_norm` was added to `model.py` (default `False`, so every earlier result is unchanged bit-for-bit). Setting it to `True` applies the same four LayerNorms to the branch features *before* they enter the two-layer bidirectional gating.

| Configuration | R² (in-distribution, 5 seeds) | Params |
|---|---|---|
| Ours (default) | 0.9717 ± 0.0013 | 6.02 M |
| Ours + `base_norm` | **0.9742** | +1,024 (4 LayerNorms) |
| `concat_fusion` | 0.9744 ± 0.0009 | — |

Paired tests for Ours + `base_norm`: vs Ours (default) Δ R² = +0.0025, p = 4.3e-4, 5W/0L; vs `concat_fusion` Δ R² = −0.0002, p = 0.73, 2W/3L; vs every external baseline 5W/0L and significant.

The same directory holds the Cold-Cell runs for this configuration, the seed-42 gate statistics (`a1_gate_stats.csv`, broken down by cancer type, target pathway and error stratum), the 14 targeted-drug case study (`a1_targeted_drugs.csv`), and the long-budget baseline runs (MultiDRP trained for 50 epochs instead of its default 10, with per-epoch validation curves). Aggregated tables are in `ablation_fusion_norm_summary.md` and `ablation_fusion_norm_results.xlsx`.

### 10.2 Cold-start verification (`results/cold_start_checks/`)

| Check | Output |
|---|---|
| Cold-Drug, this configuration vs all baselines, 5 seeds | `p1_a1_cold_drug.{csv,json}` + `_paired.csv` |
| MultiDRP on Cold-Cell extended to 30 epochs, per-epoch curves | `p2_multidrp_coldcell_30ep.{csv,json}`, `curves/` |
| Exact per-seed paired tests against all seven external baselines | `p3_a1_all7_paired.{csv,json}` |
| Raw-data merge, label scale, cancer-type / pathway counts, feature dimensions | `p3_data_provenance.md` |

`cold_start_checks_summary.md` combines all four.

### 10.3 Reporting caveats

- `use_base_norm` **closes the gap** to `concat_fusion` but does not beat it (Δ R² = −0.0002, p = 0.73, 2W/3L). It is parity, not a gain, and should be described that way.
- On the Cold-Drug split every configuration collapses to R² ≈ 0 while PCC stays around 0.34–0.39: ranking ability survives, absolute calibration does not. None of the paired tests against Ours_orig / BANDRP / DRN-CDR / MultiDRP is significant, so this split is reported as a limitation only and carries no comparative claim.
- Extending MultiDRP from 10 to 30 epochs on Cold-Cell does not change its ranking: the first epoch already reaches roughly the level its 10-epoch run ends at.

---

## 11. Questions and issues

Open an issue on this repository for anything that does not reproduce, or for a data file whose expected shape is unclear. Failure reports that include the seed, split file, and the offending `results.json` are the fastest to act on.
