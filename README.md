# Code and Results — Fusing Pixel-Level Anomaly Detection with Vision-Language Model Reasoning for Interpretable Industrial Defect Detection

This repository contains the code, raw model outputs, and derived results underlying the paper above. It accompanies the manuscript submitted to *Pattern Recognition* (Elsevier).

## Folder structure

```
code/                       The Kaggle notebook that produced every result below
raw_vlm_outputs/            Raw LLaVA / Qwen2-VL inference outputs (unparsed model responses)
final_results/              Derived metrics actually reported in the paper's tables and text
figures/                    The generated figures used in the manuscript
exploratory_superseded/     Early debugging runs, kept for transparency (see note below)
```

## `code/`

- **`notebook101914ddb4.ipynb`** — the full, executed pipeline: VLM inference (LLaVA-v1.6-Mistral-7B, Qwen2-VL-7B-Instruct), pixel-level anomaly scoring (ResNet-18 feature-distance and patch-level variants), WinCLIP zero-shot baseline, threshold calibration, bootstrap confidence intervals, McNemar significance testing, and the learned-gate ablation. Cell outputs are preserved from the actual run that generated the numbers in the paper.

## `raw_vlm_outputs/`

Unparsed model outputs per category and backbone (`llava_*.json` / `qwen_*.json`), plus the confirmed-clean true-negative test sets and the pixel/WinCLIP anomaly scores. This is the primary experimental data — everything in `final_results/` is computed from these files.

## `final_results/` — mapped to the paper

| File | Paper location |
|---|---|
| `VERIFIED_primary_results.json` | Tables 1, 2, 3, 6; Perception-Reasoning Gap and McNemar results in Section 5 (official MVTec-AD pill benchmark, n=167) |
| `multi_category_results_FIXED.json` | Table 4; Figure 5 (cross-category generalization: hazelnut, screw) |
| `visa_pcb1_results.json` | Table 5; Figure 6 (cross-dataset generalization: VisA, PCB1) |
| `screw_global_pooled_WITH_CI.json` | Table 7 (global-pooled pixel scorer, screw) |
| `screw_patch_level_results_WITH_CI.json` | Table 7 (patch-level fix, screw) |
| `patch_level_pill_hazelnut_results.json` | Table 8 (patch-level fix generalization check, pill and hazelnut) |
| `supplementary_clean_set_results.json` | Section 5.10 (expanded n=100 clean-set validation) |

`VERIFIED_primary_results.json` is the single most important file here: it contains the McNemar statistics and learned-gate ablation numbers that don't otherwise have a standalone file.

## `figures/` — note the filenames don't match the paper's figure numbers

The files here keep their original pipeline-generated names, which are **not** in the same order as the final manuscript (Figure 2 was inserted after the fact; the original pipeline output files were numbered before that insertion). Mapping:

| File | Paper figure |
|---|---|
| `fig2.png` | **Figure 2** — example Pill/Hazelnut/Screw images, Good vs. Defective |
| `fig3.png` | **Figure 3** — Perception-Reasoning Gap |
| `fig4.png` | **Figure 4** — Balanced accuracy across methods |
| `fig5.png` | **Figure 5** — Cross-category generalization |
| `fig6.png` | **Figure 6** — Cross-dataset generalization |

(Figure 1, the fusion-pipeline diagram, is a hand-drawn schematic embedded directly in the manuscript and is not a generated file.)

## `exploratory_superseded/` — why this folder exists

These files come from an earlier version of the pipeline that calibrated anomaly-score thresholds as `mean(clean_scores) × 1.5`. This produced unstable and in some cases nonsensical thresholds (e.g. a WinCLIP threshold above 1.0 on a bounded [0,1] score). The pipeline was corrected to calibrate thresholds against the official n=167 MVTec-AD benchmark split and a principled decision boundary, and re-run; **all numbers in the paper come from that corrected run**, captured in `final_results/` above.

These files are kept here, unmodified, for transparency about the debugging process — not because they contain results reported anywhere in the paper. None of the numbers in this folder should be treated as matching the manuscript.

## Third-party data (not included here)

This work uses the following third-party datasets, which are publicly available at their own repositories and are not redistributed in this deposit:
- MVTec-AD: https://www.mvtec.com/company/research/datasets/mvtec-ad
- VisA: https://huggingface.co/datasets/BrachioLab/visa

## Citation

If you use this code or data, please cite the associated paper (full citation to be added upon publication).
