# Project : Tumour vs Healthy Tissue, from patches to slide heatmaps

> **Research prototype for a learning project. It is not a diagnostic device and must not be used for clinical decisions.** It is meant to show how a model could flag suspicious areas for a pathologist to review.

Deep Learning & ML course project (PatchCamelyon + CAMELYON16). Free Kaggle GPU, PyTorch.

## What is in this repo
| File | What it does |
|---|---|
| `stage1_pcam_resnet18.ipynb` | **Stage 1:** fine-tunes an ImageNet ResNet18 to classify 96x96 PCam patches as tumour/healthy |
| `project9_stage2a_unet_stain_training.ipynb` | **Stage 2A:** U-Net (ResNet18 encoder, Dice+BCE) for tumour segmentation, plus the stain-shift ablation |
| `project9_stage2b_slide_heatmap.ipynb` | **Stage 2B:** whole-slide pipeline on 3 CAMELYON16 slides, heatmap and FROC-style analysis |
| `figures/` | training curves, predictions, ablation, heatmaps |
| weights | `resnet18_pcam_best.pt`, `unet_resnet18_pcam_best.pt`, `unet_coloraug_best.pt` |

## Results

### Stage 1: patch classification (16,000 test patches)
- Accuracy **85.2%**, AUC **0.943** (validation accuracy was 89.1%).
- Tumours caught 5,962 / 8,018 (**74.4%** sensitivity), missed 2,056; false alarms 317 / 7,982 (4.0%).
- Lowering the threshold from 0.5 to 0.1 cuts missed tumours from 2,056 to 963 but raises false alarms from 317 to 1,295.

### Stage 2A: segmentation (8,000 held-out patches)
| | Dice | IoU |
|---|---|---|
| All patches | 0.919 | 0.851 |
| Patches with a real tumour boundary | 0.888 | 0.798 |

About half of PCam masks are empty and 18% are fully tumour, so the boundary-patch score is the honest one.

### Stain-shift robustness (boundary-patch Dice, 1,000 test patches)
| Colour-shift strength | Baseline | Baseline + Macenko | Trained with colour augmentation |
|---|---|---|---|
| 0.0 | 0.894 | 0.594 | 0.890 |
| 0.3 | 0.587 | 0.646 | 0.873 |
| 0.5 | 0.047 | 0.595 | 0.811 |

Macenko made performance independent of the shift but lowered accuracy on clean images, probably because 96x96 patches hold too little tissue to estimate stain vectors reliably. Colour augmentation worked best here. The test shifts are simulated and resemble the augmentation, so real scanner differences may be harder.

### Stage 2B: slide level (CAMELYON16, 3 slides)
- One slide has about **21.5 billion pixels** (97,792 x 219,648). A 96x96 patch is 9,216 pixels, so a model cannot see a whole slide at once and is trained on patches.
- Patch-level AUC on tumour slides: 0.924 (tumor_002), 0.931 (tumor_005). normal_004 (no tumour) peaked at a score of 0.55.
- The simplified FROC-style analysis found both lesions at every threshold, but with only 2 lesions this is illustrative and not a measured sensitivity. See the notebook for the trade-off table.
- Highest-scoring "non-tumour" patches on tumor_002 look similar to tumour (large pale cells). They may be benign look-alikes or unannotated tumour; this needs a pathologist.

## Limitations
- Only 3 slides and 2 lesions at slide level; the FROC-style analysis is simplified and is not the official CAMELYON16 metric.
- PCam is derived from CAMELYON16, so the slides used for the heatmaps may overlap with the data the model saw. Treat slide-level numbers as optimistic.
- The segmentation train/val/test split comes from one PCam pool, so patches from the same slide can appear in more than one split.
- Stain shifts are simulated, not real scanner differences.

## How to run
1. Kaggle: new notebook, GPU on, Internet on, add the dataset *Metastatic Tissue Classification - PatchCamelyon* (andrewmvd).
2. Run `stage1...` and `stage2a...` top to bottom (seeds fixed to 42, mixed precision, best checkpoint saved).
3. Upload `unet_coloraug_best.pt` as a Kaggle dataset, then run `stage2b...` (downloads about 4 GB of slides, CPU only, about 3 minutes for the heatmaps).

## Links
- Kaggle notebooks: [ADD LINKS]
- Demo video (2-3 min): [ADD LINK]

## Data and references
- PatchCamelyon: https://github.com/basveeling/pcam
- CAMELYON16/17: https://camelyon17.grand-challenge.org (public AWS bucket `s3://camelyon-dataset`)
- U-Net (Ronneberger et al., 2015); Detecting Cancer Metastases on Gigapixel Images (Liu et al., 2017); CAMELYON16 (Ehteshami Bejnordi et al., JAMA 2017); Macenko et al. (2009)
