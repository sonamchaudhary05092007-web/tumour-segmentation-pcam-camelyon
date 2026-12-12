# Project : Tumour vs Healthy Tissue, from patches to slide heatmaps

> **Research prototype for a learning project. It is not a diagnostic device and must not be used for clinical decisions.** It is meant to show how a model could flag suspicious areas for a pathologist to review.

Deep Learning & ML course project (PatchCamelyon + CAMELYON16). Free Kaggle GPU, PyTorch.

## What is in this repo
| File | What it does |
|---|---|
| `stage1_pcam_resnet18.ipynb` | **Stage 1:** fine-tunes an ImageNet ResNet18 to classify 96x96 PCam patches as tumour/healthy |
| `project9_stage2a_unet_stain_training.ipynb` | **Stage 2A:** U-Net (ResNet18 encoder, Dice+BCE) for tumour segmentation, plus the stain-shift ablation |
| `project9_stage2b_slide_heatmap.ipynb` | **Stage 2B:** whole-slide pipeline on 3 CAMELYON16 slides, heatmap and FROC-style analysis |
| `figures/` | training curves, predictions, ablation, heatmaps, FROC curve |
| `requirements.txt` | Python package dependencies across all 3 stages |
| weights | `resnet18_pcam_best.pt` (Stage 1, in repo root); `unet_coloraug_best.pt` (Stage 2 final colour-augmented U-Net, available under [Releases](https://github.com/sonamchaudhary05092007-web/tumour-segmentation-pcam-camelyon/releases)) |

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
- The Week 2 robustness study focused on stain normalization (Macenko vs. colour-augmentation training) on a ResNet18 U-Net rather than adding attention gates (`Attention U-Net`).

## How to run
1. Install dependencies locally (`pip install -r requirements.txt`, plus `apt-get install -y openslide-tools` on Linux) or run on Kaggle (GPU on, Internet on, add the dataset *Metastatic Tissue Classification - PatchCamelyon* by `andrewmvd`).
2. Run `stage1_pcam_resnet18.ipynb` and `project9_stage2a_unet_stain_training.ipynb` top to bottom (seeds fixed to 42, mixed precision `torch.cuda.amp`, best checkpoints saved).
3. Attach `unet_coloraug_best.pt` (from [Releases](https://github.com/sonamchaudhary05092007-web/tumour-segmentation-pcam-camelyon/releases)) as a Kaggle dataset, then run `project9_stage2b_slide_heatmap.ipynb` (downloads about 4 GB of CAMELYON16 slides, CPU only, about 3 minutes for the heatmaps).

## Links
- Stage 1 Kaggle notebook: https://www.kaggle.com/code/sonamchaudhary1001/tumor-classification
- Stage 2A Kaggle notebook: https://www.kaggle.com/code/sonamchaudhary1001/training
- Trained weights (Stage 2): [GitHub Releases](https://github.com/sonamchaudhary05092007-web/tumour-segmentation-pcam-camelyon/releases)
- Demo video (2–3 min): [ADD LINK]

## Key Figures
![Stage 1 Training Loss](figures/loss_curve.png)

![Stage 2A Stain-Shift Ablation](figures/stain_ablation_final.png)

![Stage 2B Slide Heatmaps](figures/slide_heatmaps.png)

![Stage 2B FROC-Style Curve](figures/froc_curve.png)

## Data and references
- PatchCamelyon: https://github.com/basveeling/pcam
- CAMELYON16/17: https://camelyon17.grand-challenge.org (public AWS bucket `s3://camelyon-dataset`)
- U-Net (Ronneberger et al., 2015); Detecting Cancer Metastases on Gigapixel Images (Liu et al., 2017); CAMELYON16 (Ehteshami Bejnordi et al., JAMA 2017); Macenko et al. (2009)
