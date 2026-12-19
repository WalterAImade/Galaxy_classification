# Galaxy classification — AN2DL 2026–27 challenge "Flying SPAGHETTI"

Team **WalterAI** (Giuliano Livi, Enrico Castelli, Riccardo Serraino, Matteo Giovanelli) ·
Artificial Neural Networks and Deep Learning, Politecnico di Milano.

The task: classify 256×256 RGB telescope images of galaxies into 10 morphology classes (the classes of Galaxy10
DECaLS), scored by the weighted F1 on 14,736 test images, with 4,328 labelled images of which 1,338 were deliberately
corrupted.

**Final model:** a DINOv3 ViT-L/16 self-trained from a teacher of its own family (Noisy Student), 4 networks,
8-orientation test-time augmentation and class-count matching — **0.8730** weighted F1 on the public leaderboard.

## Approach in short

1. **Data cleaning** — EfficientNet-B0 embeddings exposed 332 non-galaxy "aliens" (K-means) and 998 brightened grey
   copies of other training images with swapped labels (2↔3, 5↔6); with 8 more bad images removed, 2,990 remain.
2. **Recipe** — centre crop 224 enlarged to 448 on the GPU, rotation/flip/shift/zoom/brightness augmentation,
   frozen warm-up then AdamW + cosine schedule, label smoothing, stochastic depth, stratified 5-fold CV, TTA over the
   8 orientations, and per-class offsets that match the predicted class counts to the training proportions.
3. **Pseudo-labels** — each generation trains also on the soft, count-corrected predictions of the previous ensemble
   on the test images, keeping the most confident 60–80% of each predicted class (+2 points for the CNNs).
4. **Transformers** — DINOv3 among the ConvNeXts gave the largest ensemble gain; a DINOv3 ViT-L trained *without*
   the CNN teacher beat the CNN-taught one, and then taught a new ViT-L: the final model.

| Step | Model | Public LB |
|---|---|---|
| WalterNet 1 | EfficientNet-B0 | 0.7200 |
| WalterNet 2 | ConvNeXt-T, modern recipe, count matching | 0.7977 |
| WalterNet 3 | ConvNeXt-T, 5-fold ensemble | 0.8100 |
| WalterNet 4–7.1 | ConvNeXt-T/S with pseudo-labels | 0.8298 → 0.8548 |
| WalterNet 8 | DINOv3 ViT-B + ConvNeXts ensemble | 0.8637 |
| WalterNet 9 | DINOv3 ViT-L, no teacher | 0.8661 |
| WalterNet 9 | ConvNeXts + DINOv3 ViT-L no teacher | 0.8710 |
| **WalterNet 9** | **DINOv3 ViT-L, self-trained** | **0.8730** |

The full story, every experiment (including the negative ones) and the concepts behind them are in
[`docs/WalterAI_Oral_Study_Guide.pdf`](docs/WalterAI_Oral_Study_Guide.pdf); the 3-page report source is in
[`docs/report/`](docs/report/).

## Repository layout

```
├── notebooks/                    the notebooks, executed (outputs visible); they run from this folder
│   ├── Data Cleaning.ipynb       analysis and cleaning of the training set (CPU)
│   ├── WalterNet1–7.ipynb        baselines and the pseudo-label generations (Kaggle / Colab T4)
│   ├── WalterNet7_1.ipynb        WalterNet 7 trained to convergence (seed 0)
│   ├── WalterNet8.ipynb          backbones and inputs: one template, the variant chosen by VARIANT
│   ├── WalterNet9.ipynb          DINOv3 ViT-L, teacher-free students, self-training (template)
│   ├── WalterNet10_specialist.ipynb   specialist for classes 0, 3, 6, 7 (negative result)
│   ├── Backbone / Input Comparison, Brightness Shift, Noise Match   data hypotheses and probes
│   ├── Ensemble WalterNet7_1 / WalterNet8, Final Ensemble (0.8710), Final Ensemble 2 (0.8730 / 0.8726)
│   └── executed_runs/            the executed copy of every seed or variant of WalterNet 7.1, 8 and 9
├── scripts/                      training on a rented 4-GPU machine (one network per GPU) and progress monitors
├── results_WalterNet*/           per-generation outputs: test probabilities (.npy), out-of-fold predictions, figures
├── results_*_ensemble/, results_WalterNet9_Lnopl_teacher/   the teacher packages used for pseudo-labels
├── csv_files/                    the cleaning outputs: train_final.csv (2,990 kept images), removed_final.csv
├── submissions/                  the final submission (0.8730); every other one is rebuilt by the notebooks
└── docs/                         report source, study guide, model evolution diagram
```

Not included: the competition images, the trained weights (≈10 GB) and the course lab notebooks the code is based
on. Every code cell starts with a tag giving its origin: `[LAB file, cell N]`, `[ADAPTED from LAB …]` or
`[NOT FROM LAB]`.

## Reproducing

1. Download the competition data from Kaggle into `datasets/train/`, `datasets/test/` and `csv_files/`
   (`train.csv`, `sample_submission.csv`), then run `notebooks/Data Cleaning.ipynb` to rebuild
   `datasets/train_final/`.
2. Install the libraries: `pip install -r requirements.txt` (a CUDA build of PyTorch for training).
3. The training notebooks detect Kaggle, Colab or a local machine and find the data by name. WalterNets 1–7 and the
   specialist ran on a T4 (Kaggle/Colab); WalterNets 7.1–9 on 4× RTX 5090, launched with
   `bash scripts/run_walternet9.sh` (see the comments at the top of each script; `VARIANT=dinov3_large_selftrain`
   for the final model).
4. `notebooks/Final Ensemble 2.ipynb` rebuilds the final submissions on a CPU from the saved test probabilities in
   `results_WalterNet8/` and `results_WalterNet9/`.

## Tools

PyTorch, timm (≥ 1.0.20 for DINOv3), scikit-learn, pandas, matplotlib/seaborn. Claude (Anthropic) through Claude
Code helped write and debug the notebooks, run the experiments on rented GPUs and analyse the results.
