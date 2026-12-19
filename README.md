# Wildlife CNN: Transfer Learning, Fine-Tuning & Grad-CAM

A PyTorch transfer learning, progressive fine-tuning, and explainability project for **90-class wildlife image classification** on the [`mertcobanov/animals`](https://huggingface.co/datasets/mertcobanov/animals) dataset (Selected Topics in AI — Final Project).

**Team Members:** Basel · Abdelrahman · Mohamed Elkady  
**Team number:** 19  
**Deadline:** Sunday, 20 December 2026

---

## Project Overview

1. **Data Pipeline & Augmentation (Task 1 — Basel):**  
   Loads `mertcobanov/animals` (5,400 RGB images across 90 balanced classes, 60 images/class; widths 145–4928 px, heights 120–4064 px), performs a deterministic stratified 70/15/15 split (`seed=42` → **3,780 train / 810 val / 810 test**), and applies ImageNet normalization with wildlife-safe training augmentations (`RandomResizedCrop`, horizontal flip, ±15° rotation, mild color jitter).
2. **Transfer Learning Benchmark (Task 2 — Abdelrahman):**  
   Trains frozen ImageNet-pretrained backbones (**ResNet-50**, **DenseNet-121**, **GoogLeNet**) with 90-class linear heads for 10 epochs (`AdamW`, `lr=1e-3`, batch size 32, `torch.amp` mixed precision) and benchmarks all models across accuracy, macro/weighted precision, recall, F1, training time, batch-1 latency, batch-64 throughput, and parameter counts.
3. **Progressive Fine-Tuning (Task 3 — Abdelrahman):**  
   Selects the best feature extractor strictly by validation macro-F1 (**ResNet-50**, `0.9393`) and unfreezes progressively with differential learning rates (`backbone_lr=1e-4`, `head_lr=1e-3`, early stopping `patience=4`, frozen `BatchNorm2d` layers kept in `eval()`):
   - **Stage 1 (`layer4` + head):** reaches **0.9478** validation macro-F1 (selected as `best_finetuned.pt`).
   - **Stage 2 (full network):** drops to `0.9208` validation macro-F1 due to overfitting on 42 training images/class.
4. **Grad-CAM & Error Analysis (Tasks 4–5 — Mohamed Elkady):**  
   Own Grad-CAM class with a forward hook (feature maps) and a full backward hook (gradients) on `model.layer4[-1]`. Explains the feature-extraction and fine-tuned ResNet-50 on all 810 test images, measures focus size (`area50`), sharpness (`top10_share`), border/background proxy (`border_share`) and FE–FT map correlation, and draws a 4 correct + 4 misclassified grid (`figures/gradcam_grid.png`). The numbers are exported to `figures/gradcam_macros.tex`, which the paper reads automatically. Task 5 discussion is in the notebook and in Section 4.4 of the paper.

---

## Benchmark Summary (Colab GPU Run)

| Model | Stage | Val Macro-F1 | Test Acc | Macro-F1 | Train Time | Latency (bs=1) | Throughput (bs=64) | Trainable / Total Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ResNet-50** | Feature Extraction | **0.9393** | 0.9296 | 0.9297 | 787.2 s | **15.21 ms/img** | 779.6 img/s | 184.4K / 23.69M |
| DenseNet-121 | Feature Extraction | 0.9246 | 0.9321 | 0.9321 | 762.8 s | 31.57 ms/img | 624.8 img/s | 92.3K / 7.05M |
| GoogLeNet | Feature Extraction | 0.8992 | 0.9012 | 0.8980 | 735.6 s | 17.65 ms/img | **1367.8 img/s** | 92.3K / 5.69M |
| **ResNet-50** | **Fine-Tune Stage 1 (Final)** | **0.9478** | **0.9358** | **0.9363** | 924.7 s | 16.27 ms/img | 801.8 img/s | 15.15M / 23.69M |
| ResNet-50 | Fine-Tune Stage 2 (Full) | 0.9208 | 0.9111 | 0.9117 | 363.3 s | 16.48 ms/img | 733.8 img/s | 23.69M / 23.69M |

Numbers are from the final full Colab run (19 Dec 2026). Fine-tuning gained 5 test images (fixed 20, broke 16; McNemar p = 0.62, not significant).

---

## Repository Structure

```text
.
├── main.ipynb                  # Combined Google Colab notebook (Tasks 1–5; Tasks 4–5 cells added, need one full Colab run)
├── paper/                      # LaTeX source for the 4–6 page scientific paper (upload folder to Overleaf)
│   ├── main.tex                # Master document
│   ├── sec1_intro.tex          # Section 1: Introduction (Basel)
│   ├── sec2_data.tex           # Section 2: Dataset & Preprocessing (Basel)
│   ├── sec3_method.tex         # Section 3: Methodology (Abdelrahman; Grad-CAM subsection by Mohamed Elkady)
│   ├── sec4_results.tex        # Section 4: Results & Discussion (Abdelrahman; Grad-CAM + Task 5 discussion by Mohamed Elkady)
│   ├── sec5_conclusion.tex     # Section 5: Conclusion (Basel; final numbers filled)
│   ├── references.tex          # Bibliography entries
│   └── figures/                # All generated plots ready for Overleaf
└── .gitignore                  # Excludes checkpoints (*.pt) and split_indices.npz
```

---

## How to Run on Google Colab

1. Open `main.ipynb` in Google Colab and select a GPU runtime (**Runtime > Change runtime type > T4 GPU**).
2. Run all cells top-to-bottom. All hyperparameters are centralized in the `CFG` cell (`seed=42`).
3. Approve the Google Drive mount prompt in Section 2.1 if you want checkpoints (`.pth`), CSVs, and figures persisted to `/content/drive/MyDrive/wildlife_cnn_gradcam`.
4. See the **Hand-over to Tasks 4-5 (Mohamed Elkady)** cell at the bottom of `main.ipynb` for checkpoint loading (`best_resnet50_fe.pt`, `best_finetuned.pt`) and the target Grad-CAM layer (`model.layer4[-1]`).

---

## Remaining Before Submission

- [x] Tasks 4–5 cells, abstract, Grad-CAM method/results, Task 5 discussion and conclusion; two-column 11 pt layout.
- [x] Full top-to-bottom Colab run (no errors); Grad-CAM grid, numbers and updated figures copied into `paper/figures/`; paper text and tables updated to this run (6 pages).
- [x] Team number (19) and names set in `main.ipynb` (Cell 0) and `paper/main.tex`.
- [ ] Compile `paper/` (Overleaf or `latexmk -pdf main.tex`).
- [ ] **Final Naming:** rename the deliverables to `Project_Team19_Abdelrahman_Basel_Elkady.ipynb` and `Project_Team19_Abdelrahman_Basel_Elkady.pdf` and submit.
