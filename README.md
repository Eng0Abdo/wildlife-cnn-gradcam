# Wildlife CNN: Transfer Learning, Fine-Tuning & Grad-CAM

A PyTorch transfer learning, progressive fine-tuning, and explainability project for **90-class wildlife image classification** on the [`mertcobanov/animals`](https://huggingface.co/datasets/mertcobanov/animals) dataset (Selected Topics in AI — Final Project).

**Team Members:** Basel · Abdelrahman · Kady  
**Deadline:** Sunday, 20 December 2026

---

## Project Overview

1. **Data Pipeline & Augmentation (Task 1 — Basel):**  
   Loads `mertcobanov/animals` (5,400 RGB images across 90 balanced classes, 60 images/class; widths 145–4928 px, heights 120–4064 px), performs a deterministic stratified 70/15/15 split (`seed=42` → **3,780 train / 810 val / 810 test**), and applies ImageNet normalization with wildlife-safe training augmentations (`RandomResizedCrop`, horizontal flip, ±15° rotation, mild color jitter).
2. **Transfer Learning Benchmark (Task 2 — Abdelrahman):**  
   Trains frozen ImageNet-pretrained backbones (**ResNet-50**, **DenseNet-121**, **GoogLeNet**) with 90-class linear heads for 10 epochs (`AdamW`, `lr=1e-3`, batch size 32, `torch.amp` mixed precision) and benchmarks all models across accuracy, macro/weighted precision, recall, F1, training time, batch-1 latency, batch-64 throughput, and parameter counts.
3. **Progressive Fine-Tuning (Task 3 — Abdelrahman):**  
   Selects the best feature extractor strictly by validation macro-F1 (**ResNet-50**, `0.9393`) and unfreezes progressively with differential learning rates (`backbone_lr=1e-4`, `head_lr=1e-3`, early stopping `patience=4`, frozen `BatchNorm2d` layers kept in `eval()`):
   - **Stage 1 (`layer4` + head):** reaches **0.9440** validation macro-F1 (selected as `best_finetuned.pt`).
   - **Stage 2 (full network):** drops to `0.9260` validation macro-F1 due to overfitting on 42 training images/class.
4. **Grad-CAM & Error Analysis (Tasks 4–5 — Kady):**  
   Hook-based Grad-CAM on `model.layer4[-1]` comparing feature-extraction vs. fine-tuned saliency maps across correctly classified and misclassified test samples, followed by domain-shift and error analysis.

---

## Benchmark Summary (Colab GPU Run)

| Model | Stage | Val Macro-F1 | Test Acc | Macro-F1 | Train Time | Latency (bs=1) | Throughput (bs=64) | Trainable / Total Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ResNet-50** | Feature Extraction | **0.9393** | 0.9296 | 0.9297 | 714.3 s | **15.87 ms/img** | 804.9 img/s | 184.4K / 23.69M |
| DenseNet-121 | Feature Extraction | 0.9246 | **0.9321** | **0.9321** | 734.6 s | 29.75 ms/img | 655.9 img/s | 92.3K / 7.05M |
| GoogLeNet | Feature Extraction | 0.8992 | 0.9012 | 0.8980 | 719.1 s | 18.70 ms/img | **1301.7 img/s** | 92.3K / 5.69M |
| **ResNet-50** | **Fine-Tune Stage 1 (Final)** | **0.9440** | 0.9284 | 0.9287 | 669.0 s | 16.31 ms/img | 807.5 img/s | 15.15M / 23.69M |
| ResNet-50 | Fine-Tune Stage 2 (Full) | 0.9260 | 0.9309 | 0.9299 | 375.4 s | 16.48 ms/img | 845.3 img/s | 23.69M / 23.69M |

---

## Repository Structure

```text
.
├── main.ipynb                  # Combined Google Colab notebook (Tasks 1–3 executed; hand-over ready for Tasks 4–5)
├── paper/                      # LaTeX source for the 4–6 page scientific paper (upload folder to Overleaf)
│   ├── main.tex                # Master document
│   ├── sec1_intro.tex          # Section 1: Introduction (Basel)
│   ├── sec2_data.tex           # Section 2: Dataset & Preprocessing (Basel)
│   ├── sec3_method.tex         # Section 3: Methodology (Abdelrahman; Grad-CAM placeholder for Kady)
│   ├── sec4_results.tex        # Section 4: Results & Discussion (Abdelrahman; Grad-CAM/Task 5 placeholder for Kady)
│   ├── sec5_conclusion.tex     # Section 5: Conclusion (Basel; pending final numbers)
│   ├── references.tex          # Bibliography entries
│   └── figures/                # All generated plots ready for Overleaf
└── .gitignore                  # Excludes checkpoints (*.pt) and split_indices.npz
```

---

## How to Run on Google Colab

1. Open `main.ipynb` in Google Colab and select a GPU runtime (**Runtime > Change runtime type > T4 GPU**).
2. Run all cells top-to-bottom. All hyperparameters are centralized in the `CFG` cell (`seed=42`).
3. Approve the Google Drive mount prompt in Section 2.1 if you want checkpoints (`.pth`), CSVs, and figures persisted to `/content/drive/MyDrive/wildlife_cnn_gradcam`.
4. See the **Hand-over to Tasks 4-5 (Kady)** cell at the bottom of `main.ipynb` for checkpoint loading (`best_resnet50_fe.pt`, `best_finetuned.pt`) and the target Grad-CAM layer (`model.layer4[-1]`).

---

## Remaining Before Submission

- [ ] **Kady:** Implement Tasks 4–5 in `main.ipynb` (hook-based Grad-CAM grid and domain-shift discussion) and run the complete notebook top-to-bottom on Colab GPU.
- [ ] **Paper (`paper/`):** Fill image resolution min/median/max in `sec2_data.tex` (`145/480/4928` width, `120/347/4064` height), complete Abstract, Grad-CAM subsections, Task 5 discussion, and `sec5_conclusion.tex`, then compile in Overleaf.
- [ ] **Final Naming:** Set the registered team number in `main.ipynb` (Cell 0) and `paper/main.tex`, and rename deliverables to `Project_Team<No>_Abdelrahman_Basel_Kady.ipynb` and `Project_Team<No>_Abdelrahman_Basel_Kady.pdf`.
