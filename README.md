# Wildlife CNN project: Basel's stream (Task 1, paper sections 1, 2, 5, references)

## Files
- `Task1_data_pipeline_Basel.ipynb`: config, loader, split, charts, samples, augmentation, DataLoaders
- `paper/`: LaTeX skeleton with sections 1, 2, 5 and references (upload the folder to Overleaf)

## Status
The notebook was tested on synthetic stand-in images only, **not** on the real dataset. It has no saved outputs yet.

## To finish
1. Run the notebook in Colab (GPU). Check it prints 90 classes, 60 images per class and a 3780/810/810 split.
   If not, correct the numbers in `sec2_data.tex` and `sec5_conclusion.tex`.
2. Copy `figures/class_distribution.png` and `figures/samples.png` into `paper/figures/`.
3. Fill the image sizes (red) in `sec2_data.tex` from section 1.3 of the notebook.
4. Fill the red items in the conclusion once Tasks 2-5 are done.
5. Set the team number.

## For Abdelrahman and Kady
Add your cells below Task 1. Call `make_loaders()` before training each model.
`split_indices.npz` records the split.
