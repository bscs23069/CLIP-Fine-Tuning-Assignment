# CLIP Fine-Tuning: Full vs LoRA (Flickr8k)

Fine-tunes `openai/clip-vit-base-patch32` for image–text retrieval on Flickr8k with a **manually implemented symmetric contrastive loss**, comparing full fine-tuning against LoRA (r=8, alpha=16, dropout 0.1, on `q_proj`/`v_proj` in both the vision and text encoders).

**Author:** Mayasa Fakhar (BSCS23069)

## Results (held-out test set, 1,214 pairs)

| Metric | Original CLIP | Full Fine-Tuning | LoRA |
|---|---:|---:|---:|
| Training loss (final epoch) | — | 0.0390 | 0.1863 |
| Validation loss (final epoch) | — | 0.1679 | 0.2318 |
| Test loss | 1.1695 | 0.1563 | 0.2111 |
| Image-to-text R@1 (%) | 54.61 | 55.68 | **60.13** |
| Image-to-text R@5 (%) | 81.55 | 83.86 | **87.73** |
| Text-to-image R@1 (%) | 53.71 | 57.33 | **61.61** |
| Text-to-image R@5 (%) | 80.72 | 82.37 | **86.49** |
| Total parameters | 151,277,313 | 151,277,313 | 151,768,833 |
| Trainable parameters | 0 | 151,277,313 | 491,520 |
| Trainable percentage | 0% | 100% | 0.324% |
| Training time (s, CPU) | — | 1,987.7 | 2,406.2 |
| Checkpoint size (MB) | — | 580.6 | 5.37 |

**Key findings:** both methods improved on pretrained CLIP. LoRA gave the best retrieval on every metric while training only 0.32% of the parameters and producing a 108× smaller checkpoint. Full fine-tuning reached the lowest loss but overfit the 1,000-pair training set. The full analysis is in [`reports/report.pdf`](reports/report.pdf).

> These runs used a Colab session with no GPU assigned (CPU only), so peak GPU memory was not measured and training times reflect CPU execution.

## Repository structure

```
README.md                  this file
CLIP_Full_vs_LoRA.ipynb    complete notebook with outputs (data → baseline → loss → full FT → LoRA → evaluation)
reports/report.pdf         technical report
reports/report.md          report source
results/comparison.csv     metrics table
results/plots/             loss, retrieval, parameter, time, checkpoint-size and retrieval-example plots
results/*_split.csv        exact train/val/test pairs used
results/*_history.json     per-epoch losses and training times
```

Model checkpoints (`full_finetuned/`, about 580 MB, and `clip_lora/`, about 5 MB) are hosted on Google Drive rather than in this repository:
https://drive.google.com/drive/folders/1BcALR1kSpqFUB9yDVZqvf9gChgmBmnhu?usp=drive_link

## How to reproduce

1. Open `CLIP_Full_vs_LoRA.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU** (strongly recommended).
2. Arrange Google Drive as follows:
   ```
   MyDrive/CLIP_Assignment/
   ├── Images/          Flickr8k .jpg files
   └── captions.txt     "image,caption" (5 captions per image)
   ```
   The notebook creates `checkpoints/`, `results/` and `reports/` itself.
3. Run all cells from top to bottom. Key settings: seed 42, 70/15/15 image-disjoint split, 1,000 training pairs, batch size 16, 3 epochs, τ = 0.07, AdamW with lr 1e-5 (full) / 1e-4 (LoRA) and weight decay 0.01.

## Requirements

`torch transformers peft accelerate scikit-learn matplotlib pandas pillow tqdm tabulate`

On Colab, uninstall the preinstalled `torchao` (`pip uninstall -y torchao`) if PEFT reports an incompatible torchao version.
