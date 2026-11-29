# CLIP Fine-Tuning on Flickr8k: Full Fine-Tuning vs LoRA

**Author:** Mayasa Fakhar (BSCS23069)
**Course assignment:** #04 – CLIP Fine-Tuning and LoRA
**Model:** `openai/clip-vit-base-patch32` · **Dataset:** Flickr8k (one caption per image, seed 42)
**Checkpoints (Google Drive):** https://drive.google.com/drive/folders/1BcALR1kSpqFUB9yDVZqvf9gChgmBmnhu?usp=drive_link

---

## 1. Objective

Evaluate pretrained CLIP on image–text retrieval, then fine-tune it with a manually implemented symmetric contrastive loss using two strategies, full fine-tuning and LoRA, and compare retrieval quality, trainable parameters, training time and checkpoint size on the same held-out test set.

## 2. Understanding CLIP

CLIP has two encoders. The **image encoder** (ViT-B/32) cuts a 224×224 image into 32×32 patches, processes them with a Vision Transformer and summarises the whole picture into one vector. The **text encoder** (a 12-layer Transformer) tokenizes the caption and summarises its meaning using the end-of-text token. A linear **projection** after each encoder maps both outputs into the **same 512-dimensional embedding space**.

The two outputs must be comparable because a similarity score only makes sense between vectors in the same space. After L2 normalization every embedding lies on the unit sphere, so the dot product equals the **cosine similarity**, which measures only direction, not length. To rank several captions for an image, CLIP encodes the image and every caption, computes the cosine similarity of the image with each caption, and sorts the captions from highest to lowest score. The scores rank candidates; they are not calibrated probabilities.

## 3. Contrastive learning

For a batch of N aligned pairs, the scaled similarity matrix is S = Î·Tᵀ / τ (τ = 0.07), with shape N×N.

- **Positive pair:** an image and the caption that describes it, i.e. the diagonal entry (i, i).
- **Off-diagonal entries act as negatives:** entry (i, j) with i ≠ j compares image i with a caption written for a different image, so it is a mismatch. The batch therefore supplies N−1 negatives per query for free.
- **Why both directions:** L_i2t (cross-entropy over each row) makes each image select its caption among all captions; L_t2i (over each column, i.e. rows of Sᵀ) makes each caption select its image among all images. They normalise over different sets, so training only one direction could leave the other retrieval task weak. The loss is L = (L_i2t + L_t2i) / 2 with labels [0, 1, …, N−1].
- **Misaligned rows:** if image i were no longer paired with caption i, the labels would point at wrong captions. The model would be trained to pull unrelated pairs together and push true pairs apart, so it would learn noise, retrieval could fall below the baseline, and evaluation would be wrong because the diagonal would no longer be the ground truth.
- **Effect of minimising the loss:** the gradient of the softmax cross-entropy with respect to the logits is p_ij − 1[i = j]. The positive logit S_ii is pushed **up**, and each negative S_ij is pushed **down** in proportion to how confusing it currently is. Hard negatives get the largest push. Geometrically, matching image and text embeddings rotate towards each other on the unit sphere and mismatched ones rotate apart. Backpropagation carries this signal into both encoders.

**Sanity check on one batch (baseline):** similarity matrix shape (16, 16), loss 1.169 (a random guesser would score ln 16 = 2.773), mean diagonal logit 4.55 vs mean off-diagonal 2.41, and 14 of 16 images ranked their own caption first.

## 4. Data and preprocessing

| Item | Value |
|---|---|
| Caption rows in `captions.txt` | 40,455 (5 per image) |
| Images | 8,091 (none missing) |
| Pairs after selecting one caption per image (seed 42) | 8,091 |
| Split (image-disjoint, `random_state=42`) | 70 / 15 / 15 |
| Training subset used (`MAX_TRAIN_SAMPLES`) | 1,000 pairs |
| Validation / test pairs | 1,214 / 1,214 |

Disjointness of the train, validation and test image sets is checked by assertion, and the exact splits are saved in `results/*_split.csv`. Preprocessing uses the official `CLIPProcessor`: resize and centre-crop to 224×224, CLIP mean/std normalization, and tokenization with padding and truncation (maximum 77 tokens). The custom `Dataset` returns the image and caption from the same row, and the `DataLoader` shuffles whole pairs, so alignment is preserved.

## 5. Methods

| Setting | Full fine-tuning | LoRA |
|---|---|---|
| Trainable weights | all CLIP parameters | low-rank A, B in `q_proj` and `v_proj` of both encoders |
| LoRA rank / alpha / dropout | – | 8 / 16 / 0.1 |
| Optimizer | AdamW, lr 1e-5, weight decay 0.01 | AdamW, lr 1e-4, weight decay 0.01 |
| Batch size / epochs / τ | 16 / 3 / 0.07 | 16 / 3 / 0.07 |
| Loss | manual symmetric contrastive loss | identical function |

**LoRA verification:** 24 candidate projection layers were found in each branch. After applying PEFT, there are 48 trainable LoRA tensors in the vision branch and 48 in the text branch (12 layers × 2 projections × A/B). Assertions confirmed that every trainable parameter is a LoRA parameter and all 398 base tensors are frozen. After training, a frozen base weight (`text_model…layers.0.self_attn.q_proj.base_layer.weight`) was confirmed to be unchanged.

**Hardware note:** the Colab session used for these runs had **no GPU** (`CUDA available: False`), so all training and evaluation ran on CPU. This affects the training times below, and peak GPU memory could not be measured.

## 6. Results (held-out test set, 1,214 pairs)

| Metric | Original CLIP | Full Fine-Tuning | LoRA |
|---|---:|---:|---:|
| Training loss (final epoch) | — | 0.0390 | 0.1863 |
| Validation loss (final epoch) | — ¹ | 0.1679 | 0.2318 |
| Test loss | 1.1695 | **0.1563** | 0.2111 |
| Image-to-text R@1 (%) | 54.61 | 55.68 | **60.13** |
| Image-to-text R@5 (%) | 81.55 | 83.86 | **87.73** |
| Text-to-image R@1 (%) | 53.71 | 57.33 | **61.61** |
| Text-to-image R@5 (%) | 80.72 | 82.37 | **86.49** |
| Total parameters | 151,277,313 | 151,277,313 | 151,768,833 ² |
| Trainable parameters | 0 | 151,277,313 | **491,520** |
| Trainable percentage | 0% | 100% | **0.324%** |
| Training time (s, CPU) | — | **1,987.7** | 2,406.2 |
| Peak GPU memory | — | n/a (CPU run) | n/a (CPU run) |
| Checkpoint size (MB) | — | 580.6 | **5.37** |

¹ The baseline is not trained, so it has no training curve; its validation loss was skipped to save evaluation time.
² Frozen base weights plus 491,520 LoRA weights.

**Loss per epoch**

| Epoch | Full train | Full val | LoRA train | LoRA val |
|---:|---:|---:|---:|---:|
| 1 | 0.3273 | 0.2291 | 0.7822 | 0.4475 |
| 2 | 0.0814 | 0.1895 | 0.3094 | 0.2728 |
| 3 | 0.0390 | 0.1679 | 0.1863 | 0.2318 |

![Training loss comparison](../results/plots/train_loss_comparison.png)

![Validation loss comparison](../results/plots/val_loss_comparison.png)

![Retrieval comparison](../results/plots/retrieval_comparison.png)

![Trainable parameters and training time](../results/plots/params_and_time_comparison.png)

![Checkpoint size](../results/plots/checkpoint_size_comparison.png)

## 7. Analysis

**Fine-tuning helped both methods.** Both fine-tuned models beat pretrained CLIP on all four retrieval metrics, and test loss fell from 1.17 to 0.16 (full) and 0.21 (LoRA). Pretrained CLIP was already strong (about 54% R@1, about 81% R@5) because its pre-training covers similar everyday photos. Fine-tuning adapts it to Flickr8k's caption style.

**LoRA retrieved better than full fine-tuning.** LoRA was ahead on every recall metric: +4.45 points image-to-text R@1, +4.28 text-to-image R@1, and +3.87 / +4.12 at R@5. Compared with the baseline, LoRA gained 5.5–7.9 points, while full fine-tuning gained only 1.1–3.6.

**Lower loss did not mean better retrieval.** Full fine-tuning reached the lowest training (0.039) and test (0.156) loss, yet retrieved worse. Two reasons fit the evidence:
1. *Overfitting and over-confidence.* With 151M free parameters and only 1,000 training pairs, full fine-tuning drove training loss almost to zero. Its validation-minus-training gap was 0.129, compared with 0.046 for LoRA. It learned to separate the 15 in-batch negatives very sharply, but that did not carry over equally to ranking against all 1,214 test candidates.
2. *The metrics measure different things.* Test loss is averaged over batches of 16, which contain only 15 mostly easy negatives. Recall@K ranks each query against the whole test pool, including many hard negatives with similar content (for example, several "dog running in the snow" captions). The qualitative examples show this: full fine-tuning gave near-identical scores (0.528, 0.528, 0.525) to three different snow-dog captions and ranked the true one third, while LoRA ranked it second.

LoRA changes only low-rank updates to the attention projections, so it acts as a strong regulariser that preserves CLIP's pretrained alignment while adapting it. This is the likely reason it generalised better on this small training set.

**Efficiency.** LoRA trains 308× fewer parameters (0.32%) and its checkpoint is 108× smaller (5.4 MB vs 580.6 MB), so it can be stored and shared as a small adapter on top of the original model. LoRA did **not** train faster in this run (2,406 s vs 1,988 s). Every step still runs the forward and backward pass through the entire frozen network, because gradients must flow through the frozen layers to reach the adapters in earlier layers. LoRA also adds extra adapter multiplications and dropout. LoRA's main savings are optimizer state and gradient memory, which matter most on a memory-limited GPU, not on CPU. Wall-clock times on a shared Colab CPU are also noisy, and this was a single run.

**Learning curves.** Validation loss fell in every epoch for both methods, so neither had started to diverge within 3 epochs. Full fine-tuning's widening train–validation gap suggests that more epochs would mainly increase overfitting.

## 8. Retrieval examples

For the query image with ground truth "Shaggy little dog jumps in the snow .", original CLIP did not place the true caption in its top 3, full fine-tuning ranked it 3rd and LoRA ranked it 2nd. All top-ranked captions were semantically close (dogs running in snow), which shows how fine-grained the remaining errors are. For the query "Child riding wheeled, yellow toy…", both fine-tuned models ranked the correct caption 1st, while the baseline ranked it 2nd.

![Text-to-image examples](../results/plots/text_to_image_examples.png)

## 9. Limitations and future work

- The runs used CPU only (no GPU was assigned), so timing results do not reflect GPU behaviour and peak GPU memory was not measured.
- Only a small training subset (1,000 pairs) and 3 epochs were used, with one caption per image, a single seed and no hyperparameter search. In particular, full fine-tuning might do better with a smaller learning rate, fewer epochs or early stopping on validation recall.
- A batch size of 16 gives only 15 in-batch negatives per query, far fewer than CLIP's original training. Larger batches would make the training objective closer to the retrieval task.
- Future work: use all five captions, run multiple seeds, apply LoRA to `k_proj`, `out_proj` and MLP layers, sweep the rank, and measure GPU memory on a T4.

## 10. Reproducibility

Seed 42 is used for Python, NumPy, PyTorch, caption selection, the splits and the DataLoader. The exact splits are in `results/*_split.csv`, the loss histories in `results/*_history.json` and all metrics in `results/comparison.csv`. The notebook `CLIP_Full_vs_LoRA.ipynb` contains every cell with its outputs. Model checkpoints (`full_finetuned/` and `clip_lora/`) are on Google Drive at the link at the top of this report.
