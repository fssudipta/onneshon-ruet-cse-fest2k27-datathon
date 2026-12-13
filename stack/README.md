# Stacked pipeline

Three notebooks share one split: `StratifiedKFold(5, shuffle=True, random_state=42)` over the training answers. Fold 0 (596 questions) is only scored, never trained on. Folds 1–4 (2,380 questions) train the adapters. The stacker learns on fold 0 how to combine the models.

| Notebook | Accelerator | Time | Output |
|---|---|---|---|
| `01_gemma4_31b_ft_vicrop_pipeline` | GPU T4 ×2 | 7.5 h | `gemma4-31b-ft-tiled__{train,test}__fold0.npz` |
| `02_qwen35_9b_dora_rot5_pipeline` | GPU T4 ×2 | 7.5 h | `qwen9b-dora-e3-rot5__…` and `qwen9b-dora-b-rot5__…` |
| `03_final_stacked_submission` | None | ~15 min | `submission.csv` |

## Methods

**01: Gemma 4 31B**
1. Trains a LoRA on folds 1–4 (up to 150 min, 1.5 epochs).
2. Scores fold 0 and the test set.
3. Re-scores the least-confident questions with an image crop, OCR and 3 option orders, at most 60 % of each set and at the same rate for both.

**02: Qwen VL (9B class)**
1. Trains two DoRA variants on folds 1–4.
2. Scores fold 0 and the test set in all 5 option orders.

**03: stacker (CPU)**
1. Combines notebooks 01 and 02 with a TF-IDF text model and a retrieval member.
2. Learns one weight per member and 4 letter biases with repeated 5-fold CV on fold 0.
3. Checks the combination with a nested CV.

## Running on Kaggle

| Notebook | Inputs | Settings |
|---|---|---|
| 01 | competition data, `01_gemma_artifacts` output | GPU T4 ×2, Internet Off |
| 02 | competition data, a Qwen VL checkpoint, `01_gemma_artifacts` output | GPU T4 ×2, Internet Off |
| 03 | competition data, outputs of 01 and 02 | Accelerator None |

For 02, the first checkpoint found is used, in this order: Qwen3.5-9B, Qwen3-VL-8B, Qwen2.5-VL-7B.

1. Start 01 and 02 at the same time with **Save Version → Save & Run All (Commit)**. Both stop at 7.5 h.
2. Run 03.
3. Submit `/kaggle/working/submission.csv` only if the last line of the log is `CHECK: OK`.

If 01 or 02 stops early, attach its own output to a new run. The adapter and stored scores are reused.
