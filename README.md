# RUET CSE Fest 2K27 Datathon: Bangla VQA

Answers five-option Bangla multiple-choice questions about images with Gemma 4 31B (NF4, `unsloth/gemma-4-31B-it-unsloth-bnb-4bit` @ `8e256fc`). No fine-tuning. Both prediction notebooks scored 0.84–0.86 on the leaderboard.

## Team DataKoi

| Name | Role |
|---|---|
| Fatima Sad Sudipta | Team lead |
| Md Ariful Islam | Member |
| Hamid Abrar Khan | Member |

## Repository

| Path | Contents |
|---|---|
| `train.jsonl`, `test.jsonl`, `sample_submission.csv`, `images/` | Competition data |
| `notebooks/01_gemma_artifacts.ipynb` | Downloads the pinned Gemma checkpoint and the bitsandbytes 0.50.2 wheel |
| `notebooks/02_ocr_setup.ipynb` | Downloads EasyOCR 1.7.2 wheels and its Bangla and detection models |
| `notebooks/03_gemma31b_rag_6h.ipynb` | Prediction, about 6 h |
| `notebooks/04_gemma31b_ocr_10h.ipynb` | Prediction, about 10 h |
| `research/` | Research notes, experiment log and analysis scripts (see `research/README.md`) |
| `stack/` | Stacked pipeline: Gemma 31B LoRA, Qwen VL DoRA and a CPU stacker (see `stack/README.md`) |

## Methods

**03: retrieval prior, about 6 h**
1. Every test question is scored once at 280 visual tokens. The score is the next-token log-probability of each answer letter.
2. The least-confident questions (about 40 %) are re-scored at 560 tokens with the options rotated. The two scores are averaged.
3. A retrieval prior is added: the 20 most similar training questions (character n-gram TF-IDF) vote for options that match their correct answers.
4. 200 held-out training questions are scored through the same pipeline first, and their accuracy is printed.

**04: OCR, about 10 h**
1. EasyOCR (Bangla and English) reads the text in every test image. The text is added to a Bangla prompt.
2. Every question is scored at 560 visual tokens, two questions per batch.
3. Up to 50 % of the least-confident questions are re-scored at 1120 tokens. Log-probabilities are averaged.
4. No retrieval prior and no training data are used.

## Running on Kaggle

Notebooks 01 and 02 are run once. Their saved outputs are attached to the prediction notebooks as inputs.

| Notebook | Accelerator | Internet | Inputs |
|---|---|---|---|
| 01 | None | On | - |
| 02 | None | On | - |
| 03 | GPU T4 ×2 | Off | competition data, output of 01 |
| 04 | GPU T4 ×2 | On (download at setup) | competition data, output of 02 |

1. Import the notebook (File → Import Notebook), then set the accelerator, Internet and inputs from the table.
2. Run it with **Save Version → Save & Run All (Commit)**.
3. When the run finishes, download `submission.csv` from the Output tab and submit it.

Notebook 03 settings (first cell): `RUN_MODE='predict'`, `HARD_LIMIT_H=5.9`, `BUDGET=280`, `REFINE_BUDGET=560`, `RAG_WEIGHT=3.0`. The log prints `VALIDATION ACCURACY [final pipeline]`.

Notebook 04 settings (first cell): `SESSION_BUDGET_HOURS=10.0` (lower it if the session has less time left), `TARGET_COVERAGE=0.50`. It writes a complete `submission.csv` after the first pass and updates it during the second.

Both notebooks need Transformers 5.20.2 (Kaggle's pinned environment at the time of the runs).
