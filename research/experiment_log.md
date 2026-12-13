# Bangla VQA ensemble: audit findings, experiment plan, artifacts

Status (updated 2026-12-07): **Gemma only: the Qwen3.5-4B adapter is dropped, and no other models are in the final system.** Pipeline: `00_offline_artifacts` (package checkpoint and wheel) → `04_gemma31b_timeboxed_inference` (offline submission). `01_environment_and_artifacts` (llama.cpp) is shelved.

Previous status: **Gemma 4 31B NF4 measured at 81–82 % on the seed-42 validation split (your E03E run). Notebook 04 = time-boxed test inference.**

Earlier status: **Phase A (data audit and validation design) done. Notebook 01 (2×T4 image smoke test) written but not yet run.**
I have no GPU results. Every number in the results table below is either from the earlier run as reported, or "not measured".

## 0. Blocker: the previous notebook is not in the repository

`score-67.ipynb` is not in this repository. The repository holds only `train.jsonl`, `test.jsonl`,
`sample_submission.csv` and `images/`. So the ten checks in brief §3 (label/permutation mapping, image preprocessing
parity, chat template, prompt, scoring, option bias, fit, validation provenance, bugs) **have not been
done yet**. Needed from you:

1. `score-67.ipynb` **with outputs**, committed to the repository or pasted in.
2. The **400 validation IDs** it held out (2976 − 400 = 2576 matches the "2,576 training examples" you described).
   Save them as `splits/val400_legacy_ids.txt`, one ID per line, and rerun `python3 analysis/make_splits.py`.
   This matters: the existing LoRA adapter was trained on the other 2,576 rows. Scoring it on any other split leaks
   training data into its validation score. Until the legacy IDs arrive, `splits/val400_ids.txt` is a fresh stratified
   split (seed 2027). It is valid for zero-shot models but **not** for the existing adapter.
3. The adapter files and the exact base checkpoint ID it was trained from.

## 1. Phase A findings (from `analysis/*.py`, reproducible)

| Check | Result |
|---|---|
| Rows | train 2,976, test 3,947; no duplicate IDs; no missing images; every question has exactly 5 distinct, non-empty options |
| Answer prior (train) | A 21.6 %, B 20.8 %, C 20.2 %, D 20.3 %, **E 17.2 %**. Mildly non-uniform. Do not "debias" letters to uniform without checking on validation. |
| Image formats | 6,902 RGB, 12 RGBA (PNG), 7 palette (GIF), 1 CMYK, 1 grayscale. Every pipeline must use one `prep_image()` (RGBA→white background, CMYK/P/L→RGB). |
| Image sizes | median 1200×799; 9 images ≤ 224²; 498 larger than 1 MP; maximum 6557 px. Capped at 1536 px on the long side before sending. |
| Exact-duplicate images | none (MD5), within train or between train and test |
| Near-duplicate images | none at dHash distance ≤ 20/256, within train or between train and test (1 test image at ≤ 30). **No image-level leakage risk** for validation. |
| Repeated question text | 96 generic templates repeat inside train (e.g. "লোকটি কী করছেন?" ×15). 355 test questions share text with a train question, but only 15 share question text *and* option set, and with different images. Not leakage. |
| Length shortcuts | answer is the longest option in 23.2 % of rows and the shortest in 20.7 %, close to chance (20 %). No exploitable artefact. |

Question types (Bangla keyword rules in `analysis/categorize.py`; primary category, approximate):

| Category | train | test |
|---|---:|---:|
| object/species/scene recognition | 29.5 % | 28.2 % |
| OCR, Bangla text in image | 22.6 % | 23.4 % |
| spatial/pose (left/right hand, front/back) | 10.9 % | 12.6 % |
| action | 9.2 % | 8.7 % |
| person/architect/founder (knowledge) | 6.9 % | 7.1 % |
| geography (district, location) | 4.3 % | 6.4 % |
| culture/religion/festival | 4.7 % | 2.6 % |
| colour | 3.8 % | 3.4 % |
| other (purpose, science, dates, counting) | 8.1 % | 7.6 % |

About 19 % of questions mainly need external, Bangladesh-specific knowledge (founding years, architects, scientific
names, districts). Train and test distributions match closely, so a validation split stratified on these categories
represents the test set.

What this means for the 0.90 target: about a quarter of the questions need reading Bangla text in photos, and many need
fine-grained local recognition (net types, leafy greens, fish species, pose with left vs right). These are the known
weak spots of current open VLMs, and 4-bit quantisation tends to hurt OCR first. The per-category error analysis in
Notebook 03 will show where the ceiling is. I am not predicting a number.

### Validation design (`splits/`)

- `val400_ids.txt`: VAL400. It will be the legacy 400 once provided; currently stratified by category × answer letter, seed 2027.
- `bench200_ids.txt`: BENCH200, a stratified subset of VAL400, for screening only.
- `train_meta.jsonl`: category, tags, knowledge flag, 5-fold assignment, and membership flags for every train row.
- **ZS_ALL**: models never fine-tuned on this data (Gemma 4, Qwen 27B) can be scored on **all 2,976** labelled rows.

Statistical resolution (95 % CI half-width of a single accuracy):

| n | at 0.66 | at 0.80 | at 0.90 |
|---:|---:|---:|---:|
| 200 | ±6.6 pp | ±5.5 pp | ±4.2 pp |
| 400 | ±4.6 pp | ±3.9 pp | ±2.9 pp |
| 2,976 | ±1.7 pp | ±1.4 pp | ±1.1 pp |

So BENCH200 is only good for go/no-go screening of gaps of roughly 8 pp or more. Model and strategy decisions use paired
comparisons (McNemar) on identical examples. Ensemble weights for the zero-shot models are fitted with cross-validation
on ZS_ALL. The fine-tuned 4B is the exception: unbiased scores exist only on its own held-out 400. Options: (a) fit the
ensemble on VAL400 with 5-fold CV inside it (cheap, noisy), or (b) retrain the 4B as 5 fold-models to get out-of-fold
scores on all 2,976 (about 5× training cost). Choose (b) only if Phase D shows the 4B adds measurable complementary
value.

## 2. Model artifacts to test

I confirmed the model families exist from the Gemma release notes and Unsloth pages (sources at the end). **I could not
read Hugging Face file listings from this container (network blocked).** Notebook 01 therefore lists each repo at run
time, chooses the quant in preference order, requires a matching `mmproj` (otherwise the candidate is rejected as
text-only), and records exact filenames, sizes, SHA-256 and the repo revision in `artifacts_manifest.json`.

| Key | Repo | Quant preference | Why | Fits 2×T4 (30 GB)? |
|---|---|---|---|---|
| `gemma4_31b` | `unsloth/gemma-4-31B-it-GGUF` | UD-Q4_K_XL → Q4_K_M, + mmproj F16 | primary large candidate | expected (~19–20 GB weights + projector; to measure) |
| `gemma4_31b_qat` | `unsloth/gemma-4-31B-it-qat-GGUF` | UD-Q4_K_XL → Q4_0 | QAT should lose less to 4-bit; Q4_0 is fast on CUDA | as above |
| `qwen35_27b` | `unsloth/Qwen3.5-27B-GGUF` | UD-Q4_K_XL → Q4_K_M, + mmproj | requested; natively multimodal | expected (~17 GB; to measure) |
| `qwen36_27b` | `unsloth/Qwen3.6-27B-GGUF` | same | newer 27B; search results show the repo exists; test only if 3.5-27B passes | expected |
| `gemma4_26b_a4b` | `unsloth/gemma-4-26B-A4B-it-GGUF` | UD-Q4_K_XL | MoE, about 4B active: likely several times faster, which leaves room for rotations and selective inference | expected |
| `qwen36_35b_a3b` | `unsloth/Qwen3.6-35B-A3B-GGUF` | UD-Q4_K_XL | MoE speed candidate | tight (~21 GB) |
| Gemma 4 12B "Unified" | to be located | - | released June 2026 with an encoder-free design; llama.cpp support unknown, so lowest priority | - |
| Qwen3.5-4B + LoRA | your artifacts | bf16→fp16 (Transformers) | baseline | yes (one copy per GPU) |

Hard constraints:
- **Two ~18 GB models cannot be resident together** on 2×T4. An ensemble of two large models runs them in sequence
  (model 1 over all questions, then model 2), or uses a selective cascade. Never run two workers that each load the 31B.
- Each llama.cpp model gets one `llama-server` with `--split-mode layer --tensor-split 1,1`. Notebook 01 parses the
  CUDA0/CUDA1 buffer lines from the load log as proof of the split, and samples `nvidia-smi` for peak memory.
- T4 is sm_75: no bf16 math and no FP8. The build targets `CMAKE_CUDA_ARCHITECTURES=75`; the F16 projector is preferred over BF16.
- Qwen3.5/3.6 use a hybrid recurrent (Gated DeltaNet) plus attention stack. Prefix-cache reuse across option rotations
  may be weaker than for Gemma. This has to be measured before rotations are budgeted for Qwen.

## 3. Experiment plan with gates

**Gate 1, Notebook 01 (next run):** for each candidate: loads on both GPUs, projector active, A–E logprobs recoverable,
and predictions change when the image is replaced by gray (image sensitivity). It records latency and peak VRAM.
Only models that pass go further.

**Gate 2, Notebook 02, BENCH200 screening (same 200 IDs for all):**
- Strategy S1 direct letter scoring (one forward pass, A–E probabilities from top logprobs) for each passing model,
  plus the 4B adapter (once the legacy split is known).
- Discard a candidate if it is more than 8 pp below the best, unless it is ≥ 3× faster (then it stays as a cascade first stage).
- Record per example: 5 option probabilities, prediction, entropy, margin, latency, prompt tokens, model and config hash.

**Gate 3, finalists on ZS_ALL (2,976) and VAL400:**
- S3 rotations: 1, 2 and 5 cyclic permutations, mapped back to original letters, with the same examples. Also report
  the predicted-letter histogram against the gold histogram (positional bias).
- S2 short structured reasoning (≤ 128 tokens, final line `Answer: X`), compared on BENCH200 first because it costs
  roughly 5–20× more. Kept only if the paired McNemar test shows a gain.
- S4 full-option likelihood: implemented first for the 4B in Transformers (sum and length-normalised option-token
  logprob). llama-server does not expose prompt-token logprobs cleanly, so for the GGUF models this is only pursued if
  the 4B shows a clear gain.
- S5 calibration: temperature scaling per model, fitted with cross-validation. Reliability diagrams, and accuracy as a
  function of margin.

**Gate 4, Notebook 03, ensemble** on saved score files only. Calibrated soft voting with weights fitted by cross-validation,
hard voting, and a cascade (cheap model; expensive model only below a margin threshold). Complementarity: pairwise
disagreement, accuracy when models agree vs disagree, "rescue" counts, all-wrong cases, broken down by category.
Keep a model only if removing it lowers cross-validated ensemble accuracy.

**Gate 5, training (Phase E):** only after Gate 3 shows where the errors are. **Decision (user, 2026-12-07): any
training uses the competition `train.jsonl` only, with no extra BVQA or other external data.** Ordered by expected value:
(1) finish the 4B run that stopped at 391 of 764 steps on competition data only, using both GPUs (DDP), compared at the
same steps on VAL400; (2) option-permutation augmentation (a relabelling of competition rows, not new data); (3) LoRA rank
and modules. One change at a time, always on VAL400. Training is not part of the current Gemma 31B pipeline, which is
zero-shot.

**Gate 6, Notebook 04:** written only after Gates 1–4. Offline, resumable (append-only JSONL of per-ID scores, skip IDs
already done), with model-sequential execution and a runtime guard.

### Runtime budget (to be replaced by measurements)

12 h = 43,200 s. Target ≤ 8 h of compute for 10,000 questions, which is **≤ 2.9 s wall per question for the whole
ensemble**. The earlier 4B used ~0.68 s/question/GPU over two GPUs, so about 1 h for 10k. That leaves roughly 2.5 s per
question for the large model(s). Notebook 01 measures the real per-question latency of each 31B/27B model. If a dense
model exceeds about 2 s per question with images, it can only run in a cascade, on the uncertain fraction.

## 4. Results table

| Model | Quantization | Val accuracy | Speed | Peak VRAM | Notes |
|---|---|---:|---:|---:|---|
| Qwen3.5-4B LoRA | existing (score-67) | 0.6575 (400; as reported, not re-verified) | ~0.68 s/q/GPU (reported) | not measured | baseline; split provenance unknown |
| Gemma 4 31B | bnb NF4 (unsloth bnb-4bit @8e256fc), Transformers | **0.8100** (2 rotations, prob-mean, 400, seed-42 split; E03E). Re-analysed: shift0 0.8025, log-mean **0.8225** | 4.56 s per rotated input (batch 1, 2×T4 layer split, one GPU active at a time) | 11.07 / 7.39 GiB | E04 notebook: time-boxed test inference |
| Gemma 4 31B + LightGBM stacker | - | 0.8055 (5-fold CV ×5 seeds, Gemma features only) | - | - | worse than log-mean; dropped |
| Gemma 4 12B / Qwen 9B (your runs) | - | 0.6700 / 0.6525 (same 400) | - | - | reported in E03E notes |
| Qwen3.5-27B | UD-Q4_K_XL | not measured | not measured | not measured | Gate 1 pending |
| Gemma 4 26B-A4B | UD-Q4_K_XL | not measured | not measured | not measured | speed candidate |
| Ensemble | calibrated | not measured | not measured | not measured | - |

## 5. External resources (to keep updated)
- llama.cpp (MIT), built from the tag recorded in `BUILD_INFO.json`.
- Gemma 4 weights (Apache 2.0, per Google's release) and Unsloth GGUF conversions.
- Qwen3.5/3.6 weights (licence to be recorded from the model card when downloaded).
- Additional BVQA data: **not used** (decision 2026-12-07: competition data only). Only the old score-67 adapter was trained with it; any retrained model will not be.

Sources consulted for model availability: Google's Gemma 4 announcement and the Gemma release notes
(ai.google.dev/gemma/docs/releases); Unsloth Hugging Face pages for `gemma-4-31B-it-GGUF`, `gemma-4-31B-it-qat-GGUF`
and `Qwen3.5-27B-GGUF`; Unsloth's Qwen3.5 run guide (unsloth.ai/docs/models/qwen3.5).

## E05: fine-tune + predict in one ≤4 h notebook (Gemma 31B NF4, competition data only)
`notebooks/05_gemma31b_finetune_and_predict.ipynb`, `APPROACH = 'A' | 'B'`:
- A: LoRA r16/α32 on q,k,v,o,gate,up,down of layers 44–59.
- B: LoRA r16/α32 on q,k,v,o of layers 30–59.
Letter cross-entropy with random option rotation, 280 visual tokens for training and inference, training time = what is left
after reserving measured test-inference time. Adapter used only if it beats zero-shot on the same 200 held-out questions.
Verified only in a CPU mock (toy model, real data/IDs); not yet run on Kaggle.

### E05 results and next step (2026-12-08, user's leaderboard)
- Approach A: **0.79**. Approach B: 0.71. Both used ~¼ epoch of training at 280 visual tokens.
- Next: chained training. `RUN_MODE='train'` runs (≤4 h each, ≈1 epoch) resume from the previous run's
  `E05_adapter_A.pt`, then one `RUN_MODE='full'` run predicts. The 200 measured validation questions stay held out;
  the other 200 of the old 400 now go into training (2,776 training questions).

### E05 approach-A run, re-analysed (2026-12-08)
The 0.79 run did **not** train: training needed time the test pass used (2.65 s/q single worker at 280 tokens, threading
not faster), so `train_minutes = 0` and zero-shot was used. Validation at 280 = 0.79 = leaderboard, so validation tracks LB.
Same 200 questions with E03E's 560-token scores: 560 rot0 0.83; 560 rot0+rot2 0.845; 280 rot0 + 560 rot2 on the lowest-margin
20 % = 0.83 (5 % 0.80, 10 % 0.81, 15 % 0.825). Image detail is the measured lever. E05 now defaults to RUN_MODE='predict':
Phase 2 re-scores least-confident questions at 560 with rotation 2.

### E05 3-hour preset (2026-12-08)
User cap: 3 h total, competition data only, 200-question validation printed. Measured E05 timings: ~32 min load+checks,
2.64 s/q at 280 tokens (419 tokens/q) -> 280 for all 3,947 alone is 174 min, so it cannot fit. Defaults now: HARD_LIMIT_H 2.95,
Phase 1 at 140 tokens for all, Phase 2 = rotation 2 at 560 on the least-confident share that the remaining time allows
('auto', same share on validation). 140-token accuracy is unmeasured; the run prints it.

### Retrieval prior from training questions (2026-12-08)
The user's last upload was the OLD notebook again: no 560 passes, 1,114 test questions dropped to 140 by the old controller.
RAG measured offline (`analysis/rag_prior_probe.py`): TF-IDF char 2–4-grams over question+options, top-20 training neighbours
whose gold answer text is among the options vote with cosine similarity; weight × vote added to the mean log-probs.
- 560 rot0: 0.802 -> 0.820 at w=4; both halves improve (0.815->0.830, 0.790->0.810).
- 560 rot0+rot2: 0.8225 -> 0.835.
- 280: 0.79 -> 0.795–0.80.
The config was chosen on the same data, so expect ~+1. In E05 as RAG_WEIGHT=3, K=20. Validation neighbours exclude the 200
held-out questions.

### 6-hour preset (2026-12-08)
Measured on the 200 held-out questions from saved scores (`/tmp` analysis, same data as analysis/rag_prior_probe.py):
280 first pass + rotation-2 at 560 on the lowest-margin 20–60 % -> 0.83, + retrieval prior (w=3) -> 0.85;
560 for all -> 0.83 (+RAG 0.84). Defaults: HARD_LIMIT_H 5.9, BUDGET 280, auto refinement share up to 60 % (~40 % expected).
Not adopted (reviewed): Sinkhorn rebalancing (measured −0 to −0.5), temperature scaling (does not change the argmax of a
same-model log-mean), blank-image PMI, few-shot images, CoT generation, extra shift 4, second model / QLoRA (no time, Gemma only).

### 0.841 run analysis and next step (2026-12-09)
Leaderboard 0.841 with the 6-hour preset (validation 0.85). On validation, the 125 confident questions were 94.4 % correct and
the 75 re-scored ones 64 %. On those 75, rotation 2 at 560 alone scored 0.667 against 0.640 averaged. The test re-score
changed 26.8 % of the 1,565 re-scored answers. E05 now compares on validation two phase-2 methods, full detail (560, rot 2)
and full + 4 zoomed tiles (280 each), each averaged or replacing. It picks the best with the retrieval prior.
