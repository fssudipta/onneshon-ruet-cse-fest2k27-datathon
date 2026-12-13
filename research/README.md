# Research (read later)

Background reading and analysis behind the notebooks. Nothing here is needed to make a submission.

## Reading order

1. `report.md`: summary of the findings and what they meant for the pipeline.
2. `experiment_log.md`: every experiment in order (E03E to E05) with its validation score, and what was kept or dropped.
3. `notes/`: the detailed source notes behind the report, with links.
   - `mcq_scoring_and_test_time.md`: letter scoring, option-order bias, rotations, calibration.
   - `gemma_t4_speed_and_finetuning.md`: Gemma 4 speed on Kaggle T4, quantization, LoRA.
   - `bangla_ocr_and_resolution.md`: Bangla OCR tools, image resolution, cropping.
   - `bangla_knowledge_retrieval_and_datasets.md`: retrieval, Bangla encoders, Bangla VQA datasets.

## Summary

- Image detail was the biggest lever. 280 visual tokens scored 0.79 on the 200 validation questions; 560 tokens scored 0.83.
- Re-scoring only the least-confident questions at 560 tokens kept most of that gain at a fraction of the time.
- A retrieval prior from similar training questions added about 1 to 2 points at no GPU cost.
- No gain: letter rebalancing, temperature scaling, a LightGBM stacker over Gemma scores.

## Analysis scripts

Run from the repository root:

```bash
pip install -r research/requirements.txt
```

| Script | What it does | Output |
|---|---|---|
| `analysis/audit_basic.py` | Data audit: duplicates, image sizes and modes, answer and option statistics | console |
| `analysis/audit_neardup.py` | Finds near-duplicate images with a difference hash | `analysis/train_neardup_pairs_thr10.json` |
| `analysis/categorize.py` | Sorts questions into types (recognition, OCR, counting, knowledge, ...) with regex rules | console |
| `analysis/make_splits.py` | Builds the stratified validation split (400) and benchmark subset (200) | `splits/` |
| `analysis/rag_prior_probe.py` | Measures the retrieval prior on saved Gemma scores | console |

Example:

```bash
python research/analysis/rag_prior_probe.py
```

`data/` holds the saved Gemma scores the probe reads:
- `E03E_raw_logprobs.csv`: 560 tokens, 2 option orders, 400 validation questions;
- `E05_val_zeroshot_280.jsonl`: 280 tokens, the 200 questions used in notebook 03.
