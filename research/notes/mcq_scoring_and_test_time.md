# MCQ scoring and test-time-compute strategies for Gemma 4 31B (NF4) on 5-option Bangla VQA

Research date: 2026-12-07. Method note: in this session arxiv.org, huggingface.co and ai.google.dev could not be fetched (DNS blocked by the sandbox network policy), so every finding below comes from search-engine extracts of the cited pages, not full-text reads. Exact table numbers that the extracts did not show are listed under Gaps rather than guessed. Pipeline context (from the assignment, not external): rot0 80.25%, mean-prob over rotations {0,2} 81.0%, mean-logprob 82.25% on 400 val questions; 78% of answers have p_top ≥ 0.9999 (90.4% correct), the rest ~45% correct; 4.56 s per forward pass on 2×T4.

Budget arithmetic (inference from the assignment numbers): 12 h = 43,200 s ≈ 9,470 forward passes at 4.56 s. That is ≈2.4 passes/question for 4k questions but only ≈0.95 passes/question for 10k. **The current 2-rotation scheme (2 passes/question) does not fit for 10k questions (≈25 h) unless the per-pass cost is cut**, e.g. with KV-cache reuse of the shared image+question prefix (see Inferences under the permutation question).

## Letter-token scoring vs option-text likelihood vs generate-then-extract

### Takeaway
For strong instruction-tuned models, letter (symbol) scoring of a full lettered prompt is the right default and generally beats cloze/option-text likelihood; generate-then-extract is more order-robust only when the model's first token often is not the answer letter, which Gemma's empty-thought, letter-first setup largely avoids.

### Cited Findings
- Robinson & Wingate (ICLR 2023) define "multiple choice prompting" (MCP: show question + lettered options, score the letter) vs "cloze prompting" (CP: score the answer text). MCP consistently and significantly outperforms CP for models with high "multiple choice symbol binding" (MCSB) ability (Codex, InstructGPT); with MCP the best models approach or beat SOTA on most of 20 datasets; MCSB ability varies greatly by model, and the nature of answer choices can change which strategy wins, [arXiv 2210.12353](https://arxiv.org/abs/2210.12353); [ICLR poster](https://iclr.cc/virtual/2023/poster/10737)
- A 2026 follow-up reports that large performance gaps between MCP and cloze formats persist, are not well explained, and depend on task characteristics, [arXiv 2601.22699](https://arxiv.org/pdf/2601.22699)
- Wang et al. 2024 ("My Answer is C", Findings of ACL 2024): first-token letter probabilities and the model's written answer disagree in >60% of cases for some chat models (e.g. Llama2-7b-Chat), mainly because of conversational preambles/refusals; they recommend checking the text output too, [arXiv 2402.14499](https://arxiv.org/abs/2402.14499); [ACL Anthology](https://aclanthology.org/2024.findings-acl.441)
- Wang et al. (COLM 2024, "Look at the Text"): when first-token/text mismatch exceeds ~50%, text answers are more robust to option-order changes than first-token probabilities even after debiasing with PriDe, [arXiv 2404.08382](https://arxiv.org/abs/2404.08382)

### Inferences
- Gemma 4 31B is a large IT model with strong symbol binding, and the pipeline forces the answer position (empty thought channel, then letter), so the "My Answer is C" failure mode (preamble before the letter) should be small. A cheap check: on the 400 val items, greedy-generate a few tokens and measure the rate at which the generated letter ≠ argmax letter logit; if it is near 0, generate-then-extract buys nothing.
- Full option-text likelihood (cloze) is likely worse here: Bangla options are multi-token, length-normalisation choices matter, and Robinson & Wingate's evidence favours MCP for high-MCSB models. It also costs ~5× more scoring work per question. Not recommended as primary; at most a tie-breaker on the uncertain ~22%.

### Gaps
- Could not retrieve the exact MCP-vs-CP accuracy tables (arxiv blocked). No source found that compares letter-scoring vs cloze specifically for VLMs or for Bangla.

## Option-order / selection bias and permutation averaging

### Takeaway
Selection bias is real in both LLMs and VLMs and grows with difficulty; permutation averaging and PriDe-style prior removal both help, and PriDe gets most of the benefit at near-zero cost by estimating a per-position prior on a small (2–20%) slice. Cyclic permutations (n=5 passes) are the standard cheap alternative to full n! permutations.

### Cited Findings
- Zheng et al. (ICLR 2024, "LLMs Are Not Robust Multiple Choice Selectors"): PriDe factors the prediction into a prior over option IDs and a content term; it estimates the prior by permuting option contents on a small number of test samples and applies it to the rest. Label-free, inference-time, negligible extra cost; outperforms Cyclic/Full Permutation especially in the low-cost regime; priors are stable whether estimated on 2% or 20% of test samples; cross-domain transfer works with priors from 5% of source-domain samples; full permutation was not run on 5-option CSQA due to cost; 20 LLMs evaluated, [arXiv 2309.03882](https://arxiv.org/pdf/2309.03882); [ICLR](https://iclr.cc/virtual/2024/poster/17638)
- Cyclic permutation reduces cost from ×n! to ×n forward passes and guarantees each option content appears once at each ID, [Zheng et al. via search extract](https://arxiv.org/pdf/2309.03882)
- Random option permutation can cut MMLU accuracy sharply (Llama2-13B reported −33.89%); majority vote and confidence aggregation over permutations mitigate but do not fully restore performance; the vulnerability persists across sizes and in recent VLMs, [Zong et al., "Fool Your (Vision and) Language Model…"](https://arxiv.org/pdf/2310.01651)
- MMBench CircularEval (re-ask with circularly shifted options, must be right in all) drops accuracy substantially for most VLMs, e.g. MiniGPT4-7B −24.1 pts, MiniGPT4-13B −23.2, Yi-VL-6B −9.8 (Table 2), [MMBench, arXiv 2307.06281](https://arxiv.org/pdf/2307.06281); ChEF reports LLaVA 43.13 → 10.24, [ChEF, arXiv 2311.02692](https://arxiv.org/pdf/2311.02692)
- LVLM-specific (Atabuzzaman et al., Sep 2025): answer preference changes with option order and bias grows with task difficulty; an inference-time logit-level debiasing (ensemble bias vector + confidence-adaptive correction) improves accuracy in hard settings and consistency under reordering, [arXiv 2509.16805](https://arxiv.org/html/2509.16805v1)
- LREC 2026: 14 models on MMMU, CVQA, MMBench are sensitive to both choice order and modality order (image vs text placement), [LREC 2026.lrec-1.716](https://aclanthology.org/2026.lrec-1.716/)
- Video-LMs (BOLD, Loginova): reducing selection bias improves overall accuracy, with far fewer resources than exhaustive permutations; builds on PriDe, [arXiv 2510.00628](https://arxiv.org/html/2510.00628v2)
- Recent MMLU measurement (2026, "A, B, C, or Stable?"): cyclic methods gave roughly +0.3 to +3.6 pts depending on setup (table fragmentary in extract; indicative only); FREAK (2026) found performance still varies by order even with cyclic evaluation, [arXiv 2608.11947](https://arxiv.org/pdf/2608.11947); [FREAK arXiv 2603.19765](https://arxiv.org/pdf/2603.19765)
- Permutation self-consistency for ranking (Tang et al., NAACL 2024): shuffling inputs and aggregating gives large gains (e.g. GPT-3.5 +7–18%, LLaMA-2-70B +8–16%); temperature sampling matters little vs shuffling, [arXiv 2310.07712](https://arxiv.org/abs/2310.07712); [NAACL](https://aclanthology.org/2024.naacl-long.129)

### Inferences
- The observed +2.0 pts from mean-logprob over 2 rotations (vs +0.75 for mean-prob) fits a product-of-experts reading: mean log-prob lets a confident-but-wrong rotation be vetoed rather than dominating. Keep log-prob aggregation.
- Diminishing returns: going 2 → 5 cyclic rotations likely gives a further gain of order ~1 pt (consistent with the +0.3–3.6 range above) but costs 2.5× more. Better: (a) apply a PriDe prior estimated from the val set's rotation runs (free) and (b) spend extra rotations only on uncertain items (see selective compute).
- Big cost lever: options come after image+question in the prompt, so all rotations share an identical prefix. Computing the KV cache for image+question once and re-running only the option suffix (~tens of tokens) should make extra rotations far cheaper than 4.56 s each. This is what would make even 2 rotations fit 10k questions in 12 h. (Inference; not benchmarked.)
- Also test image position (before vs after text), LREC 2026 shows modality order matters; Gemma docs/report convention is image first.

### Gaps
- Exact PriDe accuracy gains (Tables 3–4, App. C) not retrievable. No published accuracy-vs-number-of-permutations curve found. No VLM-specific PriDe numbers on a Gemma model.

## Calibration (temperature, contextual, batch) and argmax accuracy

### Takeaway
Temperature scaling never changes argmax and cannot raise single-pass accuracy; it matters only for aggregation across rotations and for thresholds. Bias-correcting calibrations (contextual, batch, PriDe) shift per-class scores and can change argmax; batch calibration is the strongest zero-shot variant reported.

### Cited Findings
- Batch Calibration (Zhou et al., ICLR 2024, Google): zero-shot, inference-only; estimates per-class contextual bias by marginalising output scores over a batch, linear decision boundary; best over contextual (CC), domain-context (DC) and prototypical (PC) calibration on average of 13 NLP tasks on PaLM 2 (1-shot ICL); insensitive to batch size, [arXiv 2309.17249](https://arxiv.org/abs/2309.17249v2); [Google Research blog](https://blog.research.google/2023/10/batch-calibration-rethinking.html)
- Contextual calibration (Zhao et al. 2021) uses a content-free input to estimate bias, as summarised in [Batch Calibration](https://arxiv.org/html/2309.17249v2)

### Inferences
- Temperature scaling is monotone per item so it leaves rot0 accuracy unchanged, but it changes how the two rotations are combined when one is saturated at 0.9999 and the other is not. Tune a temperature (or equivalently use logprob averaging, which already helped) on val.
- Batch calibration on 5 letter positions is essentially a label-free PriDe: subtract the mean log-prob per letter over the test set. Given 78% of outputs are saturated, this will only flip low-margin items; expected gain small (<1 pt) but free. Must be validated on the 400 items (risk: overfitting a prior with only 400 items; use rotations so each letter's prior is estimated over ~800 scored rows).

### Gaps
- No source found reporting batch/contextual calibration effects on large IT VLMs' argmax accuracy for MCQ VQA specifically.

## Test-time scaling: CoT, describe-then-answer, self-consistency, Gemma 4 thinking

### Takeaway
Thinking/CoT helps reasoning-heavy (STEM/math) multimodal benchmarks but often hurts or does not help perception- and OCR-heavy VQA; the error profile here (Bangladesh facts, Bangla OCR) is knowledge and perception limited, so CoT is unlikely to pay off, and full thinking on every question does not fit the 2×T4/12 h budget.

### Cited Findings
- Gemma 4 official vision numbers are thinking-mode results: 31B MMMU-Pro 76.9, MATH-Vision 85.6 (high resolution); at 280-token image budget 75.8 / 83.4; Gemma 3 27B (non-thinking, Pan & Scan) 49.7 / 46.0, [Gemma 4 Technical Report, arXiv 2607.02770](https://arxiv.org/html/2607.02770v1); model card lists same headline figures, [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- Multilingual: "Gemma 4 31B IT Thinking" 85.2% MMMLU, [DeepMind Gemma 4 page](https://deepmind.google/models/gemma/gemma-4/); a third-party write-up gives 88.4% (conflict; prefer official), [Towards AI](https://pub.towardsai.net/googles-gemma-4-is-the-most-architecturally-interesting-open-model-released-this-year-b245a406cd6a?gi=a8db3e4d2ade)
- No official thinking-on vs off ablation found; a third-party blog asserts non-thinking scores "will be lower, especially on math/reasoning" without measurements, [gemma4all blog](https://gemma4all.com/blog/gemma-4-benchmarks-performance)
- Qwen3-VL-235B Instruct beats Thinking on 15 benchmarks incl. OCRBench, DocVQA, CC-OCR, AI2D, BLINK, SimpleQA; Thinking leads on MMMU, MMMU-Pro, MMStar, RealWorldQA, [llm-stats comparison](https://llm-stats.com/models/compare/qwen3-vl-235b-a22b-instruct-vs-qwen3-vl-235b-a22b-thinking); [Qwen3-VL report arXiv 2511.21631](https://arxiv.org/pdf/2511.21631). Thinking reported ~1.5–2× slower wall-clock (blog, low reliability), [codersera](https://codersera.com/blog/qwen3-vl-8b-instruct-vs-qwen3-vl-8b-thinking-2025-guide)
- Extended CoT often lowers VQA accuracy vs direct answering on perception-grounded tasks (attention dispersion away from relevant regions; TextVQA evaluated); region-guided prompting restores it, [arXiv 2603.14184](https://arxiv.org/html/2603.14184)
- In medical VQA, CoT frequently underperforms direct answering due to a perception bottleneck; anchoring perception on a region of interest mitigates/reverses it, [arXiv 2603.06665](https://arxiv.org/html/2603.06665)
- CoT struggles on vision-centric spatial tasks; model papers mostly evaluate math-heavy sets, [ACL 2026 short](https://aclanthology.org/2026.acl-short.71.pdf)

### Inferences
- The two biggest error buckets (Bangladesh people/places/dates; Bangla text reading) are parametric-knowledge and perception failures. CoT cannot add facts the model lacks and the cited work shows CoT can degrade text reading. Expect ≈0 or negative gain on those; maybe some gain on counting/arithmetic-style items if present.
- Cost: thinking traces are hundreds to thousands of decoded tokens; on 2×T4 with a 31B NF4 model, decode throughput is low (not measured in sources, see Gaps), so even 200-token CoT on the uncertain 22% subset of 10k items (~2,200 items) is likely many hours. Full thinking on all items does not fit.
- A cheap, perception-targeted alternative to CoT: a short "transcribe the Bangla text in the image" step (or a higher image token budget, below) only for OCR-type uncertain questions, then letter-score with the transcription in context.
- Self-consistency with sampled CoT is multiplicative in cost and not affordable; "self-consistency" via option permutations (already used) is the affordable analogue.

### Gaps
- No Gemma 4 thinking-on/off accuracy or token-length numbers found; no Gemma 4 OCRBench score found (Roboflow lists 84.7% on a legacy OCR eval, method unclear, [Roboflow](https://playground.roboflow.com/models/google/gemma-4-31b)). No T4 decode-throughput figure for Gemma 4 31B NF4 found; must be measured locally.

## Selective / confidence-based compute allocation

### Takeaway
Spending extra compute only on low-confidence items is well supported and is the best fit here: the model's own confidence already separates a 90%-accurate 78% bulk from a ~45%-accurate 22% tail, so extra rotations/zoom/OCR passes should go only to the tail.

### Cited Findings
- Adaptive-Consistency (Aggarwal et al. 2023): stop sampling once the majority answer passes a confidence threshold; threshold trades accuracy vs cost, [arXiv 2305.11860](https://arxiv.org/pdf/2305.11860)
- ReASC (2026): response-level confidence stopping cuts inference cost up to 70% vs self-consistency while preserving accuracy (GSM8K, Gemma-3-4B-it), [arXiv 2601.02970](https://arxiv.org/html/2601.02970v1)
- CAWS (EMNLP 2025) halts when the leading answer is dominant and stable; CASE (Findings EMNLP 2026) uses token-level confidence weighting with early stopping, [EMNLP 2025](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1638.pdf); [Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1983.pdf)
- Uniform allocation over-samples easy questions and under-explores hard ones (UAB, 2026), [arXiv 2605.26849](https://arxiv.org/html/2605.26849)
- Agreement is useful for allocating compute even where it is weak for trusting an answer, [arXiv 2607.08065](https://arxiv.org/pdf/2607.08065)
- Atabuzzaman et al.'s LVLM debiasing uses confidence-adaptive correction (applies more correction when less confident), [arXiv 2509.16805](https://arxiv.org/html/2509.16805v1)

### Inferences
- Signals, in expected order of usefulness: (1) rot0 top-prob / margin (already shows 90.4% vs 45% split); (2) rotation disagreement (argmax differs between rot0 and rot2), cheap once two rotations exist; (3) entropy, which is nearly redundant with margin for 5 options.
- Suggested cascade (budget-fitting for 10k): pass 1 = rot0 for all (~10k passes, or less with prefix caching). Pass 2+ only for items with p_top < 0.9999 (~22% ≈ 2.2k items): extra rotations (1–4) with logprob mean + PriDe prior, and/or a higher image-token-budget pass for OCR-type items. Back-of-envelope with the given numbers: if the tail goes from ~45% to ~55% accuracy, overall gain ≈ 0.22 × 10 ≈ +2.2 pts. Ceiling is bounded by knowledge gaps.
- Re-running confident items adds little: at 90.4% accuracy with saturated probabilities, rotations rarely flip them; verify on val by checking how many of the +2 pts from rot2 came from the ≥0.9999 bucket.

### Gaps
- No VLM-MCQ-specific study of confidence-gated permutation found; effect size above is an estimate to be measured on the 400-item val split.

## Prompting for non-English / culturally specific VQA

### Takeaway
Culturally specific VQA is hard for open MLLMs (CVQA: mostly ≤50%), and the bottleneck is knowledge, not prompt language; evidence on English-vs-native instruction language for Bengali specifically was not found, so it should be A/B-tested on val.

### Cited Findings
- CVQA (NeurIPS 2024): culturally diverse multilingual MCQ VQA (~9–10k questions, 26–31 languages, 28–30 countries) written in both English and local languages; open MLLMs mostly achieve ≤50%, [CVQA arXiv 2406.05967](https://arxiv.org/abs/2406.05967v2); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1568882ba1a50316e87852542523739c-Abstract.html)
- Positional/modality-order sensitivity also on CVQA, [LREC 2026](https://aclanthology.org/2026.lrec-1.716/)
- Gemma 4: out-of-the-box support for 35+ languages, pretrained on 140+, per search extract of [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)

### Inferences
- Low-cost options to A/B on val: English instruction + Bangla question/options (keep answer as letter); a system prompt stating the domain ("questions about Bangladesh: its people, districts, history, culture; text in images is Bangla"); keeping letters as Latin A–E (not Bangla ক–ঙ) to match symbol-binding training. These change only prompt prefix and keep 1 pass/question.
- Prompting cannot add missing Bangladesh facts; the biggest lever for the 58–69% knowledge buckets would be retrieval or fine-tuning (out of scope here; project memory notes fine-tuning must use only competition train.jsonl).

### Gaps
- No per-language (Bengali) English-vs-native prompt results from CVQA were retrieved. No study found on instruction language for Gemma VLMs.

## Gemma 4 specifics

### Takeaway
Thinking is toggled by a think token at the start of the system prompt; the 31B still emits an (empty) thought block when off, which the current pipeline already uses. Image resolution is controlled by a token budget (70–1120), and higher budgets give better visual accuracy, directly relevant to the Bangla OCR error bucket.

### Cited Findings
- Thinking is enabled by including the thinking token at the start of the system prompt; removing it disables thinking; the 31B still emits thought tags with an empty thought block when off (E2B/E4B differ). Recommended sampling: temperature 1.0, top_p 0.95, top_k 64, [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4); tech report says a think token in a leading system turn activates thinking, [arXiv 2607.02770](https://arxiv.org/html/2607.02770v1)
- Image token budget choices: 70, 140, 280, 560, 1120; patches capped at 9× budget (e.g. 280 → 2,520 patches); higher budget recommended for best visual accuracy, lower is faster but loses detail, [Gemma vision docs](https://ai.google.dev/gemma/docs/capabilities/vision)
- 31B: MMMU-Pro 76.9 / MATH-Vision 85.6 at high resolution vs 75.8 / 83.4 at 280 tokens (thinking mode), [arXiv 2607.02770](https://arxiv.org/html/2607.02770v1). Third-party summary reports InfographicVQA 92.0 and OmniDocBench 1.5 edit distance 0.131 for 31B (latter also on model card mirror; former unverified), [xiaohu.ai summary](https://xiaohu.ai/en/article/gemma-4-tech-report/)
- 26B A4B MMMU-Pro 73.8 (one model-card mirror; unconfirmed on canonical page), [model card mirror](https://ai.google.dev/gemma/docs/core/model_card_4.md)
- Model card says the model handles document/PDF parsing and multilingual OCR, [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)

### Inferences
- The report's own resolution ablation (+1.1 MMMU-Pro, +2.2 MATH-Vision from 280 → high res) suggests that raising the image budget (e.g. to 1120) for OCR-type or uncertain items is a more promising test-time lever for the 78%-accuracy Bangla-text bucket than CoT. Cost scales with image tokens (prefill), so apply selectively and measure on T4 (memory too: NF4 31B on 2×16 GB leaves limited KV headroom).
- Since the published Gemma 4 scores are thinking-mode, the non-thinking letter-logit pipeline is below those headline numbers by an unknown margin; but for this task's error profile, a val A/B of thinking on the uncertain subset is the only reliable way to know, and its decode cost likely limits it to a few hundred items.

### Gaps
- Exact image-token default used by the HF processor for 31B, OCRBench score, and a thinking-off ablation were not found (ai.google.dev / huggingface.co / arxiv full text unreachable in this session).
