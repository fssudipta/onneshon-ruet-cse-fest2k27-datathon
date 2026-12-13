# Bangla text reading in Gemma 4 31B: visual-token budget, offline OCR, OCR-in-prompt, crop tricks

Research note (as of 2026-12-07). Note on method: this session could not fetch pages. ai.google.dev, huggingface.co, arxiv.org, dev.to and deeplearn.org all failed DNS in the sandbox, so every finding below comes from search-engine summaries of the cited pages, not from reading them in full. Exact table numbers that need the full pages are listed under Gaps. Items marked "(unverified, from prior knowledge)" have no source found in this session and must be checked before anyone relies on them.

## Q1. What do Gemma 4 docs say about visual token budgets (70–1120), which budget suits OCR, and are there accuracy-vs-budget curves (Gemma 3 P&S, Gemma 4)?

### Takeaway
Gemma 4 takes a variable-resolution image budget of 70/140/280/560/1120 "soft tokens". The checkpoint processor default is 280. Google's docs say high budgets (1120) keep more resolution for "fine, intricate details", and summaries of the model card say higher budgets suit OCR, documents and small text. I found no published accuracy-vs-budget curve for Gemma 4 or for Gemma 3 Pan & Scan. The competition's own drop from ~0.78 to 0.71 on text questions, after budgets fell to 140/70, is the best available evidence that budget matters for Bangla signboard reading.

### Cited Findings
- Gemma 4 budget sizes are 70, 140, 280, 560 or 1120 tokens. The budget sets how far the input image is resized. High budgets such as 1120 "preserve a higher image resolution, generating more patches", which suits fine, intricate details. The system makes 9× as many patches as the chosen budget, so 1120 tokens ≈ 10,080 16-px patches. Source: [Gemma docs: Vision understanding](https://ai.google.dev/gemma/docs/capabilities/vision) (via search summary)
- A model-card summary says lower budgets suit classification, and higher budgets suit OCR, document parsing and reading small text. This is a secondary summary; I could not retrieve the model card text. Source: [Gemma docs: Vision understanding](https://ai.google.dev/gemma/docs/capabilities/vision); [AI Weekly: Google Space demos Gemma 4's tunable vision token budget](https://aiweekly.co/node/6772)
- Gemma 4 `processor_config.json` (31B) has `max_soft_tokens` = 280 (the default), `patch_size` = 16 and `pooling_kernel_size` = 3. The video processor uses `max_soft_tokens` = 70 with 32 frames. Source: [mlx-community/gemma-4-31b-6bit processor_config](https://huggingface.co/mlx-community/gemma-4-31b-6bit/blob/main/processor_config.json); [OpenMOSE/Gemma4-Text processor_config](https://huggingface.co/OpenMOSE/Gemma4-Text/blob/main/processor_config.json)
- `max_soft_tokens` caps the pooled patch count, so the image is scaled to fit under it. Resizing targets multiples of patch_size × pooling_kernel_size (48 px), so aspect ratio is roughly kept rather than squashed to a square. Source: [Keras Hub Gemma4ImageConverter](https://keras.io/keras_hub/api/models/gemma4/gemma4_image_converter)
- Worked example: a 672×960 input gives 42×60 = 2,520 patches, and 2,520 / 9 = 280 soft tokens, plus begin/end image tokens. Source: [MaxText processor_gemma4 source](https://maxtext.readthedocs.io/en/maxtext-v0.2.2/_modules/maxtext/multimodal/processor_gemma4.html)
- Each soft token pools a 3×3 block of 16×16 patches, i.e. one 48×48-px region. The same blog-level source says the default is 280 and that 1120 "captures more detail for sharp OCR". Source: [DEV Community: Gemma 4 soft tokens](https://dev.to/eteimz/gemma-4-soft-tokens-the-rise-and-fall-of-16x16-words-5a7c)
- Gemma 3 background: its vision encoder runs at a fixed 896×896. The report says this causes artifacts on non-square or high-resolution images, "sometimes making text unreadable or small objects disappear". Pan & Scan (P&S), inspired by LLaVA AnyRes, adds crops at inference time. Source: [Gemma 3 Technical Report, arXiv 2503.19786](https://arxiv.org/html/2503.19786)
- In HF Transformers, Gemma 3 `do_pan_and_scan=True` produces several crops plus the base image and is "meant to improve quality on DocVQA or similar tasks requiring higher resolution images". It has knobs for minimum crop size, maximum crops and the minimum aspect ratio that triggers P&S. Source: [HF Transformers Gemma3 docs](https://huggingface.co/docs/transformers/v4.50.0/model_doc/gemma3)
- Gemma 3 IT DocVQA scores are 75.8 / 87.1 / 86.6 and InfoVQA 50.0 / 64.9 / 70.6 for 4B / 12B / 27B. These scores do not isolate P&S. Source: [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3)
- Research on variable-resolution tokenisation with a "granularity dial" also exists, [Find the Fungible, arXiv 2610.18690](https://arxiv.org/pdf/2610.18690). Content not retrieved.

### Inferences
- Approximate pixel areas per budget: 280 tokens ≈ 2,520 patches ≈ 0.65 MP (e.g. 672×960); 560 ≈ 1.3 MP; 1120 ≈ 2.6 MP (e.g. ~1344×1920). 140 is ≈ 0.32 MP and 70 is ≈ 0.16 MP, roughly 330×480. That is too small for Bangla glyphs on a distant signboard: matras, conjuncts and vowel signs collapse within one 48-px soft-token cell. This fits the observed fall to 0.71 when the time controller pushed many images to 140/70.
- Bangla script is more detail-dense than Latin (stacked conjuncts, diacritics), so the 1120 budget probably helps text questions more than English OCR benchmarks would suggest. No source measured this; it needs a local A/B test on the ~23% text-reading subset.
- Budget routing: give 560 (or 1120) only to text-reading questions and 280 to the rest. Text questions can be found with Bangla keywords in the question, e.g. লেখা, ব্যানার, সাইনবোর্ড, পোস্টার, প্ল্যাকার্ড, লোগো, "কী লেখা আছে". This protects accuracy where resolution matters and saves time where it does not. Time arithmetic: at 4.5 s per 560 pass, 10k questions take 12.5 h serially, over the 12 h budget. 4k questions take 5 h. So for a 10k test set, a uniform 560 does not fit, and routing (280 for ~77% of questions) is the main lever, not a uniform downgrade.
- Cost of 1120: visual tokens double versus 560. Prefill dominates for short-answer MCQ, so expect roughly 1.5–2× the per-pass time (~7–9 s on 2×T4 NF4). This is an estimate; measure it. Applying 1120 only to the ~23% text questions adds about 0.23 × (extra ~3–4 s) ≈ 0.8 s per question on average.
- Gemma 4 has no Pan & Scan flag; the variable budget replaces it. The manual equivalent is to send a second image (a crop of the text region) in the same prompt; see Q4.

### Gaps
- I could not retrieve the Gemma 4 model card or technical report text, so it is unconfirmed whether they publish any accuracy-vs-budget curve (e.g. OmniDocBench, DocVQA or OCRBench at 280 vs 1120). Searches surfaced none.
- I could not get the Gemma 3 P&S ablation numbers (with/without P&S on DocVQA, InfoVQA, TextVQA). arxiv.org was blocked; see the "Pan & Scan" section and tables in arXiv 2503.19786.
- I found no measured Gemma 4 latency per budget on T4.

## Q2. Which offline Bangla OCR systems exist, how good are they on scene text, how fast on T4/CPU, under what licence, and how can they be packaged for Kaggle?

### Takeaway
The most relevant evidence is BanglaWild (2,535 in-the-wild Bengali scene-text images). It reports EasyOCR as the only conventional OCR baseline that reads Bengali reliably. Among the other candidates: Tesseract `ben` is weaker on real-world images; PaddleOCR added Bengali in v3.4 (Jan 2026) but has no published Bengali scene-text numbers; Surya supports `bn` but is document-oriented and its weights carry a restrictive licence; bbOCR/APSIS-Net is document-focused. None has a documented Bengali T4 latency. Most of them likely read Bangla signboards worse than a strong VLM at high resolution, so OCR output is best used as a hint, not as ground truth.

### Cited Findings
- BanglaWild: 2,535 Bengali scene-text images, each with a verbatim and an orthographically standardised transcription. It benchmarks both conventional OCR and VLMs. EasyOCR is the one conventional baseline that reads Bengali reliably, both before and after fine-tuning. About 60% of word-level errors in the strongest systems look like visual misrecognition; conjunct-related errors are under 2%. LoRA fine-tuning reduces catastrophic failures in weak models but does not raise the ceiling for competent ones. Code and data: github.com/SadabShiper/BanglaWild. Source: [BanglaWild (deeplearn.org mirror of arXiv abstract)](https://deeplearn.org/arxiv/881638/banglawild:-an-in-the-wild-bengali-scene-text-recognition-benchmark-for-ocr-and-vision-language-models)
- BRACU thesis, 216 real-world Bengali images in 9 categories: EasyOCR 90.98% character-level and 78.06% word-level accuracy. Tesseract scored lower on both. A Tesseract + EasyOCR + Google Vision hybrid was best (WER 19.66%, ~96.6% character accuracy). The authors say these categories favour OCR, so scene text is likely worse. This is a student thesis, not peer-reviewed. Source: [BRAC University thesis](https://dspace.bracu.ac.bd/bitstreams/ba79fe28-fbb3-41bb-8f7b-53990b1f892d/download)
- A Bengali signboard study says existing OCR tools usually fail to keep accuracy in uncontrolled real-world conditions. It used EasyOCR as one component. Source: [BRAC University signboard thesis](https://dspace.bracu.ac.bd/bitstreams/c4395a96-7bb6-4d69-8582-681b88f5943f/download)
- EasyOCR release notes: batched GPU inference was added in 2022, and second-generation recognition models are "multiple times smaller" and faster. The DBNet detector option requires a GPU. (The default detector is CRAFT.), [EasyOCR release notes](https://www.github.com/pentoai/EasyOCR/blob/master/releasenotes.md)
- EasyOCR's relative speed depends heavily on the deployment hardware. Source: [EfficientOCR, arXiv 2310.10050](https://arxiv.org/pdf/2310.10050)
- PaddleOCR 3.4.0 (Jan 2026) expanded to 111 languages, "including ... Bengali". A third-party list of language-specific PP-OCRv5 recognisers (arabic, cyrillic, devanagari, el, en, eslav, korean, latin, ta, te, th) has no Bengali entry, so the exact `bn` model name is unconfirmed. PP-OCRv5 weights are Apache-2.0 on HF mirrors. One benchmark reports ~8.5 ms (server) and ~5.4 ms (mobile) GPU recognition per crop, in an unclear setup. Source: [PP-OCRv5 docs](https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5.html); [PP-OCRv5 HF blog](https://huggingface.co/blog/baidu/ppocrv5); [PP-OCRv5 paper arXiv 2603.24373](https://arxiv.org/abs/2603.24373); [PaddleOCR ONNX models](https://huggingface.co/marsena/paddleocr-onnx-models)
- Surya: multilingual document OCR, and its language list includes `bn`. Surya 2 is a 650M-parameter OCR model at ~5 pages/s on an RTX 5090. Older versions ran recognition at ~0.66 s/page on an A10. Licence: code GPL (old) / Apache-2.0 (Surya 2); weights are under a modified OpenRAIL-M with a revenue/funding threshold ($2M old, $5M Surya 2). No Bengali accuracy figures found. Source: [surya GitHub](https://github.com/VikParuchuri/surya); [surya-ocr-2 on HF](https://huggingface.co/datalab-to/surya-ocr-2); [surya-ocr PyPI](https://pypi.org/project/surya-ocr)
- bbOCR: open-source Bengali document OCR pipeline. It contributes the synthetic recognition sets SynthTIGER and SynthINDIC, the APSIS-Net recogniser and the BCD3 document benchmark. It targets documents, not scenes. Source: [bbOCR, arXiv 2308.10647](https://arxiv.org/pdf/2308.10647)
- Bengali scene-text data for any fine-tuning or evaluation: Bharat Scene Text Dataset (6,582 scene images, 126,292 words, 11 Indian languages + English, with recognition and end-to-end tasks), [BSTD, arXiv 2511.23071](https://arxiv.org/html/2511.23071v2). IndicSTR12 has a Bengali split of 2,354 train and 785 test cropped words, benchmarked with PARSeq, CRNN and STARNet, [IndicSTR12, arXiv 2403.08007](https://ar5iv.labs.arxiv.org/html/2403.08007). Transfer learning for Indian-language scene text, [arXiv 2201.03180](https://arxiv.org/pdf/2201.03180)
- Bangla license-plate OCR engines (BLPnet; a real-time Bangla LPR system) exist, but they are narrow-domain. Source: [BLPnet arXiv 2202.12250](https://arxiv.org/pdf/2202.12250); [arXiv 2108.08339](https://arxiv.org/pdf/2108.08339)
- VLM OCR across scripts (GlotOCR Bench, 158 scripts): models do well on Latin and "degrade substantially on mid-resource scripts such as Arabic, Cyrillic, and Devanagari". Source: [GlotOCR Bench, arXiv 2604.12978](https://arxiv.org/html/2604.12978v1). For Kazakh, classical OCR still had lower CER than the MLLMs tested, which included Gemma-3-12B. Source: [arXiv 2603.13238](https://arxiv.org/abs/2603.13238)

### Inferences
- The most practical offline candidate is EasyOCR `['bn','en']`. It is pip-installable (`easyocr`, which depends on torch, already present on Kaggle). The `craft_mlt_25k.pth` detector and `bengali_g2.pth`-style recogniser weights (~100 MB total) can be uploaded as a Kaggle dataset and pointed to with `model_storage_directory=..., download_enabled=False`. Licence: Apache-2.0 (unverified, from prior knowledge; check the LICENSE file). Speed on T4 is likely ~0.1–0.5 s per photo (CRAFT detection dominates; unmeasured). That is small next to Gemma's 4.5 s, but it competes for GPU memory with the 31B NF4 model sharded over both T4s. It could run on CPU instead (likely 1–3 s per image, unverified) or in a separate pre-pass before Gemma loads.
- Tesseract `ben` needs the apt binary plus `ben.traineddata`. Kaggle images often include `tesseract-ocr` but not always `ben`; the traineddata file would have to be added as a dataset and `TESSDATA_PREFIX` set. Evidence suggests it is weaker than EasyOCR on non-document Bengali.
- PaddleOCR: the `paddlepaddle-gpu` wheel and CUDA versions on Kaggle can conflict with torch. The ONNX exports (run with onnxruntime) avoid that. Bengali model availability must be checked offline before investing effort.
- Surya is document-layout-oriented and heavy (650M); its scene-text value for Bangla is unknown, and the weight licence threshold is fine for a competition. Lower priority.
- Run OCR as a pre-pass only on images of text-type questions (~23%). For 10k questions that is ~2.3k images, which is cheap.

### Gaps
- I found no published CER/WER for EasyOCR vs PaddleOCR vs Tesseract vs VLMs on BanglaWild (the full table was not retrievable). The repo github.com/SadabShiper/BanglaWild should contain it, and whether Gemma 3/4 were evaluated there is unknown.
- I found no Bengali-specific latency for any OCR engine on T4.
- No verified source in this session for EasyOCR's or Tesseract's licence, or for whether the official PaddleOCR Bengali recogniser exists.
- TrOCR-Bangla and docTR Bengali: no evidence found (docTR has no official Bengali vocab as far as found; unverified).

## Q3. Is there evidence that adding OCR text to VLM prompts improves text-VQA, mainly for weak models, and is there a risk from noisy OCR?

### Takeaway
OCR tokens were essential for pre-LLM TextVQA models and still help prompted MLLMs on text-heavy tasks. The gain is largest for models with weak native OCR. I found no clean ablation on a modern strong VLM such as Gemma 3/4 or Qwen2.5-VL with external OCR in the prompt. Noisy OCR demonstrably hurts LLM QA, and OCR quality matters, so for a strong VLM reading Bangla, OCR should be framed as an optional, possibly wrong hint. It helps most when the VLM's own reading is uncertain, e.g. at low budget.

### Cited Findings
- Adding OCR information to MLLM prompts improves overall performance, with the largest gains on text-specific tasks such as TextVQA ("remarkable performance boosts"). Source: [Rethinking Visual Prompting for MLLMs with External Knowledge, arXiv 2407.04681](https://arxiv.org/pdf/2407.04681)
- M4C: removing the ability to copy OCR tokens dropped TextVQA accuracy from 39.40 to 14.94. Source: [M4C, arXiv 1911.06258](https://arxiv.org/pdf/1911.06258)
- Better OCR source → better TextVQA: about +6% from using higher-quality TextOCR annotations. Source: [TextOCR, arXiv 2105.05486](https://arxiv.org/pdf/2105.05486)
- Simply inserting OCR tokens into BLIP's text encoder is a naive baseline; a dedicated OCR encoder and losses gave further gains (TextVQA 55.21%). Source: [Towards Models that Can See and Read, arXiv 2301.07389](https://arxiv.org/pdf/2301.07389)
- Raw OCR words in the LLM prompt improve OCR-oriented benchmarks but cost heavy compute on dense text. Source: [TAP-VL (search summary), arXiv 2411.04642](https://web3.arxiv.org/pdf/2411.04642)
- QA systems are "highly prone to OCR induced errors" and degrade on noisy OCR text (MultiOCR-QA; text-only LLMs). Source: [MultiOCR-QA, arXiv 2502.16781](https://arxiv.org/html/2502.16781v2)
- Under image degradation, fine-tuned modular OCR pipelines reached up to 57.50% exact match vs 38.00% for an end-to-end VLM baseline. The same paper notes LMM semantic reasoning can sometimes compensate for recognition failures when context is present. Source: [Beyond OCR Accuracy, arXiv 2609.13815](https://arxiv.org/pdf/2609.13815)
- Traditional pipeline OCR is markedly more robust to semantic perturbations than end-to-end OCR (DeepSeek-OCR study). Source: [Visual Merit or Linguistic Crutch?, arXiv 2601.03714](https://arxiv.org/html/2601.03714)
- Signboard-oriented VQA (Vietnamese ViSignVQA) is a close analogue task with an OCR-integrated method. Source: [ViSignVQA, arXiv 2512.22218](https://arxiv.org/pdf/2512.22218)
- OCR-derived noisy instruction data (422K) gave up to 20% gains on text-VQA over LLaVA. This is a training-time, not prompt-time, use. Source: [LLaVAR, arXiv 2306.17107](https://www.arxiv.org/pdf/2306.17107)

### Inferences
- MCQ format strongly favours OCR hints even when OCR is noisy. The model only has to match OCR fragments to one of 5 options, so a fuzzy character-n-gram overlap between the OCR string and each option is a cheap, strong signal. It could even be used outside the VLM as a tie-breaker or ensemble feature (e.g. if one option has high normalised overlap and Gemma's top-option probability is low, switch).
- Recommended prompt framing: "Text detected by an OCR tool (may contain errors): …". Put it after the image and before the options, and only for text-type questions. This limits harm on non-text questions, where spurious OCR could mislead.
- The risk is real for a strong model: with Gemma at ~78% on text questions at 560 tokens, wrong OCR could flip correct answers. Validate locally on the train split, comparing accuracy with and without the OCR hint per budget, before submitting.

### Gaps
- I found no paper that ablates external OCR in the prompt for Gemma 3/4, Qwen2.5/3-VL or InternVL on TextVQA/ST-VQA, nor any Bangla-specific study.

## Q4. What cropping/tiling tricks improve small-text reading in VLMs, and what do they cost?

### Takeaway
Training-free zoom-in cropping on the relevant region significantly improves small-detail and text questions without hurting others. It costs one extra encoder pass and extra prefill tokens per crop. For Gemma 4, the practical version is to add a second image: a crop of the detected text region (from OCR boxes or the largest text box) at a moderate budget.

### Cited Findings
- "MLLMs Know Where to Look" (ICLR 2025): MLLMs fail on small details from perception, not localisation; they "know where to look" even when wrong. Three training-free cropping methods based on attention and gradients significantly improved accuracy on detail-sensitive benchmarks (incl. TextVQA without external OCR tokens) while keeping performance on large-object benchmarks. Tested on InstructBLIP and LLaVA-1.5. Code: github.com/saccharomycetes/mllms_know. Source: [arXiv 2502.17422](https://arxiv.org/html/2502.17422v1); [ICLR 2025 poster](https://iclr.cc/virtual/2025/poster/30449)
- ViCrop (predecessor): automatic cropping with external localisers or the MLLM's own signals boosted BLIP2-T5 zero-shot TextVQA accuracy by 32.23%. Source: [ViCrop, arXiv 2310.16033](https://arxiv.org/html/2310.16033v2)
- Gemma 3 P&S (multi-crop + base image) was introduced because text became unreadable at fixed 896² resolution. Source: [Gemma 3 Technical Report](https://arxiv.org/html/2503.19786); [HF Gemma3 docs](https://huggingface.co/docs/transformers/v4.50.0/model_doc/gemma3)

### Inferences
- Cheap pipeline for text-type questions:
  1. Run EasyOCR detection (CRAFT boxes) or just the detector.
  2. Take the union of the largest or most confident text boxes, pad them by ~15%, and crop.
  3. Send the full image at 280 plus the crop at 280–560 as two images in one prompt.

  Total visual tokens are about 560–840, similar to the current single 560 pass, but the effective resolution on the text is much higher. Bangla signboards are often a small part of a wide street scene, which is where this should pay off most.
- Attention-based cropping (as in mllms_know) needs a first forward pass plus attention extraction. On 31B NF4 over 2×T4 that roughly doubles cost, so a detector-based crop is more practical in the time budget.
- Gains reported in the papers come from weaker 2023 models (BLIP2, LLaVA-1.5). Gains on a strong variable-resolution model like Gemma 4 at 560–1120 will be smaller; validate locally.

### Gaps
- I found no published crop/zoom results for Gemma 4 or for Bangla text.
- Time-cost numbers for multi-image prompts on Gemma 4 with T4 NF4 were not found; measure locally.
