# Bangladesh-specific knowledge injection for a Bangla MCQ VLM (BanglaBERT, retrieval, RAG) and the Bangla VQA literature

Research limits: web search worked, but full-page fetches of arxiv.org, openaccess.thecvf.com and meta.wikimedia.org were blocked in this session (DNS refused). Every number below therefore comes from search-result snippets of primary pages (arXiv, ACL Anthology, CVF, Hugging Face model cards) and not from reading the full PDFs. Exact per-model tables for ChitroJera, BanglaProtha and BanglaVerse could not be retrieved; they are listed as gaps. Statements marked "Inference" are my own reasoning, not sourced facts.

Project context (from the repository's memory notes, not from web research): the final system is Gemma 4 31B NF4 zero-shot at about 4.56 s per rotated input, with 81.0–82.25% on a 400-question validation split. The user wants test inference to take about 2–3 h. Fine-tuning may use only the competition train.jsonl (2,976 rows).

## 1. BanglaBERT and other Bangla/multilingual encoders: what are they useful for here?

### Takeaway
BanglaBERT is a strong Bangla text classifier, but it is a 110M/335M text-only encoder with no image input and little stored world knowledge. Trained on about 3k questions, it is unlikely to beat or usefully rerank a 31B VLM on knowledge questions. Its realistic roles are (a) a cheap question-type gate, deciding which questions get retrieval, and (b) a weak extra feature. For retrieval itself, a multilingual retriever (multilingual-e5-large or BGE-M3) is the better choice than BanglaBERT.

### Cited Findings
- BanglaBERT (base, 110M) is an ELECTRA discriminator pretrained with Replaced Token Detection. It scores BLUB 77.09: sentiment 72.89 macro-F1, NLI 82.80 accuracy, NER 77.78 micro-F1, QA 72.63 EM / 79.34 F1. BanglaBERT-large (335M) scores 78.43 BLUB with QA 76.10 EM / 81.50 F1. Source: [HF model card](https://huggingface.co/csebuetnlp/banglabert); [GitHub](https://github.com/csebuetnlp/banglabert)
- BanglaBERT beats mBERT by 6.8 and XLM-R (base) by 4.3 BLUB points in the supervised setting. Source: [NAACL Findings 2022 paper](https://aclanthology.org/2022.findings-naacl.98)
- Licence: cc-by-nc-sa-4.0 (non-commercial, share-alike). Text must go through the authors' normalizer before tokenising for best results, so the `normalizer` package has to be bundled for offline use. Source: [HF model card](https://huggingface.co/csebuetnlp/banglabert)
- In ChitroJera, the authors' dual-encoder baselines pair image encoders (BEiT, ViT) with BanglaBERT as the text encoder. They beat other models of their scale, but prompted LLMs (GPT-4 family) performed best overall, and adding image captions significantly boosted LLM accuracy. Source: [ChitroJera arXiv 2410.14991](https://arxiv.org/abs/2410.14991v1); [Moonlight review (secondary)](https://www.themoonlight.io/review/chitrojera-a-regionally-relevant-visual-question-answering-dataset-for-bangla)
- Bangla retrieval: a BRAC University Bengali FAQ-retrieval thesis found multilingual-e5-large best overall, with BGE-M3 and multilingual-e5-large-instruct close behind. A community model card lists BGE-M3 slightly ahead of multilingual-e5-large on a Bangla aggregate (0.644 vs 0.631), but its benchmark components are unclear. Source: [BRACU thesis](https://dspace.bracu.ac.bd/bitstreams/aef74f93-ebd2-4880-8b64-dc180bbad433/download); [kazalbrur/bangla-embed-e5-small](https://huggingface.co/kazalbrur/bangla-embed-e5-small)
- On MIRACL (16 languages, Bengali included), mE5-large averages 66.5 nDCG@10. BGE-M3's dense score is reported as 71.5 on the MIRACL dev set in a citing paper, though the two figures come from different papers and may not be comparable. Source: [mGTE paper](https://arxiv.org/html/2407.19669v2); [BGE-M3 paper](https://arxiv.org/pdf/2402.03216v1)
- Kaggle LLM Science Exam (text MCQ): top solutions combined Wikipedia retrieval ("open book", faiss over a Wikipedia plaintext dump, sentence-level chunks) with ensembles of DeBERTa-v3-large MCQ heads. One published ensemble went 0.819 → 0.837 public score by mixing open-book and non-retrieval DeBERTa models. This is evidence that encoder MCQ heads can help, but there the encoders were the main model, not a reranker on top of a much stronger LLM. Source: [10th-place solution repo](https://www.github.com/Lizhecheng02/Kaggle-LLM_Science_Exam); [speakerdeck summary](https://speakerdeck.com/sugupoko/202309-kaggle-llm-science-exam-matomezi-liao)
- The project's own memory notes record that a LightGBM stacker on Gemma's own scores lowered cross-validated accuracy (project note, not web).

### Inferences
- An option reranker built on BanglaBERT and trained on about 2.4k train questions (keeping a validation split) can learn answer-format priors (option length, lexical overlap with the question) but not facts such as who designed a monument. It cannot see the image. Expect its stand-alone accuracy well below Gemma's 82%. Blending it is likely to give ≤0.5 pt or a loss, matching the failed LightGBM stacker. Low priority.
- The most useful BanglaBERT role is a **question-type classifier** (knowledge-needed vs visual): fine-tune for a few minutes on the 2,976 training questions labelled with the user's existing category tags. It runs in about 1 ms per question on a T4. It lets retrieval or longer prompts be applied only to the ~19% knowledge questions, keeping the time budget. A regex/keyword rule or multilingual-e5 kNN on question text may do as well, so compare it against those.
- sahajBERT, IndicBERT, XLM-R and LaBSE: no evidence found that they beat BanglaBERT on Bangla classification or mE5/BGE-M3 on Bangla retrieval. LaBSE is a sentence-alignment model, typically weaker at retrieval than mE5/BGE-M3. Treat these as no better than the two choices above.
- Licence note: BanglaBERT's NC licence is probably fine for a student competition but should be stated in the write-up. multilingual-e5 (MIT) and BGE-M3 (MIT) are more permissive (licences from general knowledge, not checked this session).

### Gaps
- No published result found for a BERT-style reranker stacked on a ≥30B VLM for MCQ VQA.
- Per-language MIRACL-bn scores for BGE-M3 vs mE5 were not retrievable (arXiv blocked).
- sahajBERT benchmark numbers were not searched.

## 2. Retrieval of similar training questions (kNN in-context learning) and image-similarity retrieval

### Takeaway
Choosing in-context examples by question (and image) similarity consistently beats random examples in the literature. Evidence on modern instruction-tuned VLMs is thinner, and adding image similarity over question similarity is not clearly better. The most valuable form here is probably **label lookup for near-duplicate landmarks and objects** (same monument or fish in train and test), shown to Gemma as one or two text-only examples, since each extra image is expensive.

### Cited Findings
- PICa (GPT-3, OK-VQA): in-context example selection "indeed helps" few-shot knowledge VQA. Dissimilar examples give much lower accuracy. The best selection averages question-text similarity and CLIP image similarity. Source: [Yang et al., AAAI 2022](https://arxiv.org/pdf/2109.05014)
- Frozen-LLM few-shot VQA (Flan-T5 XL): selecting examples by question or question+image similarity is significantly better than random. Example selection matters more than how visual embeddings are connected. +9.1% going from zero-shot to one-shot with good selection. Source: [A Tale of Two Approaches, 2024](https://arxiv.org/html/2403.11317v1)
- Flamingo used CLIP embeddings to retrieve similar in-context examples. A later paper notes the gains were shown only for short-answer questions. Source: [Cache-of-Thought, 2025](https://arxiv.org/pdf/2502.20587)
- SciVQA 2025 (modern MLLMs): few-shot examples improve performance, but retrieving by question vs question+image similarity makes no major difference. Source: [Coling-UniA at SciVQA 2025](https://arxiv.org/html/2507.02357)

### Inferences
- Cost and implementation: precompute SigLIP/CLIP image embeddings and mE5 question embeddings for the 2,976 training items, plus the test items. That takes a few minutes on a T4, and cosine search is under 1 ms. The real cost is the extra prompt to Gemma. A text-only example (question + 5 options + answer, about 100–200 Bangla tokens) adds modest prefill. A second image adds a full image token block (hundreds of tokens) and could raise the ~4.5 s per input substantially. Prefer text-only examples, or include the neighbour's image only when image similarity is very high (likely the same landmark).
- Best use is a high-precision "same entity" signal: if a test image's SigLIP neighbour in train has cosine > ~0.9 and the question asks the same thing (for example the architect of the same building), adding "a similar training question: Q / options / answer" as context should fix many knowledge errors. Using training labels as context is legitimate supervised use of competition data, not hardcoding, provided it is automatic and documented. Measure how often test or validation images have such neighbours before building it. If overlap is low, gains will be small.
- Avoid leakage during validation: kNN must retrieve only from the training fold, never from the validation question itself.

### Gaps
- No published result for kNN-ICL with Gemma-family VLMs or with Bangla MCQ found.
- Gemma 4's per-image token count and T4 prefill cost per extra image were not verified; measure them.

## 3. Offline RAG from Bangla/English Wikipedia: build, cost, and evidence for knowledge-heavy VQA

### Takeaway
RAG gives large gains on encyclopedic VQA benchmarks (InfoSeek roughly 20% → 40–50% for a 7B VLM) and measurable gains on cultural QA (up to +3.6 pt on low-resource languages, state-of-the-art on IndoCulture with local Wikipedia). It is the most principled way to close the 58–69% knowledge-category gap. The catch is retrieval quality: Encyclopedic-VQA shows a 48.8% vs 87.0% gap between automatic and oracle retrieval. With a 31B model that already knows much, expect gains only on the ~19% knowledge slice, and only if retrieval hits the right article.

### Cited Findings
- Encyclopedic-VQA: an oracle retriever reaches 87.0% on single-hop questions, while an automatic retrieval-augmented prototype reaches 48.8%. Retrieval quality is the bottleneck. Source: [Encyclopedic VQA, ICCV 2023](https://arxiv.org/pdf/2306.09224)
- InfoSeek: zero-shot Qwen2.5-VL-7B is about 20%, rising to about 40% with retrieval-augmented methods (for example mKG-RAG). ReAG (CVPR 2026, Qwen2.5-VL-7B) reaches 52.5 E-VQA and 49.2 InfoSeek. Source: [RMCD 2602.06050](https://arxiv.org/pdf/2602.06050); [ReAG, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Compagnoni_ReAG_Reasoning-Augmented_Generation_for_Knowledge-based_Visual_Question_Answering_CVPR_2026_paper.pdf)
- A-OKVQA: the generative-retrieval method ReAuSE gains 4.9–9.6% over similar-scale baselines. Source: [ReAuSE, AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/34653/36808)
- Retriever choice moves InfoSeek accuracy by about 2 pt (49.1 vs 50.9). Source: [PMSR 2509.00798](https://arxiv.org/html/2509.00798)
- Cultural QA: adding Indonesian Wikipedia to a domain corpus set a new state-of-the-art on IndoCulture. RAG over Hakka Wikipedia beat no-retrieval. CORAL gives up to +3.58 pt on low-resource languages. Source: [IndoSoSci 2601.12921](https://arxiv.org/html/2601.12921v1); [CORAL 2604.25676](https://arxiv.org/pdf/2604.25676)
- Cross-lingual RAG: systems prefer retrieving documents in the query language, and low-resource languages show high variability in citation behaviour. Source: [BordIRlines 2410.01171](https://arxiv.org/pdf/2410.01171)
- Wikimedia dumps are produced monthly and are "not backups, not consistent, not complete". Source: [Wikimedia Data dumps](https://meta.wikimedia.org/wiki/Data_dumps)
- Kaggle LLM Science Exam precedent: offline faiss over a full Wikipedia plaintext dump, chunked into sentences, worked inside Kaggle notebook limits. A GPU retrieval variant cut retrieval time from 10m20s to 3m20s. Source: [10th-place repo](https://www.github.com/Lizhecheng02/Kaggle-LLM_Science_Exam)

### Inferences (build plan and costs; estimates, not measured)
- Corpus: bnwiki pages-articles dump, about 150k+ articles (article count not verified this session; check dumps.wikimedia.org/bnwiki). Optionally add enwiki articles in Bangladesh categories (districts, upazilas, monuments, universities, fish/flora of Bangladesh). Extract with WikiExtractor in notebook 00 (internet on). Keep only the lead plus infobox fields, which hold "architect", "established", "district" and "scientific name". Chunk into about 100–200-word passages, giving roughly 0.3–1M passages.
- Index: BM25 (rank_bm25/pyserini, CPU) plus dense multilingual-e5-base/large or BGE-M3 in a faiss flat index. Embedding about 0.5M passages with an e5-base model on a T4 is on the order of tens of minutes, and should be precomputed in notebook 00 and saved as a Kaggle dataset. Query-time retrieval is milliseconds. Disk: about 0.5M × 768 fp16 ≈ 0.8 GB.
- Query construction: question text plus the 5 options (the options name the candidate entities). A hybrid BM25+dense search over Bangla entity names works better than dense alone for proper nouns. Option-specific retrieval (a query per option) gives evidence per candidate.
- Injection: only for questions the gate classifies as knowledge-needed. Pass the top 2–3 passages (about 300–600 tokens) in the prompt. Extra prefill on a 31B NF4 model on a T4 may add roughly 0.5–2 s per input; measure it. At 19% of questions this is a small share of total time.
- Risk: wrong passages can mislead a model that already answers correctly. Gate also on Gemma's own confidence (apply RAG, or a second RAG pass, only where the margin between the top-2 option log-probabilities is small). Validate on the 400-question split plus the per-category breakdown before adopting it.
- Budget check: 10k test questions × 2 rotations × 4.56 s ≈ 25 h, far beyond 12 h. Even 4k × 2 ≈ 10 h. The user's 2–3 h target therefore already constrains rotations, and any knowledge augmentation must be gated to a subset.
- Licence and rules: Wikipedia text is CC BY-SA 4.0 (attribution + share-alike; from general knowledge). Using it as a retrieval corpus at inference is "external data". Kaggle allows or forbids external data per competition, and attaching disallowed data can deactivate submission (secondhand source). Check this competition's rules and/or ask on its forum, and document the corpus, its dump date and its licence. This also fits the memory note's training-data rule, since it is context only, not training. Do not build the corpus from the test questions' answers (for example scraping pages for test entities and writing answers in), which would look like hardcoding. Build it generically from the full dump or whole categories. Source: [Kaggle rule summary (secondhand)](https://huggingface.co/datasets/VenkatManda/KaggleQuestions); [DrivenData permissive-licence example](https://community.drivendata.org/t/external-data-clarification/2003)

### Gaps
- Exact bnwiki article count and dump size for 2026 (meta.wikimedia.org blocked).
- No published RAG result specifically for Bangla VQA or for Gemma 4.
- Gemma 4 31B NF4 prefill throughput on T4 for long prompts has not been measured.
- This competition's actual external-data rule has not been seen.

## 4. Bangla VQA datasets and papers

### Takeaway
Bangla VQA has moved from translated or open-ended datasets (Rafi 2022, BVQA, Bangla-Bayanno) to culturally grounded MCQ benchmarks (ChitroJera 2024, BanglaProtha WACV 2026, BanglaVerse EMNLP Findings 2026). The consistent finding is that **missing cultural knowledge, not visual grounding, is the main bottleneck**. Open models score about 40–55% on cultural MCQ, and fine-tuning helps more than prompting. CoT adds about 3 pt. This matches the user's observation that Gemma's knowledge categories trail its average.

### Cited Findings
- **Rafi et al. 2022**: the earliest human-annotated Bengali VQA, built on VQA v2.0 images with a top-down attention model. Source: [Bangla-Bayanno related work](https://arxiv.org/pdf/2508.19887)
- **BVQA (Bhuyan et al., IEEE Access 2025)**: about 17,800 open-ended QA pairs from about 3,500 human-captioned images, generated with LLM in-context learning. Proposes the MCRAN model. Code at eftekhar-hossain/Bengali-VQA. Source: [Athabasca listing](https://pure.athabascau.ca/en/publications/bvqa-connecting-language-and-vision-through-multimodal-attention-/)
- **Bangla-Bayanno (arXiv 2508.19887, 2025)**: 52,650 QA pairs over 4,750+ images. Answer types are nominal, quantitative and yes/no. Built by translation with LLM-assisted refinement. Source: [arXiv](https://arxiv.org/abs/2508.19887v1)
- **ChitroJera (Barua et al., arXiv 2410.14991; ECML PKDD 2025)**: about 15k samples. Images and captions come from Bangla sources (BanglaLekhaImageCaptions, Bornon, BNATURE). Questions were generated by GPT-4 Turbo from captions, which later work criticises as limiting authenticity. Baselines are text encoders, image encoders, multimodal models and dual-encoders (BEiT/ViT + BanglaBERT). Prompted LLMs did best, and captions helped LLMs. Exact-match accuracy is noted as harsh because of Bangla suffixes. Code at github.com/farhanishmam/ChitroJera. Source: [arXiv](https://arxiv.org/abs/2410.14991v1); [ECML PKDD listing](https://mlanthology.org/ecmlpkdd/2025/barua2025ecmlpkdd-chitrojera)
- **BanglaProtha (Fahim et al., WACV 2026, pp. 1159–1169)**: native Bengali cultural questions with semantically similar MCQ options over nine cultural aspects, about 8,034 items. Open-source models average about 40%. Fine-tuning gave a substantial bump over prompting strategies. Adapter fine-tuning beat applying L-LoRA alone. Code at farhanishmam/BanglaProtha. Source: [CVF open access](https://openaccess.thecvf.com/content/WACV2026/html/Fahim_BanglaProtha_Evaluating_Vision_Language_Models_in_Underrepresented_Long-tail_Cultural_Contexts_WACV_2026_paper.html); [author PDF](https://moshiiur.github.io/assets/pdf/WACV_26__BanglaProtha.pdf)
- **BanglaVerse (arXiv 2603.21165; EMNLP 2026 Findings)**: 1,152 manually curated images across nine domains, VQA plus captioning, extended to four languages and five Bangla dialects (about 32.3k artifacts). Main finding: the bottleneck is missing cultural knowledge rather than visual grounding, and dialects degrade performance. Zero-shot VQA averages 55.34%, and CoT raises it to 58.36%. Repo at faiyazabdullah/BanglaVerse. Source: [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.2129/); [arXiv](https://arxiv.org/html/2603.21165v1)
- Other 2025–2026 Bangla multimodal sets surfaced but are off-target: a Bangla medical VQA benchmark (arXiv 2605.18111), BanglaMemeEvidence (2607.03981) and BanglaMemeX (2609.08029). Source: [arXiv 2605.18111](https://arxiv.org/pdf/2605.18111); [BanglaMemeX](https://arxiv.org/pdf/2609.08029)
- Curated list of cultural VLM benchmarks: [awesome-cultural-vlm](https://github.com/buraksatar/awesome-cultural-vlm)

### Inferences
- The competition data (image + Bangla question + 5 Bangla options) looks closest in format to BanglaProtha and BanglaVerse. Their "fine-tuning beats prompting" and "knowledge is the bottleneck" results support either (a) LoRA on Gemma using competition data, or (b) retrieval. Under the 2–3 h budget and the current zero-shot design, gated retrieval is cheaper to try than LoRA on a 31B model on T4s.
- These datasets cannot be used for training under the user's rule (competition data only). Their per-category error analyses can still guide which categories to target.

### Gaps
- Per-model accuracy tables (GPT-4o, Gemini, Qwen-VL, LLaVA, Gemma) for ChitroJera, BanglaProtha and BanglaVerse could not be read (arXiv and CVF fetches blocked).
- No Bangla VQA paper found that evaluates Gemma 3/4 or tests RAG.

## 5. Culturally specific VQA/QA (CVQA, BLEnD): how much do retrieval or fine-tuning close the gap?

### Takeaway
Cultural benchmarks show large gaps for under-represented cultures (open MLLMs ≤50% on CVQA; up to a 57-point culture gap for GPT-4 on BLEnD). The evidence that fine-tuning (BanglaProtha) and retrieval (IndoCulture, CORAL) close part of the gap is real but modest in absolute terms: single-digit points on cultural QA. Huge RAG gains appear only on encyclopedic, entity-lookup benchmarks. The Bangladesh fact questions here (architect, founding year, district, scientific name) are entity-lookup style, which favours RAG if retrieval finds the entity.

### Cited Findings
- CVQA (NeurIPS 2024): 9k questions, 28 countries, 26 languages, 39 country–language pairs. Open MLLMs mostly score ≤50%. Source: [CVQA arXiv](https://arxiv.org/html/2406.05967v2); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1568882ba1a50316e87852542523739c-Abstract.html)
- The CVQA India–Bengali subset holds 143 questions per split in one analysis. On the aggregated CVQA India subsets, Qwen2.5-VL-7B scores about 0.62–0.68, with Pangea-7B and LLaVA-1.6 around 0.50 median. Source: [Culture-sensitive neurons 2510.24942](https://arxiv.org/html/2510.24942)
- BanglaVerse lists CVQA with 286 Bengali items in its comparison table. Source: [BanglaVerse](https://arxiv.org/html/2603.21165v2)
- BLEnD: 52.6k QA pairs, 16 countries/regions, 13 languages, short-answer and MCQ. GPT-4 shows up to a 57.34% gap between well- and poorly-represented cultures. For low-resource languages, models do better when asked in English than in the local language. Source: [BLEnD, NeurIPS 2024](https://arxiv.org/abs/2406.09948v1)
- A small-model BLEnD system using a Wikipedia-derived cultural knowledge base argues that small models lack the parametric knowledge and benefit from external evidence. Source: [arXiv 2603.01910](https://arxiv.org/pdf/2603.01910)
- Translating cultural facts into the prompt's language changed results more than expected. Source: [CEUR-WS Vol-4283 paper 107](https://ceur-ws.org/Vol-4283/paper107.pdf)

### Inferences
- The BLEnD finding (English helps for low-resource languages) suggests a cheap prompt experiment: add an English gloss or translation of the question, or retrieve English Wikipedia passages, for knowledge questions. Gemma's English knowledge of Bangladeshi entities is likely richer than its Bangla knowledge. This needs a Bangla→English step (Gemma itself, at extra cost) or English-language retrieval keyed on transliterated entity names.
- Realistic expectation for this project (estimate): gated RAG plus kNN-label context might lift the knowledge categories from 58–69% by several points. On a 19% slice, that is roughly +0.5 to +2 pt overall. It is worth trying only if validated per category on the 400-question split, and only if gating keeps total runtime within the 2–3 h target.

### Gaps
- Whether BLEnD includes Bangladesh/Bengali was not confirmed by search. From memory it covers Assam (Assamese) rather than Bangladesh; unverified.
- No study found that measures RAG or fine-tuning gains specifically on CVQA-Bengali.
