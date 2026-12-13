# Gemma 4 on Kaggle 2×T4: inference speed and QLoRA fine-tuning (research as of 2026-12-07)

Research limits: in this session only search snippets and github.com were fetchable. unsloth.ai, discuss.vllm.ai, dev.to and llamaperf.com did not resolve, so the claims from those sites come from search-result summaries, not full pages, and are marked "(snippet)". No claim below was verified on a T4 by me. The 15-call research budget was used up.

## Q1. How to make Gemma 4 31B inference several times faster on 2×T4 without losing accuracy

### Takeaway
The current setup takes 4.56 s for about 750 tokens on one T4 at a time. That is roughly 165 prefill tok/s. A compute estimate puts the floor for a dense 31B on one T4 at around 2 s per pass. So swapping the engine (llama.cpp or vLLM) can probably give at most about 1.5–2.5× on prefill. It cannot give "several times". Larger speedups need structural changes: (1) run both GPUs at once, either with two model replicas or with true pipeline micro-batching; (2) score all 5 options in one forward pass and do not run per-permutation passes; (3) cut visual or prompt tokens; or (4) switch to the 26B-A4B MoE, which uses about 4B active parameters per token. vLLM does not currently run Gemma 4 on Turing.

### Cited Findings
- **vLLM on Turing is blocked for Gemma 4.** vLLM issue #38918 is mirrored on the vLLM forum. It reports an `OutOfResources: shared memory (98304 > 65536)` failure on SM75 (2× Quadro RTX 6000, vLLM 0.26.0, `google/gemma-4-31B-it-qat-w4a16-ct`). The cause is the global attention layers with head_dim=512. Upgrading did not fix it as of v0.30.0rc1. A fix PR (#39018) was referenced, but whether it merged is unconfirmed (snippet, Sept 2026). Source: [vLLM forum](https://discuss.vllm.ai/t/title-outofresources-shared-memory-98304-65536-on-turing-sm75-global-attention-layers-with-head-dim-512/2990)
- vLLM forces the TRITON_ATTN backend for Gemma 4 because Gemma 4 mixes head dims (256 sliding / 512 global). A separate report says this makes generation much slower even on an RTX 4090. Source: [vLLM issue #38887](https://github.com/vllm-project/vllm/issues/38887)
- vLLM's general minimum is compute capability 7.0, so T4 qualifies. T4 has no bf16, so dtype must be set to float16 explicitly (third-party guide, snippet). Source: [markaicode vLLM T4 guide](https://markaicode.com/benchmarks/cuda-production-benchmark-latency/)
- **llama.cpp supports Gemma 4 vision.** PR #21309 ("gemma 4 (vision + moe, no audio)") merged on 2026-04-02. Builds older than about b8635 fail with unknown architecture. The 31B and 26B-A4B GGUFs load with `--mmproj`. Source: [llama.cpp PR #21309](https://github.com/ggml-org/llama.cpp/pull/21309); [multimodal docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- Gemma 4 31B Q8_0 on llama.cpp with 2× RTX 3090 and layer split ran prefill at about 800–900 tok/s and decode at 23–24 tok/s. A segfault on prompts of 5,500+ tokens (std::regex stack overflow in the tokenizer) was fixed in PR #21406 on 2026-04-04. Source: [llama.cpp issue #21401](https://github.com/ggml-org/llama.cpp/issues/21401)
- Another 31B Q8_0 llama.cpp baseline reports a prompt eval of 1,176 tok/s (hardware not stated in the snippet). Source: [llama.cpp PR #23398 (Gemma4 MTP)](https://github.com/ggml-org/llama.cpp/pull/23398)
- **T4 reference:** a community llama-bench scoreboard has the Tesla T4 at pp512 = 1219 ± 4 tok/s and tg = 46.4 tok/s for Llama-2 7B Q4_0 without flash attention. Source: [knightli llama.cpp GPU scoreboard (2026-04-23)](https://knightli.com/en/2026/04/23/llama-cpp-gpu-benchmark-cuda-rocm-vulkan-scoreboard/)
- A T4 article on an unspecified Gemma 4 size (likely a small E-variant) reports 1270 tok/s prompt speed with default settings, 1060 with an "SM count and matrix fix", and 81 with `-ub 1` (snippet; model size unknown). Keep the default large ubatch. Source: [DEV Community: "One Word, Two GPUs"](https://dev.to/gde/one-word-two-gpus-why-gemma-4-answers-the-same-question-differently-on-a-laptop-and-a-tesla-t4-1dj2)
- The same article's title indicates Gemma 4 can give **different answers on T4 than on a laptop GPU** for the same question (numerical/precision differences). This is relevant if validation accuracy was measured on other hardware. Source: [Medium mirror](https://xbill999.medium.com/one-word-two-gpus-why-gemma-4-answers-the-same-question-differently-on-a-laptop-and-a-tesla-t4-0e6f0f55620c)
- Multi-GPU in llama.cpp with Gemma 4: one user ran `--split-mode tensor`. The MTP PR notes multi-GPU needs `-sm layer` plus `--spec-draft-device`. No `-sm row` reports for Gemma 4 were found (snippet). Source: [llama.cpp PR #23398](https://github.com/ggml-org/llama.cpp/pull/23398)
- **bitsandbytes 4-bit:** bnb 0.40.0 added batch-size-1 4-bit inference kernels with a projected about 2.2× speedup over fp16 for **decode** on T4-class GPUs. Prefill (the large-matmul path) dequantizes weights and runs fp16 GEMM. Source: [bitsandbytes 0.40.0 release](https://github.com/TimDettmers/bitsandbytes/releases/tag/0.40.0)
- A weight-only 4-bit study found that 4-bit weight-only quantization reduces prefill speed by about 10% and raises decode speed by 40–60%. Prefill is compute-bound. Source: [arXiv 2604.02556](https://arxiv.org/pdf/2604.02556v1)
- No direct T4 benchmark of bnb NF4 against GGUF Q4 prefill for a ~30B model was found (see Gaps).

### Inferences
- **Compute floor.** Prefill FLOPs are about 2 × 31e9 × 750 ≈ 46 TFLOP. T4's fp16 tensor-core peak is 65 TFLOPS, but realistic sustained throughput is about 20–30 TFLOPS at a 70 W cap with clock throttling. That gives roughly 1.5–2.5 s per question on one GPU. The current 4.56 s is therefore about 2–3× off the floor. Scaling the T4 7B Q4_0 figure (1219 tok/s) by about 4.4× parameters suggests llama.cpp 31B Q4 prefill of roughly 250–300 tok/s on one T4, or about 2.5–3 s per 750-token prompt plus mmproj encoding. That is a ~1.5× gain, not "several times". This is an extrapolation, not a measurement.
- **Biggest free win: use both GPUs concurrently.** The 4-bit 31B is about 17–19 GB, so it does not fit one 16 GB T4. A replica per GPU is therefore not possible for 31B. Options:
  - (a) True pipeline parallelism. Split layers across GPU0/GPU1 and stream question i+1 into GPU0 while GPU1 finishes question i. Use two CUDA streams/threads, or llama.cpp's pipeline-parallel mode with `-np 2` parallel sequences and continuous batching, which overlaps micro-batches across devices. In theory this is close to 2× throughput.
  - (b) Batch 2–4 prompts per forward pass in Transformers. Prefill is already compute-bound at 750 tokens, so batching gives little extra on prefill, but it amortizes kernel-launch and Python overhead.
  - (c) With the 26B-A4B MoE at Q4 (~15–16 GB with mmproj), one replica per GPU may just barely fit (tight; unverified).
- **Prompt-structure wins.** Score all 5 options from one forward pass by reading logits of the letters A–E at the answer position. If permutation/debias passes are used, share the image + question prefix in a KV cache and re-run only the option-list suffix. llama.cpp server does this automatically with `cache_prompt` and slot prefix reuse. In HF, use `past_key_values` copies. If the image is placed first, the 560 visual tokens plus question (~70–80% of the prompt) are computed once, so each extra permutation costs only about 150–200 tokens.
- **Visual tokens.** Gemma 4 supports configurable image token budgets (the current pipeline uses 560). The earlier time controller lowered detail and lost accuracy (0.80→0.71). A fixed mid budget is better than an adaptive drop: run validation at 280 vs 560 vs 1120 to find the knee.
- torch.compile on Turing with bnb 4-bit is unlikely to help much: bnb ops graph-break, and the time goes to fp16 GEMMs that are already cuBLAS. SDPA on T4 uses the mem-efficient/math kernel, since FA2 is unavailable. Neither fix was found documented for T4.
- ExLlamaV2 supports Turing in general, but no Gemma 4 (head_dim 512 + vision) support in ExLlamaV2/V3 was found. ExLlamaV3 is known to target Ampere+. Treat both as unavailable.
- **Recommended path, by probability of success:**
  1. Stay on HF, add a 2-stage pipeline overlap plus single-pass 5-letter scoring plus prefix KV reuse.
  2. Benchmark the patched llama.cpp build with the 31B QAT Q4_0 GGUF + mmproj F16, `-ngl 99 -sm layer -np 2 -ub 512`, measuring pp tok/s and validation accuracy, because GGUF Q4 vs NF4 can shift logits.
  3. Evaluate 26B-A4B as a speed fallback.

### Gaps
- No measured llama.cpp pp512 for any ~30B model on T4 (single or dual) was found. The Gemma 4 mmproj image-encode time on T4 is also unknown.
- No measured bnb-NF4 vs GGUF prefill comparison on T4 was found.
- The merge status of the vLLM PR #39018 Turing fix is unconfirmed. Even if merged, vLLM has no Turing-friendly 4-bit path verified for Gemma 4 vision (the QAT w4a16 checkpoint failed above).
- No direct evidence on whether `-sm row` or tensor split works for Gemma 4 on T4.

## Q2. Gemma 4 26B-A4B MoE vs 31B dense: accuracy, speed, fit on 2×T4

### Takeaway
26B-A4B scores about 3 points lower on MMMU-Pro (73.8 vs 76.9; one Google table says 69.1, which conflicts). With about 4B active parameters, its per-token compute is roughly 6–7× lower, so prefill should be several times faster. At 4-bit it is about 14–16 GB and fits 2×T4 easily, possibly one per GPU.

### Cited Findings
- MMMU-Pro: 31B = 76.9%. 26B-A4B = 73.8% in most sources, but one Google model-card table gives 69.1% (conflict). Source: [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4); [Raschka release notes](https://sebastianraschka.com/blog/2026/gemma-4-release-notes.html); [Gemma 4 technical report](https://huggingface.co/papers/2607.02770.md)
- llama.cpp supports the 26B-A4B with vision (MoE + vision added in PR #21309). One user reported OCR freezing/crashing with the 26B-A4B mmproj F16 in llama-server. Source: [PR #21309](https://github.com/ggml-org/llama.cpp/pull/21309); [issue #21497](https://github.com/ggml-org/llama.cpp/issues/21497)

### Inferences
- A 3-point MMMU-Pro gap may translate to a similar or larger gap on Bangla MCQ, since multilingual knowledge tends to scale with total parameters. Validate before switching. It is a good candidate for ensembling: run the MoE on all questions fast, and the 31B only on low-margin questions (a confidence-gated cascade). This could give near-31B accuracy at a fraction of the time.
- The HF Transformers + bnb MoE path is often slow, because expert loops are not fused. llama.cpp's MoE kernels are better optimized, so the MoE speed advantage is more likely to materialize in llama.cpp (unverified on T4).

### Gaps
- No T4 speed measurements for 26B-A4B were found. No Bangla-specific benchmark comparison between the two was found.

## Q3. QLoRA fine-tuning Gemma 4 (31B / 26B-A4B / 12B / E4B) on ~3k examples on Kaggle 2×T4

### Takeaway
Unsloth officially supports Gemma 4 vision fine-tuning, including 31B. It publishes a **Gemma-4-31B Kaggle notebook**. 31B QLoRA needs about 22 GB at 2k sequence length per Unsloth and Google. On 2×T4 that requires splitting the model across both GPUs (device_map / model parallel), which Unsloth's single-GPU-oriented path may not support. Budget it as risky. E4B (10 GB) and 12B fit a single T4 comfortably. 26B-A4B LoRA needs >40 GB and MoE QLoRA is reportedly not recommended. Small-data LoRA on VLM MCQ has produced large gains in papers (e.g. +20–30 points), but those started from weak zero-shot baselines. From an 80% zero-shot 31B, expect small gains and real overfitting risk.

### Cited Findings
- Unsloth supports Gemma 4 E2B, E4B, 26B-A4B and 31B for text/vision/audio/RL fine-tuning. It claims about 1.5× faster training and about 60% less VRAM than FA2 setups. Loss of 13–15 on E2B/E4B is called "normal" (snippet). Source: [Unsloth Gemma 4 fine-tuning guide](https://unsloth.ai/docs/models/gemma-4/train)
- Unsloth recommends loading with `FastVisionModel` and initially keeping `finetune_vision_layers=False`. E2B needs about 8 GB and E4B about 10 GB VRAM. The Chinese page recommends E4B QLoRA over E2B LoRA (snippet). Source: [Unsloth guide (de)](https://unsloth.ai/docs/de/modelle/gemma-4/train); [Unsloth guide (zh)](https://unsloth.ai/docs/zh/mo-xing/gemma-4/train)
- 31B QLoRA needs about 22 GB (Unsloth). Google's guide gives a similar figure, measured at 2,048-token sequences. 26B-A4B LoRA needs >40 GB. A secondary article quotes "MoE QLoRA not recommended" (unverified in primary docs). Source: [Unsloth guide](https://unsloth.ai/docs/models/gemma-4/train); [pasqualepillitteri summary](https://pasqualepillitteri.it/en/news/37639/gemma-4-fine-tuning-vram-google-guide)
- A community guide says 31B QLoRA runs on a 24 GB RTX 4090 at batch 1–2 with gradient checkpointing. Source: [botmonster guide](https://botmonster.com/ai/gemma-4-fine-tuning-unsloth-domain-specific-single-gpu/)
- Unsloth lists a free **"Gemma-4-31B (Kaggle)"** notebook at kaggle.com/code/danielhanchen/gemma4-31b-unsloth. Source notebooks are in github.com/unslothai/notebooks (`nb/`). The contents were not inspected. It may be text-only, and it may rely on Kaggle's 2×T4 split. Source: [Unsloth notebooks page](https://unsloth.ai/docs/get-started/unsloth-notebooks)
- Google's official "Fine-Tune Gemma for Vision Tasks using HF Transformers and QLoRA" guide (TRL SFTTrainer) has a Kaggle run option. It uses google/gemma-4-E2B as the example. Source: [Google AI guide](https://ai.google.dev/gemma/docs/core/huggingface_vision_finetune_qlora)
- NVIDIA NeMo AutoModel has an image-text-to-text fine-tuning recipe for Gemma-4-E4B-it. Source: [NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/gemma-4)
- Unsloth issue: bf16 CUBLAS errors on Blackwell. This shows dtype-specific bugs exist. On T4, training must use fp16 with loss scaling; no T4-specific Gemma 4 report was found. Source: [unsloth issue #5154](https://github.com/unslothai/unsloth/issues/5154)
- **Reported gains from small-data VLM MCQ fine-tunes:**
  - SciVQA (multiple-choice science VQA): LoRA lifted Qwen 7B from about 0.60 to 0.81 and Qwen 32B from about 0.52 to 0.84. Results were sensitive to model size and hyperparameters. Source: [arXiv 2506.06600](https://arxiv.org/pdf/2506.06600v2)
  - LoRA adapters gave Qwen-VL +45.2 / +24.5 / +62.2 % on three domain tasks. Source: [arXiv 2411.00915](https://arxiv.org/pdf/2411.00915)
  - An ImageCLEF 2026 exam-MCQ entry: GRPO raised test accuracy 0.73 → 0.78, and strict letter-only prompting beat verbose explanation. Source: [CEUR-WS Vol-4283 paper](https://ceur-ws.org/Vol-4283/paper272.pdf)
  - A multilingual VQA paper trained on 1,908 VQA pairs with a frozen vision encoder; r=64 was judged too costly on the larger set. Source: [arXiv 2611.16500 (EvenVLM)](https://arxiv.org/pdf/2611.16500)
- The search found no source that measured overfitting curves or forgetting from small-data VLM LoRA.

### Inferences
- **Fit on 2×T4 (32 GB total):** 31B NF4 weights are about 17–18 GB, plus LoRA states, plus activations for ~750-token sequences with gradient checkpointing. That should fit across two T4s (~22 GB at 2k tokens; less at 750). It needs naive model parallelism (device_map="auto"), so only one GPU is busy at a time. Throughput estimate: forward + backward is about 3× forward FLOPs, so about 6–8 s per example on T4. 3k examples ≈ 5–7 h per epoch. That fits one Kaggle 12 h session for 1 epoch only, with no time for validation sweeps. This is a FLOP extrapolation, not a measurement.
- **E4B / 12B:** these fit one T4 each. You could train with DDP on both GPUs, or run two hyperparameter configs in parallel. Each epoch is about 1 h or less. But they start far below 31B zero-shot accuracy (80–82%), and a fine-tuned E4B is unlikely to surpass a zero-shot 31B on knowledge-heavy Bangla MCQ.
- **Recommended hyperparameters** (common Unsloth/QLoRA defaults; the Unsloth page could not be opened to confirm exact numbers): r=16, alpha=16–32, dropout 0, LR 1e-4 to 2e-4 (lower, ~5e-5 to 1e-4, for 31B), 1–2 epochs, cosine schedule, vision layers frozen. Train on the answer-letter token only (completion-only loss) to match next-token letter scoring.
- **Risk assessment:** with only ~3k questions and a strong 80% baseline, the expected gain is a few points at best. It could be negative from overfitting or format drift. Hold out ~500 questions and compare against zero-shot. Cheaper alternatives with similar expected value: few-shot prompting is costly at 750 tokens per example; calibration/debiasing of the letter prior, such as subtracting the per-letter logit bias estimated on validation, is nearly free.
- Training must be fp16 with GradScaler on T4. Gemma models have a history of fp16 activation overflow, so watch for inf/NaN losses.

### Gaps
- The contents of the Unsloth 31B Kaggle notebook (vision or text, single or dual GPU, time per step) could not be verified because unsloth.ai and kaggle.com were not fetchable.
- No measured Gemma 4 time per epoch on T4 was found.
- No reported results exist for fine-tuning Gemma 4 on Bangla or any low-resource-language VQA.

## Q4. Kaggle practicalities: CUDA 13, building llama.cpp, output limits, offline wheels

### Takeaway
The `CUDA::cuda_driver` CMake failure is a known stub/soname problem. The usual fix is to point CMake at the toolkit's `lib64/stubs/libcuda.so`, or to create a `libcuda.so.1` symlink to it. Use a llama.cpp build after 2026-04-04 that includes Gemma 4 vision (PR #21309) and the long-prompt segfault fix (#21406). Build in a separate notebook and ship binaries + GGUFs as a Kaggle dataset/model for offline use.

### Cited Findings
- CMake's `CUDA::cuda_driver` resolves to the toolkit stub `libcuda.so`, while binaries need `libcuda.so.1` from the driver. In environments without the driver at build time, linking fails or leaves unresolved references (`cuMemCreate` etc.). Source: [CMake discourse thread](https://discourse.cmake.org/t/linking-against-cuda-cuda-driver-not-working-right-with-libcuda-stub-wants-libcuda-so-1-not-libcuda-so/7455); [CMake issue #25536](https://gitlab.kitware.com/cmake/cmake/-/issues/25536)
- An AUR llama.cpp-cuda build links explicitly against `/opt/cuda/targets/x86_64-linux/lib/stubs/libcuda.so`. Source: [AUR llama.cpp-cuda](https://aur.archlinux.org/packages/llama.cpp-cuda?O=40)
- Relevant llama.cpp fixes: Gemma 4 vision+MoE (PR #21309, 2026-04-02), long-prompt tokenizer segfault (PR #21406, 2026-04-04). Source: [PR #21309](https://github.com/ggml-org/llama.cpp/pull/21309); [issue #21401](https://github.com/ggml-org/llama.cpp/issues/21401)
- Unsloth publishes `unsloth/gemma-4-31B-it-GGUF` and `unsloth/gemma-4-31B-it-qat-GGUF` (the latter has an MTP draft folder for speculative decoding). Source: [HF unsloth/gemma-4-31B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-qat-GGUF/tree/main); [HF unsloth/gemma-4-31B-it-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF)

### Inferences
- **Build recipe to try** (inferred, not tested on Kaggle):
  ```
  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DCUDA_cuda_driver_LIBRARY=$CUDA_HOME/lib64/stubs/libcuda.so
  ```
  Clear the CMake cache first. At runtime, the real driver `libcuda.so.1` is present on GPU Kaggle sessions. Building with `-DCMAKE_CUDA_ARCHITECTURES=75` only also shortens compile time.
- **MTP / speculative decoding helps decode only, not prefill.** Next-token letter scoring needs a single decode step, so MTP is irrelevant here.
- Package the compiled `build/bin` plus `.so` files, and the GGUF + mmproj, as a Kaggle Dataset. The Q4 31B GGUF is about 17–19 GB, so check it against the ~20 GB per-notebook output limit. Uploading as a Kaggle Model or Dataset directly avoids the notebook-output cap.

### Gaps
- No primary source was found on the exact Kaggle 2026 image CUDA version (13.x) or current notebook output and dataset size limits. kaggle.com was not reachable in this session.
- No report was found of a successful llama.cpp CUDA build on the Kaggle CUDA 13 image specifically.
