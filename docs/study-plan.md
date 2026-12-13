# LLM Architecture and Training — Study Plan

Initial handoff from the ChatGPT learning discussion, December 2026. Companion reference: [llm-training-architecture.html](llm-training-architecture.html).

## Objective and workflow

Build a bottom-up understanding of modern language models through mathematics, diagrams, readable Python/PyTorch implementations, small experiments, and tests. Keep theory and implementation together. The HTML is the consolidated illustrated reference; this Markdown file is the concise working roadmap. Use Git history rather than numbered copies of the HTML. Update both as appropriate after each study milestone.

The existing README describes an encoder-decoder Transformer (source and target sequences, encoder self-attention, causal decoder self-attention, and decoder cross-attention). The current HTML focuses on a decoder-only LLM. The source has not yet been comprehensively audited, and the tests have not yet been run during this handoff. Treat README feature claims as a starting point, not validation.

## Progress at handoff

| Topic | Theory / documentation | Implementation / validation |
|---|---|---|
| Training pipeline: pre-training, SFT, reward model, RL post-training | Covered at overview level | Not audited |
| Tokenization, batch dimensions, embeddings | Covered; V3 adds English sentences | Next runnable example |
| Transformer blocks, causal attention, residuals, normalization | Covered | Map existing source; compare encoder-decoder with decoder-only |
| Q/K/V, attention scores, softmax, multi-head attention | Covered, including toy calculation | Verify with small numerical tests |
| RoPE, GQA/MQA/MLA, FFN/MoE | Covered at architectural level | Inspect existing support; don't assume all are implemented |
| Parameter scale, total vs active parameters, openness | Covered with representative models | Optional parameter counting experiment |
| Corpus preparation, multilingual tokenization | Covered at overview level | Tokenizer/data pipeline experiments pending |
| Continuous/discrete multimodal input and gradient flow | Covered at overview level | Experiments pending |
| Next-token pre-training, teacher forcing, causal mask, cross-entropy | Covered | Decoder-only training demonstration pending |
| Inference, temperature, top-k/top-p, beam search, KV cache | Covered at overview level | Compare with existing inference code; verify cache support |
| SFT and preference-based reward modeling | Covered at overview level | Small experiments pending |
| Policy gradient: scalar reward to parameter updates | Main unresolved theory question | Pending |
| Credit assignment, advantage, PPO, GRPO, DPO, RLVR | Planned | Pending |
| Distributed training, runtime and memory efficiency | Planned | Pending |

"Covered" means discussed or documented, not mastered or tested.

## Next steps after opening the repository in Codex

### 1. Inspect the actual project

- Read `README.md`, `pyproject.toml`, `src/`, `examples/`, and `tests/`. Map the model entry point, configuration, embedding/position handling, attention, FFN, encoder/decoder, masking, training, decoding, and visualization to concrete paths and symbols.
- Establish a baseline using the repository's `uv`/pytest workflow; record test results and environment constraints.
- Explain the encoder-decoder versus decoder-only architecture distinction before designing changes. Keep the existing model intact unless a change is agreed.

### 2. Close the raw-text-to-tensor gap (latest discussion)

Use three simple sentences, e.g. `I love cats.`, `You love dogs.`, and `Cats chase mice.`. Define an explicit toy tokenizer/vocabulary with four tokens per sentence including punctuation, and choose a small hidden dimension such as `d=3` or `d=4`.

- Demonstrate `B=3` sequences, `T=4` positions: raw text → tokens → integer IDs of shape `[3,4]` → shared trainable embedding table `E[V,d]` → actual floating-point vectors of shape `[3,4,d]`.
- Print exact tokens, IDs, embedding rows, tensor values/shapes, and show that identical token IDs share the same initial embedding; context-dependent states change later through attention.
- Explain that batches need not share source text or tokens. Reuse of tokens, overlapping windows, padding/truncation, packing, and next-token target shifts are distinct concepts. If using padding or document packing, explain masks and loss treatment.
- A toy tokenizer is fine when explicitly labeled; if demonstrating a real tokenizer, compute its actual IDs and do not assume every word is one token or every sentence is four tokens. The current V3 toy IDs are illustrative, not verified real-tokenizer outputs.
- Update the HTML diagram with verified values and a clear visual embedding lookup (one integer selects a row of the weight matrix). Verify text and SVG bounds. The imported V3 is preserved verbatim: its toy case mapping (`cats` vs `Cats`), dense labels, and duplicated version-history entry should be checked and cleaned up in a subsequent edit; its old rolling retention note is superseded by Git version control.

### 3. Build a minimal modern decoder-only path

Plan after auditing the repository. Prefer an incremental, small, readable PyTorch example or separate model reusing suitable existing components. Show `[B,T,d]` through a pre-norm causal attention block, FFN, residuals, and LM head `[B,T,V]`. Derive and inspect parallel Q/K/V projections, reshaping into heads, scaled dot-product attention, causal mask, softmax, head concatenation, and output projection. Validate attention weights, shape invariants, and causal behavior with tests. Add shifted targets and next-token cross-entropy; demonstrate forward pass, backward pass, optimizer update, and autoregressive generation. Compare explicitly with encoder-decoder cross-attention. Later consider RoPE, weight tying, KV cache, and efficient attention variants.

### 4. Resume the main post-training question

The central unresolved question is: **How does a single scalar reward for a sampled response update billions of policy parameters?**

Start with a small categorical policy (e.g. a few logits), sample an action, assign a reward, and derive the likelihood-ratio identity: gradient of expected reward = expectation of reward times gradient of log policy probability. Show the sign, actual numerical gradient, and one optimizer step. Extend to autoregressive responses where sequence log probability is a sum of token log probabilities. Separate reward model training from policy training; reward need not be differentiable through sampling. Explain credit assignment, baselines, value estimates, advantages, and variance before comparing PPO, GRPO, DPO, and RL with verifiable rewards. Use a small runnable experiment and document assumptions; distinguish algorithms rather than suggesting every LLM uses the same recipe.

### 5. Later topics

- Real text datasets, tokenizers, sequence packing, multilingual training and multimodal encoders/codecs.
- Parameter count and compute/memory accounting, attention complexity, activation storage, mixed precision, checkpointing, and optimizer states.
- Data, tensor, pipeline and expert parallelism; optimizer sharding and distributed training infrastructure.
- Inference performance: prefill/decode, batching, KV cache, quantization, and serving.

## Handoff conventions

- Primary deliverables: the single offline HTML reference, readable code, focused examples, unit tests, and this study plan.
- The HTML is imported from V3 of the chat-based document; keep its visual identity and final Study Tracker chapter. Use Git revisions for future versions.
- Work locally first; do not publish to Google Drive or push repository changes until explicitly requested. Keep private details and credentials out of project files.
- Suggested first Codex prompt: “Read AGENTS.md and docs/study-plan.md. Inspect the existing implementation and report how it maps to the HTML reference. Start by proposing a small reproducible B=3, T=4 text-to-embedding example, without modifying existing model code yet.”
