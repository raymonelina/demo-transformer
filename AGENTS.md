# AGENTS.md — demo-transformer

## Mission

This is a hands-on learning repository for understanding Transformer and modern LLM architecture, training, inference, and post-training from first principles. Develop theory, implementation, and experimental validation together. The learner is an experienced software engineer seeking precise, implementation-level explanations, not just high-level analogies.

## Repository orientation

- `src/`: existing Python/PyTorch Transformer implementation.
- `examples/`: executable, preferably small and reproducible demonstrations.
- `tests/`: correctness and regression tests.
- `docs/llm-training-architecture.html`: living illustrated technical reference (initial baseline: HTML V3).
- `docs/study-plan.md`: working roadmap, progress, and next questions.
- `README.md`, `pyproject.toml`, `uv.lock`: existing project setup; inspect them before changing dependencies or commands.

The original project README describes an encoder-decoder Transformer, including self-attention, decoder cross-attention, RoPE, relative positions, FFNs, training, and decoding. The HTML primarily describes a GPT-style decoder-only model. Do not conflate these architectures. Verify actual implementation details in the source before claiming support or correctness. Preserve existing functionality; favor adding a separate decoder-only model/example if appropriate rather than replacing the original architecture without agreement.

## Working method

1. Establish the concept, assumptions, mathematics, and tensor shapes.
2. Locate relevant files/classes/functions in the repository; cite paths and symbols in explanations.
3. Identify what exists, what differs from the theory, and what needs improvement. Discuss substantial design choices before implementing them.
4. Add or improve focused implementation, runnable examples, and tests when requested.
5. Run relevant tests and examples when execution is available; report actual commands/results and clearly identify anything not run.
6. Update the HTML and study plan when the explanation or experiment is settled. Keep code and documentation consistent.

Use English for technical documentation, diagrams, code comments, and filenames. Conversation may be in English or Chinese. Use precise technical terminology, plain explanations, and concrete worked examples. Prefer small inspectable PyTorch implementations over unnecessary frameworks and abstraction. Follow existing conventions. Use `uv` for Python environment and dependency management; inspect `pyproject.toml` and use the existing pytest workflow (e.g. `uv run pytest`). Keep CPU examples small by default; make GPU use optional where reasonable. Use fixed seeds where helpful. Avoid expensive training runs and unnecessary dependencies without agreement.

## HTML design and editing rules

- The HTML file is a single self-contained offline document: inline CSS, SVG, and JavaScript; no CDN, external fonts, external images, or server required for rendering. External reference links are fine.
- Preserve the existing visual style, table of contents, chapter structure, print support, and embedded interactive examples unless explicitly changing them. Maintain readable typography, responsive layouts, semantic colors, and purposeful diagrams. Avoid repetitive generic box layouts; use matrices, labeled tensors, flow diagrams, charts, and numerical examples suited to each concept.
- Show data flow end to end: raw text → tokenization → IDs → embedding lookup → hidden states → attention/FFN → logits → loss or decoding. Label all tensor axes and their sizes; distinguish parameters from activations, and training from inference.
- Prefer actual reproducible outputs from runnable examples over invented values. Clearly label illustrative toy vocabularies, numbers, and assumptions. Real tokenizer IDs depend on model/tokenizer; preserve whitespace and case distinctions where relevant.
- Explain what is known publicly about external models and distinguish documented facts from inference. Cite reliable primary sources when introducing new model-specific or historical claims; do not guess proprietary details.
- Keep the Study Tracker as the final chapter. Update it and `docs/study-plan.md` as topics progress; distinguish documented from implemented and validated.
- Render modified HTML in a browser (if available) and inspect the affected sections, diagrams, narrow-width layout and print behavior. Check SVG bounds, navigation anchors, and interactive controls. Report validation limitations rather than claiming a visual check that was not done.
- Use stable filenames. Git history replaces the old rolling three-file V1/V2/V3 convention; do not create numbered HTML copies for routine edits. The HTML may retain a short change history if useful.

## Change safety

- Inspect working-tree status before editing and preserve unrelated user changes. Do not overwrite or delete existing code or documentation unnecessarily.
- Avoid unrelated refactors, dependency upgrades, or large generated artifacts.
- Do not commit, push, open PRs, publish GitHub Pages, or update Google Drive unless the user explicitly requests it. GitHub is intended to become the authoritative project source once the user adds these files locally. Do not include secrets, access keys, private information, or sensitive data in the repository.
- In summaries, list changed paths, what was verified, known limitations, and the next useful study step.
