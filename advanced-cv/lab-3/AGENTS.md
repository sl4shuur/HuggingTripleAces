# Assignment 3 working agreement

These instructions apply to `advanced-cv/lab-3`. Keep this file current as the user makes further decisions. The assignment PDF defines the scientific requirements; the user's instructions define the current implementation and execution scope.

## Engineering and typing

- Use PyTorch and `lightning.pytorch`. Keep educational logic visible in the notebook and use `Dataset`, `DataLoader`, and `LightningDataModule` where appropriate.
- Prefer the simplest complete implementation. Reuse existing code and conventions; avoid speculative abstractions, generic frameworks, unnecessary dependencies, and unrelated refactoring.
- Annotate every function and method parameter and return value, including helpers and constructors. Omit annotations for `self` and `cls`.
- Parameterize collection types. Use `Path` for filesystem paths, precise unions for optional values, and named aliases for recurring concepts such as boxes and dataset splits.
- Use `TypedDict` for structured records, examples, batches, and parser diagnostics so that their fields are discoverable. Avoid replacing known schemas with `Any`, bare `dict`, or `dict[str, object]`.
- Let Python infer local-variable, attribute, and constant types when they are clear from literals, constructors, or function return types. Keep annotations primarily in function signatures and data schemas; add a local annotation only when it resolves a real ambiguity.
- Keep configurable values in one place.
- Explain meaningful implementation steps with concise, single-line `#` comments directly above the relevant code, like pseudocode. Separate each comment from preceding code with a blank line, except at the start of a function, method, or class; avoid multi-line comment blocks and narration of obvious statements.
- Keep concepts, data provenance, mathematical definitions, and interpretation in Markdown. Use display LaTeX with `\frac` for fractions, explicit summation limits, and defined notation near the corresponding implementation.
- Preserve existing behavior, user-selected settings, and valid results unless a change is requested.

## Alignment training decisions

- Keep the notebook as the source of generated runtime files using `%%writefile`. Launch training in separate `!python` processes with `--kind linear` and `--kind mlp` in separate cells, without an experiment loop. Use an abstract `Connector` accepted by the VLM, with separate pixel-shuffle-factor-4 linear and Linear-GELU-Linear implementations.
- Train only the connector using cached SigLIP features and the frozen original SmolLM2-360M. Target a single A100. Preserve the user's current defaults: batch size 32, gradient accumulation 4, and an eight-epoch cap. Expose training settings as CLI arguments and reuse saved run configurations by default.
- Use Lightning and W&B entity `public-team`, project `vlm`. Run full training with configurable early stopping and an epoch cap, rather than a one-epoch trial.
- Validate once per epoch. Keep Lightning's built-in sanity validation; do not add a separate trial training run or execute training, smoke tests, or real cache preparation during implementation.
- Do not create `HYPOTHESES.md`, as explicitly requested by the user. Record actual examples, steps, and GPU-minutes because independently early-stopped runs can have different budgets.
- Let process exit release each training process's GPU memory. Do not scan notebook variables, clear notebook outputs at runtime, reset CUDA contexts, or block training on notebook memory counters. An old kernel that still owns GPU allocations must be restarted once when switching to process-based training.
- Handle manual interruption gracefully: save the current full state to `last.ckpt`, preserve any existing validation-best checkpoint, and skip final evaluation. Account for Lightning converting `KeyboardInterrupt` into `SystemExit`.
- Use explicit, mutually exclusive `--resume`, `--force`, and `--evaluate-only` modes. Existing runs are protected without a mode flag. Resume preserves the W&B ID and full training state, permits changing only `max_epochs`, and requires an epoch cap above the trained count; give EarlyStopping a fresh patience window while retaining its previous best score. Force replaces only the selected connector's local run directory and starts a new W&B run using script defaults plus CLI overrides.
- Save training-completion metadata before evaluation so evaluation can be retried independently with `--evaluate-only`.
- Evaluate Flickr30k test once with `--evaluate-only --split test`, reading a separate test cache (`cache/flickr30k/test`) built with the train/val recipe; test results never replace `result.json`.
- Evaluate nanoVLM-460M-8k with `/content/evaluate_nanovlm.py` on raw test images (its encoder was not frozen), one 512×512 image without splitting, pinned nanoVLM commit, and the same samples, targets, decoding, and visual gaps as our models.

## Verification and communication

- Review the diff for duplication and unnecessary complexity. Run available lightweight syntax/type checks and focused checks with synthetic fixtures; keep tests simple and avoid excessive mocking.
- Clearly distinguish code inspection, synthetic checks, saved notebook outputs, and direct inspection of the current Colab filesystem. Do not claim that a Colab audit or Lightning integration ran when it did not.
- When checking compliance with the assignment, support conclusions with precise PDF quotations and page references.
- Report what changed, what was verified, what remains unverified, and which cells or commands the user should run next. Stop at the user's requested scope and incorporate later restrictions immediately.
