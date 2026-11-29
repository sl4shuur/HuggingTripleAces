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

## Verification and communication

- Review the diff for duplication and unnecessary complexity. Run available lightweight syntax/type checks and focused checks with synthetic fixtures; keep tests simple and avoid excessive mocking.
- Clearly distinguish code inspection, synthetic checks, saved notebook outputs, and direct inspection of the current Colab filesystem. Do not claim that a Colab audit or Lightning integration ran when it did not.
- When checking compliance with the assignment, support conclusions with precise PDF quotations and page references.
- Report what changed, what was verified, what remains unverified, and which cells or commands the user should run next. Stop at the user's requested scope and incorporate later restrictions immediately.
