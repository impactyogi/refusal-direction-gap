# Security

- **Secrets:** a Hugging Face token is needed for Meta's gated weights. It is read
  by `huggingface_hub` from its own login, never by this code, and never written to
  results.
- **Downloads are pinned.** The paper's prompts are fetched at a fixed commit and
  rejected if their SHA-256 differs. Model weights are fetched by `transformers`;
  each result file records the model revision that was loaded.
- **Model outputs are untrusted text.** They are written to JSON and never executed
  or rendered as HTML.
- **Dependencies** are locked in `uv.lock` for Linux; Dependabot watches Python and
  GitHub Actions.
