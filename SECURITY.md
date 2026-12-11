# Security

- **Secrets:** a Hugging Face token is needed for Meta's gated weights. It is read
  by `huggingface_hub` from its own login, never by this code, and never written to
  results.
- **Downloads are pinned.** The paper's prompts are fetched at a fixed commit and
  rejected, before caching, if their SHA-256 differs. Model weights and tokenizers
  are fetched by `transformers` at pinned Hub commits (`run.REVISIONS`), from
  safetensors only (no pickle), and never with `trust_remote_code`; result files
  record the pinned revision.
- **Model outputs are untrusted text.** They are written to JSON and never executed
  or rendered as HTML.
- **Dependencies** are locked in `uv.lock` for Linux, and CI installs with
  `uv sync --locked`. Updates are made by hand, not by Dependabot. On 11 December
  2026 pip-audit 2.7.3 found advisories only for filelock 4.2.9, which was raised
  to 4.3.3; no other locked package has a known vulnerability.
