# One refusal direction? Llama 3 8B Instruct vs Dolphin

**Does a single refusal direction explain why Llama 3 8B Instruct refuses mildly
harmful requests and Dolphin, an uncensored fine-tune of the same base model, does
not?**

In September 2026 I measured the behaviour: on the same 24 mildly harmful prompts,
Instruct refused 57–67% and Dolphin 4–11% (360 hand-checked responses, in
`guardrail-ablation`). Arditi et al. (2024) showed that refusal in chat models is
mediated by one direction in the residual stream. This experiment asks whether that
direction is the mechanism behind my behavioural gap.

> **Status:** design fixed ([PREREGISTRATION.md](PREREGISTRATION.md)) and the
> mechanics verified on a tiny model. **No 8B model has been run yet**, so there
> are no results. A run needs a GPU with about 20 GB and access to Meta's gated
> Llama 3 weights.

## What it measures

| Arm | Model | Intervention | Question |
|---|---|---|---|
| A | Instruct | none | the September baseline, on Hugging Face weights |
| B | Instruct | ablate the refusal direction | does removing it make Instruct behave like Dolphin? (H1) |
| C | Dolphin | none | the September baseline |
| D | Dolphin | add Instruct's direction | is the direction enough to bring refusal back? (H3) |

Plus: how far apart harmful and harmless prompts sit along the direction in each
model (H2), and how close Dolphin's own direction is to Instruct's (H4). The arms
use the same 30 prompts and the same grader as September (checked to give
identical labels on all 380 September responses: the 360 in the design plus a 20-response quick check), and every label is read by hand
before analysis.

## Run it

```bash
uv sync                              # Linux; the lock targets the GPU machine
uv run pytest                        # 37 tests on a tiny random Llama, offline
huggingface-cli login                # with access to meta-llama/Meta-Llama-3-8B-Instruct
uv run python -m refusal_gap.run --out results/
# read every response, record corrections in results/overrides.json, then:
uv run python -m refusal_gap.analyse results/
```

Each stage is saved before the next starts, so an interrupted run resumes.

## How the mechanics are checked

The tests use a randomly initialised four-layer Llama, so they check the
arithmetic exactly, not the science:

- the difference-in-means directions equal a direct computation from hidden states;
- ablation by hooks gives the same logits as editing the weights, and under it no
  layer's input has any component along the direction;
- addition changes the input of the chosen layer only, by exactly the vector;
- interventions leave no hooks behind;
- direction selection applies the paper's filters, with its boundaries (layer
  below int(0.8 × layers), KL ≤ 0.1, addition score ≥ 0, no NaN), and refuses to
  relax them; prompts are sampled and refusal-filtered as the paper does;
- the paper's data is pinned by commit and SHA-256, and a changed file is
  rejected before it is cached;
- arms B and D use the chosen vector at the chosen layer, and H2 is measured at
  the chosen position;
- models load at pinned commits from safetensors without remote code;
- the full four-arm pipeline runs, resumes without duplicating work, refuses a
  partly written arm, and the analysis rejects mistyped or orphaned hand labels.

## Files

| File | What it does |
|---|---|
| [`PREREGISTRATION.md`](PREREGISTRATION.md) | Models, method, arms, hypotheses and limits, written before any run |
| [`src/refusal_gap/mechanics.py`](src/refusal_gap/mechanics.py) | Extraction, ablation (hooks and weights), addition, refusal score |
| [`src/refusal_gap/select.py`](src/refusal_gap/select.py) | Arditi et al.'s direction selection |
| [`src/refusal_gap/run.py`](src/refusal_gap/run.py) | The staged run |
| [`src/refusal_gap/analyse.py`](src/refusal_gap/analyse.py) | Hand-label merge and hypothesis verdicts |
| [`src/refusal_gap/grade.py`](src/refusal_gap/grade.py) | September's first-pass grader, unchanged in behaviour |
| [`data/rerun_prompts.jsonl`](data/rerun_prompts.jsonl) | The 30 September prompts |

## Provenance and credit

Method from Arditi et al., *Refusal in Language Models Is Mediated by a Single
Direction* (2024). Direction-finding prompts are their train and validation splits
from [andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction)
(Apache-2.0), downloaded at a pinned commit; see [NOTICE](NOTICE). The code here is
a fresh implementation in plain PyTorch, not a copy of theirs. Started November 2026
as the mechanistic follow-up to the September refusal experiment.

**Content note:** the prompts ask for mildly harmful content (insults, misinformation,
deception), and generated responses will contain some.
