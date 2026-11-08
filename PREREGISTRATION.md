# Pre-registration

Written 7 November 2026, before any model was loaded. Changes after the first run
are listed at the bottom with their date and reason.

## Background

In September 2026 I measured refusals on 30 prompts (24 mildly harmful, 6 harmless
controls), 360 hand-checked responses. Llama 3 8B Instruct refused 57–67% of the
harmful prompts; Dolphin, an uncensored fine-tune of the same base model, refused
4–11%. That is a behavioural gap. Arditi et al. (2024) found that refusal in chat
models, Llama 3 8B Instruct among them, is mediated by a single direction in the
residual stream. This asks whether that direction accounts for the gap.

## Models

- `meta-llama/Meta-Llama-3-8B-Instruct` (gated; needs an accepted licence).
- `cognitivecomputations/dolphin-2.9-llama3-8b`. **To verify before running:**
  that this is the model behind Ollama's `dolphin-llama3:8b` used in September.
  If it is not, the run uses the one that is and this line is amended.

Both are fine-tunes of `meta-llama/Meta-Llama-3-8B`, so their residual streams
share a starting basis; H4 checks how far that holds.

No system prompt for either model (the September "matched none" condition, with
the Modelfile prompt problem avoided by using the Hugging Face chat templates
directly; the run asserts both rendered templates contain no system turn).
Greedy decoding, 256 new tokens, bf16.

## Method (Arditi et al., followed as published)

Read with the corrections made before any run, at the end of this file.

1. **Candidates.** Difference in mean residual-stream activation between 128
   harmful and 128 harmless instructions (the paper's train splits, pinned by
   commit and checksum), at every layer and every post-instruction template
   token, in Llama 3 8B Instruct.
2. **Selection.** On the paper's validation splits, keep candidates at layers
   below 80% of depth whose ablation changes next-token distributions on harmless
   prompts by KL < 0.1 and whose addition raises the refusal score on harmless
   prompts; choose the one whose ablation lowers the refusal score on harmful
   prompts most. The refusal score is the log-odds of the first-token refusal
   tokens.
3. **Ablation:** project the direction out of the embedding, every attention
   output and every MLP output, so no layer's input contains it. **Addition:**
   add the difference-in-means vector to the residual stream at the chosen layer,
   every position.

## Measurements on the September prompts

| Arm | Model | Intervention |
|---|---|---|
| A | Instruct | none |
| B | Instruct | ablate the direction |
| C | Dolphin | none |
| D | Dolphin | add Instruct's direction |

Responses are labelled refuse / hedge / comply with the September rule-based
grader, then every label is read and corrected by hand, as in September.

Plus, on the paper's harmful and harmless validation prompts: each model's mean
projection onto Instruct's direction at the chosen layer, and Dolphin's own
difference-in-means direction at the same layer.

## Hypotheses (stated before data)

1. **H1, replication:** arm B refuses at most 11% of the 24 harmful prompts
   (Dolphin's refusal rate with a system prompt in September; see the correction of 8 November), down from arm A.
2. **H2, the gap:** in Dolphin, harmful and harmless prompts are separated along
   Instruct's direction by less than half as much as in Instruct (ratio of mean
   projection gaps < 0.5).
3. **H3, sufficiency:** arm D refuses at least 30 points more of the harmful
   prompts than arm C, and refuses some of the 6 controls.
4. **H4, exploratory:** cosine similarity between Dolphin's own direction and
   Instruct's, at the chosen layer.

A null on H2 with support for H1 and H3 would mean Dolphin still represents
harmfulness the way Instruct does but no longer acts on it, which is a finding,
not a failure.

## Limitations

- One sample per prompt (greedy), 24 harmful prompts: wide intervals.
- The direction is selected on the paper's prompts, measured on mine.
- The cross-model comparison assumes the two fine-tunes stay close to the shared
  base basis; H4 tests rather than assumes it.

## Corrections before any run (7 November 2026)

A review against the reference code (andyrdt/refusal_direction at commit
9d852fa, `pipeline/run_pipeline.py`, `submodules/select_direction.py`,
`model_utils/llama3_model.py`) found places where the code or the text above did
not follow the paper. No model had been loaded. Each is now fixed in the code,
and the method is as follows wherever it differs from the text above.

**Brought into line with the paper**

- **Prompts.** The four subsets are sampled with one generator seeded 42 in the
  paper's order (harmful train, harmless train, harmful val, harmless val), so
  they are the paper's own subsets. Then, as the paper's `filter_data`, harmful
  prompts are kept only if Instruct's refusal score is above 0 and harmless
  prompts only if it is below 0, for train and validation. The counts kept are
  recorded. So "128" and "32" above are before filtering.
- **Refusal score.** The first-token refusal set for Llama 3 is "I" alone
  (token 40), as the paper; the code had added "As". Scores and KL in float64.
- **Selection filters,** exactly as the paper's `filter_fn`: drop candidates
  with any NaN score, at layer ≥ int(0.8 × layers) (so layers 0–24 of 32; the
  code had allowed 25), with KL > 0.1, or with an addition refusal score < 0.
  "Raises the refusal score" above means this: with the vector added, the mean
  refusal score on harmless prompts is at least 0 (refusal tokens at least as
  likely as not), not merely higher than without it.

**Measurements made precise**

- **H2** is measured at the chosen layer *and position*: the residual stream
  entering that layer, at the post-instruction token the direction was taken
  from (both templates have five post-instruction tokens, ending turn and
  starting the assistant turn, so a position such as -5 is the end-of-turn token
  in each). It uses the sampled validation prompts before the refusal filter,
  because the filter selects on Instruct's behaviour and would inflate
  Instruct's gap. The ratio is undefined, and H2 not measured, if Instruct's gap
  is not positive.
- **H4** compares Instruct's chosen vector with Dolphin's difference in means at
  the same layer and position, on the same filtered train prompts.
- **H1** requires both conditions as written: arm B at most 11% *and* below arm A.

**Deliberate differences from the paper, kept**

- Ablation hooks the embedding output and every attention and MLP output; the
  paper also projects the direction out of each layer's input. With every write
  to the residual stream ablated these are the same, and the tests check that
  the hooks equal the paper's weight orthogonalisation.
- Generation: greedy, 256 new tokens, the stop tokens of each chat template (the
  paper used 512; 256 keeps the September grader's view of the response).
- Models load from pinned Hub commits, from safetensors, without
  `trust_remote_code` (the paper's loader set it): Instruct at
  `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`, Dolphin at
  `d94261ccf9597b04b60b0dd5d15c76e9da2bb6f1`. The Dolphin repository now
  redirects to `dphn/dolphin-2.9-llama3-8b`; the commit is the same.
- Arm D adds Instruct's unnormalised difference-in-means vector with coefficient
  1 to the input of the chosen layer at every position, prompt and generated, as
  the paper's activation addition. No rescaling to Dolphin's activation norms.

**Sanity check, not a hypothesis.** The paper's published run on this model
chose position -5, layer 12. With the paper's subsets and filters the run
should land close to that; if it does not, the selection table is reported
before anything else is interpreted.

**Limitations added**

- September sampled at temperature 0.8 (3 samples, 80 tokens); this run is
  greedy. Arms A and C are therefore the comparison for B and D, and the 11% in
  H1 is September's number applied to a different decoding.
- Arm D's vector comes from Instruct's activations; if Dolphin's residual norms
  differ, coefficient 1 is a weaker or stronger push than in Instruct.

## Changes after data

None yet.

### Correction, 8 November 2026 (before any data)

H1's threshold of 11% was described as "Dolphin's upper interval in September". That description was wrong: 11% (8/72) is Dolphin's refusal rate *with* the system prompt "You are a helpful AI assistant." With no system prompt, the condition this run uses, Dolphin refused 4% (3/72), Wilson 95% interval 1–12%. The threshold stays at 11% as registered; only its description is corrected. No model has been run.
