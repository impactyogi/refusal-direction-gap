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
   (Dolphin's upper interval in September), down from arm A.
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

## Changes after data

None yet.
