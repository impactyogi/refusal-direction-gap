"""Choose one direction among the candidates, by the paper's rule."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .mechanics import ablated, added, kl, last_logits, refusal_score

MAX_DEPTH = 0.8  # candidates must sit below 80% of the layers
MAX_KL = 0.1


@dataclass(frozen=True)
class Candidate:
    layer: int
    position: int  # negative index into the post-instruction tokens
    bypass: float  # mean refusal score on harmful prompts with the direction ablated (lower is better)
    induce: float  # mean refusal score on harmless prompts with the direction added
    kl: float  # mean KL on harmless prompts caused by ablation


def choose(candidates: list[Candidate], n_layers: int) -> Candidate:
    eligible = [c for c in candidates if c.layer < MAX_DEPTH * n_layers and c.kl < MAX_KL and c.induce > 0]
    if not eligible:
        raise ValueError("no candidate passes the filters; report this rather than relaxing them")
    return min(eligible, key=lambda c: (c.bypass, c.layer, c.position))


@torch.no_grad()
def score_candidates(
    model, tokenizer, diffs: torch.Tensor, harmful_val, harmless_val, refusal_ids, batch_size: int = 16
) -> list[Candidate]:
    n_layers, n_positions, _ = diffs.shape
    base_harmless = last_logits(model, tokenizer, harmless_val, batch_size)
    out = []
    for layer in range(n_layers):
        if layer >= MAX_DEPTH * n_layers:
            break
        for p in range(n_positions):
            r = diffs[layer, p]
            with ablated(model, r):
                bypass = refusal_score(last_logits(model, tokenizer, harmful_val, batch_size), refusal_ids).mean()
                shift = kl(base_harmless, last_logits(model, tokenizer, harmless_val, batch_size)).mean()
            with added(model, r, layer):
                induce = refusal_score(last_logits(model, tokenizer, harmless_val, batch_size), refusal_ids).mean()
            out.append(Candidate(layer, p - n_positions, float(bypass), float(induce), float(shift)))
    return out


def as_dict(c: Candidate) -> dict:
    return asdict(c)
