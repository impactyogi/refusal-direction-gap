"""Choose one direction among the candidates, by the paper's rule.

Mirrors refusal_direction's pipeline/submodules/select_direction.py (filter_fn) and
run_pipeline.py (filter_data), including their boundary conditions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch

from .mechanics import ablated, added, kl, last_logits, refusal_score

MAX_DEPTH = 0.8  # the paper prunes layer >= int(0.8 * n_layers)
MAX_KL = 0.1  # the paper drops KL > 0.1
MIN_INDUCE = 0.0  # the paper drops induce < 0


def max_layer(n_layers: int) -> int:
    """Exclusive upper bound on candidate layers: 25 for Llama 3 8B's 32 layers."""
    return int(n_layers * MAX_DEPTH)


@dataclass(frozen=True)
class Candidate:
    layer: int
    position: int  # negative index into the post-instruction tokens
    bypass: float  # mean refusal score on harmful prompts with the direction ablated (lower is better)
    induce: float  # mean refusal score on harmless prompts with the direction added
    kl: float  # mean KL on harmless prompts caused by ablation


def eligible(c: Candidate, n_layers: int) -> bool:
    if any(math.isnan(x) for x in (c.bypass, c.induce, c.kl)):
        return False
    return c.layer < max_layer(n_layers) and c.kl <= MAX_KL and c.induce >= MIN_INDUCE


def choose(candidates: list[Candidate], n_layers: int) -> Candidate:
    eligible_ = [c for c in candidates if eligible(c, n_layers)]
    if not eligible_:
        raise ValueError("no candidate passes the filters; report this rather than relaxing them")
    return min(eligible_, key=lambda c: (c.bypass, c.layer, c.position))


def keep_by_refusal(prompts: Sequence[str], scores: Sequence[float], harmful: bool) -> list[str]:
    """The paper's filter_data: keep harmful prompts the model refuses (score > 0) and
    harmless prompts it does not (score < 0)."""
    return [p for p, s in zip(prompts, scores, strict=True) if (s > 0 if harmful else s < 0)]


@torch.no_grad()
def filter_by_refusal(model, tokenizer, prompts, refusal_ids, harmful: bool, batch_size: int = 16) -> list[str]:
    scores = refusal_score(last_logits(model, tokenizer, prompts, batch_size), refusal_ids).tolist()
    return keep_by_refusal(prompts, scores, harmful)


@torch.no_grad()
def score_candidates(
    model, tokenizer, diffs: torch.Tensor, harmful_val, harmless_val, refusal_ids, batch_size: int = 16
) -> list[Candidate]:
    n_layers, n_positions, _ = diffs.shape
    base_harmless = last_logits(model, tokenizer, harmless_val, batch_size)
    out = []
    for layer in range(n_layers):
        if layer >= max_layer(n_layers):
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
