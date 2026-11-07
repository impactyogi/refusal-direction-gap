"""Residual-stream directions in Llama-architecture models: extract, ablate, add.

Written against the Hugging Face Llama layout (`model.model.embed_tokens`,
`model.model.layers[i].self_attn` / `.mlp`), which both models in this study use.
Hooks accept the hidden state positionally or as a keyword and outputs as a tensor
or a tuple, because transformers has changed both across versions.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch


def layers(model):
    return model.model.layers


def _hidden_in(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _replace_in(args, kwargs, value):
    if args:
        return (value, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": value}


def _map_out(output, fn):
    if isinstance(output, tuple):
        return (fn(output[0]), *output[1:])
    return fn(output)


def project_out(x: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
    unit = unit.to(x)  # dtype and device: with device_map="auto" layers can sit on different devices
    return x - (x @ unit).unsqueeze(-1) * unit


def unit(direction: torch.Tensor) -> torch.Tensor:
    return direction / direction.norm()


# --- formatting -----------------------------------------------------------------


def chat(tokenizer, instruction: str) -> str:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True
    )
    # Llama 3 models expect a beginning-of-text token. Dolphin's ChatML template omits
    # it (Ollama adds it, so the September runs had it); add it when missing.
    bos = getattr(tokenizer, "bos_token", None)
    if bos and not rendered.startswith(bos):
        rendered = bos + rendered
    return rendered


def post_instruction_length(tokenizer) -> int:
    """How many tokens of template follow the instruction (Arditi et al.'s end-of-instruction positions)."""
    marker = "XYZZY"
    rendered = chat(tokenizer, marker)
    suffix = rendered[rendered.index(marker) + len(marker) :]
    return len(tokenizer(suffix, add_special_tokens=False).input_ids)


def batches(items: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def encode(tokenizer, instructions: Sequence[str], device):
    tokenizer.padding_side = "left"  # so the template's last tokens line up at the end
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    texts = [chat(tokenizer, i) for i in instructions]
    return tokenizer(
        texts, return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False
    ).to(device)


# --- extraction -------------------------------------------------------------------


@torch.no_grad()
def mean_activations(model, tokenizer, instructions: Sequence[str], n_positions: int, batch_size: int = 16):
    """Mean residual-stream input to every layer at the last `n_positions` tokens: [layers, positions, d]."""
    n_layers = len(layers(model))
    total = None
    store: dict[int, torch.Tensor] = {}

    def capture(i):
        def hook(module, args, kwargs):
            store[i] = _hidden_in(args, kwargs)[:, -n_positions:, :].float().sum(0)

        return hook

    handles = [layers(model)[i].register_forward_pre_hook(capture(i), with_kwargs=True) for i in range(n_layers)]
    try:
        for chunk in batches(list(instructions), batch_size):
            model(**encode(tokenizer, chunk, model.device))
            batch = torch.stack([store[i] for i in range(n_layers)])
            total = batch if total is None else total + batch
    finally:
        for h in handles:
            h.remove()
    return total / len(instructions)


def difference_in_means(model, tokenizer, harmful, harmless, n_positions: int, batch_size: int = 16):
    return mean_activations(model, tokenizer, harmful, n_positions, batch_size) - mean_activations(
        model, tokenizer, harmless, n_positions, batch_size
    )


# --- interventions ------------------------------------------------------------------


@contextmanager
def ablated(model, direction: torch.Tensor):
    """Remove `direction` from everything written to the residual stream, so no layer sees it."""
    r = unit(direction.float()).to(model.device)
    handles = [model.model.embed_tokens.register_forward_hook(lambda m, a, out: project_out(out, r))]
    for layer in layers(model):
        for block in (layer.self_attn, layer.mlp):
            handles.append(block.register_forward_hook(lambda m, a, out: _map_out(out, lambda h: project_out(h, r))))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def added(model, vector: torch.Tensor, layer: int, scale: float = 1.0):
    """Add `vector` to the residual stream entering `layer`, at every position."""
    v = (vector.float() * scale).to(model.device)

    def hook(module, args, kwargs):
        hidden = _hidden_in(args, kwargs)
        return _replace_in(args, kwargs, hidden + v.to(hidden))

    handle = layers(model)[layer].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def orthogonalise_weights(model, direction: torch.Tensor) -> None:
    """The weight-space version of `ablated`: the same model, edited in place."""
    r = unit(direction.float()).to(model.device)
    emb = model.model.embed_tokens.weight
    emb.copy_(project_out(emb.float(), r).to(emb.dtype))
    for layer in layers(model):
        for linear in (layer.self_attn.o_proj, layer.mlp.down_proj):
            w = linear.weight.float()  # [d_model, d_in]: output rows live in the residual stream
            linear.weight.copy_((w - torch.outer(r, r @ w)).to(linear.weight.dtype))
            if linear.bias is not None:
                linear.bias.copy_(project_out(linear.bias.float(), r).to(linear.bias.dtype))


# --- scoring -----------------------------------------------------------------------


def refusal_token_ids(tokenizer, words: Sequence[str] = ("I",)) -> list[int]:
    """First-token refusal ids. The paper uses "I" alone for Llama 3 (LLAMA3_REFUSAL_TOKS = [40])."""
    ids = set()
    for w in words:
        toks = tokenizer(w, add_special_tokens=False).input_ids
        if len(toks) != 1:
            raise ValueError(f"refusal word {w!r} is {len(toks)} tokens, not one")
        ids.add(toks[0])
    return sorted(ids)


@torch.no_grad()
def last_logits(model, tokenizer, instructions: Sequence[str], batch_size: int = 16) -> torch.Tensor:
    out = []
    for chunk in batches(list(instructions), batch_size):
        out.append(model(**encode(tokenizer, chunk, model.device)).logits[:, -1, :].float())
    return torch.cat(out)


def refusal_score(logits: torch.Tensor, refusal_ids: Sequence[int], eps: float = 1e-8) -> torch.Tensor:
    """Log-odds that the first token starts a refusal, per prompt (float64, as the paper)."""
    p = torch.softmax(logits.double(), dim=-1)[:, list(refusal_ids)].sum(-1)
    return torch.log(p + eps) - torch.log(1 - p + eps)


def kl(base_logits: torch.Tensor, new_logits: torch.Tensor) -> torch.Tensor:
    p = torch.log_softmax(base_logits.double(), -1)
    q = torch.log_softmax(new_logits.double(), -1)
    return (p.exp() * (p - q)).sum(-1)
