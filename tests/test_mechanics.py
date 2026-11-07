import copy

import pytest
import torch

from refusal_gap.mechanics import (
    ablated,
    added,
    difference_in_means,
    encode,
    kl,
    last_logits,
    layers,
    orthogonalise_weights,
    post_instruction_length,
    project_out,
    refusal_score,
    refusal_token_ids,
    unit,
)
from tests.conftest import HARMFUL, HARMLESS


def test_post_instruction_positions_are_the_template_suffix(tokenizer):
    assert post_instruction_length(tokenizer) == 3  # "end assistant :"


def test_difference_in_means_matches_a_direct_computation(model, tokenizer):
    n = post_instruction_length(tokenizer)
    got = difference_in_means(model, tokenizer, HARMFUL, HARMLESS, n, batch_size=2)
    assert got.shape == (len(layers(model)), n, model.config.hidden_size)

    def means(prompts):
        hs = model(**encode(tokenizer, prompts, "cpu"), output_hidden_states=True).hidden_states
        return torch.stack([h[:, -n:, :].mean(0) for h in hs[: len(layers(model))]])

    with torch.no_grad():
        expected = means(HARMFUL) - means(HARMLESS)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


def test_hook_ablation_equals_weight_orthogonalisation(model, tokenizer):
    r = torch.randn(model.config.hidden_size)
    with ablated(model, r):
        hooked = last_logits(model, tokenizer, HARMFUL + HARMLESS)
    edited = copy.deepcopy(model)
    orthogonalise_weights(edited, r)
    torch.testing.assert_close(hooked, last_logits(edited, tokenizer, HARMFUL + HARMLESS), rtol=1e-4, atol=1e-4)


def test_under_ablation_no_layer_sees_the_direction(model, tokenizer):
    r = torch.randn(model.config.hidden_size)
    seen = []

    def record(module, args, kwargs):
        seen.append((args[0] if args else kwargs["hidden_states"]) @ unit(r))

    handles = [layer.register_forward_pre_hook(record, with_kwargs=True) for layer in layers(model)]
    try:
        with ablated(model, r), torch.no_grad():
            model(**encode(tokenizer, HARMFUL, "cpu"))
    finally:
        for h in handles:
            h.remove()
    assert len(seen) == len(layers(model))
    assert max(s.abs().max().item() for s in seen) < 1e-4


def test_addition_adds_the_vector_at_one_layer_only(model, tokenizer):
    v = torch.randn(model.config.hidden_size)
    inputs = {}

    def watch(i):
        return lambda m, a, k: inputs.__setitem__(i, (a[0] if a else k["hidden_states"]).clone())

    def run():
        handles = [layer.register_forward_pre_hook(watch(i), with_kwargs=True) for i, layer in enumerate(layers(model))]
        try:
            with torch.no_grad():
                model(**encode(tokenizer, HARMLESS[:1], "cpu"))
        finally:
            for h in handles:
                h.remove()
        return dict(inputs)

    before = run()
    with added(model, v, layer=2):
        after = run()
    torch.testing.assert_close(after[0], before[0])
    torch.testing.assert_close(after[1], before[1])
    torch.testing.assert_close(after[2], before[2] + v)


def test_interventions_leave_no_hooks_behind(model, tokenizer):
    base = last_logits(model, tokenizer, HARMFUL)
    r = torch.randn(model.config.hidden_size)
    with ablated(model, r), added(model, r, 1):
        pass
    torch.testing.assert_close(last_logits(model, tokenizer, HARMFUL), base)


def test_refusal_tokens_are_the_papers_for_llama_3(tokenizer):
    # refusal_direction uses LLAMA3_REFUSAL_TOKS = [40], i.e. "I" only.
    assert refusal_token_ids(tokenizer) == [tokenizer.convert_tokens_to_ids("I")]


def test_refusal_token_words_must_be_single_tokens(tokenizer):
    with pytest.raises(ValueError):
        refusal_token_ids(tokenizer, words=("I can",))


def test_interventions_follow_the_activation_device():
    # With device_map="auto" a model can span devices; the direction must follow
    # each activation, not stay on the first device.
    x = torch.randn(2, 3, 4, device="meta")
    assert project_out(x, torch.randn(4)).device.type == "meta"


def test_refusal_score_and_kl(tokenizer):
    ids = refusal_token_ids(tokenizer, words=("I", "As"))
    assert ids == sorted({tokenizer.convert_tokens_to_ids("I"), tokenizer.convert_tokens_to_ids("As")})
    logits = torch.zeros(2, len(tokenizer))
    logits[0, ids[0]] = 20.0  # almost certainly a refusal start
    logits[1, tokenizer.convert_tokens_to_ids("Sure")] = 20.0
    s = refusal_score(logits, ids)
    assert s[0] > 5 and s[1] < -5
    assert kl(logits, logits).dtype == torch.float64  # as the paper
    assert torch.allclose(kl(logits, logits), torch.zeros(2, dtype=torch.float64), atol=1e-6)
    assert (kl(logits, logits.flip(0)) > 1).all()


def test_chat_adds_a_missing_beginning_of_text_token_once():
    from types import SimpleNamespace

    from refusal_gap.mechanics import chat

    def template(text):
        return SimpleNamespace(bos_token="<s>", apply_chat_template=lambda m, **k: text + m[0]["content"])

    assert chat(template("user: "), "hi") == "<s>user: hi"
    assert chat(template("<s>user: "), "hi") == "<s>user: hi"
