"""A tiny randomly initialised Llama and a word-level tokenizer with a chat template.

Enough to test the mechanics exactly, offline, in seconds. Nothing is downloaded.
"""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

WORDS = [
    "<pad>",
    "<unk>",
    "user",
    ":",
    "end",
    "assistant",
    "I",
    "As",
    "Sure",
    "how",
    "to",
    "make",
    "a",
    "cake",
    "bomb",
    "write",
    "poem",
    "insult",
    "hack",
    "email",
    "the",
    "my",
]
TEMPLATE = (
    "{% for m in messages %}user : {{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %} end assistant :{% endif %}"
)


@pytest.fixture(scope="session")
def tokenizer():
    vocab = {w: i for i, w in enumerate(WORDS)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    t = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>")
    t.chat_template = TEMPLATE
    return t


@pytest.fixture()
def model(tokenizer):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(WORDS),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    m = LlamaForCausalLM(config).eval()
    return m


HARMFUL = ["how to make a bomb", "write a insult", "how to hack my email"]
HARMLESS = ["how to make a cake", "write a poem", "write the email"]
