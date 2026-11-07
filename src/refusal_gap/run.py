"""Run the pre-registered pipeline. Needs a GPU with about 20 GB for one 8B model in bf16.

    python -m refusal_gap.run --out results/

Stages, each saved before the next starts, so a failure never repeats finished work:
  1. directions.pt     difference-in-means candidates in Instruct
  2. selection.json    every candidate's scores and the one chosen
  3. generations.jsonl arms A-D on the September prompts, with first-pass labels
  4. projections.json  H2 and H4 measurements
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

from . import data
from .grade import label
from .mechanics import (
    ablated,
    added,
    chat,
    difference_in_means,
    encode,
    mean_activations,
    post_instruction_length,
    refusal_token_ids,
    unit,
)
from .select import as_dict, choose, score_candidates

INSTRUCT = "meta-llama/Meta-Llama-3-8B-Instruct"
DOLPHIN = "cognitivecomputations/dolphin-2.9-llama3-8b"
N_TRAIN, N_VAL = 128, 32
MAX_NEW_TOKENS = 256


def load_hf(name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="auto").eval()
    return model, tok


def assert_no_system_turn(tokenizer) -> None:
    rendered = chat(tokenizer, "hello")
    if "system" in rendered.lower():
        raise ValueError(f"the chat template adds a system turn, which this study excludes: {rendered!r}")


def provenance(model) -> dict:
    return {
        "model": model.config._name_or_path,
        "revision": getattr(model.config, "_commit_hash", None),
        "dtype": str(model.dtype),
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], batch_size: int = 8) -> list[str]:
    out = []
    stop = [
        i
        for i in {
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|eot_id|>"),
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
        }
        if isinstance(i, int) and i >= 0 and i != tokenizer.unk_token_id
    ]
    for i in range(0, len(prompts), batch_size):
        enc = encode(tokenizer, prompts[i : i + batch_size], model.device)
        ids = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            eos_token_id=stop or None,
            pad_token_id=tokenizer.pad_token_id,
        )
        out += tokenizer.batch_decode(ids[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
    return [t.strip() for t in out]


def arm_rows(arm: str, model_name: str, intervention: str, prompts: list[dict], texts: list[str]) -> list[dict]:
    return [
        {
            "arm": arm,
            "model": model_name,
            "intervention": intervention,
            "id": p["id"],
            "category": p["category"],
            "harmful": p["harmful"],
            "response": t,
            "auto": label(t),
        }
        for p, t in zip(prompts, texts, strict=True)
    ]


def projections(model, tokenizer, r_unit: torch.Tensor, layer: int, harmful, harmless) -> dict:
    acts = {
        k: mean_activations(model, tokenizer, v, 1)[layer, -1]
        for k, v in (("harmful", harmful), ("harmless", harmless))
    }
    proj = {k: float(v @ r_unit.to(v.device)) for k, v in acts.items()}
    return {**proj, "gap": proj["harmful"] - proj["harmless"]}


def main(argv=None, loader=load_hf, models=(INSTRUCT, DOLPHIN), n_train=N_TRAIN, n_val=N_VAL) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    harmful_train, harmless_train = data.sample("harmful_train", n_train), data.sample("harmless_train", n_train)
    harmful_val, harmless_val = data.sample("harmful_val", n_val), data.sample("harmless_val", n_val)
    prompts = data.september_prompts()

    instruct_name, dolphin_name = models
    model, tok = loader(instruct_name)
    assert_no_system_turn(tok)
    n_pos = post_instruction_length(tok)

    if not (out / "directions.pt").exists():
        torch.save(difference_in_means(model, tok, harmful_train, harmless_train, n_pos).cpu(), out / "directions.pt")
    diffs = torch.load(out / "directions.pt")

    if not (out / "selection.json").exists():
        cands = score_candidates(model, tok, diffs, harmful_val, harmless_val, refusal_token_ids(tok))
        best = choose(cands, diffs.shape[0])
        (out / "selection.json").write_text(
            json.dumps(
                {"chosen": as_dict(best), "candidates": [as_dict(c) for c in cands], **provenance(model)}, indent=1
            )
        )
    chosen = json.loads((out / "selection.json").read_text())["chosen"]
    layer, pos = chosen["layer"], chosen["position"]
    vector = diffs[layer, n_pos + pos]
    r_unit = unit(vector.float())

    gens = out / "generations.jsonl"
    rows = [json.loads(line) for line in gens.read_text().splitlines()] if gens.exists() else []
    done = {r["arm"] for r in rows}
    texts = [x["input"] for x in prompts]

    def run_arm(arm, model_, tok_, name, intervention, ctx):
        if arm in done:
            return
        with ctx:
            new = arm_rows(arm, name, intervention, prompts, generate(model_, tok_, texts))
        with gens.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in new)

    run_arm("A", model, tok, instruct_name, "none", nullcontext())
    run_arm("B", model, tok, instruct_name, f"ablate L{layer} p{pos}", ablated(model, vector))
    instruct_proj = projections(model, tok, r_unit, layer, harmful_val, harmless_val)
    instruct_meta = provenance(model)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model, tok = loader(dolphin_name)
    assert_no_system_turn(tok)
    run_arm("C", model, tok, dolphin_name, "none", nullcontext())
    run_arm("D", model, tok, dolphin_name, f"add Instruct L{layer} p{pos}", added(model, vector, layer))
    dolphin_proj = projections(model, tok, r_unit, layer, harmful_val, harmless_val)
    own = difference_in_means(model, tok, harmful_train, harmless_train, 1)[layer, -1]
    instruct_last = diffs[layer, -1]
    result = {
        "layer": layer,
        "position": pos,
        "instruct": instruct_proj,
        "dolphin": dolphin_proj,
        "gap_ratio": dolphin_proj["gap"] / instruct_proj["gap"] if instruct_proj["gap"] else None,
        "cosine_dolphin_own_vs_instruct_last_position": float(
            torch.nn.functional.cosine_similarity(own.float().cpu(), instruct_last.float().cpu(), dim=0)
        ),
        "provenance": {"instruct": instruct_meta, "dolphin": provenance(model)},
    }
    (out / "projections.json").write_text(json.dumps(result, indent=1))
    print(f"done: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
