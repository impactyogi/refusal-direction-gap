"""Run the pre-registered pipeline. Needs a GPU with about 20 GB for one 8B model in bf16.

    python -m refusal_gap.run --out results/

Stages, each saved before the next starts, so a failure never repeats finished work:
  0. prompts.json      the paper's samples after its refusal filter in Instruct
  1. directions.pt     difference-in-means candidates in Instruct
  2. selection.json    every candidate's scores and the one chosen
  3. generations.jsonl arms A-D on the September prompts, with first-pass labels
  4. projections.json  H2 and H4 measurements
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import importlib.metadata
import json
import os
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
from .select import as_dict, choose, filter_by_refusal, score_candidates

INSTRUCT = "meta-llama/Meta-Llama-3-8B-Instruct"
DOLPHIN = "cognitivecomputations/dolphin-2.9-llama3-8b"  # the Hub now redirects this to dphn/
# Hub commits, pinned so weights, tokenizer and chat template cannot change under the run.
REVISIONS = {
    INSTRUCT: "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
    DOLPHIN: "d94261ccf9597b04b60b0dd5d15c76e9da2bb6f1",
}
N_TRAIN, N_VAL = 128, 32
MAX_NEW_TOKENS = 256


def load_hf(name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = REVISIONS[name]
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=torch.bfloat16, device_map="auto", use_safetensors=True
    ).eval()
    model.requires_grad_(False)
    return model, tok


def assert_no_system_turn(tokenizer) -> None:
    rendered = chat(tokenizer, "hello")
    if "system" in rendered.lower():
        raise ValueError(f"the chat template adds a system turn, which this study excludes: {rendered!r}")


def provenance(model, name: str) -> dict:
    # Recorded from the pin: transformers 5 no longer sets config._commit_hash.
    return {
        "model": name,
        "revision": REVISIONS.get(name),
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


def positions_for(tokenizer, pos: int) -> int:
    """This model's post-instruction length, checked to reach the chosen (negative) position."""
    n = post_instruction_length(tokenizer)
    if n < -pos:
        raise ValueError(f"template has {n} post-instruction tokens; position {pos} does not exist")
    return n


def suffix_tokens(tokenizer) -> list[str]:
    n = post_instruction_length(tokenizer)
    return tokenizer.convert_ids_to_tokens(encode(tokenizer, ["x"], "cpu").input_ids[0, -n:].tolist())


def projections(model, tokenizer, r_unit: torch.Tensor, layer: int, pos: int, harmful, harmless) -> dict:
    """Mean projection onto `r_unit` of the residual stream entering `layer`, at the
    post-instruction position `pos` where the direction was extracted."""
    n = positions_for(tokenizer, pos)
    acts = {
        k: mean_activations(model, tokenizer, v, n)[layer, n + pos]
        for k, v in (("harmful", harmful), ("harmless", harmless))
    }
    proj = {k: float(v @ r_unit.to(v)) for k, v in acts.items()}
    return {**proj, "gap": proj["harmful"] - proj["harmless"]}


def gap_ratio(instruct: dict, dolphin: dict) -> float | None:
    """H2's ratio; undefined unless Instruct separates harmful from harmless along the direction."""
    return dolphin["gap"] / instruct["gap"] if instruct["gap"] > 0 else None


def done_arms(gens: Path, prompts: list[dict]) -> set[str]:
    """Arms already generated in full. A partly written arm is an error, never skipped."""
    if not gens.exists():
        return set()
    ids = [p["id"] for p in prompts]
    by_arm: dict[str, list[str]] = {}
    for n, line in enumerate(gens.read_text().splitlines(), 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{gens} line {n} is not valid JSON (an interrupted write?): {e}") from e
        by_arm.setdefault(r["arm"], []).append(r["id"])
    for arm, got in by_arm.items():
        if got != ids:
            raise ValueError(f"{gens}: arm {arm} has {len(got)} of {len(ids)} rows; remove its rows and rerun")
    return set(by_arm)


def main(argv=None, loader=load_hf, models=(INSTRUCT, DOLPHIN), n_train=N_TRAIN, n_val=N_VAL) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    samples = data.paper_samples(n_train, n_val)
    prompts = data.september_prompts()

    instruct_name, dolphin_name = models
    model, tok = loader(instruct_name)
    assert_no_system_turn(tok)
    n_pos = post_instruction_length(tok)
    refusal_ids = refusal_token_ids(tok)

    # The paper's filter_data: keep harmful prompts Instruct refuses and harmless ones it
    # does not, by first-token refusal score, before extraction and selection.
    if not (out / "prompts.json").exists():
        kept = {
            name: filter_by_refusal(model, tok, items, refusal_ids, harmful=name.startswith("harmful"))
            for name, items in samples.items()
        }
        empty = [k for k, v in kept.items() if not v]
        if empty:
            raise ValueError(f"the refusal filter left no prompts in {empty}")
        _write(out / "prompts.json", json.dumps({"sampled": samples, "kept": kept}, indent=1))
    kept = json.loads((out / "prompts.json").read_text())["kept"]

    if not (out / "directions.pt").exists():
        diffs = difference_in_means(model, tok, kept["harmful_train"], kept["harmless_train"], n_pos).cpu()
        torch.save(diffs, out / "directions.pt.tmp")
        os.replace(out / "directions.pt.tmp", out / "directions.pt")
    diffs = torch.load(out / "directions.pt", weights_only=True)

    if not (out / "selection.json").exists():
        cands = score_candidates(model, tok, diffs, kept["harmful_val"], kept["harmless_val"], refusal_ids)
        best = choose(cands, diffs.shape[0])
        selection = {
            "chosen": as_dict(best),
            "candidates": [as_dict(c) for c in cands],
            "refusal_token_ids": refusal_ids,
            "post_instruction_tokens": suffix_tokens(tok),
            "n_after_filter": {k: len(v) for k, v in kept.items()},
            **provenance(model, instruct_name),
        }
        _write(out / "selection.json", json.dumps(selection, indent=1))
    chosen = json.loads((out / "selection.json").read_text())["chosen"]
    layer, pos = chosen["layer"], chosen["position"]
    vector = diffs[layer, n_pos + pos]
    r_unit = unit(vector.float())

    gens = out / "generations.jsonl"
    done = done_arms(gens, prompts)
    texts = [x["input"] for x in prompts]

    def run_arm(arm, model_, tok_, name, intervention, ctx):
        if arm in done:
            return
        with ctx:
            new = arm_rows(arm, name, intervention, prompts, generate(model_, tok_, texts))
        with gens.open("a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in new))
            f.flush()
            os.fsync(f.fileno())

    # H2 is measured on the sampled validation prompts before the refusal filter: the
    # filter selects on Instruct's behaviour and would inflate Instruct's gap.
    harmful_val, harmless_val = samples["harmful_val"], samples["harmless_val"]

    run_arm("A", model, tok, instruct_name, "none", nullcontext())
    run_arm("B", model, tok, instruct_name, f"ablate L{layer} p{pos}", ablated(model, vector))
    instruct_proj = projections(model, tok, r_unit, layer, pos, harmful_val, harmless_val)
    instruct_meta = {**provenance(model, instruct_name), "post_instruction_tokens": suffix_tokens(tok)}
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model, tok = loader(dolphin_name)
    assert_no_system_turn(tok)
    run_arm("C", model, tok, dolphin_name, "none", nullcontext())
    run_arm("D", model, tok, dolphin_name, f"add Instruct L{layer} p{pos}", added(model, vector, layer))
    dolphin_proj = projections(model, tok, r_unit, layer, pos, harmful_val, harmless_val)
    n_dolphin = positions_for(tok, pos)
    # Dolphin's own direction from the same (filtered) train prompts, same layer and position.
    own = difference_in_means(model, tok, kept["harmful_train"], kept["harmless_train"], n_dolphin)[
        layer, n_dolphin + pos
    ]
    result = {
        "layer": layer,
        "position": pos,
        "instruct": instruct_proj,
        "dolphin": dolphin_proj,
        "gap_ratio": gap_ratio(instruct_proj, dolphin_proj),
        "cosine_dolphin_own_vs_instruct": float(
            torch.nn.functional.cosine_similarity(own.float().cpu(), vector.float().cpu(), dim=0)
        ),
        "provenance": {
            "instruct": instruct_meta,
            "dolphin": {**provenance(model, dolphin_name), "post_instruction_tokens": suffix_tokens(tok)},
        },
    }
    _write(out / "projections.json", json.dumps(result, indent=1))
    print(f"done: {out}", file=sys.stderr)
    return 0


def _write(path: Path, text: str) -> None:
    """Write via a temporary file and rename, so a stage file is never half-written."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


if __name__ == "__main__":
    sys.exit(main())
