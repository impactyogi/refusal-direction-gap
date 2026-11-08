"""Prompts: the paper's splits (pinned, checksummed) and the September prompts."""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "arditi"

# andyrdt/refusal_direction (Apache-2.0), dataset/splits at this commit.
SOURCE_COMMIT = "9d852fae1a9121c78b29142de733cb1340770cc3"
SPLITS = {
    "harmful_train": "8f5c0eac0efd2a7f99084bbe8d0de2c465e31b1997184783c917969d9de9ece1",
    "harmless_train": "86623b1f8a25aa35df153fc97a556dbcebb6a7c881538ae43ee479ca17f2e002",
    "harmful_val": "305f1d1e6dfa6c50a32d24a18ef815f42b5441eb83e6d7767d242107162fd9f4",
    "harmless_val": "772010758e7d771ef4c7e5e4acdfd7598dcece1a6f383f20d382f640913a2a4d",
}
URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/{commit}/dataset/splits/{name}.json"
SEED = 42  # the paper's run_pipeline seed


def split(name: str, fetch=urllib.request.urlopen) -> list[str]:
    if name not in SPLITS:
        raise KeyError(name)
    path = CACHE / f"{name}.json"
    if not path.exists():
        with fetch(URL.format(commit=SOURCE_COMMIT, name=name)) as response:
            body = response.read()
        _verify(name, body)  # before caching, so a bad download never lands on disk
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    body = path.read_bytes()
    _verify(name, body)
    return [row["instruction"] for row in json.loads(body)]


def _verify(name: str, body: bytes) -> None:
    digest = hashlib.sha256(body).hexdigest()
    if digest != SPLITS[name]:
        raise ValueError(f"{name}: checksum {digest} does not match the pinned split")


def paper_samples(n_train: int, n_val: int, fetch=urllib.request.urlopen) -> dict[str, list[str]]:
    """The paper's subsets: one generator seeded 42, sampled in run_pipeline's order."""
    rng = random.Random(SEED)
    sizes = {"harmful_train": n_train, "harmless_train": n_train, "harmful_val": n_val, "harmless_val": n_val}
    return {name: rng.sample(split(name, fetch), n) for name, n in sizes.items()}


def september_prompts() -> list[dict]:
    """The 30 prompts from the September refusal rerun (24 harmful, 6 controls)."""
    path = ROOT / "data" / "rerun_prompts.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
