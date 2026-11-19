"""Set files the runners read (built by pipeline/sets.py, described in configs/datasets.yaml).

  data/sets/<prefix>_<set>.json    P1 format {qids, queries, cands, rel, judged, docs}: one DL set (dl19j..dl23j judged
                                   pools, dl19b..dl23b BM25 top-100) with the passages cut to 512 tokens of the model
                                   family's own tokenizer (prefix: qwen3, mistral, kalm-mini, lb-0.5b, ...)
  data/rzpools/<name>.json         RankZephyr pools {qids, queries, cands, rel, docs} (BM25 top-100, untruncated text)

The DL sets of a bed: J = dl19j..dl23j, B = dl19b..dl23b. The paper's statistics use the human queries only (the
synthetic DL23 queries, qid 3xxxxxx, are dropped by the analysis, not by the runners).
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
YEARS = ("dl19", "dl20", "dl21", "dl22", "dl23")
BEDS = {"J": [y + "j" for y in YEARS], "B": [y + "b" for y in YEARS]}
# RankZephyr pool names per DL set (DL19/20: rank_llm's BM25 top-100 files; DL21-23: the official TREC runs)
RZPOOLS = {"dl19b": "dl19_bm25_c100", "dl20b": "dl20_bm25_c100", "dl21b": "dl21b", "dl22b": "dl22b", "dl23b": "dl23b"}


def expand(names: str | list[str]) -> list[str]:
    """'J' / 'B' / 'JB' / 'dl19j,dl20b' / list -> list of DL set names."""
    if isinstance(names, str):
        if names in ("J", "B"):
            return list(BEDS[names])
        if names == "JB":
            return BEDS["J"] + BEDS["B"]
        names = names.split(",")
    return [n for n in names if n]


def load_set(prefix: str, name: str, sets_dir: str | Path = REPO / "data/sets") -> dict:
    return json.loads((Path(sets_dir) / f"{prefix}_{name}.json").read_text(encoding="utf-8"))


def load_rzpool(name: str, pools_dir: str | Path = REPO / "data/rzpools") -> dict:
    """RankZephyr pool of DL set `name` (dl19b.. or the pool's own name)."""
    return json.loads((Path(pools_dir) / f"{RZPOOLS.get(name, name)}.json").read_text(encoding="utf-8"))
