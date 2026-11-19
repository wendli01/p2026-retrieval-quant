"""Loaders for the stored per-query data (paths relative to the repository root).

Kinds of stored data a cell can come from, most raw first:
  scores   per-candidate scores {qid: {docid: score}} per DL set, one directory (or RankZephyr file family) per arm;
           paired with the model's F16 arm through stats.per_query (E9 pools)
  rows     per-query rows written by an analysis ({set, q, key, human, b10, d10, ...}); three layouts:
           list (E49 raw49, E52 raw52, E67 raw67, E70 raw70), {bed: {key: row}} (E46 raw46, E51 raw51) and BEIR
           {dataset: {key: row}} (E46, E51, E66)
  e55      per-query deltas of the 87 label-free calibration cells from E55's cache (data/e55e_perquery_pad.pkl,
           exported to data/e55/perquery_dl.json by tools/e55_cache_to_json.py: [set, qid, d10]) — used where the
           scores came from embedding vectors that are not distributed
  stored   a summary record of an experiment (delta, 95% CI, TOST, base) — the fallback where no per-query data is
           distributed at all
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from stats import NB, MARGIN, boot, per_query  # noqa: F401  (boot re-exported for pipeline/cells.py)

YEARS = ("dl19", "dl20", "dl21", "dl22", "dl23")
SETS = {"J": [y + "j" for y in YEARS], "B": [y + "b" for y in YEARS]}
BEIR = ("scifact", "nfcorpus", "arguana")
POOLS_FILE = "experiments/E9_dl21_23_dense/data/pools.json"
STORED = "data/stored"   # summary records of the experiments, at their original paths
E55_CACHE = "data/e55/perquery_dl.json"   # in this repository (not the archive)
REPO = Path(__file__).resolve().parents[1]


class Store:
    """Read access to the repository's stored results under `root`, with caching."""

    def __init__(self, root):
        self.root = Path(root)

    @lru_cache(maxsize=None)
    def path(self, rel):
        """`rel` under the data root (the extracted per-query archive), else under data/stored/ of this repository
        (the experiments' small summary records the archive does not hold), else the root path (missing)."""
        p = self.root / rel
        if p.exists():
            return p
        q = REPO / STORED / rel
        return q if q.exists() else p

    def json(self, rel):
        p = self.path(rel)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    @lru_cache(maxsize=1)
    def pools(self):
        return self.json(POOLS_FILE)

    # ------------------------------------------------------------------ per-candidate scores
    def scores(self, d, sn, fmt="dir"):
        """{qid: {docid: score}} of DL set `sn` from arm directory `d` (fmt "dir": <d>/<set>.json) or from a RankZephyr
        file family (fmt "rz:<arm>": DL19/20 <y>_bm25_c100100_<arm>.json, DL21-23 <set>100_<arm>.json in `d`)."""
        if fmt == "dir":
            x = self.json(f"{d}/{sn}.json")
        else:
            arm, y = fmt.split(":", 1)[1], sn[:4]
            x = self.json(f"{d}/{y}_bm25_c100100_{arm}.json" if y in ("dl19", "dl20") else f"{d}/{sn}100_{arm}.json")
        return None if x is None else x["scores"]

    def pair_rows(self, base, arm, bed, base_fmt="dir", arm_fmt="dir"):
        """Per-query rows of `arm` against `base` over the bed's five sets, "DL19-23 human" scope (synthetic DL23
        queries dropped), in set and pool order; None unless every set exists for both arms."""
        rows = []
        for sn in SETS[bed]:
            b, a = self.scores(base, sn, base_fmt), self.scores(arm, sn, arm_fmt)
            if b is None or a is None:
                return None
            rows += per_query(self.pools(), sn, b, a)
        return [r for r in rows if r["human"]]

    # ------------------------------------------------------------------ stored per-query rows
    def rows_list(self, rel):
        x = self.json(rel)
        if x is None:
            return None
        rows = x["rows"] if isinstance(x, dict) else x
        return [r for r in rows if r.get("human", True)]

    def rows_bed(self, rel, bed):
        x = self.json(rel)
        return None if x is None else [dict(r, key=k) for k, r in x["rows"][bed].items()]

    def rows_beir(self, rel, prefix=""):
        """{dataset: [row, ...]} of a BEIR rows file (E46/E51 key the datasets "beir_<set>", E46/E66 "<set>")."""
        x = self.json(rel)
        return None if x is None else {s: list(x["rows"][prefix + s].values()) for s in BEIR}

    @lru_cache(maxsize=1)
    def _e55(self):
        d = json.loads((REPO / E55_CACHE).read_text(encoding="utf-8"))
        return {(c["model"], c["cfg"]): c["rows"] for c in d["cells"]}

    def rows_e55(self, model, cfg, bed):
        r = self._e55().get((model, cfg))
        return None if r is None else [dict(key=f"{s}:{q}", d10=v) for s, q, v in r[bed]]


# ------------------------------------------------------------------ statistics of a cell from its rows
def dl_cell(rows, seed=0):
    """delta, 95%/90% CI, p, TOST, n and the 16-bit nDCG@10 (mean b10, if the rows carry it) of one DL cell.
    `seed`: the bootstrap seed of the experiment's analysis (0 everywhere except E42 anal42.py compare(), 42)."""
    st = boot([r["d10"] for r in rows], seed=seed)
    if rows and "b10" in rows[0]:
        st["base"] = float(np.mean([r["b10"] for r in rows]))
    return st


def beir_mean3_sum(per_set):
    """BEIR cell as paper/fixes.py mean3() computed it from per-dataset summaries: Python sum of the three per-dataset
    mean deltas / 3 (each mean as numpy computed it in the experiment's boot()); no interval."""
    vals = [float(np.asarray([r["d10"] for r in per_set[s]], float).mean()) for s in BEIR]
    return dict(delta=sum(vals) / 3, per_set=dict(zip(BEIR, vals)))


def beir_mean3_strat(per_set, seed=0):
    """BEIR cell as E51 ana51.py cell(..., "beir_mean3"): unweighted mean of the per-dataset means; percentile
    bootstrap resampling within each dataset (10k, one generator, datasets in SciFact, NFCorpus, ArguAna order)."""
    rng = np.random.default_rng(seed)
    means = np.zeros(NB)
    ds = [np.asarray([r["d10"] for r in per_set[s]], float) for s in BEIR]
    for d in ds:
        means += d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    means /= len(ds)
    lo90, hi90 = np.percentile(means, [5, 95])
    lo, hi = np.percentile(means, [2.5, 97.5])
    base = float(np.mean([np.mean([r["b10"] for r in per_set[s]]) for s in BEIR]))
    return dict(delta=float(np.mean([np.mean(d) for d in ds])), lo=float(lo), hi=float(hi), lo90=float(lo90),
                hi90=float(hi90), tost=bool(lo90 > -MARGIN and hi90 < MARGIN), n=int(sum(len(d) for d in ds)), base=base)


def beir_mean3_normal(recs, z90=1.6449, z95=1.9600):
    """Interval of the unweighted mean of three per-dataset deltas from their stored intervals (normal approximation,
    datasets independent): se_i from the 90% interval (else the 95% one), se = sqrt(sum se_i^2) / 3. Used where the
    per-query rows are not distributed (Qwen3-Embedding: scores come from embedding vectors)."""
    d, var = 0.0, 0.0
    for r in recs:
        x = r.get("d10", r)
        d += x.get("delta", x.get("d")) / 3
        lo, hi, z = (*x["ci90"], z90) if x.get("ci90") else (*x["ci"], z95)
        var += ((hi - lo) / (2 * z)) ** 2 / 9
    se = var ** 0.5
    lo90, hi90 = d - z90 * se, d + z90 * se
    return dict(lo=d - z95 * se, hi=d + z95 * se, lo90=lo90, hi90=hi90, tost=bool(lo90 > -MARGIN and hi90 < MARGIN))


# ------------------------------------------------------------------ stored summary records (fallback)
def norm(x):
    """One stored paired comparison in any of the experiments' summary layouts -> delta/lo/hi/tost/base
    (paper/fixes.py nr())."""
    if x is None:
        return None
    if "delta" in x and "lo" in x:
        out = dict(delta=x["delta"], lo=x["lo"], hi=x["hi"], tost=bool(x.get("tost", x["lo"] > -MARGIN and x["hi"] < MARGIN)))
        out["base"] = x.get("base", x.get("base10", x.get("b10")))
        return out
    if "delta" in x and "ci" in x:   # flat layout read by paper/data.py rec() (E16 dense records)
        lo, hi = x["ci"]
        tost = x.get("tost")
        return dict(delta=x["delta"], lo=lo, hi=hi, tost=bool(lo > -MARGIN and hi < MARGIN) if tost is None else bool(tost),
                    base=x.get("b10", x.get("base10", x.get("base"))), p=x.get("p"))
    d = x.get("d10", x.get("d"))
    if isinstance(d, dict):
        delta, ci, tost = d["delta"], d["ci"], d.get("tost")
        extra = dict(lo90=d["ci90"][0], hi90=d["ci90"][1]) if "ci90" in d else {}
        if "p" in d:
            extra["p"] = d["p"]
    else:
        delta, ci, tost, extra = d, x.get("ci"), x.get("tost"), {}
        if x.get("ci90"):
            extra = dict(lo90=x["ci90"][0], hi90=x["ci90"][1])
    if delta is None:
        return None
    if ci is None:
        return dict(delta=delta, lo=None, hi=None, tost=None, base=None)
    if tost is None:
        tost = ci[0] > -MARGIN and ci[1] < MARGIN
    return dict(delta=delta, lo=ci[0], hi=ci[1], tost=bool(tost), base=x.get("b10", x.get("base10")), **extra)


def delta_of(x):
    """Delta of a number or a stored record (d10, d or delta, recursively)."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    for k in ("d10", "d", "delta"):
        if k in x:
            return delta_of(x[k])
    return None
