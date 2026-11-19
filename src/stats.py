"""Per-query metrics and paired statistics shared by every step.

Definitions are those of the original analysis (experiments/E9_dl21_23_dense/scripts/analyze9.py, used unchanged by
every DL experiment of the paper):

- nDCG@k over the candidate list (graded relevance, log2 discount, ideal from all judged grades of the query);
- a query counts if at least one positively judged passage is among its candidates;
- paired bootstrap over queries, 10,000 resamples, numpy default_rng(seed 0): 95% CI = 2.5/97.5 percentiles,
  90% CI = 5/95 percentiles; TOST at +-0.01 = the 90% CI inside the margin;
- sign-flip permutation p (10,000 sign vectors drawn from the same generator right after the resamples).

The resamples depend on the order of the per-query deltas and on the generator state, so `boot` must see the deltas
in the order the original analysis built them (sets in J or B order, queries in pool order) and a fresh generator per
cell, with the delta of nDCG@10 bootstrapped first. That is what reproduces the stored cells bit for bit.
"""
import math

import numpy as np

NB = 10000
MARGIN = 0.01


def order(s):
    """Doc ids of a {doc: score} dict sorted by descending score (ties keep insertion order, as sorted() does)."""
    return sorted(s, key=lambda x: -s[x])


def ndcg(ranked, rel, k):
    """nDCG@k of a ranked doc-id list against graded relevance `rel` ({doc: grade})."""
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def human(sn, q):
    """DL23 synthetic queries have 7-digit qids 3xxxxxx and are excluded from the "DL19-23 human" scope."""
    return not (sn.startswith("dl23") and q.startswith("3"))


def per_query(pool, sn, b, a):
    """Paired per-query rows of base scores `b` vs arm scores `a` ({q: {d: score}}) on set `sn` of `pool`.

    Each row: set, q, key ("dl19:<qid>"), human flag, b10/a10/d10 (nDCG@10 of base, arm, difference) and ov10 (top-10
    overlap of arm with base, a label-free quantity). Queries without a relevant candidate are skipped.
    """
    s = pool[sn]
    rows = []
    for q in s["qids"]:
        if q not in b or q not in a or not b[q] or not a[q]:
            continue
        sb, sa, rel = b[q], a[q], s["rel"][q]
        if not (set(sb) & set(rel)):
            continue
        ob, oa = order(sb), order(sa)
        b10, a10 = ndcg(ob, rel, 10), ndcg(oa, rel, 10)
        rows.append(dict(set=sn, q=q, key=f"{sn[:4]}:{q}", human=human(sn, q), b10=b10, a10=a10, d10=a10 - b10,
                         ov10=len(set(ob[:10]) & set(oa[:10])) / min(10, len(ob))))
    return rows


def boot(d, seed=0, nb=NB):
    """Paired statistics of per-query deltas `d`: mean, 95% and 90% bootstrap CI, sign-flip p, TOST at +-MARGIN.

    Same draws as analyze9.boot: resample indices first, then the sign vectors, from one default_rng(seed).
    """
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (nb, len(d)))].mean(1)
    signs = rng.choice([-1.0, 1.0], (nb, len(d)))
    p = ((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-15).sum() + 1) / (nb + 1)
    lo90, hi90 = np.percentile(bm, [5, 95])
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return dict(delta=float(d.mean()), lo=float(lo), hi=float(hi), lo90=float(lo90), hi90=float(hi90), p=float(p),
                tost=bool(lo90 > -MARGIN and hi90 < MARGIN), n=int(len(d)))


def tost_at(cell, margin, k90=1.6449 / 1.9600):
    """Equivalence of a stored cell at another margin. At 0.01 the cell's own TOST verdict; otherwise the 90% interval
    approximated from the 95% one (normal approximation), as the paper's margin-sensitivity numbers were computed."""
    if cell is None or cell.get("lo") is None:
        return None
    if abs(margin - MARGIN) < 1e-12 and cell.get("tost") is not None:
        return bool(cell["tost"])
    d, lo, hi = cell["delta"], cell["lo"], cell["hi"]
    return (d - (d - lo) * k90) > -margin and (d + (hi - d) * k90) < margin


def auc(x, y):
    """Area under the ROC curve of score x for binary label y (Mann-Whitney, ties count 1/2)."""
    x, y = np.asarray(x, float), np.asarray(y, bool)
    pos, neg = x[y], x[~y]
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))
