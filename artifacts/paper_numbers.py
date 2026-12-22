"""Every number the short paper quotes from Table 1's cells, the label-free check and NeuCLIR, with the phrase it appears in.

Reads results/cells.json, check.json, transfer.json and neuclir.json. Prints one line per number: section, what it is, the value computed
here, and the paper's phrase; with --tex paper_short/main.tex it also checks that each phrase occurs in the paper
(OK / MISSING), so a changed result shows up as a mismatch.

usage: uv run --with numpy python artifacts/paper_numbers.py [--cells ...] [--check ...] [--tex paper_short/main.tex] [--json]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from rules import FIXES, Cells, headline, status  # noqa: E402
from stats import auc  # noqa: E402
from table2 import ROWS, cell  # noqa: E402

WORDS = {2: "two", 3: "three", 4: "four", 6: "six", 7: "seven", 8: "eight", 9: "nine", 12: "twelve", 13: "thirteen",
         14: "14", 15: "15", 16: "sixteen"}
R06, R4B = "Qwen3-Reranker-0.6B (llama.cpp)", "Qwen3-Reranker-4B"


def pct(x):
    return f"{100 * x:.0f}"


def share(C, m, cfg):
    """Recovered share of a repair at its level: 1 - delta_repair / delta_plain (judged pools; RankZephyr BM25)."""
    bed = "B" if C.listwise(m) else "J"
    return 1 - C.get(m, cfg, bed)["delta"] / C.get(m, cfg.split("+")[0], bed)["delta"]


def fit_acc(v, y):
    best = None
    for t in np.concatenate([np.unique(v), [np.inf]]):
        p = v >= t
        key = (float((p == y).mean()), -int((p & ~y).sum()), -t)
        if best is None or key > best[0]:
            best = (key, t)
    t = best[1]
    lower = v[v < t]
    return float((t + lower.max()) / 2) if len(lower) and np.isfinite(t) else float(t)


def fit_fsr(v, y, target=0.05):
    ok = [t for t in np.unique(v) if ((v >= t) & ~y).sum() <= target * (v >= t).sum()]
    if not ok:
        return float(np.inf)
    t = min(ok)
    lower = v[v < t]
    return float((t + lower.max()) / 2) if len(lower) else float(t)


def numbers(C, K, T, NF):
    N = []

    def add(sec, what, value, phrase):
        N.append(dict(section=sec, what=what, value=value, phrase=phrase))

    h = headline(C)
    rows = {r["model"]: r for r in h["models"]}
    s = h["summary"]
    # ---------------------------------------------------------------- Section 3 / abstract: deep judgments
    for m, lab in ((R06, "0.6B"), (R4B, "4B")):
        c = C.get(m, "Q4_K_M", "J")
        add("3", f"Q4_K_M loss on the DL judged pools, {lab} reranker [95% CI]", -c["delta"],
            f"{-c['delta']:.4f} [{-c['hi']:.4f}, {-c['lo']:.4f}]")
    add("abstract", "Q4_K_M costs both Qwen3 rerankers", None,
        f"costs both Qwen3 rerankers {-C.get(R06, 'Q4_K_M', 'J')['delta']:.3f}")
    hw = float(np.median([(c["hi90"] - c["lo90"]) / 2 for c in C.cells.values()
                          if c["bed"] == "J" and c.get("hi90") is not None]))
    add("3", "margin minus the median 90% half-width on the judged pools (passes only if |delta| below this)", 0.01 - hw,
        f"within about $\\pm${0.01 - hw:.3f}")
    # ---------------------------------------------------------------- Section 4: how far, plain
    by = {}
    for m, r in rows.items():
        by.setdefault(r["plain"]["config"], []).append(m)
    for lv, txt in (("Q3_K_M", "down to Q3\\_K\\_M for {n} models"), ("Q4_K_M", "Q4\\_K\\_M for {n}"),
                    ("Q5_K_M", "Q5\\_K\\_M for {n}"), ("Q6_K", "Q6\\_K for the Qwen3 rerankers and RankZephyr"),
                    ("Q8_0", "only Q8\\_0 for KaLM-mini")):
        n = len(by.get(lv, []))
        add("4", f"models whose safe plain level is {lv}: {', '.join(by.get(lv, []))}", n, txt.format(n=WORDS.get(n, n)))
    add("4 / abstract", "median file saving, plain (strict rule, +-0.01)", s["plain"]["median"],
        f"median file is {pct(s['plain']['median'])}\\% smaller")
    add("4", "range of plain savings", (s["plain"]["min"], s["plain"]["max"]),
        f"between {pct(s['plain']['min'])}\\% and {pct(s['plain']['max'])}\\%")
    ms = h["margin_sensitivity"]
    add("4", "median plain saving at +-0.005 / +-0.02", (ms["0.005"]["summary"]["plain"]["median"],
                                                        ms["0.02"]["summary"]["plain"]["median"]),
        None)
    k, mb = C.get("KaLM-mini", "Q3_K_M", "J")["delta"], C.get("mxbai-rerank-base-v2", "Q3_K_M", "J")["delta"]
    add("4", "Q3_K_M loss, KaLM-mini / mxbai-rerank-base-v2 (judged pools)", (k, mb),
        f"one loses {-k:.3f}, the other {-mb:.3f}")
    # ---------------------------------------------------------------- Section 5: imatrix
    ims = {m: share(C, m, "Q3_K_M+imatrix") for m in C.order if C.get(m, "Q3_K_M+imatrix", "B" if C.listwise(m) else "J")}
    grp = [(("Qwen3-Embedding-4B", "Qwen3-Embedding-8B", "KaLM-mini"), "of the loss for three models"),
           (("GME-Qwen2-VL-2B", "Qwen3-Embedding-0.6B", "mxbai-rerank-base-v2", "mxbai-rerank-large-v2", "RankZephyr-7B",
             "jina-embeddings-v5-text-nano", "granite-embedding-311m", "harrier-270m"), "for eight")]
    for ms_, tail in grp:
        v = [ims[m] for m in ms_]
        add("5 / abstract", "imatrix recovered share at Q3_K_M: " + ", ".join(f"{m} {100 * ims[m]:.1f}%" for m in ms_),
            (min(v), max(v)), f"{pct(min(v))}--{pct(max(v))}\\% {tail}")
    tenths = int(max(ims.values()) * 10)
    add("abstract", "largest imatrix share at Q3_K_M (in tenths)", max(ims.values()),
        f"removes up to {WORDS.get(tenths, tenths) if tenths != 9 else 'nine'} tenths of the Q3\\_K\\_M loss")
    add("5", "imatrix share, Qwen3-Reranker-4B / EmbeddingGemma (none)", (ims[R4B], ims["EmbeddingGemma-300m"]),
        "nothing for EmbeddingGemma, whose final dense layers it never sees, or Qwen3-Reranker-4B")
    hold_p = [m for m in C.order if status(C, m, "Q3_K_M") or status(C, m, "Q3_K_M+imatrix")]
    hold_a = [m for m in C.order if any(status(C, m, "Q3_K_M" + fx) for fx in ("",) + FIXES)]
    add("5 / abstract", f"models holding at Q3_K_M plain or with imatrix: {', '.join(hold_p)}", len(hold_p),
        f"{WORDS[len(hold_p)]} of sixteen models hold at Q3\\_K\\_M")
    add("5 / abstract", f"... with an adapter where needed: {', '.join(hold_a)}", len(hold_a),
        f"where needed, {WORDS[len(hold_a)]} do")
    add("5 / abstract", "median saving with repairs, all sixteen models", s["fix"]["median"],
        f"median saving over all models {pct(s['fix']['median'])}\\%")
    pr = C.d.get("paired", {}).get(f"{R06}|Q3_K_M+imatrix-Q3_K_M|J")
    if pr:
        add("5", "Qwen3-Reranker-0.6B: imatrix Q3_K_M minus plain Q3_K_M (judged pools) [95% CI]", pr["delta"],
            f"worse, by {-pr['delta']:.4f} [{-pr['hi']:.4f}, {-pr['lo']:.4f}]")
    e5 = C.get("e5-mistral-7b-instruct", "Q3_K_M+imatrix", "J")["delta"] - C.get("e5-mistral-7b-instruct", "Q3_K_M", "J")["delta"]
    add("5", "e5-mistral: imatrix Q3_K_M minus plain (judged pools)", e5, f"On e5-mistral it costs {-e5:.3f}")
    # ---------------------------------------------------------------- Section 5: adapter
    losing = [m for m in C.order if C.get(m, "Q3_K_M+cov_r32", "B" if C.listwise(m) else "J")
              and C.get(m, "Q3_K_M+imatrix", "B" if C.listwise(m) else "J")]
    beats = [m for m in losing if share(C, m, "Q3_K_M+cov_r32") > share(C, m, "Q3_K_M+imatrix")]
    add("5", f"adapter (r32) beats imatrix at Q3_K_M: {', '.join(beats)}", (len(beats), len(losing)),
        f"on {WORDS[len(beats)]} of the {WORDS[len(losing)]} losing models")
    add("5", "trails", len(losing) - len(beats), f"trails it on {WORDS[len(losing) - len(beats)]}")
    add("5", "EmbeddingGemma adapter share", share(C, "EmbeddingGemma-300m", "Q3_K_M+cov_r32"),
        f"EmbeddingGemma {pct(share(C, 'EmbeddingGemma-300m', 'Q3_K_M+cov_r32'))}\\%")
    add("5", "GME adapter worse than plain (share < 0)", share(C, "GME-Qwen2-VL-2B", "Q3_K_M+cov_r32"),
        "GME, where it is worse than plain")
    add("5", "rank 8 KaLM / rank 32 Qwen3-Embedding-0.6B shares",
        (share(C, "KaLM-mini", "Q3_K_M+cov_r8"), share(C, "Qwen3-Embedding-0.6B", "Q3_K_M+cov_r32")),
        f"recovers {pct(share(C, 'KaLM-mini', 'Q3_K_M+cov_r8'))}\\% of KaLM-mini's loss, rank 32 (+40\\,MB) "
        f"{pct(share(C, 'Qwen3-Embedding-0.6B', 'Q3_K_M+cov_r32'))}\\%")
    ad = [m for m, r in rows.items() if "cov" in r["fix"]["config"]]
    add("5", f"models whose smallest equivalent configuration uses the adapter: {', '.join(ad)}", len(ad),
        f"for only {WORDS[len(ad)]} models")
    # ---------------------------------------------------------------- Section 6: the check (calibration, unseen)
    cal, uns = K["calibration"], K["unseen"]
    v, y = np.array([c["ov10"] for c in cal]), np.array([c["safe"] for c in cal])
    add("6", "calibration configurations / safe", (len(cal), int(y.sum())), f"Over {len(cal)} configurations")
    add("6", "safe calibration configurations", int(y.sum()), f"{int(y.sum())} safe)")
    add("6 / abstract", "AUC of the overlap on the calibration set", auc(v, y), f"AUC {auc(v, y):.2f}")
    add("6", "calling all calibration configurations safe", y.mean(), f"{pct(y.mean())}\\% for calling all safe")
    q4 = np.array([c["config"].split("+")[0] in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M") for c in cal])
    add("6", "rule 'Q4_K_M and up'", (q4 == y).mean(), f"{pct((q4 == y).mean())}\\% for ``Q4\\_K\\_M and up''")
    grp_ = np.array([c["model"] for c in cal])
    pred = np.zeros(len(y), bool)
    for m in np.unique(grp_):
        tr = grp_ != m
        pred[~tr] = v[~tr] >= fit_acc(v[tr], y[tr])
    add("6", "right with a threshold fitted on the other models (leave one model out)", (pred == y).mean(),
        f"right for {pct((pred == y).mean())}\\% of configurations")
    called = np.zeros(len(y), bool)
    for m in np.unique(grp_):   # also fitted on the other models (leave one model out)
        tr = grp_ != m
        called[~tr] = v[~tr] >= fit_fsr(v[tr], y[tr])
    add("6", "stricter threshold (false-safe rate <= 5%, leave one model out): safe calls / wrong / cleared of the safe ones",
        (int(called.sum()), int((called & ~y).sum()), int((called & y).sum()), int(y.sum())),
        None)
    vu, yu = np.array([c["ov10"] for c in uns]), np.array([c["safe"] for c in uns])
    th = K["threshold"]
    add("6", "unseen configurations", len(uns), f"to {len(uns)} unseen configurations")
    add("6 / abstract", "AUC on the unseen configurations", auc(vu, yu), f"AUC {auc(vu, yu):.2f}, {pct(((vu >= th) == yu).mean())}\\% right")
    add("abstract", "unseen: calling all safe", yu.mean(), None)
    # level order (bits) as a score: Q8_0 > Q6_K > Q5_K_M > Q4_K_M+imatrix > Q4_K_M > Q3_K_M+imatrix > Q3_K_M
    order = ["Q3_K_M", "Q3_K_M+imatrix", "Q4_K_M", "Q4_K_M+imatrix", "Q5_K_M", "Q6_K", "Q8_0"]
    lo = auc([order.index(c["config"]) for c in cal], y)
    add("6", "AUC of ordering the levels by bits (computed here)", lo, f"against {lo:.2f} for the level order alone")
    E = {k_: x["value"] for k_, x in K["e55_stored"].items()}
    ci = E["auc_ci_models"]
    add("6 (E55)", "overlap AUC, 95% CI with models resampled", ci, f"AUC {auc(v, y):.2f} [{ci[0]:.2f}, {ci[1]:.2f}; models resampled]")
    add("6 (E55)", "AUC of ordering the levels by bits (E55 stored)", E["auc_level_order"],
        f"against {E['auc_level_order']:.2f} for the level order alone")
    add("6 (E55)", "McNemar p, overlap rule vs 'Q4_K_M and up'", E["mcnemar_p_vs_q4_and_up"],
        f"(McNemar $p$ = {E['mcnemar_p_vs_q4_and_up']:.3f})")
    add("6 (E55)", "score-gap ratio AUC, calibration / unseen", (E["auc_score_gap_calibration"], E["auc_score_gap_unseen"]),
        f"reaches AUC {E['auc_score_gap_calibration']:.2f} and {E['auc_score_gap_unseen']:.2f} on unseen configurations")
    add("6 (E55)", "score-gap minus overlap AUC on unseen, 95% CI (below 0 = significantly below)",
        E["dauc_score_gap_minus_overlap_unseen_ci"], f"significantly below the overlap's {auc(vu, yu):.2f}"
        if E["dauc_score_gap_minus_overlap_unseen_ci"][1] < 0 else "NOT significantly below")
    add("6 (E55)", "TREC-COVID verdicts predicted with the DL threshold", E["trec_covid_acc"],
        f"TREC-COVID & 66 & {pct(E['trec_covid_acc'])}\\%")
    add("6 (E55)", "BEIR top-30 lists: wrong of the safe calls", (E["beir_top30_false_safe"], E["beir_top30_safe_calls"]),
        f"({E['beir_top30_false_safe']}/{E['beir_top30_safe_calls']})")
    add("6 (E55)", "wrong safe calls, DL BM25 lists cut to top 30 vs full top 100", (E["dl_b30_false_safe"], E["dl_b100_false_safe"]),
        "nearly doubles the overlap's wrong safe calls" if 1.6 <= E["dl_b30_false_safe"] / E["dl_b100_false_safe"] < 2.0
        else f"ratio {E['dl_b30_false_safe'] / E['dl_b100_false_safe']:.2f}")
    # ---------------------------------------------------------------- Table 2 and NeuCLIR
    for name in ROWS:
        r = T["rows"][name]
        add("Table 2", name, tuple(r[f]["right"] for f in ("ov10", "err") if f in r),
            f"{name} & {r['configurations']} & {cell(r.get('ov10'))} & {cell(r.get('err'))}")
    add("6", "TREC-COVID, DL threshold fitted to 50-query verdicts", T["rows"]["50-query"]["ov10"]["right"],
        f"is right for {pct(T['rows']['50-query']['ov10']['right'])}\\% without TREC-COVID judgments")
    nf = {k: NF["cells"][f"{m}|{cfg}|{ls}"] for k, (m, cfg, ls) in {
        "0.6B Q4": (R06, "Q4_K_M", "nfj2"), "4B Q4": (R4B, "Q4_K_M", "nfj2"), "0.6B Q6": (R06, "Q6_K", "nfj2"),
        "0.6B Q6 BM25": (R06, "Q6_K", "nfb"), "4B Q6": (R4B, "Q6_K", "nfj2"), "4B Q6 BM25": (R4B, "Q6_K", "nfb")}.items()}
    lost = {k: c["hi"] < 0 for k, c in nf.items()}
    add("3", "NeuCLIR judged pools, Q4_K_M: 0.6B loss (recurs) / 4B (interval includes 0)", (nf["0.6B Q4"]["delta"], nf["4B Q4"]["delta"]),
        "loss recurs on the judged pools of TREC-COVID and NeuCLIR" if lost["0.6B Q4"] and not lost["4B Q4"] else "NOT as in the paper")
    add("7", "NeuCLIR Q6_K equivalent: judged pools / BM25 lists, 0.6B and 4B",
        tuple(nf[k]["tost"] for k in ("0.6B Q6", "4B Q6", "0.6B Q6 BM25", "4B Q6 BM25")),
        "safe level Q6\\_K holds only on the judged pools" if nf["0.6B Q6"]["tost"] and nf["4B Q6"]["tost"]
        and not (nf["0.6B Q6 BM25"]["tost"] or nf["4B Q6 BM25"]["tost"]) else "NOT as in the paper")
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=str(REPO / "results/cells.json"))
    ap.add_argument("--check", default=str(REPO / "results/check.json"))
    ap.add_argument("--transfer", default=str(REPO / "results/transfer.json"))
    ap.add_argument("--neuclir", default=str(REPO / "results/neuclir.json"))
    ap.add_argument("--tex", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    C = Cells(json.loads(Path(a.cells).read_text(encoding="utf-8")))
    K = json.loads(Path(a.check).read_text(encoding="utf-8"))
    N = numbers(C, K, *(json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.transfer, a.neuclir)))
    tex = Path(a.tex).read_text(encoding="utf-8") if a.tex else None
    norm = (lambda t: re.sub(r"\s+", " ", t)) if tex else None
    bad = 0
    for n in N:
        st = ""
        if n["phrase"] is None:
            print(f"INFO    [{n['section']}] {n['what']}: {n['value']}")
            continue
        if tex is not None:
            ok = norm(n["phrase"]) in norm(tex)
            bad += not ok
            st = "OK      " if ok else "MISSING "
        print(f"{st}[{n['section']}] {n['what']}: {n['value']}\n          paper: \"{n['phrase']}\"")
    if a.json:
        print(json.dumps(N, indent=1, default=float))
    if tex is not None:
        k = sum(n["phrase"] is not None for n in N)
        print(f"\n{k - bad} of {k} phrases found in {a.tex}")


if __name__ == "__main__":
    main()
