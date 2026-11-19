"""Side checks the paper cites that are only analyses of stored per-query data -> results/side.json (via cells.py).

Each entry recomputes one quoted number from the per-query archive (or from the cells pipeline's own per-query rows) and
carries the value the experiment stored, so the two can be compared:

  e22_trec_covid   TREC-COVID judged pools / BM25 lists, Qwen3-Reranker GGUF levels vs F16 (E22 analyze22.py; the
                   0.6B model's Q4_K_M loss "0.017", Sec. 3)
  e11_miracl       MIRACL-de, Qwen3-Reranker-0.6B levels vs F16 (E11 analyze.py de_block; "0.016", Sec. 3)
  e8_beir30        BEIR top-30 pools (six sets pooled), both Qwen3 rerankers, Q4_K_M vs F16 (E8 analyze_rr.py; "cannot
                   be told apart", Sec. 3). Needs P1's set files (qrels of the top-30 pools), which are not in the
                   per-query archive: computed only when they are found under --extra-root
  e17_full_corpus  8.8M MS MARCO passages, both sides quantized, exact search (E17 analyze17e.py report stage, from the
                   top-1000 caches results/cache/exactE_*.npz; "Q5_K_M loses 0.009, only Q6_K equivalent", Sec. 4)
  label_density    judgment thinning on the DL judged pools, llama.cpp Qwen3-Reranker ladders
                   (analysis/label_density.py; "shrinks such differences 1.5-5x", "at most 22% of random draws", Sec. 3)
  holm_imatrix     Holm over the imatrix-versus-plain tests at Q3_K_M (analysis/holm_imatrix.py; "15 tests ... the 0.6B
                   reranker's is borderline (p_adj ~ 0.05)", Sec. 5), from the per-query rows of the cells pipeline
  fp8_w8a8         FP8 W8A8 weights in vLLM vs the bf16 arm with the same settings, DL19-23 human, per model (E14
                   analyze14.py, E21 analyze21b.py, E18 analyze18.py, E26 analyze26.py; "FP8 weights and activations in
                   vLLM are equivalent for all 14 models tested", Sec. 4). RankZephyr (E9/E8 bases) and
                   Qwen3-Embedding-4B (vectors) stay stored records
  e46_calibration  imatrix calibration texts for Qwen3-Embedding-0.6B on DL (E46 ana46.py, per-query rows raw46): mean
                   deltas, "minus MS MARCO" differences and recovered shares ("the four target corpora cost at most
                   0.006 more than MS MARCO on DL, and 16 chunks suffice", "queries alone recover 13% instead of 47%",
                   Sec. 5). Means only: the intervals stay E46's; the Wikitext arm (E44, vectors) is a stored record
  throughput       llama.cpp reranker throughput per weight level relative to F16, same server config (E8 tp_llama runs:
                   SciFact top-30 workload, 13 docs per /v1/rerank; "Weight-only formats leave llama.cpp throughput flat
                   (+-5%)", Sec. 4). A summary of stored measurements, nothing to recompute
  e55_luck         E35 anatomy for Qwen3-Reranker-0.6B, judged pools (E55 ana55c.py; "+0.010" imatrix score error,
                   "+0.034" plain Q3_K_M beyond its expected loss, Sec. 5)

Statistics: src/stats.py (the E9 / P1 definitions, the same draws); per-experiment specifics are noted per function.
"""
import json
import math
import re
from pathlib import Path

import numpy as np

from stats import boot, human, ndcg, order

X = "experiments"


# ------------------------------------------------------------------ helpers
def _walk(x, path):
    for k in path:
        x = x[k]
    return x


def _scores(S, d, sn):
    x = S.json(f"{d}/{sn}.json")
    return None if x is None else x["scores"]


def p1_rows(pool, sn, b, a):
    """P1 analyze.py per_query (d10 only): queries in pool order, skipped unless both arms scored them and a positively
    judged passage is among the base's candidates (no human filter)."""
    rows = []
    for q in pool["qids"]:
        if q not in b or q not in a:
            continue
        sb, sa, rel = b[q], a[q], pool["rel"][q]
        if not (set(sb) & set(rel)):
            continue
        ob, oa = order(sb), order(sa)
        b10, a10 = ndcg(ob, rel, 10), ndcg(oa, rel, 10)
        rows.append(dict(set=sn, q=q, b10=b10, a10=a10, d10=a10 - b10))
    return rows


def _cmp(new, stored, keys=("delta", "lo", "hi", "p", "tost")):
    """Field-wise comparison of a recomputed statistic with the stored one (exact float equality)."""
    out = {}
    for k in keys:
        if k in new and k in stored and stored[k] is not None:
            a, b = new[k], stored[k]
            out[k] = (a == b) if isinstance(a, bool) or isinstance(b, bool) else (abs(a - b) if a is not None else None)
    ok = all((v is True) or (isinstance(v, float) and v == 0.0) for v in out.values())
    return dict(diff=out, identical=ok)


def _p1_stored(x):
    """P1/E9 stored d10 record {delta, ci, ci90, p, tost} -> flat fields."""
    d = x["d10"] if "d10" in x else x
    return dict(delta=d["delta"], lo=d["ci"][0], hi=d["ci"][1], p=d.get("p"), tost=d.get("tost"), n=x.get("n"))


def _flat(st):
    return {k: st[k] for k in ("delta", "lo", "hi", "lo90", "hi90", "p", "tost", "n") if k in st}


# ------------------------------------------------------------------ registry
def side_registry():
    E22, E11, E8, E17 = (f"{X}/E22_trec_covid", f"{X}/E11_german", f"{X}/E8_weight_quant", f"{X}/E17_scale_msmarco")
    R = []
    # E22 TREC-COVID: every llama.cpp Qwen3-Reranker level vs its F16 arm (analyze22.py RR), judged pools and BM25 lists
    for m in ("l06", "l4b"):
        for lv in ("q8_0", "q6_k", "q4_k_m", "q3_k_m"):
            for sn in ("covj", "covb"):
                R.append(dict(name=f"e22|{m}|{lv}|{sn}", kind="pool_pair", exp="E22", by="analyze22.py",
                              pools=f"{E22}/data/pools.json", sets=[sn], base=f"{E22}/results/raw/{m}/f16",
                              arm=f"{E22}/results/raw/{m}/{lv}", stored=(f"{E22}/results/summary.json", [f"rr|{m}|{lv}|{sn}"]),
                              quote="Sec. 3: the 0.6B model's Q4_K_M loss recurs on TREC-COVID (0.017)"
                              if (m, lv, sn) == ("l06", "q4_k_m", "covj") else None))
    # E11 MIRACL-de: Qwen3-Reranker-0.6B llama.cpp levels vs F16 (analyze.py de_block, key q06w|<arm>|mir)
    for lv in ("q8_0_deployed", "q6_k", "q5_k_m", "q4_k_m", "iq4_xs", "q3_k_m", "q2_k"):
        R.append(dict(name=f"e11|q06|{lv}|mir", kind="pool_pair", exp="E11", by="analyze.py",
                      pools={"mir": f"{E11}/data/sets/mir.json"}, sets=["mir"], base=f"{E11}/results/raw/q06/f16",
                      arm=f"{E11}/results/raw/q06/{lv}", stored=(f"{E11}/results/summary.json", [f"q06w|{lv}|mir"]),
                      quote="Sec. 3: ... and German MIRACL-de (0.016)" if lv == "q4_k_m" else None))
    # E8 BEIR top-30 pools (six sets pooled, P1 GROUPS order), Q4_K_M vs F16, both Qwen3 rerankers
    B30 = ["scifact30", "nfcorpus30", "fiqa30", "scidocs30", "arguana30", "trec-covid30"]
    for m, f in (("q06", "summary_q06_core.json"), ("q4b", "summary_q4b.json")):
        R.append(dict(name=f"e8|{m}|q4_k_m|beir30", kind="pool_pair", exp="E8", by="analyze_rr.py",
                      pools={sn: f"{X}/P1_c1_pilot/data/qwen3_{sn}.json" for sn in B30}, sets=B30,
                      base=f"{E8}/results/raw/{m}/f16", arm=f"{E8}/results/raw/{m}/q4_k_m",
                      stored=(f"{E8}/results/{f}", ["f16|q4_k_m|BEIR top-30 (sparse)"]),
                      quote="Sec. 3: on these BEIR reranking pools (six sets), Q4_K_M cannot be told apart from 16 bits "
                            "for either Qwen3 reranker",
                      needs="P1 set files experiments/P1_c1_pilot/data/qwen3_<set>.json (not in the per-query archive)"))
    # E17 full corpus, exact search, both sides quantized (and queries only / documents only)
    for lv, ix, qa in (("FP8 weights", "v_fp8w", "v_fp8w"), ("Q6_K", "lp_q6_k", "ll_q6_k"),
                       ("Q5_K_M", "lp_q5_k_m", "ll_q5_k_m"), ("Q4_K_M", "lp_q4_k_m", "ll_q4km"),
                       ("Q3_K_M", "lp_q3_k_m", "ll_q3_k_m")):
        for setup, q, i in (("both", qa, ix), ("queries", qa, "v_bf16"), ("documents", "v_bf16", ix)):
            R.append(dict(name=f"e17|full|{setup}|{lv}", kind="e17", exp="E17", by="analyze17e.py report",
                          cache=f"{E17}/results/cache", index=i, qarm=q, size="full",
                          stored=(f"{E17}/results/summary_e.json", [f"full|{setup}|{lv}"]),
                          quote="Sec. 4: 8.8M passages, Q5_K_M loses 0.009, only Q6_K stays equivalent"
                          if setup == "both" and lv in ("Q5_K_M", "Q6_K") else None))
    # FP8 W8A8 (vLLM): every record paper/data.py quality_rows() `w8` read, where per-candidate scores are distributed
    E14R, E18R, E21R, E12R, E9R, E26R = (f"{X}/{e}/results/raw" for e in (
        "E14_fp8_compiled_equivalence", "E18_table_gapfill", "E21_precision_ladder", "E12_fp8_kv_architecture",
        "E9_dl21_23_dense", "E26_granite_encoders"))
    S14, S21, S18, S26 = (f"{X}/E14_fp8_compiled_equivalence/results/summary.json",
                          f"{X}/E21_precision_ladder/results/summary_b.json", f"{X}/E18_table_gapfill/results/summary.json",
                          f"{X}/E26_granite_encoders/results/summary.json")
    T14, W8 = "FP8 compiled − bf16 compiled", "FP8 W8A8 weights"
    fp8 = [(m, "J", f"{E14R}/{m}/c_bf16_a", f"{E14R}/{m}/c_w8a8", S14, f"{m}|{T14}|judged pools|DL19-23 human", "E14")
           for m in ("v06", "v4b", "mxl", "q8b")]
    fp8.append(("jina", "B", f"{E14R}/jina/c_bf16_a", f"{E14R}/jina/c_w8a8", S14, f"jina|{T14}|BM25 top-100|DL19-23 human", "E14"))
    for lab, b, a in (("lb-reranker-0.5B", f"{E12R}/lb-0.5b/fi_bf16", f"{E21R}/lb-0.5b/fi_w8a8"),
                      ("harrier-270m", f"{E12R}/harrier-270m/fi_bf16", f"{E21R}/harrier-270m/fi_w8a8"),
                      ("KaLM-mini", f"{E12R}/kalm-mini/fi_bf16", f"{E21R}/kalm-mini/fi_w8a8"),
                      ("GME-Qwen2-VL-2B", f"{E12R}/gme-2b/fi_bf16", f"{E21R}/gme-2b/fi_w8a8"),
                      ("bge-reranker-v2-gemma", f"{E9R}/gem/fi_bf16_a", f"{E21R}/gem/fi_w8a8"),
                      ("Qwen3-Embedding-0.6B", f"{E9R}/qwen3emb/fi_bf16_a", f"{E21R}/qwen3emb/fi_w8a8"),
                      ("e5-mistral-7b-instruct", f"{E9R}/e5mistral/fi_bf16_a", f"{E21R}/e5mistral/fi_w8a8")):
        fp8.append((lab, "J", b, a, S21, f"rr|{lab}|{W8}|judged pools|DL19-23 human", "E21"))
    fp8.append(("mxb", "J", f"{E18R}/mxb/e_fa_bf16", f"{E18R}/mxb/e_fa_w8a8", S18,
                "mxb|e_fa_w8a8|e_fa_bf16|judged pools|DL19-23 human", "E18"))
    fp8.append(("granite-311m", "J", f"{E26R}/g311/bf16", f"{E26R}/g311/fp8", S26,
                f"granite-embedding-311m-multilingual-r2 (vLLM)|{W8}|DL19-23 human", "E26"))
    for m, bed, b, a, f, key, exp in fp8:
        R.append(dict(name=f"fp8|{m}|{bed}", kind="dl_pair", exp=exp, by="analyze (E9 analyze9.stats)", bed=bed,
                      base=b, arm=a, stored=(f, [key]),
                      quote="Sec. 4: FP8 weights and activations in vLLM are equivalent for all 14 models tested"
                      if m == "v06" else None))
    R.append(dict(name="e46_calibration|q06|DL", kind="e46", exp="E46", by="ana46.py",
                  raw=f"{X}/E46_imatrix_calibration/results/raw46", stored=(f"{X}/E46_imatrix_calibration/results/summary46_dl.json", ["q06", "arms"]),
                  quote="Sec. 5: target corpora cost at most 0.006 more than MS MARCO on DL; 16 chunks suffice; Wikitext "
                        "costs 0.011; queries alone recover 13% instead of 47%"))
    R.append(dict(name="throughput|llama.cpp rerankers", kind="throughput", exp="E8", by="tp_llama.py / analyze_tp.py",
                  runs=f"{E8}/results/tp_llama/runs.jsonl", stored=(f"{E8}/results/tables_tp_llama.md", []),
                  quote="Sec. 4: weight-only formats leave llama.cpp throughput flat (+-5%)"))
    R.append(dict(name="label_density|rerankers", kind="label_density", exp="analysis", by="label_density.py",
                  stored=("analysis/label_density.json", []),
                  quote="Sec. 3: thinning shrinks such differences 1.5-5x; at most 22% of random draws"))
    R.append(dict(name="holm_imatrix", kind="holm", exp="analysis", by="holm_imatrix.py",
                  stored=("analysis/holm_imatrix_results.md", []),
                  quote="Sec. 5: corrected for the 15 imatrix-versus-plain tests (Holm), ... borderline (p_adj ~ 0.05)"))
    R.append(dict(name="e55_luck|l06|J", kind="e55_luck", exp="E55", by="ana55c.py (E35 anatomy35.per_query)",
                  stored=(f"{X}/E55_cpu_checks/results/c55.json", ["l06", "J"]),
                  quote="Sec. 5: the imatrix shrinks the score error (worth +0.010), plain Q3_K_M +0.034 above the "
                        "expected loss"))
    # E49 addendum (2026-11-17): KaLM-mini plain Q3_K_M + cov adapter on TREC-COVID (vectors not distributed: stored record)
    for arm in ("cov_r8", "cov_r32"):
        for lab in ("J", "B"):
            R.append(dict(name=f"e49|kalm|{arm}|cov{lab.lower()}", kind="stored_rec", exp="E49", by="ana49ood_r8.py (ana46)",
                          stored=(f"{X}/E49_cov_main_table/results/summary49_ood_r8.json", [f"kalm|cov|{arm}", lab]),
                          rec=["rec_all", lab],
                          quote="Sec. 5: rank 8 (+9 MB) recovers 97% of KaLM-mini's loss ..., also on TREC-COVID"
                          if (arm, lab) == ("cov_r8", "J") else None))
    return R


# ------------------------------------------------------------------ evaluators
def ev_stored_rec(S, e, extra=None):
    """A stored per-arm record (no per-query data distributed): delta, 95% CI, TOST and the recovered share."""
    f, path = e["stored"]
    x = S.json(f)
    if x is None:
        return dict(status="inputs not distributed", needs=f)
    o = x[path[0]][path[1]]
    r = x[path[0]][e["rec"][0]][e["rec"][1]]
    v = dict(delta=o["d"], lo=o["ci"][0], hi=o["ci"][1], tost=o["tost"],
             recovered=None if not r else r["rec"], rec_lo=None if not r else r["ci"][0], rec_hi=None if not r else r["ci"][1])
    return dict(status="stored record", value=v, stored=v, check=dict(identical=None, note="vectors not distributed"))
def _find(S, rel, extra):
    """Path of `rel` under the archive root, else under the extra root (inputs not distributed), else None."""
    if S.path(rel).exists():
        return S.path(rel)
    if extra and (Path(extra) / rel).exists():
        return Path(extra) / rel
    return None


def ev_pool_pair(S, e, extra=None):
    if isinstance(e["pools"], str):
        P = S.json(e["pools"])
    else:
        P = {}
        for sn, rel in e["pools"].items():
            p = _find(S, rel, extra)
            if p is None:
                return dict(status="inputs not distributed", needs=e.get("needs"))
            P[sn] = json.loads(p.read_text())
    rows = []
    for sn in e["sets"]:
        b, a = _scores(S, e["base"], sn), _scores(S, e["arm"], sn)
        if b is None or a is None:
            return dict(status="scores missing")
        rows += p1_rows(P[sn], sn, b, a)
    st = boot([r["d10"] for r in rows])
    st["base"] = float(np.mean([r["b10"] for r in rows]))
    stored = _p1_stored(_walk(S.json(e["stored"][0]), e["stored"][1]))
    return dict(status="ok", value=_flat(st) | {"base": st["base"]}, stored=stored, check=_cmp(st, stored))


def ev_dl_pair(S, e, extra=None):
    """Arm vs base over the bed's five DL sets, DL19-23 human scope (Store.pair_rows: E9 analyze9.per_query), E9 boot."""
    rows = S.pair_rows(e["base"], e["arm"], e["bed"])
    if rows is None:
        return dict(status="scores missing")
    st = boot([r["d10"] for r in rows])
    st["base"] = float(np.mean([r["b10"] for r in rows]))
    stored = _p1_stored(_walk(S.json(e["stored"][0]), e["stored"][1]))
    return dict(status="ok", value=_flat(st) | {"base": st["base"]}, stored=stored, check=_cmp(st, stored))


def ev_e46(S, e, extra=None):
    """Per arm and bed: mean delta (vs the 0.6B F16 of E16), paired mean difference to the MS MARCO imatrix of the same
    level (queries both arms scored), recovered = 1 - delta / delta_plain; compared with summary46_dl.json."""
    arms = {"q3": None, "q3_ims": "q3", "q3_ic16": "q3", "q3_ic64": "q3", "q3_imsp": "q3", "q3_imsq": "q3",
            "q3_icov": "q3", "q3_isci": "q3", "q3_infc": "q3", "q3_iarg": "q3",
            "q4": None, "q4_ims": "q4", "q4_icov": "q4", "q4_isci": "q4", "q4_infc": "q4", "q4_iarg": "q4"}
    st = _walk(S.json(e["stored"][0]), e["stored"][1])
    rows = {a: S.json(f"{e['raw']}/q06_dl_{a}.json")["rows"] for a in arms}
    out, worst = {}, 0.0
    for a, plain in arms.items():
        for bed in ("J", "B"):
            r = rows[a][bed]
            d = float(np.mean([x["d10"] for x in r.values()]))
            v = dict(delta=d)
            sv = st[a][bed]
            sd = dict(delta=sv["d"])
            if plain:
                ims = plain + "_ims"
                if a != ims:
                    ks = [k for k in r if k in rows[ims][bed]]
                    v["minus_msmarco"] = float(np.mean([r[k]["d10"] - rows[ims][bed][k]["d10"] for k in ks]))
                    sd["minus_msmarco"] = sv["vs_ims"]["delta"]
                dp = float(np.mean([x["d10"] for x in rows[plain][bed].values()]))
                v["recovered"] = 1 - d / dp
                sd["recovered"] = sv["rec"]["rec"]
            diff = {k: abs(v[k] - sd[k]) for k in v}
            worst = max([worst] + list(diff.values()))
            out[f"{a}|{bed}"] = dict(value=v, stored=sd)
    tc = [out[f"{a}|{b}"]["value"]["minus_msmarco"] for a in ("q3_icov", "q3_isci", "q3_infc", "q3_iarg") for b in "JB"]
    return dict(status="ok", arms=out,
                value=dict(target_corpora_max_cost=-min(tc), queries_only_recovered_J=out["q3_imsq|J"]["value"]["recovered"],
                           msmarco_recovered_J=out["q3_ims|J"]["value"]["recovered"],
                           chunks16_minus_msmarco_J=out["q3_ic16|J"]["value"]["minus_msmarco"],
                           wikitext_minus_msmarco_J_stored=st["E44:q3_iwk"]["J"].get("vs_ims", {}).get("delta")),
                check=dict(max_abs_diff=worst, identical=worst < 1e-12,
                           note="means only (the E46 intervals are not recomputed); differences up to 2.2e-16 come from "
                                "the summation order of the means; Wikitext = E44 vector arm, stored"))


def ev_throughput(S, e, extra=None):
    """pairs/s of every level / pairs/s of F16 in the same config (tag <level>__<config>, 4B tags prefixed 4b_)."""
    runs = [json.loads(l) for l in S.path(e["runs"]).read_text().splitlines() if l.strip()]
    tp = {}
    for r in runs:
        if r.get("status") != "ok":
            continue
        lv, _, cfg = r["tag"].partition("__")
        model = "4B" if lv.startswith("4b_") else "0.6B"
        tp[(model, lv.removeprefix("4b_"), cfg)] = r["pairs_per_s"]
    rel = {}
    for (m, lv, cfg), v in tp.items():
        f = tp.get((m, "f16", cfg))
        if f and lv != "f16":
            rel[f"{m}|{lv}|{cfg}"] = v / f - 1
    weight = {k: v for k, v in rel.items() if k.split("|")[1] not in ("bf16",)}
    per_model = {m: dict(min=min(v for k, v in weight.items() if k.startswith(m + "|")),
                         max=max(v for k, v in weight.items() if k.startswith(m + "|"))) for m in ("0.6B", "4B")}
    return dict(status="ok", relative=rel, value=per_model,
                note="relative pairs/s vs F16 in the same config; includes IQ and Q2_K files; embedder docs/s (E8 "
                     "emb throughput) are not in runs.jsonl")


def ev_e17(S, e, extra=None):
    """analyze17e.report for one comparison: reference = bf16 queries on the bf16 index, same corpus size; per query
    nDCG@10 of the exact top-1000 (E9 ndcg on integer passage ids against the DL19/20 judged-pool qrels); E9 boot."""
    c = Path(S.root) / e["cache"]
    if not (c / "exactE_v_bf16.npz").exists():
        return dict(status="cache missing")
    pools = S.pools()
    rel = {}
    for sn in ("dl19j", "dl20j"):
        for q in pools[sn]["qids"]:
            rel[q] = {int(d): g for d, g in pools[sn]["rel"][q].items()}

    def run(ix, qa):
        z = np.load(c / f"exactE_{ix}.npz")
        qk, arms = list(z["qk"]), list(z["arms"])
        a = arms.index(qa)
        I = z[f"i_{e['size']}"]
        out = {}
        for r, q in enumerate(qk):
            q = str(q)
            if q not in rel or not rel[q]:
                continue
            out[q] = ndcg([int(x) for x in I[a * len(qk) + r]], rel[q], 10)
        return out
    base, oth = run("v_bf16", "v_bf16"), run(e["index"], e["qarm"])
    qs = [q for q in base if q in oth]
    st = boot([oth[q] - base[q] for q in qs])
    st["base"] = float(np.mean([base[q] for q in qs]))
    x = _walk(S.json(e["stored"][0]), e["stored"][1])
    stored = dict(delta=x["delta"], lo=x["ci"][0], hi=x["ci"][1], p=x["p"], tost=x["tost"], n=x["n"])
    return dict(status="ok", value=_flat(st) | {"base": st["base"]}, stored=stored, check=_cmp(st, stored))


# label density (analysis/label_density.py), llama.cpp Qwen3-Reranker ladders only
LD_R, LD_SEED, LD_NB_DRAW = 50, 0, 1000
LD_SCHEMES = ["full", "frac25", "three", "one", "best1"]


def _ld_ndcg(ranked, rel, k=10):
    dcg = sum(rel.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def _ld_thin(rel, scheme, rng):
    if scheme == "full":
        return rel
    if scheme == "frac25":
        keep = {d: g for d, g in rel.items() if rng.random() < 0.25}
        if not keep:
            d = sorted(rel)[rng.integers(len(rel))]
            keep = {d: rel[d]}
        return keep
    if scheme == "best1":
        top = max(rel.values())
        c = sorted(d for d, g in rel.items() if g == top)
        return {c[rng.integers(len(c))]: 1}
    hi = sorted(d for d, g in rel.items() if g >= 2) or sorted(rel)
    k = 1 if scheme == "one" else min(3, len(hi))
    return {d: 1 for d in rng.choice(hi, size=k, replace=False)}


def _ld_boot(d, nb, rng):
    d = np.asarray(d, float)
    bm = d[rng.integers(0, len(d), (nb, len(d)))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    lo90, hi90 = np.percentile(bm, [5, 95])
    return float(d.mean()), float(lo), float(hi), bool(lo90 > -0.01 and hi90 < 0.01)


def ev_label_density(S, e, extra=None):
    pools = S.pools()
    J = [f"dl{y}j" for y in (19, 20, 21, 22, 23)]
    Q = []
    for sn in J:
        s = pools[sn]
        for q in s["qids"]:
            rel = {d: g for d, g in s["rel"][q].items() if g > 0 and d in set(s["cands"][q])}
            if rel and human(sn, q):
                Q.append((sn, q, rel))
    rng = np.random.default_rng(LD_SEED)
    D = {sc: [[_ld_thin(rel, sc, rng) for _, _, rel in Q] for _ in range(1 if sc == "full" else LD_R)] for sc in LD_SCHEMES}
    R18, R9 = f"{X}/E18_table_gapfill/results/raw", f"{X}/E9_dl21_23_dense/results/raw"
    arms = []
    for key, lab in (("l06", "Qwen3-Reranker-0.6B"), ("l4b", "Qwen3-Reranker-4B")):
        arms.append((lab, "F16 rerun", f"{R18}/{key}/f16_b"))
        for lv in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M"):
            d = f"{R9}/l06/q4km" if (key, lv) == ("l06", "Q4_K_M") else f"{R18}/{key}/{lv.lower()}"
            arms.append((lab, lv, d))
    stored = {(r["model"], r["arm"]): r for r in S.json(e["stored"][0])}
    res, worst = [], 0.0
    for lab, lv, d in arms:
        key = "l06" if "0.6B" in lab else "l4b"
        base = {sn: _scores(S, f"{R18}/{key}/f16", sn) for sn in J}
        arm = {sn: _scores(S, d, sn) for sn in J}
        idx = [i for i, (sn, q, _) in enumerate(Q) if base[sn].get(q) and arm[sn].get(q)]
        ob = {i: order(base[Q[i][0]][Q[i][1]]) for i in idx}
        oa = {i: order(arm[Q[i][0]][Q[i][1]]) for i in idx}
        row = dict(model=lab, arm=lv, n=len(idx))
        for sc in LD_SCHEMES:
            nb = np.array([[_ld_ndcg(ob[i], dr[i]) for i in idx] for dr in D[sc]])
            per_draw = np.array([[_ld_ndcg(oa[i], dr[i]) for i in idx] for dr in D[sc]]) - nb
            mean_d, lo, hi, tost = _ld_boot(per_draw.mean(0), 10_000, np.random.default_rng(0))
            r1 = np.random.default_rng(1)
            one = [_ld_boot(x, LD_NB_DRAW, r1) for x in per_draw]
            row[sc] = dict(delta=mean_d, ci=[lo, hi], tost=tost, base=float(nb.mean()), rel=float(mean_d / nb.mean()),
                           draw_equiv=float(np.mean([o[3] for o in one])), draw_loss=float(np.mean([o[2] < 0 for o in one])),
                           draw_delta_sd=float(np.std([o[0] for o in one])),
                           draw_ci_width=float(np.mean([o[2] - o[1] for o in one])))
        s = stored.get((lab, lv))
        diff = max(abs(row[sc][k] - s[sc][k]) for sc in LD_SCHEMES for k in ("delta", "base", "draw_equiv", "draw_loss",
                                                                                 "draw_delta_sd", "draw_ci_width")) if s else None
        worst = max(worst, diff or 0.0)
        row["max_abs_diff_vs_stored"] = diff
        res.append(row)
    q4 = [r for r in res if r["arm"] == "Q4_K_M"]
    ratios = [r["full"]["delta"] / r[sc]["delta"] for r in q4 for sc in LD_SCHEMES[1:]]
    loss = [r[sc]["draw_loss"] for r in q4 for sc in LD_SCHEMES[1:]]
    sq4 = [stored[(r["model"], "Q4_K_M")] for r in q4]
    sratios = [s["full"]["delta"] / s[sc]["delta"] for s in sq4 for sc in LD_SCHEMES[1:]]
    return dict(status="ok", rows=res,
                value=dict(q4_shrink_min=min(ratios), q4_shrink_max=max(ratios), q4_draw_loss_max=max(loss)),
                stored=dict(q4_shrink_min=min(sratios), q4_shrink_max=max(sratios),
                            q4_draw_loss_max=max(s[sc]["draw_loss"] for s in sq4 for sc in LD_SCHEMES[1:])),
                check=dict(max_abs_diff_all_rows=worst, identical=worst == 0.0),
                note="ratios = full delta / thinned delta of the two Q4_K_M reranker rows over the four thinned schemes")


def holm(ps):
    """Holm step-down adjusted p-values (monotone, capped at 1), in input order."""
    m, run, adj = len(ps), 0.0, [None] * len(ps)
    for rank, i in enumerate(sorted(range(m), key=lambda i: ps[i])):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def _holm_stored(S, rel):
    """Parse the stored per-model tables of analysis/holm_imatrix_results.md -> {(label, bed): (diff, p, holm_bed)}."""
    p = S.path(rel)
    out, bed = {}, None
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"## (J|B) ", line)
        if m:
            bed = m.group(1)
            continue
        c = [x.strip() for x in line.strip("|").split("|")]
        if bed and len(c) >= 7 and re.match(r"^[−+-]?\d", c[1] or "x"):
            num = lambda s: float(s.replace("−", "-").split()[0])  # noqa: E731
            out[(c[0], bed)] = (num(c[3]), float(c[4]), float(c[5]))
    return out


HOLM_LABEL = {"Qwen3-Reranker-0.6B (llama.cpp)": "Qwen3-Reranker-0.6B", "GME-Qwen2-VL-2B": "GME-2B",
              "granite-embedding-311m": "granite-r2-311m", "jina-embeddings-v5-text-nano": "jina-v5-text-nano"}


def ev_holm(S, e, perq, models):
    """Paired imatrix - plain at Q3_K_M per model and bed from the cells pipeline's per-query rows (queries sorted by
    key, E9 boot with default_rng(0)); Holm within J (the paper's family), within B and over J + B."""
    tests = []
    for m in models:
        for bed in ("J", "B"):
            rp, ri = perq.get((m, "Q3_K_M", bed)), perq.get((m, "Q3_K_M+imatrix", bed))
            if not (rp and ri):
                continue
            a = {r["key"]: r["d10"] for r in rp}
            b = {r["key"]: r["d10"] for r in ri}
            ks = sorted(set(a) & set(b))
            st = boot(np.array([b[k] for k in ks]) - np.array([a[k] for k in ks]))
            tests.append(dict(model=m, bed=bed, n=len(ks), n_plain=len(a), n_ims=len(b), diff=st["delta"], lo=st["lo"],
                              hi=st["hi"], p=st["p"]))
    for name, fam in (("J", [t for t in tests if t["bed"] == "J"]), ("B", [t for t in tests if t["bed"] == "B"]),
                      ("J+B", tests)):
        for t, adj in zip(fam, holm([t["p"] for t in fam])):
            t[f"holm_{name}"] = adj
    st = _holm_stored(S, e["stored"][0])
    worst_p, worst_d, unmatched = 0.0, 0.0, []
    for t in tests:
        s = st.get((HOLM_LABEL.get(t["model"], t["model"]), t["bed"]))
        if s is None:
            unmatched.append(f"{t['model']}|{t['bed']}")
            continue
        t["stored"] = dict(diff=s[0], p=s[1], holm_bed=s[2])
        worst_d = max(worst_d, abs(round(t["diff"], 4) - s[0]))
        worst_p = max(worst_p, abs(round(t["p"], 4) - s[1]), abs(round(t[f"holm_{t['bed']}"], 4) - s[2]))
    r06 = next((t for t in tests if t["model"].startswith("Qwen3-Reranker-0.6B") and t["bed"] == "J"), None)
    return dict(status="ok", tests=tests, family_sizes={b: sum(t["bed"] == b for t in tests) for b in "JB"},
                value=dict(r06_J_p=r06 and r06["p"], r06_J_holm=r06 and r06["holm_J"]),
                check=dict(max_abs_diff_4dp_diff=worst_d, max_abs_diff_4dp_p=worst_p, unmatched=unmatched,
                           identical=worst_d == 0 and worst_p == 0 and not unmatched,
                           note="stored values are the 4-decimal table of holm_imatrix_results.md"))


def _logit(v):
    v = np.clip(v, 1e-9, 1 - 1e-9)
    return np.log(v) - np.log1p(-v)


def _dcg_rows(G, order_, k=10):
    w = 1.0 / np.log2(np.arange(2, k + 2))
    return (G[order_[:, :k]] * w[: min(k, order_.shape[1])]).sum(1)


def anatomy_rows(pool, sn, B, Q, rng, draws, logit=False):
    """E35 anatomy35.per_query, reduced to obs / sim / beyond / sdrel (the same draws: the Gaussian null `sim_g` is
    drawn first, as there, so the shuffled null sees the same generator state)."""
    out = []
    for q in pool["qids"]:
        if q not in B or q not in Q or not B[q] or not Q[q] or not human(sn, q):
            continue
        rel = pool["rel"][q]
        if not (set(B[q]) & set(rel)):
            continue
        ob = order(B[q])
        x = np.array([B[q][d] for d in ob], dtype=np.float64)
        y = np.array([Q[q][d] for d in ob], dtype=np.float64)
        if logit:
            x, y = _logit(x), _logit(y)
        g = np.array([rel.get(d, 0) for d in ob], dtype=np.float64)
        I = sum(v / math.log2(i + 2) for i, v in enumerate(sorted(rel.values(), reverse=True)[:10]))
        n = len(x)
        base = _dcg_rows(g, np.arange(n)[None])[0] / I
        obs = _dcg_rows(g, np.argsort(-y, kind="stable")[None])[0] / I - base
        ds = y - x
        if np.ptp(x) > 0:
            b, a = np.polyfit(x, ds, 1)
        else:
            b, a = 0.0, ds.mean()
        e = ds - (a + b * x)
        sd = e.std()
        fit = a + (1 + b) * x
        if sd > 0:
            rng.normal(0.0, sd, (draws, n))   # Gaussian null of anatomy35 (not used here; keeps the generator in step)
        ep = np.repeat(e[None], draws, 0)
        for s0 in range(0, n, 10):
            blk = ep[:, s0:s0 + 10]
            ep[:, s0:s0 + 10] = np.take_along_axis(blk, rng.random(blk.shape).argsort(1), 1)
        sim = (_dcg_rows(g, np.argsort(-(fit[None] + ep), axis=1, kind="stable")) / I - base).mean()
        out.append(dict(obs=obs, sim=sim, beyond=obs - sim, sdrel=sd / x.std() if x.std() > 0 else np.nan))
    return out


def ev_e55_luck(S, e, extra=None):
    """ana55c.py run_model("l06"), bed J: queries every stored arm of the model scored; per arm a fresh
    default_rng(35), 50 draws; the quoted numbers are means (no bootstrap needed)."""
    R9, R18, R31, R51 = (f"{X}/{x}/results/raw" for x in ("E9_dl21_23_dense", "E18_table_gapfill", "E31_q4_recipes",
                                                         "E51_fix_gaps"))
    L06 = {"F16": f"{R18}/l06/f16", "F16 rerun": f"{R18}/l06/f16_b", "Q8_0": f"{R18}/l06/q8_0",
           "Q6_K": f"{R18}/l06/q6_k", "Q5_K_M": f"{R18}/l06/q5_k_m", "Q4_K_M": f"{R9}/l06/q4km",
           "Q4_K_S": f"{R31}/l06/q4_k_s", "IQ4_XS": f"{R18}/l06/iq4_xs", "Q3_K_M": f"{R18}/l06/q3_k_m",
           "Q2_K": f"{R18}/l06/q2_k", "Q4_K_M+imatrix": f"{R31}/l06/q4_k_m_imat_ms",
           "Q4_K_M+imatrix(i1)": f"{R31}/l06/q4_k_m_i1_mrd", "IQ4_XS+imatrix": f"{R31}/l06/iq4_xs_imat_ms",
           "Q3_K_M+imatrix": f"{R51}/l06/q3ims"}
    sets = [f"dl{y}j" for y in (19, 20, 21, 22, 23)]
    pools = S.pools()
    data = {}
    for a, d in L06.items():
        x = {sn: _scores(S, d, sn) for sn in sets}
        if all(v is not None for v in x.values()):
            data[a] = x
    B = data.pop("F16")
    keys = [(sn, q) for sn in sets for q in pools[sn]["qids"] if B[sn].get(q) and all(data[a][sn].get(q) for a in data)]
    kset = set(keys)
    Bf = {sn: {q: v for q, v in B[sn].items() if (sn, q) in kset} for sn in sets}
    rows = {}
    for a in ("Q3_K_M", "Q3_K_M+imatrix"):
        rng = np.random.default_rng(35)
        rr = []
        for sn in sets:
            Qf = {q: v for q, v in data[a][sn].items() if (sn, q) in kset}
            rr += anatomy_rows(pools[sn], sn, Bf[sn], Qf, rng, 50, logit=True)
        rows[a] = rr
    pi, pp = rows["Q3_K_M+imatrix"], rows["Q3_K_M"]
    v = dict(n=len(pp), imatrix_minus_plain_expected=float(np.mean([x["sim"] - y["sim"] for x, y in zip(pi, pp)])),
             plain_q3_beyond=float(np.mean([y["beyond"] for y in pp])),
             imatrix_minus_plain_observed=float(np.mean([x["obs"] - y["obs"] for x, y in zip(pi, pp)])))
    st = _walk(S.json(e["stored"][0]), e["stored"][1])
    s = dict(n=st["n"], imatrix_minus_plain_expected=st["pairs"]["Q3_K_M+imatrix - Q3_K_M"]["sim"]["m"],
             plain_q3_beyond=st["cells"]["Q3_K_M"]["beyond"]["m"],
             imatrix_minus_plain_observed=st["pairs"]["Q3_K_M+imatrix - Q3_K_M"]["obs"]["m"])
    d = {k: abs(v[k] - s[k]) for k in v}
    return dict(status="ok", value=v, stored=s, check=dict(diff=d, identical=all(x == 0 for x in d.values())),
                note="'+0.010' = -(imatrix - plain expected loss): the imatrix's smaller score error alone would gain "
                     "0.0098; '+0.034' = plain Q3_K_M's observed minus expected delta")


def build_side(S, perq, models, extra=None):
    out = {}
    for e in side_registry():
        k = e["kind"]
        if k == "pool_pair":
            r = ev_pool_pair(S, e, extra)
        elif k == "dl_pair":
            r = ev_dl_pair(S, e, extra)
        elif k == "e46":
            r = ev_e46(S, e, extra)
        elif k == "throughput":
            r = ev_throughput(S, e, extra)
        elif k == "e17":
            r = ev_e17(S, e, extra)
        elif k == "label_density":
            r = ev_label_density(S, e, extra)
        elif k == "holm":
            r = ev_holm(S, e, perq, models)
        elif k == "e55_luck":
            r = ev_e55_luck(S, e, extra)
        elif k == "stored_rec":
            r = ev_stored_rec(S, e, extra)
        else:
            raise ValueError(k)
        r.update(exp=e["exp"], analysis=e["by"], stored_source=e["stored"][0] + " " + "/".join(e["stored"][1]))
        if e.get("quote"):
            r["quote"] = e["quote"]
        out[e["name"]] = r
    return out
