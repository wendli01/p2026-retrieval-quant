"""Which stored data every cell of Table 1 / Figure 1 is computed from (phase 1: the experiments' stored layout).

A cell is (model, config, bed): config "Q4_K_M" (plain level) or "Q3_K_M+imatrix", "+cov_r32", "+cov_r8",
"+imatrix+cov_r32", "+imatrix+cov_r8", "+distill"; bed J (DL19-23 judged pools), B (DL19-23 BM25 top-100) or BEIR
(mean of SciFact, NFCorpus, ArguAna). Each entry names the most raw data that is distributed:

  pair     two per-candidate score sets (base = the model's F16 arm on the same runner, argv and sets; arm)
  rows     per-query rows an analysis wrote (list, {bed: rows} or BEIR {dataset: rows} layout)
  e55      per-query deltas in E55's cache (scores came from embedding vectors that are not distributed)
  stored   an experiment's summary record (no per-query data distributed)

Entries are listed in the order the former paper/fixes.py filled them ("first source wins" there); the order matters
only for the legacy byte estimates of some Figure 1 points (see cells.py, `bytes`). `exp` is the experiment that
produced the cell, `by` the analysis script whose statistics are reproduced.
"""
X = "experiments"
E9, E18, E21, E26, E30, E31, E33 = (f"{X}/{e}/results/raw" for e in (
    "E9_dl21_23_dense", "E18_table_gapfill", "E21_precision_ladder", "E26_granite_encoders", "E30_bm25_weight_ladder",
    "E31_q4_recipes", "E33_jina_v5_dl"))
E41R, E42R, E45R, E47, E49, E50R, E51, E52, E67, E70 = (f"{X}/{e}/results/raw" for e in (
    "E41_lora_distill", "E42_embeddinggemma_qat", "E45_lowrank_pool", "E47_imatrix_main_table", "E49_cov_main_table",
    "E50_distill_kalm", "E51_fix_gaps", "E52_q5q6_levels", "E67_harrier_padding", "E70_rankzephyr_gaps"))
RAW46, RAW51, RAW52, RAW66 = (f"{X}/E46_imatrix_calibration/results/raw46", f"{X}/E51_fix_gaps/results/raw51",
                              f"{X}/E52_q5q6_levels/results/raw52", f"{X}/E66_beir_embedders/results/raw66")

R06, R4B = "Qwen3-Reranker-0.6B (llama.cpp)", "Qwen3-Reranker-4B"
Q06, Q4B, Q8B, EG = "Qwen3-Embedding-0.6B", "Qwen3-Embedding-4B", "Qwen3-Embedding-8B", "EmbeddingGemma-300m"
RZ = "RankZephyr-7B"
LV = {"Q8_0": "q8_0", "Q6_K": "q6_k", "Q5_K_M": "q5_k_m", "Q4_K_M": "q4_k_m", "Q3_K_M": "q3_k_m", "Q2_K": "q2_k"}
# llama.cpp runners of E21 (ll21b.py), E26 (ll26.py) and E33 (emb33.py): directory key, judged-pool root, BM25 root
LL = {"lb-reranker-0.5B": ("lb", E21, E30), "mxbai-rerank-base-v2": ("mxb", E21, E30),
      "mxbai-rerank-large-v2": ("mxl", E21, E30), "e5-mistral-7b-instruct": ("e5", E21, E30),
      "KaLM-mini": ("kalm", E21, E30), "GME-Qwen2-VL-2B": ("gme", E21, E30),
      "granite-embedding-311m": ("g311", E26, E30), "jina-embeddings-v5-text-nano": ("jina", E33, E33)}
E52NAME = {R06: "Qwen3-Reranker-0.6B (llama.cpp)"}


def pair(m, cfg, bed, base, arm, exp, by, fb="dir", fa="dir", **kw):
    return dict(model=m, config=cfg, bed=bed, kind="pair", base=base, arm=arm, fb=fb, fa=fa, exp=exp, by=by, **kw)


def rows(m, cfg, bed, file, exp, by, layout="list", **kw):
    return dict(model=m, config=cfg, bed=bed, kind="rows", file=file, layout=layout, exp=exp, by=by, **kw)


def stored(m, cfg, bed, file, path, exp, by, **kw):
    return dict(model=m, config=cfg, bed=bed, kind="stored", file=file, path=list(path), exp=exp, by=by, **kw)


def registry():
    C = []
    add = C.append

    # 1. harrier-270m: E67's zero-padded model (640 -> 768), default llama-quantize recipe, against the ORIGINAL F16
    #    (judged pools E21, BM25 E30); bytes = padded GGUF file
    PAD = {"Q8_0": "pq8_0", "Q6_K": "pdef_q6_k", "Q5_K_M": "pdef_q5_k_m", "Q4_K_M": "pdef_q4_k_m",
           "Q3_K_M": "pdef_q3_k_m", "Q2_K": "pdef_q2_k", "Q4_K_M+imatrix": "pdef_ims_q4_k_m",
           "Q3_K_M+imatrix": "pdef_ims_q3_k_m"}
    for cfg in ("Q2_K", "Q3_K_M+imatrix", "Q3_K_M", "Q4_K_M+imatrix", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
        for bed in "BJ":
            add(pair("harrier-270m", cfg, bed, f"{(E21 if bed == 'J' else E30)}/harrier_ll/f16",
                     f"{E67}/harrier_ll/{PAD[cfg]}{'_B' if bed == 'B' else ''}", "E67", "ana67.py", src="E67 (padded)"))

    # 2. plain levels Q8_0..Q3_K_M on the judged pools (RankZephyr: BM25 lists), then Q4_K_M/Q3_K_M on the BM25 lists
    def plain(m, lv, bed, src):
        if m in (R06, R4B):
            t = "l06" if m == R06 else "l4b"
            arm = f"{E9}/l06/q4km" if (t == "l06" and lv == "Q4_K_M") else f"{E18}/{t}/{lv.lower()}"
            return pair(m, lv, bed, f"{E18}/{t}/f16", arm, "E18", "analyze18.py", src=src)
        if m == RZ:
            return pair(m, lv, bed, f"{E21}/rz_ll", f"{E21}/rz_ll", "E21", "analyze21c.py", fb="rz:f16",
                        fa=f"rz:{LV[lv]}", src=src)
        if m in (Q06, Q4B):
            return dict(model=m, config=lv, bed=bed, kind="e55", exp="E16", by="analyze16.py", src=src,
                        base_from=f"{RAW52}/{m}__Q5_K_M__{bed}.json")
        k, rj, rb = LL[m]
        root = rj if bed == "J" else rb
        exp, by = {E21: ("E21", "analyze21b.py"), E26: ("E26", "analyze26.py"), E33: ("E33", "analyze33.py"),
                   E30: ("E30", "analyze30.py")}[root]
        return pair(m, lv, bed, f"{root}/{k}_ll/f16", f"{root}/{k}_ll/{LV[lv]}", exp, by, src=src)

    order = [R06, R4B, "lb-reranker-0.5B", "mxbai-rerank-base-v2", "mxbai-rerank-large-v2", RZ, Q06, Q4B,
             "e5-mistral-7b-instruct", "KaLM-mini", "GME-Qwen2-VL-2B", "granite-embedding-311m", "jina-embeddings-v5-text-nano"]
    for m in order:
        for lv in ("Q8_0", "Q6_K", "Q4_K_M", "Q3_K_M"):
            add(plain(m, lv, "B" if m == RZ else "J", "data.py"))
        if m != RZ:
            for lv in ("Q4_K_M", "Q3_K_M"):
                add(plain(m, lv, "B", "data.py bm25"))

    # 3. Qwen3-Embedding-8B (E45 vectors; per-query deltas in E55's cache), EmbeddingGemma (E42 cosine score files;
    #    the E43 adapter's vectors are not kept: E51's rerun rows), the 0.6B reranker at Q5_K_M/Q6_K (E45)
    for bed in "JB":
        for lv in ("Q4_K_M", "Q3_K_M"):
            add(dict(model=Q8B, config=lv, bed=bed, kind="e55", exp="E45", by="ana45emb.py", src="E45",
                     base_from=f"{RAW51}/q8b_dl_q3.json"))
    for bed in "JB":
        for lv in ("Q4_K_M", "Q3_K_M"):
            add(pair(EG, lv, bed, f"{E42R}/eg1/eg1_f16", f"{E42R}/eg1/eg1_{lv.lower()}", "E43", "ana43.py", src="E43"))
        # E43's adapter vectors are not kept; E51 reran the same GGUF + adapter (E42 Q3_K_M + E43 cov r32) and its
        # per-query rows reproduce E43's record (summary43.json rows/q3_cov_r32) bit for bit
        add(rows(EG, "Q3_K_M+cov_r32", bed, f"{RAW51}/eg_dl_q3_cov_r32.json", "E43", "ana43.py", layout="bed", src="E43",
                 note="rows of E51's rerun (ana51.py), identical to E43 summary43.json rows/q3_cov_r32"))
    for bed in "JB":
        for cfg, arm in (("Q5_K_M", "q5_plain"), ("Q5_K_M+imatrix", "q5ims"), ("Q5_K_M+imatrix+cov_r8", "q5ims_cov_r8"),
                         ("Q6_K+imatrix", "q6ims")):
            add(pair(R06, cfg, bed, f"{E18}/l06/f16", f"{E45R}/l06/{arm}", "E45", "ana45rr.py", src="E45"))
    add(pair(R06, "Q6_K", "B", f"{E18}/l06/f16", f"{E18}/l06/q6_k", "E18", "analyze18.py", src="E18"))

    # 4. plain Q2_K (shown in the table only)
    for bed in "JB":
        add(pair(R06, "Q2_K", bed, f"{E18}/l06/f16", f"{E18}/l06/q2_k", "E18", "analyze18.py", src="E18"))
        add(pair(R4B, "Q2_K", bed, f"{E18}/l4b/f16", f"{E18}/l4b/q2_k", "E18", "analyze18.py", src="E18"))
        add(pair("jina-embeddings-v5-text-nano", "Q2_K", bed, f"{E33}/jina_ll/f16", f"{E33}/jina_ll/q2_k", "E33",
                 "analyze33.py", src="E33"))
    for bed, pool in (("J", "judged DL19-23"), ("B", "BM25 DL19-23")):
        for m, t in ((Q06, "q06"), (Q4B, "q4b")):
            add(stored(m, "Q2_K", bed, f"{X}/E16_mixed_precision_embeddings/results/summary.json",
                       ("dense", f"{t}_ll_q2_k_dl5", pool, "both"), "E16", "analyze16.py", src="E16"))
    add(pair("granite-embedding-311m", "Q2_K", "J", f"{E26}/g311_ll/f16", f"{E26}/g311_ll/q2_k", "E26", "analyze26.py",
             src="E26"))
    for bed in "JB":
        add(pair(EG, "Q2_K", bed, f"{E42R}/eg1/eg1_f16", f"{E42R}/eg1/eg1_q2_k", "E42", "anal42.py", src="E42", seed=42))

    # 5. imatrix (MS MARCO calibration)
    for m in ("lb-reranker-0.5B", "mxbai-rerank-base-v2", "mxbai-rerank-large-v2", "KaLM-mini", "GME-Qwen2-VL-2B",
              "e5-mistral-7b-instruct", "granite-embedding-311m", "jina-embeddings-v5-text-nano", RZ):
        for lv in ("Q4_K_M", "Q3_K_M"):
            for bed in "JB":
                if m == RZ:
                    if bed == "B":
                        add(pair(m, lv + "+imatrix", bed, f"{E21}/rz_ll", f"{E47}/rz_ll", "E47", "ana47.py",
                                 fb="rz:f16", fa=f"rz:ims_{LV[lv]}", src="E47"))
                    continue
                k, rj, rb = LL[m]
                root = rj if bed == "J" else rb
                add(pair(m, lv + "+imatrix", bed, f"{root}/{k}_ll/f16", f"{E47}/{k}_ll/ims_{LV[lv]}", "E47", "ana47.py",
                         src="E47"))
    for lv, a in (("Q4_K_M", "q4_ims"), ("Q3_K_M", "q3_ims")):
        for bed in "JB":
            add(rows(Q06, lv + "+imatrix", bed, f"{RAW46}/q06_dl_{a}.json", "E46", "ana46.py", layout="bed", src="E46"))
    for bed in "JB":
        add(rows(EG, "Q3_K_M+imatrix", bed, f"{RAW46}/eg_dl_q3_ims.json", "E46", "ana46.py", layout="bed", src="E46"))
    for lv in ("Q4_K_M", "Q3_K_M"):
        for bed in "JB":
            add(dict(model=Q4B, config=lv + "+imatrix", bed=bed, kind="e55", exp="E44", by="ana44.py", src="E44",
                     base_from=f"{RAW52}/{Q4B}__Q5_K_M__{bed}.json"))
    for lv in ("Q4_K_M", "Q3_K_M"):
        for bed in "JB":
            add(dict(model=Q8B, config=lv + "+imatrix", bed=bed, kind="e55", exp="E45", by="ana45emb.py", src="E45",
                     base_from=f"{RAW51}/q8b_dl_q3.json"))
    for m, t in ((R06, "l06"), (R4B, "l4b")):
        for bed in "JB":
            add(pair(m, "Q4_K_M+imatrix", bed, f"{E18}/{t}/f16", f"{E31}/{t}/q4_k_m_imat_ms", "E31", "analyze31.py",
                     src="E31"))

    # 6. cov adapters of the Qwen3 embedders (E39, E44: vectors not distributed -> stored records; 8B: E51's rows of
    #    E45's vectors)
    S44 = f"{X}/E44_imatrix_rotation/results/summary44.json"
    for bed in "JB":
        add(stored(Q06, "Q3_K_M+cov_r32", bed, S44, ("q06", "arms", "E39:ll_q3_lora_cov_r32", bed), "E39", "ana44.py",
                   src="E39"))
        add(stored(Q06, "Q3_K_M+imatrix+cov_r32", bed, S44, ("q06", "arms", "q06_q3_ims_cov_r32", bed), "E44", "ana44.py",
                   src="E44 (340-chunk imatrix)"))
        add(stored(Q4B, "Q3_K_M+cov_r32", bed, S44, ("q4b", "arms", "E39:q4b_q3_cov_r32", bed), "E39", "ana44.py",
                   src="E39"))
        add(stored(Q4B, "Q3_K_M+imatrix+cov_r32", bed, S44, ("q4b", "arms", "q4b_q3_ims_cov_r32", bed), "E44", "ana44.py",
                   src="E44"))
        add(rows(Q8B, "Q3_K_M+imatrix+cov_r32", bed, f"{RAW51}/q8b_dl_q3ims_cov_r32.json", "E45", "ana45emb.py",
                 layout="bed", src="E45", note="E51 ana51.py rows of E45's vectors (data/emb8b/q3ims_cov_r32), same F16"))

    # 7. adapter rounds E49 (llama.cpp models), E51 (Qwen3 rerankers, 8B, EmbeddingGemma, BEIR), E70 (RankZephyr);
    #    within each round in the sorted key order of the experiment's cells file (the order fixes.py read them)
    n7 = len(C)
    for m in ("GME-Qwen2-VL-2B", "KaLM-mini", "granite-embedding-311m", "jina-embeddings-v5-text-nano",
              "mxbai-rerank-base-v2", "mxbai-rerank-large-v2"):
        k, rj, rb = LL[m]
        for cfg, arm in (("Q3_K_M+cov_r8", "cov_r8"), ("Q3_K_M+cov_r32", "cov_r32"), ("Q3_K_M+imatrix+cov_r32", "ims_cov_r32")):
            for bed in "JB":
                root = rj if bed == "J" else rb
                add(pair(m, cfg, bed, f"{root}/{k}_ll/f16", f"{E49}/{k}_ll/{arm}", "E49", "ana49.py",
                         src="E49_cov_main_table"))
    for m, t in ((R06, "l06"), (R4B, "l4b")):
        for cfg, arm in (("Q3_K_M+imatrix", "q3ims"), ("Q3_K_M+cov_r8", "q3_cov_r8"), ("Q3_K_M+cov_r32", "q3_cov_r32"),
                         ("Q3_K_M+imatrix+cov_r32", "q3ims_cov_r32"), ("Q4_K_M+cov_r8", "q4_cov_r8"),
                         ("Q4_K_M+cov_r32", "q4_cov_r32"), ("Q4_K_M+imatrix+cov_r32", "q4ims_cov_r32")):
            for bed in "JB":
                add(pair(m, cfg, bed, f"{E18}/{t}/f16", f"{E51}/{t}/{arm}", "E51", "ana51.py", src="E51_fix_gaps"))
    for bed in "JB":
        add(rows(Q8B, "Q3_K_M+cov_r32", bed, f"{RAW51}/q8b_dl_q3_cov_r32.json", "E51", "ana51.py", layout="bed",
                 src="E51_fix_gaps"))
        add(rows(EG, "Q3_K_M+imatrix+cov_r32", bed, f"{RAW51}/eg_dl_q3ims_cov_r32.json", "E51", "ana51.py", layout="bed",
                 src="E51_fix_gaps"))
    for m, t in ((Q06, "q06"), (Q4B, "q4b"), (Q8B, "q8b"), (EG, "eg")):
        for cfg, arm in (("Q3_K_M", "q3"), ("Q3_K_M+imatrix", "q3ims"), ("Q3_K_M+cov_r32", "q3_cov_r32"),
                         ("Q3_K_M+imatrix+cov_r32", "q3ims_cov_r32")):
            add(dict(model=m, config=cfg, bed="BEIR", kind="beir", method="strat", file=f"{RAW51}/{t}_beir_{arm}.json",
                     prefix="beir_", exp="E51", by="ana51.py", src="E51_fix_gaps"))
    for cfg, arm in (("Q3_K_M+cov_r32", "cov_r32"), ("Q3_K_M+imatrix+cov_r32", "ims_cov_r32")):
        add(pair(RZ, cfg, "B", f"{E21}/rz_ll", f"{E70}/rz_ll", "E70", "ana70.py", fb="rz:f16", fa=f"rz:{arm}",
                 src="E70_rankzephyr_gaps"))

    def k49(e):
        lab = "granite-311m" if e["model"] == "granite-embedding-311m" else e["model"]
        lv, _, fx = e["config"].partition("+")
        return lab + "|" + lv + "|" + fx + "|DL-" + e["bed"]

    def k51(e):   # cells51.json insertion order: model, group (DL before BEIR), arm (ana51.py registry), bed (J, B)
        mo = [R06, R4B, Q06, Q4B, Q8B, EG].index(e["model"])
        arms = ["Q4_K_M+cov_r8", "Q4_K_M+cov_r32", "Q4_K_M+imatrix+cov_r32", "Q3_K_M", "Q3_K_M+imatrix", "Q3_K_M+cov_r8",
                "Q3_K_M+cov_r32", "Q3_K_M+imatrix+cov_r32"]
        return (mo, e["bed"] == "BEIR", arms.index(e["config"]), "JB".find(e["bed"]))

    rnd = {"E49_cov_main_table": 0, "E51_fix_gaps": 1, "E70_rankzephyr_gaps": 2}
    C[n7:] = sorted(C[n7:], key=lambda e: (rnd[e["src"]], k49(e) if e["src"] == "E49_cov_main_table" else
                                           (k51(e) if e["src"] == "E51_fix_gaps" else e["config"])))

    # 8. E52: plain Q5_K_M / Q6_K / Q8_0 / Q2_K fill-in (rows written by ana52.py, incl. its vector-based cells)
    E52CELLS = [(EG, "Q5_K_M", "JB"), (EG, "Q6_K", "JB"), (EG, "Q8_0", "JB"), ("GME-Qwen2-VL-2B", "Q2_K", "JB"),
                ("GME-Qwen2-VL-2B", "Q5_K_M", "JB"), ("GME-Qwen2-VL-2B", "Q6_K", "B"), ("GME-Qwen2-VL-2B", "Q8_0", "B"),
                ("KaLM-mini", "Q2_K", "JB"), ("KaLM-mini", "Q5_K_M", "JB"), ("KaLM-mini", "Q6_K", "B"),
                ("KaLM-mini", "Q8_0", "B"), (Q06, "Q5_K_M", "JB"), (Q06, "Q6_K", "B"), (Q06, "Q8_0", "B"),
                (Q4B, "Q5_K_M", "JB"), (Q4B, "Q6_K", "B"), (Q4B, "Q8_0", "B"), (Q8B, "Q2_K", "JB"), (Q8B, "Q5_K_M", "JB"),
                (Q8B, "Q6_K", "JB"), (Q8B, "Q8_0", "JB"), (R06, "Q8_0", "B"), (R4B, "Q5_K_M", "JB"), (R4B, "Q6_K", "B"),
                (R4B, "Q8_0", "B"), (RZ, "Q2_K", "B"), (RZ, "Q5_K_M", "B"), ("e5-mistral-7b-instruct", "Q2_K+imatrix", "JB"),
                ("e5-mistral-7b-instruct", "Q2_K", "JB"), ("e5-mistral-7b-instruct", "Q5_K_M", "JB"),
                ("e5-mistral-7b-instruct", "Q6_K", "B"), ("e5-mistral-7b-instruct", "Q8_0", "B"),
                ("granite-embedding-311m", "Q2_K", "B"), ("granite-embedding-311m", "Q5_K_M", "JB"),
                ("granite-embedding-311m", "Q6_K", "B"), ("granite-embedding-311m", "Q8_0", "B"),
                ("jina-embeddings-v5-text-nano", "Q5_K_M", "JB"), ("jina-embeddings-v5-text-nano", "Q6_K", "B"),
                ("jina-embeddings-v5-text-nano", "Q8_0", "B"), ("lb-reranker-0.5B", "Q2_K+imatrix", "JB"),
                ("lb-reranker-0.5B", "Q2_K", "JB"), ("lb-reranker-0.5B", "Q5_K_M", "JB"), ("lb-reranker-0.5B", "Q6_K", "B"),
                ("lb-reranker-0.5B", "Q8_0", "B"), ("mxbai-rerank-base-v2", "Q2_K", "JB"),
                ("mxbai-rerank-base-v2", "Q5_K_M", "JB"), ("mxbai-rerank-base-v2", "Q6_K", "B"),
                ("mxbai-rerank-base-v2", "Q8_0", "B"), ("mxbai-rerank-large-v2", "Q2_K", "JB"),
                ("mxbai-rerank-large-v2", "Q5_K_M", "JB"), ("mxbai-rerank-large-v2", "Q6_K", "B"),
                ("mxbai-rerank-large-v2", "Q8_0", "B")]
    def e52(m, cfg, bed):
        """E52 cell: a score pair where ana52.py scored stored or own score files, else its per-query rows (cells it
        computed from embedding vectors: Qwen3-Embedding 0.6B/4B/8B, EmbeddingGemma Q5_K_M/Q6_K)."""
        kw = dict(src="E52", measured=True)
        lv, fx = cfg.partition("+")[::2]
        if m in LL and m != "jina-embeddings-v5-text-nano":
            k, rj, rb = LL[m]
            root = rj if bed == "J" else rb
            stored_arm = (lv in ("Q6_K", "Q8_0")) or (m == "granite-embedding-311m" and bed == "J")
            arm = f"{root}/{k}_ll/{LV[lv]}" if stored_arm else f"{E52}/{k}_ll/{LV[lv]}{'_ims' if fx else ''}"
            return pair(m, cfg, bed, f"{root}/{k}_ll/f16", arm, "E52", "ana52.py", **kw)
        if m == "jina-embeddings-v5-text-nano":
            return pair(m, cfg, bed, f"{E33}/jina_ll/f16", f"{E33}/jina_ll/{LV[lv]}", "E52", "ana52.py", **kw)
        if m in (R06, R4B):
            t = "l06" if m == R06 else "l4b"
            return pair(m, cfg, bed, f"{E18}/{t}/f16", f"{E18}/{t}/{LV[lv]}", "E52", "ana52.py", **kw)
        if m == RZ:
            return pair(m, cfg, bed, f"{E21}/rz_ll", f"{E52}/rz_ll", "E52", "ana52.py", fb="rz:f16", fa=f"rz:{LV[lv]}", **kw)
        if m == EG and cfg == "Q8_0":   # E42's stored arm; its cosine score files reproduce E52's vector-based cell
            return pair(m, cfg, bed, f"{E42R}/eg1/eg1_f16", f"{E42R}/eg1/eg1_q8_0", "E52", "ana52.py", **kw)
        return rows(m, cfg, bed, f"{RAW52}/{E52NAME.get(m, m)}__{cfg}__{bed}.json", "E52", "ana52.py", **kw)

    for m, cfg, bed in sorted(((m, c, b) for m, c, bs in E52CELLS for b in bs), key=lambda t: "|".join(t)):
        add(e52(m, cfg, bed))   # cells52.json key order

    # 9. distillation (PyTorch path, against the PyTorch F16; not on the llama.cpp axes)
    for bed in "JB":
        add(pair(Q06, "Q3_K_M+distill", bed, f"{E41R}/e41/F16", f"{E41R}/e41/q3_r32_cov_kl_long", "E41", "ana41.py",
                 src="E41", pytorch=True))
    for bed in "JB":
        add(pair("KaLM-mini", "Q3_K_M+distill", bed, f"{E50R}/e50/F16", f"{E50R}/e50/q3_r32_cov_kl", "E50", "ana50.py",
                 src="E50", pytorch=True))

    # 10. BEIR, mean of SciFact / NFCorpus / ArguAna (full-corpus retrieval, embedders); interval: pipeline/cells.py
    for m, f in ((Q06, "q06"), (Q4B, "q4b"), (Q8B, "q8b")):
        for lv, a in (("Q8_0", "q8_0"), ("Q6_K", "q6_k"), ("Q5_K_M", "q5_k_m"), ("Q4_K_M", "q4km")):
            add(dict(model=m, config=lv, bed="BEIR", kind="beir_stored", file=f"{X}/E10_models_scale_family/results/summary_gguf_{f}.json",
                     keys=[f"ll_f16|ll_{a}|{s}" for s in ("scifact", "nfcorpus", "arguana")], exp="E10", by="e10_analyze.py",
                     src="E10"))
    add(dict(model=Q06, config="Q4_K_M+imatrix", bed="BEIR", kind="beir_stored", file=f"{X}/E44_imatrix_rotation/results/beir44.json",
             path=["q06", "arms", "q06_q4_ims"], exp="E44", by="anabeir44.py", src="E44 (340 chunks)"))
    add(dict(model=Q06, config="Q3_K_M+distill", bed="BEIR", kind="beir_stored", file=f"{X}/E41_lora_distill/results/beir41.json",
             path=["q3_r32_cov_kl_long"], exp="E41", by="beir41.py", src="E41", pytorch=True))
    add(dict(model=Q8B, config="Q4_K_M+imatrix", bed="BEIR", kind="beir_stored", file=f"{X}/E45_lowrank_pool/results/beir45_q8b.json",
             path=["rows", "q4ims"], exp="E45", by="ana45beir_emb.py", src="E45"))
    for lv, a in (("Q8_0", "beir_eg1_q8_0"), ("Q4_K_M", "beir_eg1_q4_k_m")):
        add(dict(model=EG, config=lv, bed="BEIR", kind="beir_abs", file=f"{X}/E42_embeddinggemma_qat/results/beir42.json",
                 arm=a, ref="beir_eg1_f16", exp="E42", by="beir42.py", src="E42"))
    E66 = {"kalm": "KaLM-mini", "gme": "GME-Qwen2-VL-2B", "jina": "jina-embeddings-v5-text-nano",
           "g311": "granite-embedding-311m", "e5": "e5-mistral-7b-instruct"}
    A66 = {"q8_0": "Q8_0", "q6_k": "Q6_K", "q5_k_m": "Q5_K_M", "q4_k_m": "Q4_K_M", "q3_k_m": "Q3_K_M",
           "ims_q3_k_m": "Q3_K_M+imatrix", "cov_r32": "Q3_K_M+cov_r32", "ims_cov_r32": "Q3_K_M+imatrix+cov_r32",
           "cov_r8": "Q3_K_M+cov_r8"}
    E49V = {"q3_k_m", "ims_q3_k_m", "cov_r32", "ims_cov_r32"}
    for fam, m in E66.items():
        for a, cfg in A66.items():
            if fam == "e5" and a not in ("q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "ims_q3_k_m"):
                continue
            add(dict(model=m, config=cfg, bed="BEIR", kind="beir", method="sum", file=f"{RAW66}/{fam}_beir_{a}.json",
                     prefix="", exp="E66" if (fam == "e5" or a not in E49V) else "E49", by="ana66.py",
                     src="E66" if (fam == "e5" or a not in E49V) else "E66 (E49 vectors)", bytes_from_dl=True))
    PAD66 = {"pad_def_q8_0": "Q8_0", "pad_def_q6_k": "Q6_K", "pad_def_q5_k_m": "Q5_K_M", "pad_def_q4_k_m": "Q4_K_M",
             "pad_def_q3_k_m": "Q3_K_M", "pad_def_q2_k": "Q2_K", "pad_ims_q4_k_m": "Q4_K_M+imatrix",
             "pad_ims_q3_k_m": "Q3_K_M+imatrix"}
    for a, cfg in PAD66.items():
        add(dict(model="harrier-270m", config=cfg, bed="BEIR", kind="beir", method="sum", file=f"{RAW66}/harrierpad_beir_{a}.json",
                 prefix="", exp="E66", by="ana66.py", src="E66", bytes_from_dl=True))
    return C
