"""Per-query results -> results/cells.json: every cell of Table 1 and Figure 1.

Per cell (model, config, bed): delta of nDCG@10 against the model's own 16-bit arm, 95% and 90% paired-bootstrap
intervals, sign-flip p, TOST verdict at +-0.01, n, the 16-bit nDCG@10 and the bytes of the GGUF file (+ adapter).
Statistics: src/stats.py (the E9 analyze9.py definitions); which data each cell comes from: pipeline/sources.py.
BEIR cells (mean of three datasets): delta as each experiment computed it; interval and TOST verdict from a bootstrap
resampling within each dataset where per-query rows are distributed (src/data.beir_mean3_strat), else from the stored
per-dataset 90% (or 95%) intervals by a normal approximation, or the experiment's own mean-of-three verdict (E42);
`ci_from` says which. Only Figure 1 uses BEIR verdicts (faded points); the safe levels use the DL lists only.

usage (from the repository root):
  uv run --with numpy --with pyyaml python pipeline/cells.py [--root DIR] [--out results/cells.json]
--root: where experiments/ (with the per-query archive extracted) lives; default the repository root.
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import data as D  # noqa: E402
from sources import registry  # noqa: E402

LEVELS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
# paired comparisons quoted in the text: (model, config A, config B, bed) -> A minus B per query (E51 ana51.py diff():
# queries sorted by key, paired bootstrap 10k, seed 0)
PAIRED = [("Qwen3-Reranker-0.6B (llama.cpp)", "Q3_K_M+imatrix", "Q3_K_M", "J"),
          ("Qwen3-Reranker-0.6B (llama.cpp)", "Q3_K_M+imatrix", "Q3_K_M", "B")]


def walk(x, path):
    for k in path:
        x = x[k]
    return x


def evaluate(S, e):
    """Statistics of one registry entry -> dict(delta, lo, hi, lo90, hi90, p, tost, n, base, per_query, inputs)."""
    k = e["kind"]
    if k == "pair":
        rows = S.pair_rows(e["base"], e["arm"], e["bed"], e["fb"], e["fa"])
        if rows is None:
            raise FileNotFoundError(f"scores missing for {e['model']}|{e['config']}|{e['bed']}: {e['base']} / {e['arm']}")
        out = D.dl_cell(rows, seed=e.get("seed", 0))
        out["_rows"] = rows
        out.update(per_query=True, seed=e.get("seed", 0), inputs=[e["base"] + ("" if e["fb"] == "dir" else f" ({e['fb']})"),
                                           e["arm"] + ("" if e["fa"] == "dir" else f" ({e['fa']})")])
        return out
    if k == "rows":
        rows = S.rows_list(e["file"]) if e["layout"] == "list" else S.rows_bed(e["file"], e["bed"])
        out = D.dl_cell(rows)
        out["_rows"] = rows
        out.update(per_query=True, inputs=[e["file"]])
        return out
    if k == "e55":
        rows = S.rows_e55(e["model"], e["config"], e["bed"])
        out = D.dl_cell(rows)
        out["_rows"] = rows
        out.update(per_query=True, inputs=[D.E55_CACHE + f" [{e['model']} | {e['config']} | {e['bed']}]"])
        bf = e.get("base_from")
        if bf:   # the 16-bit nDCG@10 of the same F16 arm on the same queries, from rows that carry it
            b = S.rows_list(bf) if bf.startswith(sources_raw52()) else S.rows_bed(bf, e["bed"])
            assert [r["key"] for r in b] == [r["key"] for r in rows], bf
            out["base"] = float(np.mean([r["b10"] for r in b]))
            out["inputs"].append(bf + " (b10: 16-bit nDCG@10)")
        return out
    if k == "stored":
        out = D.norm(walk(S.json(e["file"]), e["path"]))
        out.update(per_query=False, inputs=[e["file"] + " " + "/".join(e["path"])])
        return out
    if k == "beir":
        per = S.rows_beir(e["file"], e["prefix"])
        st = D.beir_mean3_strat(per)
        if e["method"] == "sum":   # delta as the experiment's summary computed it; interval and verdict bootstrapped
            out = D.beir_mean3_sum(per)
            out.update({kk: st[kk] for kk in ("lo", "hi", "lo90", "hi90", "tost", "n", "base")})
        else:
            out = st
        out.update(per_query=True, inputs=[e["file"]], ci_from="bootstrap within datasets")
        return out
    if k == "beir_stored":
        x = S.json(e["file"])
        if "keys" in e:
            recs = [x.get(kk) for kk in e["keys"]]
        else:
            x = walk(x, e["path"])
            recs = [x.get(s) for s in D.BEIR]
        vals = [D.delta_of(r) for r in recs]
        out = dict(delta=sum(vals) / 3, per_set=dict(zip(D.BEIR, vals)), per_query=False,
                   inputs=[e["file"] + " " + "/".join(e.get("path", [])) + (" " + ", ".join(e["keys"]) if "keys" in e else "")])
        if not e.get("pytorch"):
            out.update(D.beir_mean3_normal(recs), ci_from="normal approximation from per-dataset intervals")
        return out
    if k == "beir_abs":
        x = S.json(e["file"])
        f16 = x["abs"][e["ref"]]
        vals = [x["abs"][e["arm"]][s] - f16[s] for s in D.BEIR]
        out = dict(delta=sum(vals) / 3, per_set=dict(zip(D.BEIR, vals)), per_query=False,
                   inputs=[e["file"] + f" abs/{e['arm']} - abs/{e['ref']}"])
        m3 = next(c for c in x["cmp"] if c["arm"] == e["arm"] and c["base"] == e["ref"])["scopes"]["mean3"]["d"]
        out.update(lo=m3["ci"][0], hi=m3["ci"][1], tost=m3["tost"], ci_from="experiment's mean-of-three verdict")
        return out
    raise ValueError(k)


def sources_raw52():
    return "experiments/E52_q5q6_levels/results/raw52"


def build(root, models):
    S = D.Store(root)
    reg = registry()
    # file sizes as the former generator saw them while filling the cells: plain levels that were not measured yet
    # carry the size-ratio estimate until E52's measured cell of that level replaces it (models.yaml `estimated`)
    # plain levels that only E52 measured (models.yaml `late`) were never in that table: other cells of those levels
    # (BEIR E10, granite Q2_K J) had no size and are not drawn in Figure 1
    size_now = {m: {lv: b for lv, b in dict(M["bytes"], **M.get("estimated", {})).items() if lv not in M.get("late", [])}
                for m, M in models.items()}
    cells, seen, perq = {}, set(), {}
    for e in reg:
        key = (e["model"], e["config"], e["bed"])
        assert key not in seen, key
        seen.add(key)
        r = evaluate(S, e)
        if "_rows" in r:
            perq[key] = r.pop("_rows")
        m, cfg, bed = key
        M = models[m]
        lv = cfg.split("+")[0]
        if e.get("measured") and "+" not in cfg and lv in M.get("estimated", {}):
            size_now[m][lv] = M["bytes"][lv]
        if e.get("measured") and "+" not in cfg:
            nb = M["bytes"][lv]
        elif e["bed"] == "BEIR" and cfg in M.get("beir_config_bytes", {}):
            nb = M["beir_config_bytes"][cfg]
        elif e.get("bytes_from_dl"):
            dl = cells.get(f"{m}|{cfg}|J") or cells.get(f"{m}|{cfg}|B") or {}
            nb = dl.get("bytes")
        elif cfg in M.get("config_bytes", {}):
            nb = M["config_bytes"][cfg]
        else:
            nb = size_now[m].get(lv)
            for rank in (32, 8):
                if f"cov_r{rank}" in cfg or (cfg.endswith("distill") and rank == 32):
                    ad = M.get("adapters", {}).get(f"r{rank}")
                    nb = nb + ad if (ad and nb) else None
        c = dict(model=m, config=cfg, bed=bed, level=lv, fix=cfg.partition("+")[2] or "plain",
                 delta=r["delta"], lo=r.get("lo"), hi=r.get("hi"), lo90=r.get("lo90"), hi90=r.get("hi90"), p=r.get("p"),
                 tost=r.get("tost"), n=r.get("n"), base=r.get("base"), bytes=nb, pytorch=bool(e.get("pytorch")),
                 per_query=r["per_query"], exp=e["exp"], analysis=e["by"], kind=e["kind"], inputs=r["inputs"])
        if "ci_from" in r:
            c["ci_from"] = r["ci_from"]
        if "per_set" in r:
            c["per_set"] = r["per_set"]
        if e.get("note"):
            c["note"] = e["note"]
        cells[f"{m}|{cfg}|{bed}"] = c
    paired = {}
    for m, a, b, bed in PAIRED:
        ra = {r["key"]: r["d10"] for r in perq[(m, a, bed)]}
        rb = {r["key"]: r["d10"] for r in perq[(m, b, bed)]}
        ks = sorted(set(ra) & set(rb))
        st = D.boot(np.array([ra[k] for k in ks]) - np.array([rb[k] for k in ks]))
        paired[f"{m}|{a}-{b}|{bed}"] = dict(st, model=m, a=a, b=b, bed=bed)
    return cells, paired, perq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--out", default=str(REPO / "results/cells.json"))
    ap.add_argument("--side-out", default=str(REPO / "results/side.json"),
                    help="side checks of the paper recomputed from stored data (pipeline/side_sources.py); '' to skip")
    ap.add_argument("--extra-root", default=None,
                    help="where inputs that are not in the per-query archive may be found (P1 BEIR top-30 set files)")
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / "configs/models.yaml").read_text())
    models = cfg["models"]
    cells, paired, perq = build(a.root, models)
    meta = dict(
        description="Cells of Table 1 / Figure 1: delta nDCG@10 vs the model's own 16-bit arm, paired bootstrap (10k, "
                    "seed 0) 95% CI lo/hi and 90% CI lo90/hi90, TOST +-0.01 on the 90% CI, sign-flip p; beds J = DL19-23 "
                    "judged pools, B = DL19-23 BM25 top-100, BEIR = mean of SciFact, NFCorpus, ArguAna (interval: "
                    "see each cell's ci_from); bytes = GGUF file (+ adapter) as plotted in Figure 1.",
        margin=0.01, n_boot=10000, seed=0, generator="pipeline/cells.py")
    out = dict(meta=meta, models=models, families=cfg["families"], cells=cells, paired=paired)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    n_pq = sum(c["per_query"] for c in cells.values())
    print(f"{len(cells)} cells ({n_pq} from per-query data, {len(cells) - n_pq} from stored records) -> {a.out}")
    if a.side_out:
        from side_sources import build_side
        side = build_side(D.Store(a.root), perq, list(models), a.extra_root)
        Path(a.side_out).write_text(json.dumps(dict(
            meta=dict(description="Side checks of the paper recomputed from stored per-query data, each with the value "
                                  "its experiment stored (pipeline/side_sources.py)", generator="pipeline/cells.py"),
            checks=side), indent=1) + "\n", encoding="utf-8")
        for k, r in side.items():
            c = r.get("check", {})
            print(f"  side {k:34s} {r['status']:24s} identical={c.get('identical')}")


if __name__ == "__main__":
    main()
