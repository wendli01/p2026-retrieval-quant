"""How far each model quantizes: the paper's decision rules over results/cells.json.

strict rule (Table 1, Sections 4-5): a plain level counts if it and every larger level are TOST-equivalent (+-0.01, 90%
paired-bootstrap interval) on both DL beds (judged pools J and BM25 lists B; the listwise RankZephyr: B only); the walk
over Q8_0 .. Q3_K_M stops at the first level that fails on a measured bed; levels with a required bed unmeasured neither
count nor stop. Repaired configurations (imatrix, cov adapter, both; also at Q2_K) count on their own if equivalent on
both beds; on equal bytes the plain level wins. Saving = 1 - bytes / F16 bytes. Distillation (PyTorch path) is excluded.
Other margins (+-0.005, +-0.02): 90% interval approximated from the stored 95% one (stats.tost_at).
"""
import statistics

from stats import tost_at

LEVELS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M")
FIXES = ("+imatrix", "+cov_r32", "+cov_r8", "+imatrix+cov_r32", "+imatrix+cov_r8")
CONFIGS = ([(lv, "plain") for lv in LEVELS] + [(lv + fx, "fix") for lv in LEVELS + ("Q2_K",) for fx in FIXES])


class Cells:
    """results/cells.json with lookups: get(model, config, bed), model metadata, plotted and file bytes."""

    def __init__(self, d):
        self.d = d
        self.cells = d["cells"]
        self.models = d["models"]
        self.order = list(self.models)

    def get(self, m, cfg, bed):
        return self.cells.get(f"{m}|{cfg}|{bed}")

    def listwise(self, m):
        return self.models[m]["type"] == "listwise"

    def beds(self, m):
        return ("B",) if self.listwise(m) else ("J", "B")

    def f16(self, m):
        return self.models[m]["bytes"]["F16"]

    def file_bytes(self, m, cfg):
        """GGUF (+ adapter) bytes of a configuration: the level's file size for plain levels, else the cell's bytes."""
        if "+" not in cfg and self.models[m]["bytes"].get(cfg):
            return self.models[m]["bytes"][cfg]
        c = self.get(m, cfg, "B" if self.listwise(m) else "J") or self.get(m, cfg, "B")
        return c["bytes"] if c else None

    def unmeasured_sizes(self):
        """(model, level) whose file size is still the ratio estimate (never measured)."""
        return [(m, lv) for m, M in self.models.items() for lv, v in M.get("estimated", {}).items()
                if M["bytes"].get(lv) == v]

    def base16(self, m):
        """16-bit nDCG@10 of model m (the first stored base of Q3_K_M, Q4_K_M, Q8_0 on J, then B)."""
        for cfg in ("Q3_K_M", "Q4_K_M", "Q8_0"):
            for bed in ("J", "B"):
                c = self.get(m, cfg, bed)
                if c and c.get("base"):
                    return c["base"]
        return None


def passes(c, margin):
    if c is None or c.get("pytorch") or c.get("lo") is None:
        return None
    return tost_at(c, margin)


def status(C, m, cfg, margin=0.01):
    """True: equivalent on every required bed; False: fails on a measured bed; None: a required bed unmeasured."""
    vs = [passes(C.get(m, cfg, b), margin) for b in C.beds(m)]
    if any(v is False for v in vs):
        return False
    if all(v is True for v in vs):
        return True
    return None


def strict(C, m, margin=0.01):
    f16 = C.f16(m)
    row = dict(model=m, f16_bytes=f16, incomplete=[])
    best_p, stop = None, False
    for lv in LEVELS:
        st = status(C, m, lv, margin)
        if stop:
            continue
        if st is True:
            nb = C.file_bytes(m, lv)
            if nb and (best_p is None or nb < best_p[0]):
                best_p = (nb, lv)
        elif st is False:
            stop = True
        else:
            row["incomplete"].append(lv)
    best_f = best_p
    for lv in LEVELS + ("Q2_K",):
        for fx in FIXES:
            cfg = lv + fx
            if status(C, m, cfg, margin) is True:
                nb = C.file_bytes(m, cfg)
                if nb and (best_f is None or nb < best_f[0]):
                    best_f = (nb, cfg)
    for k, b in (("plain", best_p), ("fix", best_f)):
        nb, cfg = b if b else (f16, "F16")
        row[k] = dict(config=cfg, bytes=nb, saving=1 - nb / f16, one_bed_only=False)
    return row


def summary(rows):
    out = {}
    for k in ("plain", "fix"):
        v = [r[k]["saving"] for r in rows if k in r]
        out[k] = dict(n=len(v), median=statistics.median(v), min=min(v), max=max(v))
    return out


def loose(C):
    """Loose rule (no monotone walk): the smallest plain / repaired configuration equivalent on its measured beds."""
    rows = []
    for m in C.order:
        f16 = C.f16(m)
        best = {"plain": None, "fix": None}
        for cfg, kind in CONFIGS:
            rs = [C.get(m, cfg, b) for b in C.beds(m)]
            have = [r for r in rs if r and r.get("tost") is not None and not r.get("pytorch")]
            if not have or not all(r["tost"] for r in have):
                continue
            c = C.get(m, cfg, "B" if C.listwise(m) else "J")
            nb = c["bytes"] if c else None
            if nb is None:
                continue
            one = len(have) < len(rs)
            for k in (("plain", "fix") if kind == "plain" else ("fix",)):
                if best[k] is None or nb < best[k][0]:
                    best[k] = (nb, cfg, one)
        row = dict(model=m, f16_bytes=f16)
        for k in ("plain", "fix"):
            if best[k]:
                nb, cfg, one = best[k]
                row[k] = dict(config=cfg, bytes=nb, saving=1 - nb / f16, one_bed_only=one)
        rows.append(row)
    sav = {k: [r[k]["saving"] for r in rows if k in r] for k in ("plain", "fix")}
    return dict(models=rows, summary={k: dict(n=len(v), median=statistics.median(v), min=min(v), max=max(v))
                                      for k, v in sav.items() if v})


def headline(C):
    """Strict rule per model at +-0.01, margin sensitivity (+-0.005, +-0.01, +-0.02) and the loose rule."""
    rows = [strict(C, m, 0.01) for m in C.order]
    sens = {}
    for mg in (0.005, 0.01, 0.02):
        rr = [strict(C, m, mg) for m in C.order]
        sens[f"{mg:g}"] = dict(summary=summary(rr), models={r["model"]: dict(plain=r["plain"]["config"],
                                                                          fix=r["fix"]["config"]) for r in rr})
    lo = loose(C)
    return dict(models=rows, summary=summary(rows), margin_sensitivity=sens,
                loose=dict(summary=lo["summary"], models={r["model"]: dict(plain=(r.get("plain") or {}).get("config"),
                                                                        fix=(r.get("fix") or {}).get("config"))
                                                       for r in lo["models"]}),
                improved=[r["model"] for r in rows if r["fix"]["config"] != r["plain"]["config"]])
