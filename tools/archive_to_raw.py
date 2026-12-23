"""Optional: view the per-query archive's score files in the layout pipeline/run.py writes
(results/raw/<key>/<config>/<set>.json), without changing the archive.

For every `pair` entry of pipeline/sources.py (the 268 Table 1 / Figure 1 cells computed from per-candidate scores) the
arm's and its 16-bit reference's per-set score files are hard-linked (or copied, --copy) to
  results/raw/<key>/<config>/<set>.json        arm   (config as in Table 1: Q4_K_M, Q3_K_M+imatrix+cov_r32, ...)
  results/raw/<key>/F16/<set>.json             reference (F16 run of the same runner, argv and sets)
RankZephyr's file families (<set>100_<arm>.json) are written to the same per-set names. Where two different source
files would land on one new path (e.g. an experiment's own F16 rerun next to the original F16), the later one gets the
config suffix "@<experiment>". A map {new path: archive path} is written to results/raw/archive_map.json.

The archive itself (p26-anon-short-raw-v1.1.tar.zst) is unchanged and pipeline/cells.py keeps reading it through the
registry; this view is for rerunning arms with pipeline/run.py and comparing them file by file.

usage: python tools/archive_to_raw.py --root DIR_WITH_ARCHIVE [--out results/raw] [--copy] [--dry-run]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "pipeline"), str(REPO / "src")]
import yaml  # noqa: E402

from sources import registry  # noqa: E402

SETS = {"J": [f"dl{y}j" for y in (19, 20, 21, 22, 23)], "B": [f"dl{y}b" for y in (19, 20, 21, 22, 23)]}


def src_file(d, fmt, sn):
    if fmt == "dir":
        return f"{d}/{sn}.json"
    arm, y = fmt.split(":", 1)[1], sn[:4]
    return f"{d}/{y}_bm25_c100100_{arm}.json" if y in ("dl19", "dl20") else f"{d}/{sn}100_{arm}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=str(REPO / "results/raw"))
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    keys = {m: r["key"] for m, r in yaml.safe_load((REPO / "configs/models.yaml").read_text())["run"].items()}
    root, out = Path(a.root), Path(a.out)
    mp = {}
    for e in registry():
        if e["kind"] != "pair":
            continue
        k = keys[e["model"]]
        for cfg, d, fmt in ((e["config"], e["arm"], e["fa"]), ("F16", e["base"], e["fb"])):
            for sn in SETS[e["bed"]]:
                old = src_file(d, fmt, sn)
                new = f"{k}/{cfg}/{sn}.json"
                if new in mp and mp[new] != old:
                    new = f"{k}/{cfg}@{e['exp']}/{sn}.json"
                    if new in mp and mp[new] != old:
                        raise SystemExit(f"collision {new}: {mp[new]} vs {old}")
                mp[new] = old
    print(f"{len(mp)} files")
    if a.dry_run:
        return
    for new, old in mp.items():
        p = out / new
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            continue
        if a.copy:
            shutil.copy2(root / old, p)
        else:
            os.link(root / old, p)
    (out / "archive_map.json").write_text(json.dumps(mp, indent=0, sort_keys=True) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
