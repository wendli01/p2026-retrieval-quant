"""Calibration text of the imatrix: which text, how much (E46 for Qwen3-Embedding-0.6B and EmbeddingGemma; E48 for the
4B embedder and KaLM-mini; Sec. 5 and Limitations).

Paper (Sec. 5): "The calibration text matters little: the four target corpora cost at most 0.006 more than MS MARCO on
DL, and 16 chunks suffice. The format of the texts matters more: Wikitext costs the 0.6B embedder 0.011, and queries
alone recover 13% instead of 47%." Replaces E46 prep46.py / prep46_eg.py, imat46.sh, quant46.sh, build46*.sh, emb46.py,
queue46.sh, ana46.py, and E48 prep48.py, imat48.sh, quant48.sh, emb48.py / ll48.py, ana48.py.

Variants (E46; Qwen3-Embedding token path: passage = text<|endoftext|>, query = "Instruct: ...\\nQuery:" + text +
<|endoftext|>, passages cut at 512 tokens, items shuffled with seed 46, each file >= 400 chunks of 512 tokens and
llama-imatrix reads --chunks 361 unless the amount is the variable):
  ims   MS MARCO mix (E44 calib_ms.txt: E39's 2,000 passages + 1,000 queries)          -> the paper's recipe
  ic16, ic64  the first 16 / 64 chunks of ims (--chunks 16 / 64)
  imsp  MS MARCO passages only; imsq  MS MARCO train queries only (with the instruction), none equal to a DL query
  icov  CORD-19 (TREC-COVID corpus minus every covj/covb candidate and duplicates of them); isci / infc / iarg  the
        SciFact / NFCorpus / ArguAna corpora (ArguAna with its own instruction); iwk  wikitext (E44, vector arm)
Levels Q3_K_M and Q4_K_M of the plain recipe (pipeline/build.py quantize --imatrix), scored with pipeline/run.py on the
DL judged pools and BM25 lists (J, B), TREC-COVID (cov) and the BEIR corpora (beir), against the model's F16.

  texts    the MS MARCO mix (ims) is `pipeline/build.py calib` (src/quant_calib.py e44_ms); the other variants'
           builders (E46 prep46.py: rules above; inputs MS MARCO v1 collection + train queries, the BEIR / CORD-19
           corpora, configs/datasets.yaml) are not vendored: data/imat/calib_q06_<variant>.txt must be supplied
  plan     print the build (CPU) and run (GPU) commands of every variant (ic16 / ic64 need llama-imatrix --chunks 16 /
           64 on the ims text; pipeline/build.py imatrix has no --chunks option yet, so they are printed as notes)
  report   the DL means, "minus MS MARCO" differences and recovered shares recomputed by pipeline/cells.py from E46's
           per-query rows (results/side.json `e46_calibration|q06|DL`, checked against summary46_dl.json); the
           intervals and the TREC-COVID / BEIR / E48 tables stay E46/E48's (summary46_*.json, interim48.md)

usage:
  python side/calibration_text.py plan [--variants ims,imsq,icov] [--levels Q3_K_M,Q4_K_M]
  python side/calibration_text.py report
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "side"))
from _common import build_cmd, execute, run_cmd, side  # noqa: E402

VARIANTS = {"ims": ("MS MARCO mix (paper recipe)", 361), "ic16": ("MS MARCO mix, 16 chunks", 16),
            "ic64": ("MS MARCO mix, 64 chunks", 64), "imsp": ("MS MARCO passages only", 361),
            "imsq": ("MS MARCO queries only", 361), "icov": ("CORD-19 corpus", 361), "isci": ("SciFact corpus", 361),
            "infc": ("NFCorpus corpus", 361), "iarg": ("ArguAna corpus", 361), "iwk": ("wikitext (E44)", 361)}
MODEL, KEY, F16 = "Qwen3-Embedding-0.6B", "q06e", "models/gguf/Qwen3-Embedding-0.6B-F16.gguf"


def plan(a):
    cmds_cpu, cmds_gpu = [], []
    for v in a.variants.split(","):
        calib = "ims" if v in ("ic16", "ic64") else v
        im = f"data/imat/imatrix-q06-{v}.gguf"
        if VARIANTS[v][1] != 361:
            print(f"# {v}: llama-imatrix ... --chunks {VARIANTS[v][1]} on calib_q06_ims.txt (not a build.py option)")
        cmds_cpu.append(build_cmd("imatrix", "--model", MODEL, "--gguf", F16, "--calib", f"data/imat/calib_q06_{calib}.txt",
                                  "--out", im))
        for lv in a.levels.split(","):
            cmds_cpu.append(build_cmd("quantize", "--model", MODEL, "--types", lv, "--imatrix", im, "--suffix", f"-{v}"))
            for ds in a.datasets.split(","):
                cmds_gpu.append(run_cmd(KEY, f"{lv}+imatrix-{v}", ds, f"models/gguf/Qwen3-Embedding-0.6B-{v}-{lv}.gguf",
                                        None, "--image", "b9246-pr27715"))
    print("# CPU (imatrix, quantize)")
    execute(cmds_cpu, a.execute, gpu=False)
    print("# GPU (one arm per lock hold)")
    execute(cmds_gpu, a.execute)


def report(a):
    r = side("e46_calibration")["e46_calibration|q06|DL"]
    v = r["value"]
    print(f"target corpora (CORD-19, SciFact, NFCorpus, ArguAna) at Q3_K_M: at most {v['target_corpora_max_cost']:.4f} "
          f"worse than MS MARCO (J and B)")
    print(f"16 chunks minus 361-chunk MS MARCO, J: {v['chunks16_minus_msmarco_J']:+.4f}")
    print(f"recovered J: MS MARCO {v['msmarco_recovered_J']:.0%}, queries only {v['queries_only_recovered_J']:.0%}")
    print(f"wikitext minus MS MARCO, J (E44 vector arm, stored): {v['wikitext_minus_msmarco_J_stored']:+.4f}")
    print(f"check against summary46_dl.json: {r['check']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--levels", default="Q3_K_M,Q4_K_M")
    p.add_argument("--datasets", default="JB,cov,beir")
    p.add_argument("--execute", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    {"plan": plan, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
