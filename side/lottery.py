"""Quantization lottery: equally valid re-rounded GGUF files of one model and level (E65; Limitations, Sec. 6 transfer).

Paper: "For Qwen3-Embedding-0.6B at Q4_K_M, one of four re-rounded files passes where llama.cpp's fails (with an
imatrix, 3 of 7 texts pass), and agreement with 16 bits cannot tell which." Replaces E65 kq65.c, common65.py,
gguf65.py (draw writer), queue65.sh/arm65.sh (scoring through the stored arms' runners), ana65.py / ana65b.py.

  draw    side/kq/kq65.c (llama.cpp b9246's k-quant reference quantizers with one hook on the final integer code) writes
          one draw as a real GGUF: the llama.cpp reference file byte for byte except the codes of every Q3_K..Q6_K
          tensor, re-quantized from the F16 GGUF. mode rtn must reproduce the reference file exactly (sha256 checked,
          exit 2 otherwise); mode nt = near-tie stochastic rounding (|frac - 0.5| < delta -> up/down with p = 1/2,
          counter-based RNG keyed by seed, crc32(tensor name), element index; E65 used delta 0.08, seeds 1..4);
          mode sr = full stochastic rounding (not used for draws). CPU, single thread.
  score   each draw is scored like the stored arm of that model and level: pipeline/run.py --model <key> --config
          <level>-nt<seed> --dataset JB --gguf <draw> (GPU, under tools/with_gpu.sh), compared with the same stored
          F16 arm (E18 l06/l4b, E16 q06, E21/E30 kalm/harrier)
  report  per draw: delta nDCG@10 vs F16 with E9's paired bootstrap / TOST (src/stats.py) and the label-free top-10
          overlap (pipeline/check.py ov10_bed); writes results/side_lottery.json. Needs the draws' score files.

The imatrix-variant half of the claim (3 of 7 calibration texts pass at Q4_K_M) is E65 ana65b.py over E44/E46/E48
summary records; `report --imatrix` prints it from experiments/E65_quant_lottery/results/imatrix_variants65.json.

Build the quantizer once: gcc -O2 -ffp-contract=off -fPIC -shared -o side/kq/kq65.so side/kq/kq65.c -lm
gguf-py: the llama.cpp b9246 source tree's gguf-py (LLAMACPP_SRC, default third_party/llama.cpp-b9246; any gguf-py
that reads the files works for the draw writer, the dequantization in the error statistics uses its quants module).

usage:
  python side/lottery.py draw --f16 F16.gguf --ref Q4_K_M.gguf --mode nt --delta 0.08 --seed 1 --out draw.gguf
  python side/lottery.py draw --f16 F16.gguf --ref Q4_K_M.gguf --mode rtn --out check.gguf     # must equal --ref
  python side/lottery.py report --model q06e --level Q4_K_M --draws Q4_K_M-nt1,Q4_K_M-nt2,... [--raw results/raw]
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(os.environ.get("LLAMACPP_SRC", REPO / "third_party/llama.cpp-b9246")) / "gguf-py"))

BYTES = {"Q3_K": 110, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}
MODES = {"rtn": 0, "sr": 1, "nt": 2}
CH = 1 << 22


def lib():
    so = REPO / "side/kq/kq65.so"
    if not so.exists():
        raise SystemExit(f"build {so} first: gcc -O2 -ffp-contract=off -fPIC -shared -o {so} {so.with_suffix('.c')} -lm")
    L = ctypes.CDLL(str(so))
    L.kq65_quantize.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                                ctypes.c_float, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
    L.kq65_quantize.restype = ctypes.c_int
    return L


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def draw(a):
    from gguf import GGUFReader, quants
    L = lib()
    mode = MODES[a.mode]
    t0 = time.time()
    f16 = {t.name: t for t in GGUFReader(str(a.f16)).tensors}
    ref = GGUFReader(str(a.ref))
    out = Path(a.out)
    tmp = out.with_suffix(".gguf.tmp")
    shutil.copyfile(a.ref, tmp)
    e_d = e_r = w2 = 0.0
    ncode = nchg = 0
    with open(tmp, "r+b") as fh:
        for t in ref.tensors:
            nb = BYTES.get(t.tensor_type.name)
            if nb is None:
                continue
            x = np.ascontiguousarray(np.asarray(f16[t.name].data).astype(np.float32).ravel())
            q = np.zeros(x.size // 256 * nb, dtype=np.uint8)
            cnt = np.zeros(2, dtype=np.int64)
            r = L.kq65_quantize(int(t.tensor_type), x.ctypes.data, q.ctypes.data, x.size, mode, float(a.delta),
                                int(a.seed), zlib.crc32(t.name.encode()), cnt.ctypes.data)
            assert r == 0 and q.size == t.n_bytes, (t.name, r, q.size, t.n_bytes)
            fh.seek(int(t.data_offset))
            fh.write(q.tobytes())
            ncode += x.size
            nchg += int(cnt[1])
            if a.stats:
                qb, rb = q.reshape(-1, nb), np.asarray(t.data, dtype=np.uint8).reshape(-1, nb)
                for i in range(0, qb.shape[0], CH // 256):
                    xs = x[i * 256:(i + CH // 256) * 256].astype(np.float64)
                    wd = quants.dequantize(qb[i:i + CH // 256], t.tensor_type).ravel().astype(np.float64)
                    wr = quants.dequantize(rb[i:i + CH // 256], t.tensor_type).ravel().astype(np.float64)
                    e_d += float(((wd - xs) ** 2).sum()); e_r += float(((wr - xs) ** 2).sum()); w2 += float((xs ** 2).sum())
    os.replace(tmp, out)
    rec = dict(f16=Path(a.f16).name, ref=Path(a.ref).name, mode=a.mode, delta=a.delta, seed=a.seed, out=out.name,
               codes_changed_vs_rtn=nchg / max(ncode, 1), codes=ncode, sha256=sha256(out), ref_sha256=sha256(Path(a.ref)),
               sec=round(time.time() - t0, 1))
    if a.stats and e_r > 0:
        rec.update(rel_err_draw=(e_d / w2) ** 0.5, rel_err_ref=(e_r / w2) ** 0.5, err_ratio=(e_d / e_r) ** 0.5)
    rec["identical_to_ref"] = rec["sha256"] == rec["ref_sha256"]
    print(json.dumps(rec), flush=True)
    if mode == 0 and not rec["identical_to_ref"]:
        sys.exit(2)


def report(a):
    if a.imatrix:
        p = Path(a.root) / "experiments/E65_quant_lottery/results/imatrix_variants65.json"
        for k, v in json.loads(p.read_text()).items():
            ok = [n for n, x in v["variants"].items() if x["both"]]
            print(f"{k}: {len(ok)} of {len(v['variants'])} calibration texts TOST-equivalent on J and B: {', '.join(ok)}")
        c = json.loads((Path(a.root) / "experiments/E65_quant_lottery/results/cells65.json").read_text())
        for k, v in c.items():
            draws = {n: x.get("tost_both") for n, x in v["members"].items() if n.startswith("nt")}
            print(f"{k}: stored file equivalent on J and B: {v['members']['stored'].get('tost_both')}; "
                  f"{sum(bool(x) for x in draws.values())} of {len(draws)} re-rounded draws equivalent")
        return
    import yaml
    import data as D
    sys.path.insert(0, str(REPO / "pipeline"))
    from check import ov10_bed
    from stats import boot
    runs = yaml.safe_load((REPO / "configs/models.yaml").read_text())["run"]
    R = next(r for r in runs.values() if r["key"] == a.model)
    S = D.Store(a.root)
    base = f"{a.raw}/{R['key']}/F16"
    out = {}
    for dname in [a.level] + a.draws.split(","):
        arm = f"{a.raw}/{R['key']}/{dname}"
        rec = {}
        for bed in ("J", "B"):
            rows = S.pair_rows(base, arm, bed)
            if rows is None:
                continue
            st = boot([r["d10"] for r in rows])
            B = {sn: S.scores(base, sn) for sn in D.SETS[bed]}
            Q = {sn: S.scores(arm, sn) for sn in D.SETS[bed]}
            st["ov10"] = ov10_bed(B, Q, R.get("client") == "rerank_endpoint")
            rec[bed] = st
        out[dname] = rec
        print(dname, {b: (round(v["delta"], 4), v["tost"], round(v["ov10"], 3)) for b, v in rec.items()}, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--f16", required=True)
    d.add_argument("--ref", required=True, help="the llama-quantize b9246 file of that level (types and layout)")
    d.add_argument("--mode", default="nt", choices=sorted(MODES))
    d.add_argument("--delta", type=float, default=0.08)
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--out", required=True)
    d.add_argument("--stats", action="store_true", help="also the weight error vs the reference file (slow)")
    r = sub.add_parser("report")
    r.add_argument("--model")
    r.add_argument("--level")
    r.add_argument("--draws", default="")
    r.add_argument("--raw", default="results/raw")
    r.add_argument("--root", default=str(REPO))
    r.add_argument("--imatrix", action="store_true")
    r.add_argument("--out", default=str(REPO / "results/side_lottery.json"))
    a = ap.parse_args()
    draw(a) if a.cmd == "draw" else report(a)


if __name__ == "__main__":
    main()
