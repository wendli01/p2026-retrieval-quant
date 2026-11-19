"""Activation-weighted ("cov") low-rank factors of a GGUF weight error, and their export as a LoRA adapter GGUF.

Method (E39 fac39 -> E45 fac45 -> E49 fac49 -> E70 fac70; the same arithmetic in every copy):
  C = E[x x^T] over all calibration tokens at the input of each adapted linear layer (q/k/v share one input, gate/up one,
      o and down their own), on the F16 trajectory (the unquantized model computes the activations, fp32), accumulated
      per sequence in fp32 and summed in fp64 every 32 sequences;
  E = W_F16 - deq(W_q), both read from the GGUF files with gguf-py of the llama.cpp b9246 source: W_F16 = the F16 file
      the reference arm runs, W_q = the quantized base file (plain or imatrix Q3_K_M/Q4_K_M);
  cov = SVD of E M with M M^T = C + 0.01 mean(diag C) I:  B = U_r S^1/2,  A = S^1/2 V_r^T M^-1   (r <= R stored, nested);
  proxies: relative weight error, tr(E C E^T) and the fraction of it the rank-r term removes (r = 8, 16, 32, 64, 128).
The adapter applies W_q x + B (A x) = (W_q + B A) x with lora_alpha = r (llama.cpp scale alpha / rank = 1).

Two engines (pipeline/adapter.py factors --engine):
  whole      fac49: the HF model (fp32, sdpa) runs whole calibration sequences (batch 1, no padding); per group of layers,
             forward pre-hooks collect C and a hook on the group's last layer stops the forward. Models: Qwen2 / Qwen3
             embedders and rerankers (KaLM, mxbai, GME text decoder, Qwen3-Embedding-0.6B), ModernBERT (granite) and
             EuroBERT (jina, rebuilt from its F16 GGUF).
  layerwise  fac70: one decoder layer at a time (hidden states of all sequences kept on the host in fp32), for models that
             do not fit in memory in fp32 (RankZephyr-7B: MistralDecoderLayer; Q/K rows of the GGUF are permuted by
             convert_hf_to_gguf, so E and B are in GGUF row order and the export un-permutes B before the converter).
Provenance of factors this module does not recompute bit for bit: E39 fac39/fac4b and E44 fac44/fac4b44 (factors from
E35's dequantized tensors; Qwen3-Embedding 0.6B/4B cov / imatrix+cov), E45 fac45 = E51 fac51 (layer-by-layer Qwen3
path with R = 128 and numpy factors on the CPU: Qwen3-Reranker 0.6B/4B and Qwen3-Embedding-8B), E43 fac43 / E51
fac51eg (EmbeddingGemma). Same method; their stored factors (data/fac of those experiments) are the inputs of the
adapters in Table 1.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

RANKS = [8, 16, 32, 64, 128]
QWEN = [("self_attn.q_proj", "attn_q", "attn"), ("self_attn.k_proj", "attn_k", "attn"), ("self_attn.v_proj", "attn_v", "attn"),
        ("self_attn.o_proj", "attn_output", "o"), ("mlp.gate_proj", "ffn_gate", "mlp"), ("mlp.up_proj", "ffn_up", "mlp"),
        ("mlp.down_proj", "ffn_down", "down")]
MBERT = [("attn.Wqkv", "attn_qkv", "attn"), ("attn.Wo", "attn_output", "o"), ("mlp.Wi", "ffn_up", "mlp"), ("mlp.Wo", "ffn_down", "down")]
POOL = {"kalm": "mean", "gme": "last", "g311": "cls", "q06": "last", "jina": "last"}


class Stop(Exception):
    pass


def gguf_modules(llama_src: Path):
    sys.path.insert(0, str(Path(llama_src) / "gguf-py"))
    from gguf import GGUFReader, quants
    return GGUFReader, quants


def reader(f, llama_src):
    GGUFReader, _ = gguf_modules(llama_src)
    return {t.name: t for t in GGUFReader(str(f)).tensors}


def deq(T, name, shape, llama_src=None):
    import torch
    _, quants = gguf_modules(llama_src) if llama_src else (None, sys.modules["gguf"].quants)
    t = T[name]
    return torch.from_numpy(quants.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(shape))


def permute(w, n_head, n_head_kv=None):
    """convert_hf_to_gguf LlamaModel.permute (HF row order -> GGUF row order)."""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def unpermute(w, n_head):
    """inverse of permute(w, n_head, n_head) (GGUF row order -> HF row order)."""
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


# ---------------------------------------------------------------------------------------------------- models (engine whole)
def load(key, snap, dev, dtype, f16=None, llama_src=None):
    """(base model, LM head or None, architecture table) of model `key` from its HF snapshot (E49 fac49.load)."""
    import torch
    head = None
    if key == "jina":
        return EuroBert(f16, llama_src).to(dev).eval(), None, QWEN
    from transformers import AutoModel
    d = Path(snap)
    if key in ("mxb", "mxl"):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="sdpa")
        base, head = m.model, m.lm_head
    elif key == "gme":   # the text decoder of GME loaded into a Qwen2Model (text-only M-RoPE = 1-D RoPE)
        from safetensors.torch import load_file
        from transformers import Qwen2Config, Qwen2Model
        c = json.loads((d / "config.json").read_text())
        cfg = Qwen2Config(hidden_size=c["hidden_size"], intermediate_size=c["intermediate_size"], num_hidden_layers=c["num_hidden_layers"],
                          num_attention_heads=c["num_attention_heads"], num_key_value_heads=c["num_key_value_heads"],
                          rms_norm_eps=c["rms_norm_eps"], vocab_size=c["vocab_size"], max_position_embeddings=c["max_position_embeddings"],
                          rope_theta=c["rope_theta"], rope_parameters={"rope_type": "default", "rope_theta": c["rope_theta"]},
                          hidden_act="silu", tie_word_embeddings=True, use_sliding_window=False)
        cfg._attn_implementation = "sdpa"
        base = Qwen2Model(cfg)
        sd = {}
        for f in sorted(d.glob("model-*.safetensors")):
            for k, v in load_file(str(f)).items():
                if k.startswith("model."):
                    sd[k[6:]] = v.float()
        missing, unexpected = base.load_state_dict(sd, strict=False)
        assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    else:
        base = AutoModel.from_pretrained(d, dtype=torch.float32, attn_implementation="sdpa")
    base = base.to(dtype).to(dev).eval()
    if head is not None:
        head = head.to(dtype).to(dev).eval()
    return base, head, (MBERT if key == "g311" else QWEN)


class _Out:
    def __init__(self, h):
        self.last_hidden_state = h


def EuroBert(f16, llama_src):
    """jina-embeddings-v5-text-nano-retrieval rebuilt from its F16 GGUF as llama.cpp b9246 src/models/eurobert.cpp computes
    it (pre-norm RMSNorm blocks, bidirectional attention, NEOX RoPE, SiLU-gated FFN, final RMSNorm), with the HF module
    names of EuroBERT for the hooks and the PEFT names (E49 fac49.EuroBert)."""
    import torch
    GGUFReader, _ = gguf_modules(llama_src)

    class _EB(torch.nn.Module):
        def __init__(self):
            super().__init__()
            r = GGUFReader(str(f16))
            kv = {f.name: f.parts[-1] for f in r.fields.values()}
            T = {t.name: t for t in r.tensors}
            self.H = int(kv["eurobert.embedding_length"][0])
            self.nh = int(kv["eurobert.attention.head_count"][0])
            self.eps = float(kv["eurobert.attention.layer_norm_rms_epsilon"][0])
            self.theta = float(kv["eurobert.rope.freq_base"][0])
            NL = int(kv["eurobert.block_count"][0])
            ff = int(kv["eurobert.feed_forward_length"][0])
            H = self.H
            self.emb = torch.nn.Parameter(deq(T, "token_embd.weight", (-1, H)), requires_grad=False)
            self.norm = torch.nn.Parameter(deq(T, "output_norm.weight", (-1,)), requires_grad=False)
            self.layers = torch.nn.ModuleList()
            for i in range(NL):
                L = torch.nn.Module()
                L.self_attn = torch.nn.Module()
                L.mlp = torch.nn.Module()
                for nm, g, shp, par in (("q_proj", "attn_q", (H, H), L.self_attn), ("k_proj", "attn_k", (H, H), L.self_attn),
                                        ("v_proj", "attn_v", (H, H), L.self_attn), ("o_proj", "attn_output", (H, H), L.self_attn),
                                        ("gate_proj", "ffn_gate", (ff, H), L.mlp), ("up_proj", "ffn_up", (ff, H), L.mlp),
                                        ("down_proj", "ffn_down", (H, ff), L.mlp)):
                    lin = torch.nn.Linear(shp[1], shp[0], bias=False)
                    lin.weight = torch.nn.Parameter(deq(T, f"blk.{i}.{g}.weight", shp), requires_grad=False)
                    setattr(par, nm, lin)
                L.attn_norm = torch.nn.Parameter(deq(T, f"blk.{i}.attn_norm.weight", (-1,)), requires_grad=False)
                L.ffn_norm = torch.nn.Parameter(deq(T, f"blk.{i}.ffn_norm.weight", (-1,)), requires_grad=False)
                L.forward = self._block(L)
                self.layers.append(L)

        def rms(self, x, w):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

        def _block(self, L):
            def fwd(x, cos, sin):
                T_, nh = x.shape[0], self.nh
                hd = self.H // nh
                h = self.rms(x, L.attn_norm)
                q = L.self_attn.q_proj(h).view(T_, nh, hd).transpose(0, 1)
                k = L.self_attn.k_proj(h).view(T_, nh, hd).transpose(0, 1)
                v = L.self_attn.v_proj(h).view(T_, nh, hd).transpose(0, 1)

                def rope(t):
                    t1, t2 = t[..., :hd // 2], t[..., hd // 2:]
                    return t * cos + torch.cat([-t2, t1], -1) * sin
                q, k = rope(q), rope(k)
                att = torch.softmax((q @ k.transpose(1, 2)) / hd ** 0.5, -1) @ v
                x = x + L.self_attn.o_proj(att.transpose(0, 1).reshape(T_, self.H))
                h = self.rms(x, L.ffn_norm)
                return x + L.mlp.down_proj(torch.nn.functional.silu(L.mlp.gate_proj(h)) * L.mlp.up_proj(h))
            return fwd

        def forward(self, input_ids):
            ids = input_ids[0]
            x = self.emb[ids]
            T_ = x.shape[0]
            hd = self.H // self.nh
            inv = 1.0 / (self.theta ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
            ang = torch.arange(T_, device=x.device, dtype=torch.float32)[:, None] * inv[None]
            ang = torch.cat([ang, ang], -1)
            cos, sin = ang.cos()[None], ang.sin()[None]
            for L in self.layers:
                x = L(x, cos, sin)
            return _Out(self.rms(x, self.norm)[None])
    return _EB()


def run_check(key, base, head, chk, dev):
    """The calibration file's check set through the HF path vs the stored llama.cpp F16 scores (fac49 run_check)."""
    import torch
    out = []
    with torch.no_grad():
        for s in chk["seqs"]:
            x = torch.tensor(s, device=dev)[None]
            h = base(input_ids=x).last_hidden_state[0]
            if chk["kind"] == "rr":
                lg = head(h[-1:])[0].float()
                t0, t1 = chk["target_ids"]
                out.append(float(lg[t1] - lg[t0]))
            else:
                p = POOL[key]
                h = h.float()
                v = h.mean(0) if p == "mean" else (h[-1] if p == "last" else h[0])
                out.append(v / v.norm())
    if chk["kind"] == "rr":
        val = np.array(out)
    else:
        q = out[0]
        val = np.array([float(q @ v) for v in out[1:]])
    ref = np.array(chk["ref"])
    return {"hf": val.tolist(), "llama_f16": ref.tolist(), "maxabs": float(np.abs(val - ref).max()),
            "rank_agree": bool((np.argsort(-val) == np.argsort(-ref)).all())}


def _new_prox(jobs):
    return {n: {"w": 0.0, "a": 0.0, "w16": 0.0, "a16": 0.0, "types": {}, "a_res": np.zeros(len(RANKS)),
                "w_res": np.zeros(len(RANKS))} for n in jobs}


def _factor_one(torch, M, Minv, Cf, w16, Er, R, prox_j, facs_j, n):
    """cov factors + proxies of one matrix for one job (identical statement order to fac49 / fac70)."""
    G = (Er @ Cf) @ Er.T
    eA = float(torch.trace(G.double()))
    prox_j["w"] += float((Er.double() ** 2).sum())
    prox_j["a"] += eA
    prox_j["w16"] += float((w16.double() ** 2).sum())
    prox_j["a16"] += float(torch.trace(((w16 @ Cf) @ w16.T).double()))
    U, S, Vh = torch.linalg.svd(Er @ M, full_matrices=False)
    A = (torch.sqrt(S[:R])[:, None] * Vh[:R]) @ Minv
    B = U[:, :R] * torch.sqrt(S[:R])
    facs_j[f"A.{n}"] = A.half().cpu().numpy()
    facs_j[f"B.{n}"] = B.half().cpu().numpy()
    facs_j[f"cs.{n}"] = torch.cumsum(S.double() ** 2, 0)[:128].float().cpu().numpy()
    for kk, r in enumerate(RANKS):
        Ur = U[:, :r]
        Lr = Ur @ (Ur.T @ Er)
        prox_j["w_res"][kk] += float(((Er - Lr).double() ** 2).sum())
        prox_j["a_res"][kk] += eA - float(torch.trace(Ur.T @ G @ Ur))


def summarize(prox, jobs):
    out = {}
    for jn, p in prox.items():
        out[jn] = {"path": str(jobs[jn]["path"]), "rel_weight_error": p["w"] / p["w16"], "act_weighted_error": p["a"],
                   "act_weighted_rel": p["a"] / p["a16"], "types": p["types"],
                   "cov": {"weight_energy_removed": (1 - p["w_res"] / p["w"]).tolist(),
                           "act_weighted_error_removed": (1 - p["a_res"] / p["a"]).tolist()}}
    return out


# ---------------------------------------------------------------------------------------------------- engine whole (fac49)
def factors_whole(key, snap, calib, f16, jobs, llama_src, R=32, group_gb=3.0, dev="cpu", dtype="fp32", offload=False,
                  log=print):
    """-> (facs {job: {A./B./cs.<name>: array}}, record). `jobs`: {name: path of the quantized base GGUF}."""
    import torch
    if dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    seqs = calib["seqs"]
    ntok = sum(map(len, seqs))
    base, head, arch = load(key, snap, dev, torch.bfloat16 if dtype == "bf16" else torch.float32, f16, llama_src)
    layers = base.layers
    NL = len(layers)
    rec = {"key": key, "calib_meta": calib.get("meta"), "calib_seqs": len(seqs), "calib_tokens": ntok, "f16": str(f16),
           "R": R, "ranks": RANKS, "layers": NL, "dtype": dtype, "device": dev, "engine": "whole (E49 fac49)"}
    if calib.get("check"):
        rec["check"] = run_check(key, base, head, calib["check"], dev)
        log("check: " + json.dumps(rec["check"]))
    F = reader(f16, llama_src)
    J = {n: {"T": reader(p, llama_src), "path": p} for n, p in jobs.items()}
    hook_mod = {}
    for rel, g, k in arch:
        hook_mod.setdefault(k, rel)
    din = {k: layers[0].get_submodule(rel).in_features for k, rel in hook_mod.items()}
    per_layer = 12 * sum(v * v for v in din.values())
    gsz = max(1, min(NL, int(group_gb * 2**30 // per_layer)))
    log(f"{key}: {len(seqs)} sequences, {ntok} tokens, {NL} layers, group {gsz} layers, jobs {list(J)}")
    facs = {n: {} for n in J}
    prox = _new_prox(J)
    wdiff = []
    for g0 in range(0, NL, gsz):
        g1 = min(NL, g0 + gsz)
        tg = time.time()
        acc = {(i, k): None for i in range(g0, g1) for k in hook_mod}
        part = {kk: None for kk in acc}

        def mk(kk):
            def h(mod, args):
                x = args[0].reshape(-1, args[0].shape[-1]).float()
                xx = x.T @ x
                part[kk] = xx if part[kk] is None else part[kk] + xx
            return h

        def flush():
            for kk in part:
                if part[kk] is not None:
                    acc[kk] = part[kk].double() if acc[kk] is None else acc[kk] + part[kk].double()
                    part[kk] = None

        def stop_hook(mod, args, out):
            raise Stop()
        hs = [layers[i].get_submodule(rel).register_forward_pre_hook(mk((i, k))) for i in range(g0, g1) for k, rel in hook_mod.items()]
        hs.append(layers[g1 - 1].register_forward_hook(stop_hook))
        with torch.no_grad():
            for s_, s in enumerate(seqs):
                try:
                    base(input_ids=torch.tensor(s, device=dev)[None])
                except Stop:
                    pass
                if s_ % 32 == 31:
                    flush()
            flush()
        for h_ in hs:
            h_.remove()
        tf = time.time()
        if offload:
            base.to("cpu")
        for i in range(g0, g1):
            Mc = {}
            for k in hook_mod:
                Cin = acc[(i, k)] / ntok
                acc[(i, k)] = None
                d = torch.diagonal(Cin)
                lam, Qe = torch.linalg.eigh(Cin + 0.01 * float(d.mean()) * torch.eye(Cin.shape[0], dtype=torch.float64, device=dev))
                lam = torch.clamp(lam, min=1e-12)
                Mc[k] = ((Qe * torch.sqrt(lam)).float(), (Qe / torch.sqrt(lam)).T.float(), Cin.float())
                del Qe, lam, Cin
            for rel, gname, k in arch:
                M, Minv, Cf = Mc[k]
                mod = layers[i].get_submodule(rel)
                shape = tuple(mod.weight.shape)
                tname = f"blk.{i}.{gname}.weight"
                w16 = deq(F, tname, shape).to(dev)
                wh = mod.weight.detach().to(dev).float()
                wdiff.append(float((w16 - wh).norm() / wh.norm()))
                del wh
                n = f"layers.{i}.{rel}.weight"
                for jn, jb in J.items():
                    ty = jb["T"][tname].tensor_type.name
                    prox[jn]["types"][f"{gname}:{ty}"] = prox[jn]["types"].get(f"{gname}:{ty}", 0) + 1
                    Er = w16 - deq(jb["T"], tname, shape).to(dev)
                    _factor_one(torch, M, Minv, Cf, w16, Er, R, prox[jn], facs[jn], n)
                    del Er
                del w16
            del Mc
        if offload:
            base.to(dev)
        log(f"layers {g0}-{g1 - 1}: stats {tf - tg:.0f}s, factors {time.time() - tf:.0f}s, total {time.time() - t0:.0f}s")
    rec["w16_vs_hf_rel_diff_max"] = max(wdiff)
    assert max(wdiff) < (5e-3 if dtype == "fp32" else 1e-2), f"GGUF F16 weights do not match the HF weights ({max(wdiff)})"
    rec.update(summarize(prox, J))
    rec["seconds"] = time.time() - t0
    return facs, rec


# ---------------------------------------------------------------------------------------------------- engine layerwise (fac70)
class _ST:
    """Lazy access to a checkpoint's safetensors shards."""

    def __init__(self, d):
        from safetensors import safe_open
        idx = json.loads((Path(d) / "model.safetensors.index.json").read_text())["weight_map"]
        self.f = {s: safe_open(str(Path(d) / s), "pt") for s in set(idx.values())}
        self.idx = idx

    def get(self, k):
        return self.f[self.idx[k]].get_tensor(k)


def factors_layerwise(snap, calib, f16, jobs, llama_src, R=32, dev="cpu", arch="mistral", log=print, cattn_out=None):
    """fac70: one decoder layer at a time (MistralDecoderLayer; Q/K in GGUF row order). -> (facs, record)."""
    import torch
    if dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if arch != "mistral":
        raise SystemExit("layerwise engine: only the Mistral path (RankZephyr, E70) is ported; see the module docstring")
    from transformers import MistralConfig
    from transformers.models.mistral.modeling_mistral import MistralDecoderLayer, MistralRotaryEmbedding
    t0 = time.time()
    cfg = MistralConfig.from_pretrained(snap)
    cfg._attn_implementation = "sdpa"
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    seqs = calib["seqs"]
    ntok = sum(map(len, seqs))
    chk = (calib.get("check") or {}).get("seqs", [])
    allseq = seqs + chk
    ncal, NL = len(seqs), cfg.num_hidden_layers
    st = _ST(snap)
    emb = st.get("model.embed_tokens.weight").float()
    hs = [emb[torch.tensor(s)].contiguous() for s in allseq]
    del emb
    rot = MistralRotaryEmbedding(cfg, device=dev)
    rec = {"key": "rz", "calib_meta": calib.get("meta"), "calib_seqs": ncal, "calib_tokens": ntok, "f16": str(f16), "R": R,
           "ranks": RANKS, "layers": NL, "dtype": "fp32", "device": dev, "engine": "layerwise (E70 fac70)"}
    F = reader(f16, llama_src)
    J = {n: {"T": reader(p, llama_src), "path": p} for n, p in jobs.items()}
    facs = {n: {} for n in J}
    prox = _new_prox(J)
    wdiff = []
    hook_mod = {"attn": "self_attn.q_proj", "o": "self_attn.o_proj", "mlp": "mlp.gate_proj", "down": "mlp.down_proj"}
    for i in range(NL):
        tg = time.time()
        L = MistralDecoderLayer(cfg, i)
        sd = {k[len(f"model.layers.{i}."):]: st.get(k) for k in st.idx if k.startswith(f"model.layers.{i}.")}
        L.load_state_dict(sd, strict=True)
        hfw = {rel: sd[f"{rel}.weight"].float() for rel, _, _ in QWEN}
        del sd
        L = L.float().to(dev).eval()
        acc = {k: None for k in hook_mod}
        part = {k: None for k in hook_mod}
        on = [True]

        def mk(key):
            def h(mod, args):
                if not on[0]:
                    return
                x = args[0].reshape(-1, args[0].shape[-1]).float()
                xx = x.T @ x
                part[key] = xx if part[key] is None else part[key] + xx
            return h

        def flush():
            for key in part:
                if part[key] is not None:
                    acc[key] = part[key].double() if acc[key] is None else acc[key] + part[key].double()
                    part[key] = None
        hks = [L.get_submodule(rel).register_forward_pre_hook(mk(k)) for k, rel in hook_mod.items()]
        with torch.no_grad():
            for s_ in range(len(allseq)):
                on[0] = s_ < ncal
                x = hs[s_].to(dev)[None]
                pos = torch.arange(x.shape[1], device=dev)[None]
                pe = rot(x, pos)
                y = L(x, attention_mask=None, position_ids=pos, position_embeddings=pe)
                y = y[0] if isinstance(y, tuple) else y
                hs[s_] = y[0].float().cpu()
                if s_ % 32 == 31:
                    flush()
            flush()
        for h_ in hks:
            h_.remove()
        del L
        tf = time.time()
        Mc = {}
        for k in hook_mod:
            Cin = acc[k]
            acc[k] = None
            Cin.div_(ntok)
            Cf = Cin.float().cpu()
            if k == "attn" and cattn_out is not None:
                cattn_out[i] = Cf.numpy()
            Cin.diagonal().add_(0.01 * float(torch.diagonal(Cin).mean()))
            lam, Qe = torch.linalg.eigh(Cin)
            del Cin
            lam = torch.clamp(lam, min=1e-12)
            sq = torch.sqrt(lam)
            M = (Qe * sq).float()
            Minv = (Qe / sq).T.float()
            del Qe, lam, sq
            Mc[k] = (M, Minv, Cf.to(dev))
        for rel, gname, k in QWEN:
            M, Minv, Cf = Mc[k]
            wh = hfw.pop(rel)
            if gname == "attn_q":
                wh = permute(wh, nh, nh)
            elif gname == "attn_k":
                wh = permute(wh, nh, nkv)
            shape = tuple(wh.shape)
            tname = f"blk.{i}.{gname}.weight"
            w16 = deq(F, tname, shape).to(dev)
            wh = wh.to(dev)
            wdiff.append(float((w16 - wh).norm() / wh.norm()))
            del wh
            n = f"layers.{i}.{rel}.weight"
            for jn, jb in J.items():
                ty = jb["T"][tname].tensor_type.name
                prox[jn]["types"][f"{gname}:{ty}"] = prox[jn]["types"].get(f"{gname}:{ty}", 0) + 1
                Er = w16 - deq(jb["T"], tname, shape).to(dev)
                _factor_one(torch, M, Minv, Cf, w16, Er, R, prox[jn], facs[jn], n)
                del Er
            del w16
        del Mc
        log(f"layer {i}: stats {tf - tg:.0f}s, factors {time.time() - tf:.0f}s, total {time.time() - t0:.0f}s")
    rec["w16_vs_hf_rel_diff_max"] = max(wdiff)
    assert max(wdiff) < 5e-3, f"GGUF F16 weights do not match the (permuted) HF weights ({max(wdiff)})"
    rec.update(summarize(prox, J))
    rec["seconds"] = time.time() - t0
    return facs, rec


# ---------------------------------------------------------------------------------------------------- adapter export
def export_lora(fac_npz, tag, variant, r, base_dir, prefix, arch, out_dir, llama_src, qk_heads=None, log=print):
    """Write factors as a PEFT LoRA folder <out_dir>/<tag> and convert it with the b9246 source's convert_lora_to_gguf.py
    (f16) to <out_dir>/<tag>.gguf (E49 lora49 / E70 lora70). The folder name becomes the adapter's general.name.
      variant  cov: lora_A = A[:r], lora_B = B[:, :r] (float16 as stored); zero: lora_B = 0 (must reproduce the base)
      qk_heads (n_head, n_head_kv): B of q_proj / k_proj is stored in GGUF row order (RankZephyr); un-permute it first,
               the converter permutes it again
    Run with the b9246 image's python (torch, safetensors) or any python with them; returns the GGUF path."""
    import shutil
    import subprocess
    import torch
    from safetensors.torch import save_file
    Fz = np.load(fac_npz)
    names = sorted(k[2:] for k in Fz.files if k.startswith("A."))
    out = Path(out_dir) / tag
    g = Path(out_dir) / f"{tag}.gguf"
    out.mkdir(parents=True, exist_ok=True)
    t, mods, nperm = {}, set(), 0
    for n in names:
        A = torch.from_numpy(np.ascontiguousarray(Fz[f"A.{n}"][:r]).astype(np.float32))
        B = torch.from_numpy(np.ascontiguousarray(Fz[f"B.{n}"][:, :r]).astype(np.float32))
        assert A.shape[0] == r and B.shape[1] == r, (n, A.shape, B.shape)
        if qk_heads and ".q_proj." in n:
            B = unpermute(B, qk_heads[0])
            nperm += 1
        elif qk_heads and ".k_proj." in n:
            B = unpermute(B, qk_heads[1])
            nperm += 1
        if variant == "zero":
            B = torch.zeros_like(B)
        m = n[:-len(".weight")]
        mods.add(m.split(".")[-1])
        b = f"base_model.model.{prefix}{m}"
        t[f"{b}.lora_A.weight"] = A.contiguous()
        t[f"{b}.lora_B.weight"] = B.contiguous()
    save_file(t, str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": r, "lora_alpha": r, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
        "target_modules": sorted(mods), "base_model_name_or_path": str(base_dir),
        "task_type": "CAUSAL_LM" if prefix else "FEATURE_EXTRACTION"}, indent=1))
    cmd = [sys.executable, str(Path(llama_src) / "convert_lora_to_gguf.py"), "--base", str(base_dir), "--outtype", "f16",
           "--outfile", str(g), str(out)]
    pr = subprocess.run(cmd, capture_output=True, text=True)
    if pr.returncode:
        raise SystemExit(f"convert_lora_to_gguf failed for {tag}:\n{pr.stderr[-2500:]}")
    GGUFReader, _ = gguf_modules(llama_src)
    rd = GGUFReader(str(g))
    kv = {f.name: f for f in rd.fields.values()}
    a_arch = bytes(kv["general.architecture"].parts[-1]).decode()
    alpha = float(kv["adapter.lora.alpha"].parts[-1][0])
    assert a_arch == arch and alpha == r and len(rd.tensors) == 2 * len(names), (a_arch, alpha, len(rd.tensors))
    shutil.rmtree(out)
    log(f"{tag}: arch={a_arch} alpha={alpha} tensors={len(rd.tensors)} bytes={g.stat().st_size} unpermuted_B={nperm}")
    return g
