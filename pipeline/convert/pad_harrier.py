"""(E67 pad67.py) zero-pad harrier-270m's hidden size 640 -> 768 so that llama.cpp k-quants (256-value blocks) apply, as an
exactly equivalent model (head_dim 256, 4 heads, 1 KV head, intermediate 2048 unchanged). Input: the staged copy
(stage_harrier.py); output <dst>/ (folder name harrier-270m, same tensor names). Needs torch + safetensors (host).

Construction (r = sqrt(640/768)); the token table is NOT rescaled:
  embed_tokens  [V, 640] -> [V, 768], 128 zero columns. HF and llama.cpp both multiply by sqrt(hidden_size) in fp32, so the
                padded residual stream is h / r (h = original residual), first 640 dims; padded dims stay 0.
  q/k/v_proj, gate/up_proj: zero input columns 640..767; o_proj, down_proj: zero output rows 640..767.
  pre-norms (input_layernorm, pre_feedforward_layernorm, final norm) read h / r: mean_768((h/r)^2) = mean_640(h^2), so the
                denominator, eps included, is the original; gain (1 + w') = (1 + w) * r. EXACT.
  post-norms (post_attention_layernorm, post_feedforward_layernorm) read the sublayer output o and must return (1/r) x the
                original: the gain stays (1 + w), exact up to eps -> eps / r^2 = 1.2 eps.
  padded norm entries: gain 0 (w' = -1); q_norm / k_norm unchanged; last-token pooling + normalisation: zero dims change nothing.
Dtypes: matrices stay bf16 (original values, zeros exact); norm weights fp32.
"""
import json
import os
import shutil
from pathlib import Path

H0, H1 = 640, 768
R = (H0 / H1) ** 0.5
PRE = ("input_layernorm", "pre_feedforward_layernorm")
POST = ("post_attention_layernorm", "post_feedforward_layernorm")


def pad(src: Path, out: Path):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    sd = {}
    with safe_open(src / "model.safetensors", "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            name = k.split(".")[-2] if k.endswith(".weight") else k
            if k == "embed_tokens.weight" or any(f"mlp.{p}.weight" in k for p in ("gate_proj", "up_proj")) or \
                    any(f"self_attn.{p}.weight" in k for p in ("q_proj", "k_proj", "v_proj")):
                assert t.shape[1] == H0, (k, t.shape)
                t = torch.cat([t, torch.zeros(t.shape[0], H1 - H0, dtype=t.dtype)], dim=1)
            elif k.endswith(("self_attn.o_proj.weight", "mlp.down_proj.weight")):
                assert t.shape[0] == H0, (k, t.shape)
                t = torch.cat([t, torch.zeros(H1 - H0, t.shape[1], dtype=t.dtype)], dim=0)
            elif name in PRE or k == "norm.weight":
                g = (1.0 + t.float()) * R
                t = torch.cat([g - 1.0, torch.full((H1 - H0,), -1.0)])
            elif name in POST:
                t = torch.cat([t.float(), torch.full((H1 - H0,), -1.0)])
            elif name in ("q_norm", "k_norm"):
                assert t.shape == (256,)
            else:
                raise SystemExit(f"unhandled tensor {k} {tuple(t.shape)}")
            sd[k] = t.contiguous()
    save_file(sd, out / "model.safetensors", metadata={"format": "pt"})
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["hidden_size"] == H0 and cfg["head_dim"] == 256
    cfg["hidden_size"] = H1
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config_sentence_transformers.json",
               "modules.json"):
        dst = out / fn
        if dst.exists():
            dst.unlink()
        shutil.copyfile(src / fn, dst)
    (out / "1_Pooling").mkdir(exist_ok=True)
    pc = json.loads((src / "1_Pooling/config.json").read_text())
    pc["word_embedding_dimension"] = H1
    (out / "1_Pooling/config.json").write_text(json.dumps(pc, indent=2))
    print("wrote", out, "tensors", len(sd), "bytes", os.path.getsize(out / "model.safetensors"))
