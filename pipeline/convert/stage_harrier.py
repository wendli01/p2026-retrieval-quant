"""(E21 stage_harrier.py) stage microsoft/harrier-oss-v1-270m for convert_hf_to_gguf.py b9246, which fails on the original
snapshot. Writes <dst>/ (hard links to the HF cache; three files rewritten):

  config.json     architectures Gemma3TextModel -> Gemma3ForCausalLM. b9246 maps Gemma3TextModel to the EmbeddingGemma
                  architecture (gemma-embedding: bidirectional attention, symmetric sliding window). harrier is causal with
                  full attention in all 18 layers, i.e. the plain gemma3 architecture without SWA.
  tokenizer.json  drop the added token <image_soft_token> (id 262144 = vocab_size), a leftover of the multimodal Gemma 3
  tokenizer_config.json  tokenizer with no embedding row that trips the vocabulary assertion. The runners send token ids
                  built with the original HF tokenizer, so the GGUF vocabulary only has to load.
The folder must be named harrier-270m (convert_harrier.py checks the name; it is also general.name of the file).
"""
import json
import os
from pathlib import Path

DROP = 262144


def stage(snap: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for f in snap.rglob("*"):
        if f.is_dir():
            continue
        rel = f.relative_to(snap)
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        if rel.name in ("config.json", "tokenizer.json", "tokenizer_config.json") and rel.parent == Path("."):
            continue
        os.link(f.resolve(), dst)
    cfg = json.loads((snap / "config.json").read_text())
    assert cfg["architectures"] == ["Gemma3TextModel"] and cfg["vocab_size"] == DROP
    assert not cfg["use_bidirectional_attention"] and set(cfg["layer_types"]) == {"full_attention"}
    cfg["architectures"] = ["Gemma3ForCausalLM"]
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    tj = json.loads((snap / "tokenizer.json").read_text())
    gone = [t for t in tj["added_tokens"] if t["id"] >= DROP]
    assert [t["content"] for t in gone] == ["<image_soft_token>"], gone
    tj["added_tokens"] = [t for t in tj["added_tokens"] if t["id"] < DROP]
    (out / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False))
    tc = json.loads((snap / "tokenizer_config.json").read_text())
    tc["added_tokens_decoder"] = {k: v for k, v in tc["added_tokens_decoder"].items() if int(k) < DROP}
    for k in ("image_token", "boi_token", "eoi_token", "extra_special_tokens"):
        tc.pop(k, None)
    (out / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False, indent=2))
    print("staged", out, "dropped", [t["content"] for t in gone])
