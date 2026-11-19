"""compressed-tensors checkpoints with llm-compressor 0.14 (E8 quant_llmc.py + E27 quant27.py, merged).

Runs inside the side/llmc image (CPU by default; DEVICE=cuda or a visible GPU with device cpu onloads layer by layer,
as E27 gpucal27.sh did for AWQ). lm_head is always kept in 16 bit (vLLM #33970: quantized one-column score heads break
the kernels).
  FP8_DYNAMIC  per-channel fp8 weights, dynamic per-token fp8 activations (W8A8; data-free)          E8 -> E14/E21/E26
  W4A16        RTN int4, group 128, symmetric (data-free)                                            E8
  GPTQ_W4A16   GPTQ int4 g128, NCALIB calibration prompts (cut to 512 tokens)                        E8, E27
  AWQ_W4A16    AWQ smoothing (duo_scaling both), then int4 g128                                       E27
  KV_FP8       static per-tensor e4m3 k/v scales from calibration, weights untouched                 E27
CALIB: prompts separated by "\\n\\x1e\\n", or Qwen3 chat prompts concatenated (split on "<|im_start|>system").

usage (container): python3 quant_llmc.py SRC_DIR OUT_DIR SCHEME [CALIB_FILE] [NCALIB=256] [DEVICE=cpu]
"""
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

src, out, scheme = sys.argv[1:4]
calib = sys.argv[4] if len(sys.argv) > 4 else None
ncal = int(sys.argv[5]) if len(sys.argv) > 5 else 256
dev = sys.argv[6] if len(sys.argv) > 6 else "cpu"
from llmcompressor import oneshot  # noqa: E402
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier  # noqa: E402

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map=dev)
tok = AutoTokenizer.from_pretrained(src)
ignore, kw, enc = ["lm_head"], {}, []
if scheme in ("GPTQ_W4A16", "AWQ_W4A16", "KV_FP8", "NVFP4"):
    from datasets import Dataset
    txt = open(calib).read()
    if "\n\x1e\n" in txt:
        prompts = [p for p in txt.split("\n\x1e\n") if p.strip()][:ncal]
    else:
        prompts = ["<|im_start|>system" + p for p in txt.split("<|im_start|>system") if p.strip()][:ncal]
    enc = [tok(p, truncation=True, max_length=512, add_special_tokens=False) for p in prompts]
    ds = Dataset.from_dict({"input_ids": [e["input_ids"] for e in enc], "attention_mask": [e["attention_mask"] for e in enc]})
    kw = dict(dataset=ds, num_calibration_samples=len(enc), max_seq_length=512)
if scheme == "GPTQ_W4A16":
    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=ignore)
elif scheme == "AWQ_W4A16":
    from llmcompressor.modifiers.transform import AWQModifier
    recipe = [AWQModifier(duo_scaling="both"), QuantizationModifier(targets="Linear", scheme="W4A16", ignore=ignore)]
elif scheme == "KV_FP8":
    from compressed_tensors.quantization import QuantizationArgs
    recipe = QuantizationModifier(kv_cache_scheme=QuantizationArgs(num_bits=8, type="float", strategy="tensor",
                                                                   dynamic=False, symmetric=True))
else:   # FP8_DYNAMIC, W4A16, NVFP4A16, NVFP4
    recipe = QuantizationModifier(targets="Linear", scheme=scheme, ignore=ignore)
oneshot(model=model, recipe=recipe, **kw)
model.save_pretrained(out, save_compressed=True)
tok.save_pretrained(out)
json.dump({"scheme": scheme, "n_calib": len(enc), "device": dev, "seconds": round(time.time() - t0)},
          open(f"{out}/quant_info.json", "w"), indent=1)
print(f"DONE {scheme} -> {out} in {time.time() - t0:.0f}s", flush=True)
