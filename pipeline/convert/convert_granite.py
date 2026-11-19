#!/usr/bin/env python3
"""(E26) run b9246 convert_hf_to_gguf.py on the Granite Embedding Multilingual R2 snapshots with two overrides.

ModernBertModel.set_vocab takes the GPT-2/BPE path, whose pre-tokenizer table does not know the Granite R2
tokenizers (Gemma-3-derived, 262,152 and 180,000 pieces). Every E26 runner sends token ids built with the HF
tokenizer, so the GGUF's pre-tokenizer is never used: this wrapper labels the unknown hash "default" for the two
Granite snapshots only (by HF cache path) and leaves everything else to the unmodified converter, as E21
convert_harrier.py does. The files' own text tokenization is therefore not to be trusted (measurement files only).

It also writes the bool key modern-bert.ffn_swiglu = true when config.json has hidden_activation "silu" (97m).
b9246 ignores the key and builds a GELU-gated FFN for every ModernBERT; nfr-llamacpp:b9246-mbsilu (build_mb.sh,
modernbert_swiglu_b9246.diff) reads it and builds the SiLU-gated one. The tensors are the same either way.

usage (inside the llama.cpp full image, b9246 source at /src):
  python3 convert_granite.py /hub/models--ibm-granite--granite-embedding-311m-multilingual-r2/snapshots/<sha> \
      --outfile /m/gguf/granite-311m-F16.gguf --outtype f16
"""
import sys

sys.path.insert(0, "/src")
import convert_hf_to_gguf as conv  # noqa: E402
from conversion import base, bert  # noqa: E402

_orig = base.TextModel.get_vocab_base_pre


def get_vocab_base_pre(self, tokenizer):
    """Pre-tokenizer name for the converter; returns "default" for the unknown Granite R2 tokenizer hash
    instead of raising (the runners send token ids).
    """
    try:
        return _orig(self, tokenizer)
    except NotImplementedError:
        if "granite-embedding-" not in str(self.dir_model) or "multilingual-r2" not in str(self.dir_model):
            raise
        print("convert_granite: unknown pre-tokenizer hash for Granite R2 -> 'default' (runners send token ids)")
        return "default"


_orig_params = bert.ModernBertModel.set_gguf_parameters


def set_gguf_parameters(self):
    """ModernBERT GGUF parameters plus modern-bert.ffn_swiglu = true when hidden_activation is "silu" (97m)."""
    _orig_params(self)
    act = self.hparams.get("hidden_activation", "gelu")
    assert act in ("gelu", "silu"), act
    if act == "silu":
        self.gguf_writer.add_bool("modern-bert.ffn_swiglu", True)
        print("convert_granite: hidden_activation silu -> modern-bert.ffn_swiglu = true")


base.TextModel.get_vocab_base_pre = get_vocab_base_pre
bert.ModernBertModel.set_gguf_parameters = set_gguf_parameters
sys.argv = ["convert_hf_to_gguf.py", *sys.argv[1:]]
conv.main()
