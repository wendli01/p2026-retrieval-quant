#!/usr/bin/env python3
"""(E47) granite-embedding-311m-multilingual-r2 F16 GGUF with a correct text tokenizer, for llama-imatrix only.

E26 convert_granite.py labels Granite R2's unknown pre-tokenizer hash "default" (the E26/E30 runners send token ids,
so the GGUF's own text tokenization is wrong, spaces become separate tokens). llama-imatrix reads text, so this wrapper
writes the vocabulary as b9246's "gemma4" tokenizer instead, exactly as E21 convert_harrier.py --gemma4-vocab does for
harrier: Granite R2's tokenizer.json has the same normalizer, pre-tokenizer, decoder, BPE model (262,144 pieces,
514,906 merges, byte fallback) as harrier's / Gemma's (checked in logs/tok_granite.log); added tokens are typed from
tokenizer.json (special -> CONTROL, else USER_DEFINED). Everything else is convert_granite.py (311m: GELU, no
ffn_swiglu key). The tensors are identical to the measured file's (checked by tensorcmp47.py); the imatrix computed on
this file is applied to the measured file granite-311m-F16.gguf.

usage (inside the llama.cpp full image, b9246 source at /src):
  python3 convert_granite_tok.py /hub/models--ibm-granite--granite-embedding-311m-multilingual-r2/snapshots/<sha> \
      --outfile /m/gguf/granite-311m-tok-F16.gguf --outtype f16
"""
import json
import sys

sys.path.insert(0, "/src")
import convert_hf_to_gguf as conv  # noqa: E402,F401
import gguf  # noqa: E402
from conversion import base, bert  # noqa: E402

_orig = base.TextModel.get_vocab_base_pre


def get_vocab_base_pre(self, tokenizer):
    """Patched pre-tokenizer lookup: return "default" for the unknown Granite R2 hash instead of raising."""
    try:
        return _orig(self, tokenizer)
    except NotImplementedError:
        if "granite-embedding-" not in str(self.dir_model) or "multilingual-r2" not in str(self.dir_model):
            raise
        return "default"


def set_vocab_gemma4(self):   # = E21 convert_harrier.py set_vocab_gemma4, for the Granite R2 snapshot
    """Write the Granite R2 vocabulary as b9246's gemma4 tokenizer (added tokens typed from tokenizer.json), padded
    with UNUSED placeholders to the embedding rows.
    """
    if "granite-embedding-311m-multilingual-r2" not in str(self.dir_model):
        raise RuntimeError("for granite-embedding-311m-multilingual-r2 only")
    vocab = gguf.LlamaHfVocab(self.dir_model)
    added = {a["id"]: a["special"] for a in json.loads((self.dir_model / "tokenizer.json").read_text())["added_tokens"]}
    tokens, scores, toktypes = [], [], []
    for i, (text, score, toktype) in enumerate(vocab.all_tokens()):
        tokens.append(text)
        scores.append(score)
        if i in added and toktype != gguf.TokenType.BYTE:
            toktype = gguf.TokenType.CONTROL if added[i] else gguf.TokenType.USER_DEFINED
        toktypes.append(toktype)
    assert len(tokens) == vocab.vocab_size
    # pad to the embedding rows (config vocab_size 262,152 > 262,145 tokenizer entries) with unused placeholders, as the
    # converter's get_vocab_base does ("[PAD{i}]", UNUSED); real token ids are unchanged
    n_emb = self.hparams["vocab_size"]
    for i in range(len(tokens), n_emb):
        tokens.append(f"[PAD{i}]")
        scores.append(-1000.0)
        toktypes.append(gguf.TokenType.UNUSED)
    print(f"convert_granite_tok: {vocab.vocab_size} tokenizer entries padded to {len(tokens)} embedding rows")
    self.gguf_writer.add_tokenizer_model("gemma4")
    self.gguf_writer.add_token_list(tokens)
    self.gguf_writer.add_token_scores(scores)
    self.gguf_writer.add_token_types(toktypes)
    gguf.SpecialVocab(self.dir_model, load_merges=True).add_to_gguf(self.gguf_writer)
    self.gguf_writer.add_add_space_prefix(False)
    print("convert_granite_tok: vocabulary written as the gemma4 tokenizer")


_orig_params = bert.ModernBertModel.set_gguf_parameters


def set_gguf_parameters(self):
    """ModernBert GGUF parameters as in the original converter, asserting a GELU activation (311m has no swiglu key)."""
    _orig_params(self)
    assert self.hparams.get("hidden_activation", "gelu") == "gelu"


base.TextModel.get_vocab_base_pre = get_vocab_base_pre
bert.ModernBertModel.set_gguf_parameters = set_gguf_parameters
bert.ModernBertModel.set_vocab = set_vocab_gemma4
sys.argv = ["convert_hf_to_gguf.py", *sys.argv[1:]]
conv.main()
