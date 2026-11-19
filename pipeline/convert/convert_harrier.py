#!/usr/bin/env python3
"""(E21) run b9246 convert_hf_to_gguf.py on the staged harrier copy (stage_harrier.py) with one override.

harrier ships tokenizer.json but no tokenizer.model, so Gemma3Model.set_vocab takes the GPT-2/BPE path, whose
pre-tokenizer table does not know this tokenizer (chkhsh fc65e8f0...; harrier only, by folder name). Since every E21
runner sends token ids built with the HF tokenizer, the GGUF's pre-tokenizer is never used; by default this wrapper
labels that one hash "default" and leaves everything else to the unmodified converter. These are the measured files
(models/gguf/harrier-270m-*.gguf). Their own text tokenization is wrong (spaces become separate tokens).

--gemma4-vocab (deployment files, models/gguf/harrier-270m-tok-*.gguf): writes the vocabulary as b9246's "gemma4"
tokenizer instead (BPE merges, whitespace escaped to U+2581, byte fallback; Gemma4Model.set_vocab without its
Gemma-4 chat tokens). harrier's tokenizer.json has the same normalizer, pre-tokenizer, decoder and merge count as
Gemma 4's; added tokens are typed from tokenizer.json (special -> CONTROL, else USER_DEFINED) so that llama.cpp
matches them in raw text as the HF tokenizer does. The tensors are identical to the default output.

usage (inside the llama.cpp full image, b9246 source at /src):
  python3 convert_harrier.py [--gemma4-vocab] /m/hf/harrier-270m --outfile /m/gguf/harrier-270m-F16.gguf --outtype f16
"""
import sys

sys.path.insert(0, "/src")
import convert_hf_to_gguf as conv  # noqa: E402
import gguf  # noqa: E402
from conversion import base, gemma  # noqa: E402

_orig = base.TextModel.get_vocab_base_pre


def get_vocab_base_pre(self, tokenizer):
    """Pre-tokenizer name for the converter; returns "default" for harrier's unknown tokenizer hash
    instead of raising (the runners send token ids, so it is never used).
    """
    try:
        return _orig(self, tokenizer)
    except NotImplementedError:
        if self.dir_model.name != "harrier-270m":
            raise
        print("convert_harrier: unknown pre-tokenizer hash for harrier -> 'default' (runners send token ids)")
        return "default"


def set_vocab_gemma4(self):
    """Write harrier's vocabulary as b9246's "gemma4" BPE tokenizer, with added tokens typed CONTROL or
    USER_DEFINED from tokenizer.json (--gemma4-vocab deployment files).
    """
    if self.dir_model.name != "harrier-270m":
        raise RuntimeError("--gemma4-vocab is for the staged harrier copy only")
    vocab = gguf.LlamaHfVocab(self.dir_model)
    # tokenizer.json's added tokens (all normalized: false) are matched in the raw text before BPE by the HF tokenizer;
    # llama.cpp does that only for CONTROL and USER_DEFINED tokens. LlamaHfVocab types them by all_special_ids, which
    # misses e.g. <start_of_turn> (special) and </div> (one of 6,406 user-defined pieces).
    import json
    added = {a["id"]: a["special"] for a in json.loads((self.dir_model / "tokenizer.json").read_text())["added_tokens"]}
    tokens, scores, toktypes = [], [], []
    for i, (text, score, toktype) in enumerate(vocab.all_tokens()):
        tokens.append(text)
        scores.append(score)
        if i in added and toktype != gguf.TokenType.BYTE:
            toktype = gguf.TokenType.CONTROL if added[i] else gguf.TokenType.USER_DEFINED
        toktypes.append(toktype)
    assert len(tokens) == vocab.vocab_size
    self.gguf_writer.add_tokenizer_model("gemma4")
    self.gguf_writer.add_token_list(tokens)
    self.gguf_writer.add_token_scores(scores)
    self.gguf_writer.add_token_types(toktypes)
    gguf.SpecialVocab(self.dir_model, load_merges=True).add_to_gguf(self.gguf_writer)
    self.gguf_writer.add_add_space_prefix(False)
    print("convert_harrier: vocabulary written as the gemma4 tokenizer")


base.TextModel.get_vocab_base_pre = get_vocab_base_pre
args = sys.argv[1:]
if "--gemma4-vocab" in args:
    args.remove("--gemma4-vocab")
    gemma.Gemma3Model.set_vocab = set_vocab_gemma4
sys.argv = ["convert_hf_to_gguf.py", *args]
conv.main()
