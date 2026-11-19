# llama.cpp images

Every llama.cpp number in the paper comes from llama.cpp **build b9246** (tag `b9246`, commit `871b0b70`), in one of
two images:

| image | used for | how to get it |
|---|---|---|
| `ghcr.io/ggml-org/llama.cpp:full-cuda-b9246` (image id `sha256:53fa1955ff7f...`, repo digest `sha256:95f74e12f897...`) | every conversion, quantization and importance matrix (`pipeline/build.py`); every llama.cpp scoring arm except the Qwen3-Embedding ones below; adapter export (`pipeline/adapter.py export`, the image's python) | `docker pull ghcr.io/ggml-org/llama.cpp:full-cuda-b9246` |
| `nfr-llamacpp:b9246-pr27715` | the Qwen3-Embedding arms from E39 on (all imatrix / adapter arms of Qwen3-Embedding-0.6B/4B, and the 8B arms of E45, E51, E52) | `BUILD=/scratch/dir docker/llama.cpp/build.sh` |

`nfr-llamacpp:b9246-pr27715` is b9246 built from llama.cpp's own CUDA Dockerfile (`Dockerfile` here = b9246's
`.devops/cuda.Dockerfile` plus `-DLLAMA_BUILD_UI=OFF`, because the web-UI download failed at build time; the UI is not
used) with upstream PR [#27715](https://github.com/ggml-org/llama.cpp/pull/27715) backported
(`patches/pr27715_b9246.diff`, two edits): in embedding / rerank mode the Qwen3 graph skips the output head
(full-vocabulary logits for every token, which b9246 computes and throws away) and the host logits buffer.

What differs, and what does not:

- **Scores:** identical. With one server slot all scores were bit-identical between an unpatched local build, the
  patched build and the official image (Qwen3-Reranker 0.6B and 4B, f16 and q8_0 KV); with four slots the patched
  build differs from the control no more than the control differs from its own rerun (batch-composition noise).
  The Qwen3-Embedding F16 reference arms ran on the official image (E16), the repaired arms on the patched one; E39
  reproduced the official image's stored vectors exactly on the patched build.
- **Speed and memory:** the patched build needs 0.4-2.2 GB less VRAM and reaches 1.5-2.3x the rerank / embedding
  throughput. Throughput or VRAM numbers therefore always name their build.
- **Converter:** the image's `convert_hf_to_gguf.py` lacks its `conversion/` package; conversions use the b9246
  *source tree* (`LLAMA_SRC`, default `models/llama.cpp-b9246`: the release tarball of tag b9246, or
  `git clone --branch b9246`) run by the image's python.

The patch covers the Qwen3 architecture only; other causal embedders (Gemma 3 / harrier, Qwen2) keep b9246's
behaviour in both images, so their arms ran on the official image.
