# Quantize, Repair, Check: How Far LLM Embedders and Rerankers Can Go Below 16 Bits

This repository accompanies the WSDM 2027 short paper "Quantize, Repair, Check: How Far LLM Embedders and Rerankers
Can Go Below 16 Bits" by Lorenz Wendlinger, Wissal Messikh, Michael Dinzinger and Florian Wahl.

It contains one pipeline from Hugging Face checkpoints to the paper's table, figures and quoted numbers: building the
GGUF files, imatrices and adapters, scoring the test collections with llama.cpp, the statistics, and the side checks
the paper cites. Per-query results are in two separate archives (see below).

## Citation

If you use code or any results in this repository, please cite:

```bibtex
@inproceedings{wendlinger2027quantize,
  title     = {Quantize, Repair, Check: How Far {LLM} Embedders and Rerankers Can Go Below 16 Bits},
  author    = {Wendlinger, Lorenz and Messikh, Wissal and Dinzinger, Michael and Wahl, Florian},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)},
  publisher = {ACM},
  year      = {2027},
  doi       = {10.1145/3862322.3877509}
}
```

## Results

| file | in the paper | written by |
|---|---|---|
| `paper_short/tables/s_fixes.tex` | Table 1: how far each of the 16 models quantizes (plain GGUF levels Q8_0 to Q2_K) and what the repairs (imatrix, low-rank adapter, both) add, with file-size savings | `artifacts/table1.py` |
| `paper_short/figures/f_fixes.pdf` | Figure 1: change in nDCG@10 against the size of the GGUF file plus adapter, per model | `artifacts/figure1.py` |
| `paper_short/figures/f_check.pdf` | Figure 2: the label-free check (top-10 overlap with the 16-bit model) against the equivalence verdict | `artifacts/figure2.py` |
| `paper_short/tables/transfer.tex` | Table 2: the check outside its calibration set (unseen DL configurations, TREC-COVID, BEIR, NeuCLIR, MIRACL-de) | `artifacts/table2.py` |

The intermediate results they read are in `results/`: `cells.json` (the 421 cells of Table 1 / Figure 1 and the
paired comparisons quoted in the text), `check.json` (the 87 calibration and 133 unseen configurations of Figure 2 and
the Section 6 numbers), `side.json` (the side checks of Sections 3-5 that are analyses of stored per-query data),
`neuclir.json` (23 configurations of five models on NeuCLIR) and `transfer.json` (Table 2).

## Rebuilding the table, figures and numbers

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/); CPU only, under a minute in total. Pinned versions of every
package are in `requirements.txt` (host) and `requirements-vllm.txt` (vLLM container). From the repository root:

```bash
uv run --no-project --with numpy --with matplotlib==3.11.2 python artifacts/table1.py      # paper_short/tables/s_fixes.tex
uv run --no-project --with numpy --with matplotlib==3.11.2 python artifacts/figure1.py     # paper_short/figures/f_fixes.{pdf,png}
uv run --no-project --with numpy --with matplotlib==3.11.2 python artifacts/figure2.py     # paper_short/figures/f_check.{pdf,png}
uv run --no-project --with numpy python artifacts/table2.py                                # paper_short/tables/transfer.tex
uv run --no-project --with numpy python artifacts/paper_numbers.py [--tex main.tex]        # every quoted number with its phrase
```

These read only `results/*.json`. NeuCLIR and Table 2 can be recomputed from data in this repository:

```bash
uv run --no-project --with numpy python pipeline/neuclir.py                          # results/neuclir.json
uv run --no-project --with numpy --with pyyaml python pipeline/transfer.py           # results/transfer.json
```

To recompute the other files in `results/` from the per-query data, extract the main archive (below) into
the repository root (or pass its location with `--root`) and run

```bash
uv run --no-project --with numpy --with pyyaml python pipeline/cells.py     # results/cells.json, results/side.json (~35 s)
uv run --no-project --with numpy --with pyyaml python pipeline/check.py     # results/check.json (~10 s)
```

The regenerated `results/*.json` and table are byte-identical to the included ones; the figure PDFs differ only in
their embedded creation dates (PNG previews are byte-identical). `figure1.py --stored-sizes` draws the plain levels at
the byte counts stored with the cells instead of the measured file sizes (as in the first submitted figure, where eight
models' Q8_0/Q6_K points sat at a size-ratio estimate).

## How the code relates to the experiments

The experiments behind the paper ran as numbered experiments (E8-E70), each with its own copies of runners and
analyses. After they had run, the code was consolidated into this pipeline: one script per step, the per-model and
per-dataset differences moved into `configs/models.yaml` and `configs/datasets.yaml` (server argv as recorded in the
arms' argv files, input builders, set prefixes, build recipes), and the analyses into one registry of where every cell
comes from (`pipeline/sources.py`). The numbers in the paper come from the original runs; the consolidated code was
verified against them:

- **Analysis (phase 1):** all 421 cells (delta, 95% interval, TOST verdict, 16-bit nDCG@10, bytes) are bit-identical
  to the former generator; Table 1 byte-identical; Figure 1 and 2 identical artist by artist (PNG byte-identical);
  392 cells recomputed from per-query data, 29 from stored records (embedding vectors are not distributed). The 58
  side-check values in `results/side.json` equal the values their experiments stored (TREC-COVID, MIRACL-de, BEIR
  top-30, 8.8M-passage search, FP8, calibration text, judgment thinning, Holm, imatrix decomposition).
  Since then, the 82 BEIR cells also carry an interval and TOST verdict (their deltas unchanged; source in each cell's
  `ci_from`), which Figure 1 uses to draw every point that is not equivalent to 16 bits open and faded (the
  ±0.01 band stays as a guide); Table 1's tint now grows smoothly with |Δ| (no step at the margin); all other cells, Table 1 and Figure 2 are unchanged.
- **Build (phase 2, CPU):** `pipeline/build.py` rebuilt GGUF files of every model type from the Hugging Face
  checkpoints (pointwise rerankers via `/v1/rerank` and via `/completion`, causal and bidirectional embedders incl.
  harrier's zero padding and EmbeddingGemma's dense modules, RankZephyr), byte-identical (sha256) to the recorded files;
  imatrix quantizations and the calibration texts byte-identical; adapter export from stored factors byte-identical,
  and a CPU refit of the granite factors equal to the GPU ones up to float rounding (see `pipeline/adapter.py`).
- **Runs (phase 2, GPU):** `pipeline/run.py` reproduced stored per-query scores bit for bit for one arm per model
  type: Qwen3-Reranker-0.6B F16 on DL19 (9,260 / 9,260 scores), KaLM-mini F16 on DL19-23 judged pools (65,472 /
  65,472) and RankZephyr-7B Q3_K_M at one server slot on DL19 BM25 (4,300 / 4,300 scores, all 387 window outputs).
- **NeuCLIR and Table 2 (added for the camera-ready version, CPU):** `pipeline/neuclir.py` gives exactly the deltas,
  intervals, verdicts, overlaps and score errors of the original analysis; Table 2 equals the one in the paper;
  `pipeline/neuclir_sets.py` rebuilt the candidate lists, labels, BM25 scores, reranker texts and embedder token ids
  from the raw files, all identical to the original ones. The NeuCLIR scores come from the original runner; the
  `--dataset nf` option of `pipeline/run.py` was added afterwards and has not been run on a GPU.

## Layout

| path | contents |
|---|---|
| `configs/models.yaml` | the 16 models: table group, labels, measured GGUF sizes (`models`); run side per model (`run`: HF repo and revision, client, input builder, set prefix, image, recorded server argv, adapter position, VRAM need); build recipe per model (`build`: converter, pre-steps, levels, imatrix recipe and calibration key, recorded sha256 of the files) |
| `configs/datasets.yaml` | every collection: sources, how pools/qrels/candidates were built, truncation per model family, set-file prefixes, shipped files |
| `pipeline/sets.py` | DL19-23 pools, passages and per-tokenizer set files (`data/sets/<prefix>_<set>.json`), RankZephyr pools |
| `pipeline/build.py` | HF checkpoint -> F16 GGUF -> plain levels; calibration text -> imatrix -> imatrix levels (`pipeline/convert/`: harrier / granite converters, harrier zero padding) |
| `pipeline/adapter.py` | low-rank "cov" adapters: calibration sequences -> factors of the weight error (whole model or layer by layer for 7B) -> LoRA GGUF |
| `pipeline/run.py` | one arm (GGUF + adapter, server argv) on one dataset -> per-query scores `results/raw/<key>/<config>/<set>.json` |
| `pipeline/neuclir_sets.py`, `neuclir.py` | NeuCLIR: raw TREC files and documents -> candidate lists; scores -> `data/neuclir/perquery.json` -> `results/neuclir.json` |
| `pipeline/transfer.py` | the label-free check on other sets (Table 2) -> `results/transfer.json` |
| `pipeline/noise.py` | 16-bit reruns and run-to-run comparison |
| `pipeline/cells.py`, `sources.py`, `side_sources.py`, `check.py` | per-query data -> `results/cells.json`, `side.json`, `check.json` |
| `artifacts/` | `table1.py`, `table2.py`, `figure1.py`, `figure2.py`, `paper_numbers.py` (read `results/` only) |
| `side/` | the side checks that need runs: `full_corpus.py` (8.8M passages), `vllm_formats.py` (FP8 / W4A16 in vLLM), `calibration_text.py`, `lottery.py` (re-rounded files), `rag.py`, `probes.py`, `transfer.py`, `throughput.py`; `churn.py` (top-10 churn of quantizing a model vs switching models, from stored scores -> `results/churn.json`) |
| `src/` | `llamacpp.py` (server container with the safety rules), `vllm.py`, `clients/` (pointwise, embed, listwise), `stats.py`, `rules.py`, `data.py`, `sets.py`, `lowrank.py`, `quant_calib.py`, `gateway.py`, `table.py` |
| `docker/llama.cpp/` | the two llama.cpp images (official b9246; b9246 + PR #27715 for the Qwen3-Embedding arms) and how to build the second |
| `data/e55/` | the per-query deltas and transfer-cell list of the label-free check (JSON export of the experiment's caches) |
| `data/neuclir/` | per topic, configuration and candidate list: nDCG@10, top-10 overlap and score error on NeuCLIR |
| `data/stored/` | the experiments' small summary records that `pipeline/cells.py` reads for cells without distributed per-query data (and the stored values the side checks are compared with), at their original paths; the pipeline looks here when a file is not in the extracted archive |
| `tools/` | `with_gpu.sh` (GPU slot lock), `watchdog.sh` (kill-watchdog), `archive_to_raw.py`, `e55_cache_to_json.py` |

## Which step produced what

| paper | step | script (configuration) |
|---|---|---|
| GGUF files of Table 1 / Figure 1 (plain levels) | build | `pipeline/build.py convert` + `quantize` (`build` recipe of the model) |
| `+ ims` columns | imatrix | `pipeline/build.py calib` + `imatrix` + `quantize --imatrix` (CPU recipe: 361 chunks of 512 tokens; Qwen3 rerankers: the GPU recipe `e31`) |
| `+ cov`, `+ ims + cov` columns | adapter | `pipeline/adapter.py calib` + `factors` + `export` (rank 32; rank 8 where Table 1 marks it) |
| every cell's scores | run | `pipeline/run.py --model <key> --config <cfg> --dataset J|B|beir` (rerankers: `/v1/rerank` or `/completion` log-probabilities; embedders: `/v1/embeddings`; RankZephyr: sliding window 20/10) |
| 16-bit noise arms | noise | `pipeline/noise.py rerun` / `compare` |
| deltas, intervals, verdicts, sizes | analysis | `pipeline/cells.py` (registry `pipeline/sources.py`), `src/stats.py`, `src/rules.py` |
| label-free check (Section 6, Figure 2) | analysis | `pipeline/check.py` |
| Table 2 | analysis | `pipeline/transfer.py` |
| NeuCLIR (Sec. 3, Table 2, Limitations) | lists, runs, analysis | `pipeline/neuclir_sets.py`, `pipeline/run.py --dataset nf`, `pipeline/neuclir.py` |
| TREC-COVID, MIRACL-de, BEIR top-30 (Sec. 3); 8.8M passages, FP8 (Sec. 4); calibration text, Holm, decomposition (Sec. 5); judgment thinning (Sec. 3) | analysis of stored data | `pipeline/side_sources.py` -> `results/side.json` |
| raw data of those side checks, RAG test, probe queries, re-rounded files, transfer cells | runs | `side/*.py` (each script's docstring names the experiment it replaces and what it needs) |

## Running the experiments

GPU runs use one throwaway server container per arm (`src/llamacpp.py`): a start rule (refuse to start when the
card's memory in use plus the arm's need exceeds 30,500 MiB), a kill-watchdog on the container (`tools/watchdog.sh`),
`--memory 20g`, and run under the slot lock `tools/with_gpu.sh`. Model files go to `models/gguf/` (not in the
repository); the llama.cpp b9246 source tree (for the converters) to `models/llama.cpp-b9246` or `LLAMA_SRC`.

```bash
for s in neardupes pools passages raw; do python pipeline/sets.py $s; done        # DL19-23 pools and passages (MS MARCO, TREC files)
python pipeline/sets.py sets --prefix kalm-mini && python pipeline/sets.py rzpools   # data/sets/<prefix>_<set>.json, data/rzpools/
python pipeline/build.py ladder   --model KaLM-mini                             # F16 + Q8_0 .. Q2_K
python pipeline/build.py calib    --model KaLM-mini && python pipeline/build.py imatrix --model KaLM-mini
python pipeline/build.py quantize --model KaLM-mini --types Q4_K_M Q3_K_M --imatrix data/imat/imatrix-kalm.gguf
python pipeline/adapter.py calib  --model KaLM-mini
python pipeline/adapter.py factors --model KaLM-mini --f16 models/gguf/KaLM-mini-F16.gguf --job plain=models/gguf/KaLM-mini-Q3_K_M.gguf
python pipeline/adapter.py export --model KaLM-mini --spec kalm_plain:cov:32
tools/with_gpu.sh uv run --no-project --with numpy --with pyyaml --with transformers==5.3.0 --with tokenizers==0.22.2 \
    --with jinja2==3.1.6 --with sentencepiece==0.2.0 --with protobuf==6.33.5 --with ftfy==6.3.1 \
    python pipeline/run.py --model kalm --config Q3_K_M+cov_r32 --dataset J \
    --gguf models/gguf/KaLM-mini-Q3_K_M.gguf --lora data/lora/kalm_plain_cov_r32.gguf
```

Exact reproduction of stored scores needs the same GGUF (sha256 in `configs/models.yaml` `build`), the same argv and
image, the same set files and the same set order (the first query after a server start can differ in a few scores).
llama.cpp is bit-reproducible run to run at one request at a time; RankZephyr at four slots and the logit rerankers
at eight slots with eight client threads are not (batch composition), so their exact checks use `--np 1`.

### Hardware and run times

All GPU runs used one workstation: NVIDIA GeForce RTX 5090 (32 GB), Intel Core Ultra 7 265K, 62 GB RAM. Other jobs shared
the GPU, so the times below are the ranges our scripts recorded, not throughput measurements. They cover the levels from
16 bits to Q2_K, with and without repairs.

| step | time |
|---|---|
| tables, figures and number check from `results/` | seconds, CPU |
| importance matrix, per model | 1-140 minutes (CPU, 8 threads; the Qwen3 rerankers on the GPU) |
| low-rank adapter, per model and level | 1-32 GPU minutes |
| one configuration on both DL lists: embedders below 1B parameters | 2-30 minutes |
| ... GME-Qwen2-VL-2B, Qwen3-Embedding-4B | 10-46 minutes |
| ... e5-mistral-7b, Qwen3-Embedding-8B | 16-52 minutes |
| ... lb-reranker-0.5B, mxbai-rerank-base-v2, Qwen3-Reranker-0.6B | 11-87 minutes |
| ... mxbai-rerank-large-v2, Qwen3-Reranker-4B | 24-121 minutes |
| ... RankZephyr-7B (BM25 lists only) | 15-43 minutes |
| one embedder configuration on SciFact, NFCorpus and ArguAna | 1-23 minutes |
| one embedder configuration on both NeuCLIR lists | 8-19 minutes |
| embedding all 8.8M MS MARCO passages with llama.cpp, per model file | about 13 hours to 4 days (computed from the 25-194 passages/s we saw) |

## Models and datasets

- Models: the 16 rerankers and embedders of Table 1, from their public Hugging Face checkpoints (repo and revision in
  `configs/models.yaml`), converted and quantized with llama.cpp build b9246; Qwen3-Embedding arms with repairs and all
  Qwen3-Embedding-8B arms ran on b9246 with upstream PR #27715 backported (same scores, `docker/llama.cpp/README.md`);
  runs marked vLLM use vLLM (`side/vllm_formats.py`).
- In domain: the TREC Deep Learning 2019-2023 passage queries (277 human queries), on two candidate lists per query
  (the judged pools and the BM25 top-100); the importance matrices and adapters are computed from MS MARCO training
  text.
- Out of domain: TREC-COVID; NeuCLIR 2022-24 (Persian news in English machine translation, 173 topics); the BEIR
  SciFact, NFCorpus and ArguAna corpora; BEIR top-30 reranking pools; MIRACL (German); the full 8.8M-passage MS MARCO corpus. Sources and construction: `configs/datasets.yaml`.

### Licenses and terms of use

The MIT license of this repository covers our code and results, not the models and datasets, which keep their own terms.
Models, as stated on their Hugging Face model cards (checked 2026-12-23):

| license | models |
|---|---|
| Apache 2.0 | Qwen3-Reranker 0.6B/4B, Qwen3-Embedding 0.6B/4B/8B, lb-reranker-0.5B, mxbai-rerank base/large v2, GME-Qwen2-VL-2B, granite-embedding 311m/97m, bge-reranker-v2-gemma, Mistral-Small-3.2-24B (RAG test) |
| MIT | RankZephyr-7B, e5-mistral-7b-instruct, KaLM-mini, harrier-oss-v1 270m/0.6b, bge-reranker base/large |
| CC BY-NC 4.0 (non-commercial) | jina-embeddings-v5-text nano/small, jina-reranker-v3 |
| Gemma terms of use (gated download) | EmbeddingGemma-300m |

Datasets:

| dataset | license or terms |
|---|---|
| MS MARCO passages and queries (also the TREC Deep Learning corpus and the calibration text) | [Microsoft's terms](https://microsoft.github.io/msmarco/): non-commercial research purposes only |
| TREC Deep Learning and NeuCLIR topics and judgments | published by NIST on [trec.nist.gov](https://trec.nist.gov/data.html); we found no license statement on the data pages |
| NeuCLIR documents (`neuclir/neuclir1`) | ODC-BY |
| BEIR versions of SciFact, NFCorpus, ArguAna, FiQA, SciDocs, TREC-COVID | CC BY-SA 4.0 on the `BeIR/*` dataset cards; BEIR leaves the terms of the original collections to the user, e.g. SciFact: claims CC BY 4.0, abstracts ODC-BY 1.0; NFCorpus: free for academic use |
| CORD-19 (the documents of TREC-COVID) | a separate license per paper (`license` field of the CORD-19 metadata) |
| MIRACL (German) | Apache 2.0; the passages are from Wikipedia |

The main per-query archive contains the text of 3,103 MIRACL passages (`experiments/E11_german/data/sets/mir.json`) and no
other document text. The archive of release v1.0 also held TREC-COVID titles and abstracts; v1.1 leaves those two files
out (the lists and labels are in `experiments/E22_trec_covid/data/pools.json`, the text is in BEIR's `trec-covid.zip`) and
is otherwise the same.

## Per-query results (separate archives)

The per-query score files (`experiments/*/results/raw*/`, E17's top-1000 lists, the per-question RAG outputs of
E28/E37) and the small data files and caches the per-query analyses read (DL/TREC-COVID/MIRACL-de pools and sets,
E55's cell caches) are in the main archive, the NeuCLIR scores in a second one, both kept out of this repository for
size:

- file: `p26-anon-short-raw-v1.1.tar.zst` (972,585,869 bytes, about 0.97 GB, 7,997 files, 4.17 GB unpacked)
- sha256: `bd91f7ee01064ec802786189dcf38322a07ea955e1b2e47dd4536d62419419b0`
- file: `p26-neuclir-raw.tar.zst` (24,588,233 bytes, 66 files): candidate lists and labels, and the per-candidate scores of
  every NeuCLIR run (embedders: cosine similarities)
- sha256: `41bca7bad90b758b0ce50a50eb464d8e6c35c7897501ca014cf5c0105f0af8b5`
- download: the [releases](https://github.com/wendli01/p2026-retrieval-quant/releases) of this repository

Their paths are relative to the repository root (`experiments/<ID>_<name>/...`, the layout the experiments wrote). The
main archive is unchanged by the consolidation: `pipeline/sources.py` maps every cell to its
files in that layout. New runs of `pipeline/run.py` write `results/raw/<key>/<config>/<set>.json`;
`tools/archive_to_raw.py` gives the archive's score files the same layout (hard links or copies plus a map), for
comparing reruns file by file. The two E55 caches the pipeline needs are shipped in this repository as JSON
(`data/e55/`), so `pipeline/cells.py` no longer reads pickles. The qrels of the BEIR top-30 pools (P1's set files)
are not in the archive; without them the two BEIR top-30 entries of `side.json` report "inputs not distributed"
(`pipeline/cells.py --extra-root` points at a checkout that has them).

Not included: model files (GGUF, safetensors), embedding vectors (`*.npz`, `*.npy`; 29 cells and 32 Figure 2 points
therefore use the experiments' stored records), MS MARCO, NeuCLIR, TREC-COVID and BEIR texts
(`pipeline/sets.py` and `pipeline/neuclir_sets.py` fetch or read the original files), server logs and GPU monitor traces.
The hosted LLM of the RAG test is reached through an OpenAI-compatible endpoint configured by the user (`LLM_BASE_URL`,
`LLM_API_KEY`; `src/gateway.py`).

## License

MIT for the code and results, see [LICENSE](LICENSE). Models and datasets: see
[Licenses and terms of use](#licenses-and-terms-of-use).
