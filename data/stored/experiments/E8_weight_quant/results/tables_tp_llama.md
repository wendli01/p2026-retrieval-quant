## llama.cpp reranker (Qwen3-Reranker-0.6B): throughput, latency, peak VRAM per weight level and config

SciFact 300 q x top-30 (E5 workload), 13 docs per /v1/rerank, closed loop with max(4, 2*np) clients (conc1 = one client), 1,800 measured pairs after warm-up. VRAM = container peak (nvidia-smi, 0.25 s).

| level | config | pairs/s | tok/s | p50 ms | p95 ms | peak VRAM MiB | weights MiB | compute MiB | KV MiB | Δ nDCG@10 all sets (TOST) | Δ DL judged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| f16 | np1_ub640_c768 | 54.4 | 21188 | 753 | 896 | 2378 | 1136.48 | 374.68 | 84.0 | +0.0000 (equiv) | +0.0000 |
| f16 | np1_ub768_c768 | 54.4 | 21168 | 752 | 898 | 2452 | 1136.48 | 449.61 | 84.0 | +0.0000 (equiv) | +0.0000 |
| f16 | np2_ub1536_c1536 | 54.8 | 21339 | 748 | 882 | 3128 | 1136.48 | 899.22 | 168.0 | +0.0000 (equiv) | +0.0000 |
| f16 | np4_ub1024_c3072 | 53.9 | 20969 | 1129 | 1971 | 2966 | 1136.48 | 599.48 | 336.0 | +0.0000 (equiv) | +0.0000 |
| f16 | prod_conc1 | 55.4 | 21091 | 201 | 285 | 3096 | 1136.48 | 612.48 | 448.0 | +0.0000 (equiv) | +0.0000 |
| f16 | prod_np0_ub1024_c4096 | 58.3 | 22704 | 333 | 1078 | 3098 | 1136.48 | 612.48 | 448.0 | +0.0000 (equiv) | +0.0000 |
| bf16 | np1_ub640_c768 | 49.6 | 19328 | 822 | 977 | 2380 | 1136.48 | 374.68 | 84.0 | +0.0008 (equiv) | +0.0012 |
| bf16 | np1_ub768_c768 | 49.6 | 19326 | 823 | 974 | 2454 | 1136.48 | 449.61 | 84.0 | +0.0008 (equiv) | +0.0012 |
| bf16 | np2_ub1536_c1536 | 50.6 | 19704 | 811 | 946 | 3130 | 1136.48 | 899.22 | 168.0 | +0.0008 (equiv) | +0.0012 |
| bf16 | np4_ub1024_c3072 | 49.7 | 19369 | 1215 | 2077 | 2966 | 1136.48 | 599.48 | 336.0 | +0.0008 (equiv) | +0.0012 |
| bf16 | prod_conc1 | 51.1 | 19481 | 214 | 307 | 3096 | 1136.48 | 612.48 | 448.0 | +0.0008 (equiv) | +0.0012 |
| bf16 | prod_np0_ub1024_c4096 | 54.4 | 21178 | 361 | 691 | 3098 | 1136.48 | 612.48 | 448.0 | +0.0008 (equiv) | +0.0012 |
| q8_0 | np1_ub640_c768 | 54.1 | 21065 | 758 | 890 | 1634 | 603.87 | 374.68 | 84.0 | -0.0000 (equiv) | -0.0007 |
| q8_0 | np1_ub768_c768 | 54.0 | 21026 | 760 | 889 | 1708 | 603.87 | 449.61 | 84.0 | -0.0000 (equiv) | -0.0007 |
| q8_0 | np2_ub1536_c1536 | 54.9 | 21369 | 749 | 870 | 2244 | 603.87 | 899.22 | 168.0 | -0.0000 (equiv) | -0.0007 |
| q8_0 | np4_ub1024_c3072 | 53.9 | 20983 | 1123 | 1990 | 2112 | 603.87 | 599.48 | 336.0 | -0.0000 (equiv) | -0.0007 |
| q8_0 | prod_conc1 | 56.6 | 21549 | 194 | 275 | 2238 | 603.87 | 612.48 | 448.0 | -0.0000 (equiv) | -0.0007 |
| q8_0 | prod_np0_ub1024_c4096 | 58.3 | 22718 | 332 | 1074 | 2238 | 603.87 | 612.48 | 448.0 | -0.0000 (equiv) | -0.0007 |
| q6_k | np1_ub640_c768 | 51.2 | 19916 | 802 | 938 | 1498 | 466.28 | 374.68 | 84.0 | +0.0033 (equiv) | +0.0072 |
| q6_k | np1_ub768_c768 | 51.1 | 19887 | 806 | 939 | 1572 | 466.28 | 449.61 | 84.0 | +0.0033 (equiv) | +0.0072 |
| q6_k | np2_ub1536_c1536 | 52.1 | 20282 | 788 | 917 | 2108 | 466.28 | 899.22 | 168.0 | +0.0033 (equiv) | +0.0072 |
| q6_k | np4_ub1024_c3072 | 51.0 | 19838 | 1184 | 2034 | 1976 | 466.28 | 599.48 | 336.0 | +0.0033 (equiv) | +0.0072 |
| q6_k | prod_conc1 | 53.8 | 20482 | 205 | 289 | 2102 | 466.28 | 612.48 | 448.0 | +0.0033 (equiv) | +0.0072 |
| q6_k | prod_np0_ub1024_c4096 | 57.3 | 22308 | 342 | 646 | 2102 | 466.28 | 612.48 | 448.0 | +0.0033 (equiv) | +0.0072 |
| q5_k_m | np1_ub640_c768 | 52.7 | 20521 | 779 | 915 | 1448 | 417.94 | 374.68 | 84.0 | +0.0012 (equiv) | -0.0060 |
| q5_k_m | np1_ub768_c768 | 52.6 | 20479 | 782 | 911 | 1522 | 417.94 | 449.61 | 84.0 | +0.0012 (equiv) | -0.0060 |
| q5_k_m | np2_ub1536_c1536 | 53.6 | 20865 | 767 | 890 | 2060 | 417.94 | 899.22 | 168.0 | +0.0012 (equiv) | -0.0060 |
| q5_k_m | np4_ub1024_c3072 | 53.0 | 20616 | 1151 | 2041 | 1928 | 417.94 | 599.48 | 336.0 | +0.0012 (equiv) | -0.0060 |
| q5_k_m | prod_conc1 | 55.1 | 20973 | 201 | 285 | 2052 | 417.94 | 612.48 | 448.0 | +0.0012 (equiv) | -0.0060 |
| q5_k_m | prod_np0_ub1024_c4096 | 57.3 | 22300 | 369 | 652 | 2052 | 417.94 | 612.48 | 448.0 | +0.0012 (equiv) | -0.0060 |
| q4_k_m | np1_ub640_c768 | 52.8 | 20559 | 777 | 910 | 1404 | 372.44 | 374.68 | 84.0 | +0.0006 (equiv) | -0.0038 |
| q4_k_m | np1_ub768_c768 | 52.8 | 20561 | 777 | 915 | 1478 | 372.44 | 449.61 | 84.0 | +0.0006 (equiv) | -0.0038 |
| q4_k_m | np2_ub1536_c1536 | 53.9 | 20981 | 763 | 888 | 2016 | 372.44 | 899.22 | 168.0 | +0.0006 (equiv) | -0.0038 |
| q4_k_m | np4_ub1024_c3072 | 52.6 | 20495 | 1142 | 1971 | 1884 | 372.44 | 599.48 | 336.0 | +0.0006 (equiv) | -0.0038 |
| q4_k_m | prod_conc1 | 55.3 | 21059 | 198 | 281 | 2008 | 372.44 | 612.48 | 448.0 | +0.0006 (equiv) | -0.0038 |
| q4_k_m | prod_np0_ub1024_c4096 | 58.0 | 22601 | 333 | 1080 | 2008 | 372.44 | 612.48 | 448.0 | +0.0006 (equiv) | -0.0038 |
| iq4_xs | np1_ub640_c768 | 53.6 | 20889 | 766 | 899 | 1378 | 346.28 | 374.68 | 84.0 | -0.0054 (equiv) | +0.0047 |
| iq4_xs | np1_ub768_c768 | 53.8 | 20949 | 763 | 894 | 1452 | 346.28 | 449.61 | 84.0 | -0.0054 (equiv) | +0.0047 |
| iq4_xs | np2_ub1536_c1536 | 54.8 | 21335 | 749 | 873 | 1992 | 346.28 | 899.22 | 168.0 | -0.0054 (equiv) | +0.0047 |
| iq4_xs | np4_ub1024_c3072 | 54.5 | 21226 | 1108 | 1485 | 1860 | 346.28 | 599.48 | 336.0 | -0.0054 (equiv) | +0.0047 |
| iq4_xs | prod_conc1 | 56.1 | 21380 | 196 | 278 | 1982 | 346.28 | 612.48 | 448.0 | -0.0054 (equiv) | +0.0047 |
| iq4_xs | prod_np0_ub1024_c4096 | 59.6 | 23215 | 347 | 612 | 1982 | 346.28 | 612.48 | 448.0 | -0.0054 (equiv) | +0.0047 |
| q4_0 | np1_ub640_c768 | 53.6 | 20859 | 768 | 898 | 1390 | 358.0 | 374.68 | 84.0 | -0.0132 (no) | -0.0128 |
| q4_0 | np1_ub768_c768 | 53.7 | 20900 | 765 | 898 | 1464 | 358.0 | 449.61 | 84.0 | -0.0132 (no) | -0.0128 |
| q4_0 | np2_ub1536_c1536 | 54.5 | 21221 | 756 | 874 | 2002 | 358.0 | 899.22 | 168.0 | -0.0132 (no) | -0.0128 |
| q4_0 | np4_ub1024_c3072 | 54.0 | 21011 | 1110 | 1617 | 1870 | 358.0 | 599.48 | 336.0 | -0.0132 (no) | -0.0128 |
| q4_0 | prod_conc1 | 56.0 | 21335 | 196 | 276 | 1994 | 358.0 | 612.48 | 448.0 | -0.0132 (no) | -0.0128 |
| q4_0 | prod_np0_ub1024_c4096 | 58.7 | 22862 | 330 | 1071 | 1994 | 358.0 | 612.48 | 448.0 | -0.0132 (no) | -0.0128 |
| q3_k_m | np1_ub640_c768 | 52.1 | 20302 | 787 | 918 | 1358 | 325.16 | 374.68 | 84.0 | -0.0168 (no) | -0.0023 |
| q3_k_m | np1_ub768_c768 | 52.3 | 20351 | 784 | 919 | 1432 | 325.16 | 449.61 | 84.0 | -0.0168 (no) | -0.0023 |
| q3_k_m | np2_ub1536_c1536 | 53.3 | 20740 | 772 | 895 | 1972 | 325.16 | 899.22 | 168.0 | -0.0168 (no) | -0.0023 |
| q3_k_m | np4_ub1024_c3072 | 52.4 | 20396 | 1158 | 2059 | 1840 | 325.16 | 599.48 | 336.0 | -0.0168 (no) | -0.0023 |
| q3_k_m | prod_conc1 | 55.0 | 20946 | 200 | 280 | 1960 | 325.16 | 612.48 | 448.0 | -0.0168 (no) | -0.0023 |
| q3_k_m | prod_np0_ub1024_c4096 | 58.2 | 22672 | 337 | 630 | 1960 | 325.16 | 612.48 | 448.0 | -0.0168 (no) | -0.0023 |
| iq3_xxs-imat-clsq8 | np1_ub640_c768 | 53.4 | 20808 | 768 | 903 | 1294 | 260.24 | 374.68 | 84.0 | -0.0118 (no) | -0.0183 |
| iq3_xxs-imat-clsq8 | np1_ub768_c768 | 53.5 | 20825 | 769 | 898 | 1368 | 260.24 | 449.61 | 84.0 | -0.0118 (no) | -0.0183 |
| iq3_xxs-imat-clsq8 | np2_ub1536_c1536 | 54.4 | 21183 | 755 | 876 | 1908 | 260.24 | 899.22 | 168.0 | -0.0118 (no) | -0.0183 |
| iq3_xxs-imat-clsq8 | np4_ub1024_c3072 | 53.1 | 20679 | 1155 | 2074 | 1776 | 260.24 | 599.48 | 336.0 | -0.0118 (no) | -0.0183 |
| iq3_xxs-imat-clsq8 | prod_conc1 | 55.9 | 21315 | 196 | 276 | 1896 | 260.24 | 612.48 | 448.0 | -0.0118 (no) | -0.0183 |
| iq3_xxs-imat-clsq8 | prod_np0_ub1024_c4096 | 58.6 | 22821 | 328 | 1069 | 1896 | 260.24 | 612.48 | 448.0 | -0.0118 (no) | -0.0183 |
| q2_k | np1_ub640_c768 | 50.6 | 19715 | 809 | 948 | 1310 | 276.63 | 374.68 | 84.0 | -0.3505 (no) | -0.3384 |
| q2_k | np1_ub768_c768 | 50.7 | 19739 | 811 | 948 | 1384 | 276.63 | 449.61 | 84.0 | -0.3505 (no) | -0.3384 |
| q2_k | np2_ub1536_c1536 | 51.8 | 20163 | 793 | 921 | 1924 | 276.63 | 899.22 | 168.0 | -0.3505 (no) | -0.3384 |
| q2_k | np4_ub1024_c3072 | 51.1 | 19891 | 1192 | 2110 | 1792 | 276.63 | 599.48 | 336.0 | -0.3505 (no) | -0.3384 |
| q2_k | prod_conc1 | 53.5 | 20401 | 204 | 291 | 1912 | 276.63 | 612.48 | 448.0 | -0.3505 (no) | -0.3384 |
| q2_k | prod_np0_ub1024_c4096 | 55.8 | 21707 | 345 | 1121 | 1912 | 276.63 | 612.48 | 448.0 | -0.3505 (no) | -0.3384 |

### Equal-VRAM budget table (reranker, saturated load; conc1 runs excluded)

Best pairs/s among configs whose container peak fits the budget. 'Equivalent quality' admits only levels whose pooled 10-set ΔnDCG@10 vs F16 passes TOST ±0.01.

| budget GiB | best any level (pairs/s, level/config, MiB) | best equivalent-quality level | F16 best | Q8_0 best | best / F16 |
|---|---|---|---|---|---|
| 1.0 | none | none | none | none | — |
| 1.25 | none | none | none | none | — |
| 1.5 | 53.8 (iq4_xs/np1_ub768_c768, 1452) | 53.8 (iq4_xs/np1_ub768_c768, 1452) | none | none | — |
| 1.75 | 54.1 (q8_0/np1_ub640_c768, 1634) | 54.1 (q8_0/np1_ub640_c768, 1634) | none | 54.1 (q8_0/np1_ub640_c768, 1634) | — |
| 2.0 | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | none | 54.1 (q8_0/np1_ub640_c768, 1634) | — |
| 2.25 | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | none | 58.3 (q8_0/prod_np0_ub1024_c4096, 2238) | — |
| 2.5 | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | 54.4 (f16/np1_ub640_c768, 2378) | 58.3 (q8_0/prod_np0_ub1024_c4096, 2238) | 1.10 |
| 3.0 | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | 54.4 (f16/np1_ub640_c768, 2378) | 58.3 (q8_0/prod_np0_ub1024_c4096, 2238) | 1.10 |
| 3.5 | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | 59.6 (iq4_xs/prod_np0_ub1024_c4096, 1982) | 58.3 (f16/prod_np0_ub1024_c4096, 3098) | 58.3 (q8_0/prod_np0_ub1024_c4096, 2238) | 1.02 |

## llama-bench prefill microbenchmark (FA on, 5 reps; tokens/s)

| model | file | type | size MiB | n_prompt | n_ubatch | t/s | ± |
|---|---|---|---|---|---|---|---|
| jina | v5-nano-retrieval-F16.gguf | eurobert 0.1B F16 | 404 | 512 | 512 | 176830 | 66985 |
| jina | v5-nano-retrieval-Q8_0.gguf | eurobert 0.1B Q8_0 | 215 | 512 | 512 | 171892 | 28097 |
| jina | v5-nano-retrieval-Q6_K.gguf | eurobert 0.1B Q6_K | 166 | 512 | 512 | 148622 | 24622 |
| jina | v5-nano-retrieval-Q4_K_M.gguf | eurobert 0.1B Q4_K - Medium | 142 | 512 | 512 | 162051 | 26746 |
| jina | v5-nano-retrieval-IQ4_XS.gguf | eurobert 0.1B IQ4_XS - 4.25 bpw | 135 | 512 | 512 | 165084 | 29389 |
| jina | v5-nano-retrieval-Q3_K_M.gguf | eurobert 0.1B Q3_K - Medium | 129 | 512 | 512 | 157783 | 28073 |
| jina | v5-nano-retrieval-Q2_K.gguf | eurobert 0.1B Q2_K - Medium | 117 | 512 | 512 | 150532 | 24777 |
| qwen06 | Qwen3-Reranker-0.6B-F16.gguf | qwen3 0.6B F16 | 1136 | 512 | 512 | 66431 | 19586 |
| qwen06 | Qwen3-Reranker-0.6B-F16.gguf | qwen3 0.6B F16 | 1136 | 2048 | 512 | 61735 | 64 |
| qwen06 | Qwen3-Reranker-0.6B-F16.gguf | qwen3 0.6B F16 | 1136 | 512 | 1024 | 68471 | 8178 |
| qwen06 | Qwen3-Reranker-0.6B-F16.gguf | qwen3 0.6B F16 | 1136 | 2048 | 1024 | 76703 | 89 |
| qwen06 | Qwen3-Reranker-0.6B-BF16.gguf | qwen3 0.6B BF16 | 1136 | 512 | 512 | 50669 | 12106 |
| qwen06 | Qwen3-Reranker-0.6B-BF16.gguf | qwen3 0.6B BF16 | 1136 | 2048 | 512 | 47137 | 226 |
| qwen06 | Qwen3-Reranker-0.6B-BF16.gguf | qwen3 0.6B BF16 | 1136 | 512 | 1024 | 52348 | 4267 |
| qwen06 | Qwen3-Reranker-0.6B-BF16.gguf | qwen3 0.6B BF16 | 1136 | 2048 | 1024 | 62438 | 72 |
| qwen06 | Qwen3-Reranker-0.6B-Q8_0.gguf | qwen3 0.6B Q8_0 | 604 | 512 | 512 | 63786 | 9478 |
| qwen06 | Qwen3-Reranker-0.6B-Q8_0.gguf | qwen3 0.6B Q8_0 | 604 | 2048 | 512 | 56258 | 41 |
| qwen06 | Qwen3-Reranker-0.6B-Q8_0.gguf | qwen3 0.6B Q8_0 | 604 | 512 | 1024 | 63325 | 4796 |
| qwen06 | Qwen3-Reranker-0.6B-Q8_0.gguf | qwen3 0.6B Q8_0 | 604 | 2048 | 1024 | 78180 | 427 |
| qwen06 | Qwen3-Reranker-0.6B-Q6_K.gguf | qwen3 0.6B Q6_K | 466 | 512 | 512 | 56097 | 7566 |
| qwen06 | Qwen3-Reranker-0.6B-Q6_K.gguf | qwen3 0.6B Q6_K | 466 | 2048 | 512 | 50914 | 70 |
| qwen06 | Qwen3-Reranker-0.6B-Q6_K.gguf | qwen3 0.6B Q6_K | 466 | 512 | 1024 | 55938 | 3808 |
| qwen06 | Qwen3-Reranker-0.6B-Q6_K.gguf | qwen3 0.6B Q6_K | 466 | 2048 | 1024 | 69551 | 326 |
| qwen06 | Qwen3-Reranker-0.6B-Q5_K_M.gguf | qwen3 0.6B Q5_K - Medium | 418 | 512 | 512 | 60832 | 8710 |
| qwen06 | Qwen3-Reranker-0.6B-Q5_K_M.gguf | qwen3 0.6B Q5_K - Medium | 418 | 2048 | 512 | 54270 | 139 |
| qwen06 | Qwen3-Reranker-0.6B-Q5_K_M.gguf | qwen3 0.6B Q5_K - Medium | 418 | 512 | 1024 | 60322 | 4681 |
| qwen06 | Qwen3-Reranker-0.6B-Q5_K_M.gguf | qwen3 0.6B Q5_K - Medium | 418 | 2048 | 1024 | 75666 | 36 |
| qwen06 | Qwen3-Reranker-0.6B-Q4_K_M.gguf | qwen3 0.6B Q4_K - Medium | 372 | 512 | 512 | 61232 | 9362 |
| qwen06 | Qwen3-Reranker-0.6B-Q4_K_M.gguf | qwen3 0.6B Q4_K - Medium | 372 | 2048 | 512 | 55855 | 60 |
| qwen06 | Qwen3-Reranker-0.6B-Q4_K_M.gguf | qwen3 0.6B Q4_K - Medium | 372 | 512 | 1024 | 61142 | 4651 |
| qwen06 | Qwen3-Reranker-0.6B-Q4_K_M.gguf | qwen3 0.6B Q4_K - Medium | 372 | 2048 | 1024 | 76204 | 304 |
| qwen06 | Qwen3-Reranker-0.6B-IQ4_XS.gguf | qwen3 0.6B IQ4_XS - 4.25 bpw | 346 | 512 | 512 | 64322 | 9978 |
| qwen06 | Qwen3-Reranker-0.6B-IQ4_XS.gguf | qwen3 0.6B IQ4_XS - 4.25 bpw | 346 | 2048 | 512 | 57674 | 310 |
| qwen06 | Qwen3-Reranker-0.6B-IQ4_XS.gguf | qwen3 0.6B IQ4_XS - 4.25 bpw | 346 | 512 | 1024 | 63634 | 5232 |
| qwen06 | Qwen3-Reranker-0.6B-IQ4_XS.gguf | qwen3 0.6B IQ4_XS - 4.25 bpw | 346 | 2048 | 1024 | 79393 | 55 |
| qwen06 | Qwen3-Reranker-0.6B-Q4_0.gguf | qwen3 0.6B Q4_0 | 358 | 512 | 512 | 63561 | 9637 |
| qwen06 | Qwen3-Reranker-0.6B-Q4_0.gguf | qwen3 0.6B Q4_0 | 358 | 2048 | 512 | 56443 | 34 |
| qwen06 | Qwen3-Reranker-0.6B-Q4_0.gguf | qwen3 0.6B Q4_0 | 358 | 512 | 1024 | 63391 | 4676 |
| qwen06 | Qwen3-Reranker-0.6B-Q4_0.gguf | qwen3 0.6B Q4_0 | 358 | 2048 | 1024 | 79319 | 341 |
| qwen06 | Qwen3-Reranker-0.6B-Q3_K_M.gguf | qwen3 0.6B Q3_K - Medium | 325 | 512 | 512 | 59940 | 8495 |
| qwen06 | Qwen3-Reranker-0.6B-Q3_K_M.gguf | qwen3 0.6B Q3_K - Medium | 325 | 2048 | 512 | 54182 | 45 |
| qwen06 | Qwen3-Reranker-0.6B-Q3_K_M.gguf | qwen3 0.6B Q3_K - Medium | 325 | 512 | 1024 | 60083 | 4531 |
| qwen06 | Qwen3-Reranker-0.6B-Q3_K_M.gguf | qwen3 0.6B Q3_K - Medium | 325 | 2048 | 1024 | 74460 | 444 |
| qwen06 | Qwen3-Reranker-0.6B-Q2_K.gguf | qwen3 0.6B Q2_K - Medium | 277 | 512 | 512 | 55031 | 7345 |
| qwen06 | Qwen3-Reranker-0.6B-Q2_K.gguf | qwen3 0.6B Q2_K - Medium | 277 | 2048 | 512 | 49824 | 100 |
| qwen06 | Qwen3-Reranker-0.6B-Q2_K.gguf | qwen3 0.6B Q2_K - Medium | 277 | 512 | 1024 | 54744 | 3902 |
| qwen06 | Qwen3-Reranker-0.6B-Q2_K.gguf | qwen3 0.6B Q2_K - Medium | 277 | 2048 | 1024 | 67799 | 286 |
| qwen06 | Qwen3-Reranker-0.6B-IQ3_XXS-imat-clsq8.gguf | qwen3 0.6B IQ3_XXS - 3.0625 bpw | 260 | 512 | 512 | 62246 | 9097 |
| qwen06 | Qwen3-Reranker-0.6B-IQ3_XXS-imat-clsq8.gguf | qwen3 0.6B IQ3_XXS - 3.0625 bpw | 260 | 2048 | 512 | 55367 | 118 |
| qwen06 | Qwen3-Reranker-0.6B-IQ3_XXS-imat-clsq8.gguf | qwen3 0.6B IQ3_XXS - 3.0625 bpw | 260 | 512 | 1024 | 61560 | 4976 |
| qwen06 | Qwen3-Reranker-0.6B-IQ3_XXS-imat-clsq8.gguf | qwen3 0.6B IQ3_XXS - 3.0625 bpw | 260 | 2048 | 1024 | 76503 | 262 |
| qwen4b | Qwen3-Reranker-4B-F16.gguf | qwen3 4B F16 | 7671 | 512 | 512 | 21296 | 3432 |
| qwen4b | Qwen3-Reranker-4B-F16.gguf | qwen3 4B F16 | 7671 | 2048 | 512 | 20022 | 82 |
| qwen4b | Qwen3-Reranker-4B-F16.gguf | qwen3 4B F16 | 7671 | 512 | 1024 | 21399 | 998 |
| qwen4b | Qwen3-Reranker-4B-F16.gguf | qwen3 4B F16 | 7671 | 2048 | 1024 | 21853 | 54 |
| qwen4b | Qwen3-Reranker-4B-Q8_0.gguf | qwen3 4B Q8_0 | 4076 | 512 | 512 | 23094 | 1738 |
| qwen4b | Qwen3-Reranker-4B-Q8_0.gguf | qwen3 4B Q8_0 | 4076 | 2048 | 512 | 20844 | 86 |
| qwen4b | Qwen3-Reranker-4B-Q8_0.gguf | qwen3 4B Q8_0 | 4076 | 512 | 1024 | 22554 | 762 |
| qwen4b | Qwen3-Reranker-4B-Q8_0.gguf | qwen3 4B Q8_0 | 4076 | 2048 | 1024 | 23649 | 60 |
| qwen4b | Qwen3-Reranker-4B-Q4_K_M.gguf | qwen3 4B Q4_K - Medium | 2375 | 512 | 512 | 22072 | 1595 |
| qwen4b | Qwen3-Reranker-4B-Q4_K_M.gguf | qwen3 4B Q4_K - Medium | 2375 | 2048 | 512 | 20171 | 66 |
| qwen4b | Qwen3-Reranker-4B-Q4_K_M.gguf | qwen3 4B Q4_K - Medium | 2375 | 512 | 1024 | 21624 | 716 |
| qwen4b | Qwen3-Reranker-4B-Q4_K_M.gguf | qwen3 4B Q4_K - Medium | 2375 | 2048 | 1024 | 22830 | 26 |
| qwen4b | Qwen3-Reranker-4B-IQ4_XS.gguf | qwen3 4B IQ4_XS - 4.25 bpw | 2174 | 512 | 512 | 23906 | 1928 |
| qwen4b | Qwen3-Reranker-4B-IQ4_XS.gguf | qwen3 4B IQ4_XS - 4.25 bpw | 2174 | 2048 | 512 | 21760 | 107 |
| qwen4b | Qwen3-Reranker-4B-IQ4_XS.gguf | qwen3 4B IQ4_XS - 4.25 bpw | 2174 | 512 | 1024 | 23369 | 1041 |
| qwen4b | Qwen3-Reranker-4B-IQ4_XS.gguf | qwen3 4B IQ4_XS - 4.25 bpw | 2174 | 2048 | 1024 | 24664 | 112 |
| qwen4b | Qwen3-Reranker-4B-Q3_K_M.gguf | qwen3 4B Q3_K - Medium | 1973 | 512 | 512 | 20505 | 1487 |
| qwen4b | Qwen3-Reranker-4B-Q3_K_M.gguf | qwen3 4B Q3_K - Medium | 1973 | 2048 | 512 | 18926 | 77 |
| qwen4b | Qwen3-Reranker-4B-Q3_K_M.gguf | qwen3 4B Q3_K - Medium | 1973 | 512 | 1024 | 20234 | 617 |
| qwen4b | Qwen3-Reranker-4B-Q3_K_M.gguf | qwen3 4B Q3_K - Medium | 1973 | 2048 | 1024 | 21297 | 43 |
| qwen4b | Qwen3-Reranker-4B-Q2_K.gguf | qwen3 4B Q2_K - Medium | 1586 | 512 | 512 | 17258 | 993 |
| qwen4b | Qwen3-Reranker-4B-Q2_K.gguf | qwen3 4B Q2_K - Medium | 1586 | 2048 | 512 | 16103 | 52 |
| qwen4b | Qwen3-Reranker-4B-Q2_K.gguf | qwen3 4B Q2_K - Medium | 1586 | 512 | 1024 | 16992 | 404 |
| qwen4b | Qwen3-Reranker-4B-Q2_K.gguf | qwen3 4B Q2_K - Medium | 1586 | 2048 | 1024 | 18194 | 39 |

## llama.cpp embedder (jina-v5-nano): SciFact corpus throughput / latency / VRAM

| level | config | clients | docs/s | p50 ms (16-doc request) | p95 ms | peak VRAM MiB | idle MiB | weights MiB | compute MiB |
|---|---|---|---|---|---|---|---|---|---|
| f16 | prod | 8 | 524.6 | 190 | 340 | 856 | 808 | 216.07 | 34.88 |
| f16 | prod | 1 | 385.9 | 41 | 47 | 856 | 808 | 216.07 | 34.88 |
| f16 | min_c1024_ub640 | 8 | 454.4 | 281 | 294 | 850 | 802 | 216.07 | 29.69 |
| q8_0 | prod | 8 | 497.4 | 191 | 310 | 722 | 708 | 114.85 | 34.88 |
| q8_0 | prod | 1 | 366.1 | 43 | 49 | 722 | 708 | 114.85 | 34.88 |
| q8_0 | min_c1024_ub640 | 8 | 367.7 | 347 | 355 | 716 | 702 | 114.85 | 29.69 |
| q6_k | prod | 8 | 445.2 | 215 | 302 | 696 | 682 | 88.68 | 34.88 |
| q6_k | prod | 1 | 334.9 | 47 | 54 | 696 | 682 | 88.68 | 34.88 |
| q6_k | min_c1024_ub640 | 8 | 335.4 | 381 | 391 | 690 | 676 | 88.68 | 29.69 |
| q4_k_m | prod | 8 | 474.1 | 202 | 286 | 672 | 658 | 65.19 | 34.88 |
| q4_k_m | prod | 1 | 349.7 | 45 | 52 | 672 | 658 | 65.19 | 34.88 |
| q4_k_m | min_c1024_ub640 | 8 | 357.4 | 357 | 367 | 666 | 652 | 65.19 | 29.69 |
| iq4_xs | prod | 8 | 485.9 | 195 | 326 | 664 | 650 | 57.82 | 34.88 |
| iq4_xs | prod | 1 | 361.0 | 44 | 50 | 664 | 650 | 57.82 | 34.88 |
| iq4_xs | min_c1024_ub640 | 8 | 370.0 | 345 | 355 | 658 | 644 | 57.82 | 29.69 |
| q3_k_m | prod | 8 | 471.8 | 205 | 262 | 662 | 646 | 52.01 | 34.88 |
| q3_k_m | prod | 1 | 348.4 | 45 | 51 | 662 | 646 | 52.01 | 34.88 |
| q3_k_m | min_c1024_ub640 | 8 | 351.7 | 363 | 374 | 656 | 640 | 52.01 | 29.69 |
| q2_k | prod | 8 | 433.5 | 218 | 374 | 646 | 632 | 39.63 | 34.88 |
| q2_k | prod | 1 | 331.4 | 48 | 54 | 648 | 632 | 39.63 | 34.88 |
| q2_k | min_c1024_ub640 | 8 | 336.4 | 380 | 391 | 642 | 626 | 39.63 | 29.69 |
