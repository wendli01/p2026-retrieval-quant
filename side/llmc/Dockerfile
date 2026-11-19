# llm-compressor image of the vLLM weight formats (E8 scripts/llmc/Dockerfile): FP8_DYNAMIC (W8A8), W4A16 (RTN),
# GPTQ_W4A16, AWQ_W4A16, KV_FP8 checkpoints in compressed-tensors format. Tag used by the experiments: nfr-e8-llmc:0.14
# build: docker build -t nfr-e8-llmc:0.14 side/llmc
FROM vllm/vllm-openai:latest
RUN pip install llmcompressor==0.14.0
