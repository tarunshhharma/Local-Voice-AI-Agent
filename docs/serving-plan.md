# LLM serving: 2-day plan

Scope: 3 experiments plus cost, 1 model (Qwen2.5-3B-Instruct), llama.cpp on Windows.

## Day 1: get it running
- [x] Download the llama.cpp CUDA build and 3 GGUF files (Q8_0, Q4_K_M, Q3_K_M)
- [x] Start llama-server with each model, fully on the GPU
- [x] Point the EMI agent at it and check that one full call works end to end
- [x] Benchmark script for one caller: TTFT, ITL, P50/P99, tokens/s to CSV (`benchmarks/bench_quant.py`)
- [x] Add N concurrent requests to the benchmark (`benchmarks/bench_concurrency.py`)
- [x] Write 20 EMI test prompts with expected answers (`benchmarks/accuracy_cases.py`)

## Day 2: experiments and write-up
- [x] Experiment 1, speed and VRAM: Q8_0 vs Q4_K_M vs Q3_K_M
- [x] Experiment 1, accuracy on the 20 test prompts
- [x] Experiment 2: prefix caching on vs off, with the EMI system prompt (TTFT)
- [x] Experiment 3: 1, 4, 8 parallel callers (system tokens/s vs per-user ITL and P99)
- [x] Cost: $ per 1M tokens vs OpenAI (`benchmarks/cost.py`)
- [x] Charts and result tables from the CSVs (`benchmarks/charts.py`)
- [x] README: architecture diagram, results, why each result happened, cost comparison, next steps
- [x] Optional extra: vLLM in WSL2 as a comparison row (`--engine vllm`)
- [x] Extra: OpenAI on the same 20 accuracy cases (`benchmarks/accuracy.py --openai short`)
- [ ] 1-minute screen video of the agent running on the laptop

For every result, write one line explaining why it happened.

## Dropped (list as "next steps" in the README)
Speculative decoding, multiple models.
