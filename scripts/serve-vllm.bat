@echo off
rem Starts vLLM inside WSL2 (Ubuntu-24.04) on port 8000. Stop llama-server first: both need the GPU.
rem The limits match the llama.cpp runs: up to 8 callers, 4096 tokens each, prefix caching off.
rem --gpu-memory-utilization : share of the 6 GB that vLLM may reserve at startup
rem Extra options can be added after the script name.
wsl -d Ubuntu-24.04 -u root -- /opt/vllm/bin/vllm serve /opt/models/qwen2.5-3b-awq --served-model-name qwen2.5-3b-awq --host 127.0.0.1 --port 8000 --max-model-len 4096 --max-num-seqs 8 --gpu-memory-utilization 0.85 --disable-prefix-caching %*
