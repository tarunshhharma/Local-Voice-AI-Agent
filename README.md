# Local LLM Serving for a Hindi/Hinglish Voice Agent

I replaced the OpenAI model behind my [EMI reminder voice agent](docs/voice-agent.md) with Qwen2.5-3B running on a 6 GB laptop GPU, then measured what each inference optimization is worth. All borrower data is synthetic.

| Question | Answer |
|---|---|
| Which quantization? | **Q4_K_M**: 59% faster than Q8_0, a third less VRAM, same 12/20 accuracy |
| What does prefix caching save? | Time to first token drops from **254 ms to 42.5 ms** (about 6x) |
| How far does batching go? | 4 callers: **2.5x** total throughput. 8 callers: 3.3x, at half the speed each |
| Is vLLM faster on this GPU? | **Slightly, with several callers**: 6% more throughput at 4, 9% at 8, but a slower first token |
| Is it cheaper than an API? | **About 5x cheaper if busy 8 hours a day**, but more expensive at 1 hour a day |
| Is the model good enough? | **Not yet.** It scores 12/20, while OpenAI scores 19/20 with the same prompt. Hindi is the weak spot |

**Setup:** RTX 4050 Laptop (6 GB), Windows 11, llama.cpp `llama-server` build b13435 (CUDA 12.4), Qwen2.5-3B-Instruct GGUF, 4,096 tokens of context per caller, every layer on the GPU.

## Architecture

```mermaid
flowchart LR
    Caller["Caller<br/>text chat"] <--> Agent
    subgraph App["Voice agent (Python)"]
        Agent["Agent loop<br/>state machine in code"] --> Guard["Output filter"]
        Agent <--> Tools["Tools<br/>verify, loan, promise to pay"]
        Tools --> DB[("SQLite")]
    end
    Agent <-- "Responses API, streaming" --> Server
    subgraph Laptop["llama-server on the RTX 4050"]
        Server["4 slots<br/>batching"] --> KV["KV cache<br/>shared prompt reused"]
        Server --> Model["Qwen2.5-3B<br/>Q4_K_M"]
    end
    Bench["benchmarks/"] -- "streaming requests" --> Server
    Bench --> CSV["results/*.csv"]
```

The local model is tested in text mode. Speech still uses cloud services, as described in the [voice agent README](docs/voice-agent.md).

## Experiment 1: quantization

![Speed, VRAM and accuracy for Q8, Q4 and Q3](docs/charts/quantization.svg)

| One caller | Q8_0 | Q4_K_M | Q3_K_M |
|---|---|---|---|
| Tokens/s | 50.5 | **80.3** | 82.2 |
| ITL P50 / P99 | 19.8 / 21.6 ms | 12.4 / 12.8 ms | 12.1 / 12.6 ms |
| TTFT P50 / P99 | 248 / 282 ms | 259 / 297 ms | 293 / 365 ms |
| VRAM added | 3,876 MiB | 2,584 MiB | 2,260 MiB |
| Accuracy (English / Hindi) | 12/20 (8 / 4) | 12/20 (7 / 5) | 10/20 (5 / 5) |

**Why Q4 beats Q8:** generating a token reads every weight once, so decoding is mostly limited by memory bandwidth. Fewer bytes per weight means less to read.

**Why Q3 barely beats Q4:** its weights on the GPU are 18% smaller, but it is only 2% faster. Dividing weight size by ITL gives an effective read speed of about 166 GB/s for Q8, 155 for Q4 and 131 for Q3, so Q3 no longer seems limited by memory alone. Unpacking its weights is a likely cause, which I have not measured directly.

**Why total VRAM doesn't halve:** quantization shrinks only the weights. The KV cache stays at 576 MiB for 16,384 tokens in all three.

## Experiment 2: prefix caching

![Time to first token with caching off and on](docs/charts/prefix_cache.svg)

About 1,077 of the 1,110 prompt tokens are the same system prompt on every call. With caching on, their keys and values are reused instead of recomputed. ITL stays the same (12.5 vs 12.7 ms), because caching removes prompt work, not generation work.

## Experiment 3: concurrent callers

![Total and per-caller speed for 1, 4 and 8 callers](docs/charts/concurrency.svg)

| Callers | Total tokens/s | Tokens/s each | ITL P50 / P99 | TTFT P50 / P99 |
|---|---|---|---|---|
| 1 | 69 | 80.3 | 12.4 / 14.0 ms | 258 / 305 ms |
| 4 | 171 | 57.7 | 17.4 / 21.0 ms | 766 / 1,058 ms |
| 8 | 231 | 39.0 | 26.9 / 31.1 ms | 938 / 2,038 ms |

**Why throughput rises:** one read of the weights serves every caller in the batch. **Why the gains shrink:** each caller adds compute that can't be shared, so going from 4 to 8 callers adds only about 35%. Prefix caching was off in these runs.

### The bug that made 4 callers slower than 8

With 8 slots open, 4 callers gave 168, 117 and 84 tokens/s in three identical runs. GPU clocks were steady, so it wasn't throttling. Per-request times rose in steps, as if the server were making 1, 2, 3 or 4 passes per token.

I tested that by pinning 4 callers to chosen slots:

| Slots used | Groups of neighbours | ITL |
|---|---|---|
| 0, 1, 2, 3 | 1 | about 20 ms |
| 0, 1, 4, 5 | 2 | about 41 ms |
| 0, 2, 4, 6 | 4 | about 72 ms |

In this build, callers on slots that aren't next to each other don't share a batch. Matching the slot count to the number of callers fixed it: the next three runs gave 169, 171 and 173 tokens/s.

## Experiment 4: vLLM on the same GPU

![Total output for llama.cpp and vLLM at 1, 4 and 8 callers](docs/charts/engines.svg)

vLLM 0.35.0 ran in WSL2 with the official AWQ 4-bit model and the same benchmark. Prefix caching was off on both engines, with 72 requests per row.

| Callers | Engine | Total tokens/s | Tokens/s each | ITL P50 / P99 | TTFT P50 / P99 | Full reply P50 |
|---|---|---|---|---|---|---|
| 1 | llama.cpp | **69.5** | 80.3 | 12.4 / 14.0 ms | 258 / 305 ms | 1.83 s |
| 1 | vLLM | 66.5 | 78.8 | 12.6 / 14.4 ms | 307 / 372 ms | 1.91 s |
| 4 | llama.cpp | 171.1 | 57.7 | 17.4 / 21.0 ms | 766 / 1,058 ms | 2.97 s |
| 4 | vLLM | **180.7** | 64.9 | 15.6 / 19.9 ms | 844 / 1,140 ms | 2.83 s |
| 8 | llama.cpp | 231.1 | 39.0 | 26.9 / 31.1 ms | 938 / 2,038 ms | 4.41 s |
| 8 | vLLM | **251.3** | 49.2 | 20.6 / 29.4 ms | 1,331 / 2,248 ms | 4.06 s |

**Why they are close:** both run a 4-bit copy of the same model on the same GPU, so memory bandwidth limits both. vLLM's lead appears only when there are callers to batch.

**Steadier batching:** 4 callers on vLLM's 8 slots gave 180.7, 180.8 and 180.7 tokens/s in three runs, without the slot problem described above.

**What vLLM costs:** a later first token at every level, which a caller hears as silence, plus WSL2 and over a minute to start. For one caller on this laptop, llama.cpp is the better fit.

**What this doesn't show:** the 4-bit formats differ (AWQ and Q4_K_M), and so does the operating system layer, so this compares two setups rather than the engines alone. I did not test accuracy on vLLM.

## Cost

![Cost per 1M output tokens for OpenAI and the laptop](docs/charts/cost.svg)

The unit is 1M output tokens plus the 8.6M prompt tokens that go with them, compared with OpenAI `gpt-6-luna` at [its price on 18 December 2026](https://developers.openai.com/api/docs/pricing).

- **Break-even is about 1.5 busy hours a day** against OpenAI's cached price. An API costs nothing when idle; a laptop does not.
- Electricity alone is only $0.013. The hardware dominates the cost.
- Measured: tokens/s and GPU power. Assumed: 35 W for the rest of the laptop and a 3-year life. Prices used: a ₹55,000 laptop and ₹7.67 per kWh.
- This compares cost, not quality. The quality gap is in the next section.

## Accuracy against OpenAI

The same 20 cases, one run per row:

| Model | Prompt | Passed | English | Hindi |
|---|---|---|---|---|
| Qwen2.5-3B Q4_K_M (local) | short | 12/20 | 7/10 | 5/10 |
| OpenAI `gpt-6-luna` | short | **19/20** | 10/10 | 9/10 |
| OpenAI `gpt-6-luna` | full | 18/20 | 8/10 | 10/10 |

**Most of the gap comes from the model, not the prompt or the test.** With the same short prompt, OpenAI passes 19 cases. It also passes all six cases that fail on every local quantization (five of the six with the full prompt).

**The two prompts are too close to rank:** one case apart, from one run each. The short prompt used 14,358 input tokens for the 20 cases and the full one 26,108.

**OpenAI's three failures:** it asked for a payment date the caller had just given, tried to verify a caller who had given no details, and had one sentence replaced by the output filter, which flagged it as a loan detail before verification.

## Making a 3B model work in the agent

Changing the base URL was not enough. With the original prompt, 1 of 6 test calls got past identity verification. Q8 failed too, so quantization wasn't the cause. What fixed it:

- **A short prompt with one task per step.** The original 1,100-token prompt was written for a much larger model.
- **Code takes every step with one right answer.** It fetches the loan after verification and turns "परसों" or "day after tomorrow" into a date. The model had been saving wrong dates that still looked valid.
- **Limits on failure.** Replies are capped at 200 tokens, tool calls written as plain text are parsed and checked like real ones, and tool names are never spoken.

After that, all four scripted calls with cooperative borrowers completed, in Hindi and English.

## Limitations

- **Local accuracy is 60%.** Six of the 20 cases fail on every quantization, five of them in Hindi. In one, a borrower who lost their job was recorded by Q4 as having already paid.
- **20 cases is a small test.** It shows no visible gap between Q4 and Q8, not that they are equal.
- **Known bug:** "कल" can mean yesterday or tomorrow, and the date reader always picks tomorrow.
- P99 comes from 60 to 90 requests per setting, so treat it as a rough guide.
- Prefix caching was measured with one caller and without the agent's tool definitions.

## Run it (Windows, PowerShell)

1. Download the CUDA 12.4 build and its `cudart` zip from [llama.cpp release b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435) and unzip both into `llama.cpp/`.
2. Download the Q8_0, Q4_K_M and Q3_K_M files from [Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) into `models/`. Check the model's license before any commercial use.
3. Install and start the server:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\scripts\serve-q4.bat            # also serve-q8.bat and serve-q3.bat
```

In a second window, with the venv active:

```powershell
# Talk to the agent on the local model (uses synthetic borrowers)
python -m app.db.seed                 # first time only: it clears emi.db and creates new borrowers
$env:LLM_BASE_URL = "http://127.0.0.1:8080/v1"
$env:LLM_MODEL = "qwen2.5-3b-q4_k_m"
$env:OPENAI_API_KEY = "not-needed"
python -m app.chat 42 --any-time

# Reproduce the results
python -m benchmarks.bench_quant --baseline-mib 790   # your VRAM use before starting the server
python -m benchmarks.accuracy
python -m benchmarks.accuracy --openai short          # or full; needs your real OpenAI key, costs under 1 cent
python -m benchmarks.bench_prefix_cache
python -m benchmarks.bench_concurrency                # for 8 callers, start the server with $env:SLOTS = 8
python -m benchmarks.bench_concurrency --engine vllm  # needs the vLLM server below
python -m benchmarks.cost
python -m benchmarks.charts
pytest
```

### Optional: vLLM in WSL2

Needs about 12 GB of disk. Run this as root in an Ubuntu 24.04 WSL2 distro:

```bash
apt install python3-venv python3-dev gcc
python3 -m venv /opt/vllm
/opt/vllm/bin/pip install vllm==0.35.0
/opt/vllm/bin/hf download Qwen/Qwen2.5-3B-Instruct-AWQ --local-dir /opt/models/qwen2.5-3b-awq
```

Stop `llama-server` first, because both don't fit in 6 GB. Then run `.\scripts\serve-vllm.bat` from Windows and wait for "Application startup complete".

## Next steps

- Measure prefix caching with several callers at once.
- Try a larger model and see how much of the gap to OpenAI it closes, mainly for Hindi.
- Speculative decoding.
- Run the 20 accuracy cases on vLLM's AWQ model.
