# EMI Voice Agent + Local LLM Serving

This folder is a copy of the finished EMI voice agent (original: `..\Voice AI Project`, repo `emi-voice-agent`). This project's own repo is `https://github.com/tarunshhharma/Local-Voice-AI-Agent` (`origin`, branch `main`). The current work is **LLM serving and optimization**, described first. The voice agent sections below it still apply when touching agent code. Don't edit the original folder.

# Current project: EMI LLM Serving & Optimization

## Goal
Self-host the LLM behind the EMI voice agent (Hindi/Hinglish) on my laptop and measure inference optimizations. This is an inference-engineering portfolio project. Follow the 2-day plan in `docs/serving-plan.md` and tick items off as I confirm them.

## Setup
- Windows, NVIDIA RTX 4050 laptop GPU (6 GB VRAM; Windows itself uses some of it)
- llama.cpp CUDA build for Windows, using `llama-server` (OpenAI-compatible)
- Model: Qwen2.5-3B-Instruct GGUF in Q8_0, Q4_K_M and Q3_K_M, stored in `models/` (gitignored)
- Python for all scripts
- The agent picks its LLM from `LLM_BASE_URL` and `LLM_MODEL` in `.env`; leave both empty to use OpenAI

## Experiments
1. Quantization: Q8_0 vs Q4_K_M vs Q3_K_M (tokens/s, VRAM, accuracy)
2. Prefix caching on vs off (TTFT), using the long EMI system prompt
3. Concurrency: 1, 4, 8 parallel callers (system tokens/s, per-user ITL, P50/P99)
4. Cost: $ per 1M tokens vs the OpenAI API

## Metrics
TTFT, ITL, tokens/s, P50/P99 latency, VRAM, accuracy on 20 EMI test calls. Measure with streaming requests. Save every run to `results/*.csv`.

## Measurement rules
- Change one variable at a time. Discard warm-up requests and repeat each measurement.
- Record the settings in every CSV row: model file, llama.cpp build, context size, parallel slots, GPU layers, cache on/off, prompt and output token counts.
- Keep all layers on the GPU. If a config doesn't fit in VRAM, report that instead of silently offloading to CPU.
- Report the sample size next to P50/P99; P99 from a few requests means little.

## Known gotchas
- The agent uses the OpenAI **Responses API** with streaming and tool calls (`app/pipeline/llm.py`). Confirm the installed llama.cpp build supports that before connecting the agent.
- `evals/eval_run.py` uses one `OpenAI()` client for the agent, the simulated caller and the judge. For accuracy runs, only the agent should use the local model; keep the caller and judge on OpenAI so scores stay comparable.
- The accuracy check is 20 EMI test prompts with expected answers (still to be written); keep it identical for every quantization. It is separate from the existing simulated-call eval (10 personas x 4 runs).

## How I work
- I'm learning inference engineering. Before writing each file, explain in 3-4 lines what it does and why.
- Keep code simple and readable. No unnecessary frameworks.
- Work one step at a time and wait for me to run it before moving on.
- Don't guess `llama-server` flags: check `llama-server --help` for the installed build.
- The learning-notes rule below also applies here, with the heading `## LLM Serving · Task <N>: <short title> (<date>)`.

# Voice agent (existing code)

Hinglish EMI reminder voice agent, synthetic data only. Full plan (architecture, tools, data model, 7-day roadmap) is in `docs/plan.md`; read it before changing agent code.

## Stack
Python 3.11, FastAPI, asyncio, Silero VAD, Sarvam/Deepgram STT, OpenAI LLM, ElevenLabs TTS, SQLite (SQLAlchemy).

## Environment
Windows, plain venv (`.\venv\Scripts\Activate.ps1`). Run the server with `uvicorn app.main:app --reload`. API keys live in `.env` (gitignored); never print or commit them.

## Goal
Voice AI interview prep. The user must be able to explain every design choice.

## Working rules
- Keep code simple and readable. No extra abstractions until needed.
- Do one task at a time, then stop and wait for the user to confirm it runs.
- After non-trivial code, explain in 3-5 bullets what it does and why, and what an interviewer might ask.
- After every task, append a section to `C:\Users\Tarun\Downloads\emi-voice-agent-notes.md` (outside the project). Append only, never overwrite earlier sections. Create the file if missing, and confirm the path after writing. Heading: `## Day <N> · Task <N>: <short title> (<date>)`, then these subsections in order:
  - What we built
  - Why we did it this way (decision and rejected alternative)
  - Concepts explained (2-4 lines each)
  - Interview questions this answers (2-3 line answers in the user's voice)
  - Bugs and fixes ("None" if nothing broke)
  - a `> ✍️ **HANDWRITE THESE**` quote block with 3-5 points, each under 20 words

  Keep it concise, with no code dumps (reference file names).
- Do not overwrite `docs/plan.md`, `docs/design-notes.md` or anything in `.cursor/`.

## Conventions from the plan
- Code decides the call state and which tools are allowed; the LLM only handles language inside a state.
- Guardrails (calling hours, no disclosure before verification, output filter) are enforced in code, not only in the prompt.
- Text mode first: test the agent brain without audio before adding VAD/STT/TTS.
- Confirm current provider model names before using them.

## Progress
- Before starting work, read the latest entry in `docs/design-notes.md` to see where we left off. For the serving project, also check the newest files in `results/`.
- `docs/design-notes.md` is append-only: add an end-of-day entry only when I ask (what got done, what broke, what's next).

## Dependencies
- Pin every version in `requirements.txt`. Ask before adding a new dependency and say why it's needed.
- Create the venv with `py -V:Astral/CPython3.11.14 -m venv venv` so the Python version matches the plan (`py -3.11` doesn't find the installed 3.11 on this laptop).
- If `Activate.ps1` is blocked, use `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Provider APIs
- Don't guess SDK methods or model names for Sarvam, ElevenLabs, Deepgram, Twilio or OpenAI. Check their current docs, or ask me to paste the relevant page.

## Code rules
- No blocking calls inside async code (no `time.sleep`, no sync HTTP clients, no heavy CPU work on the event loop); use async clients or `asyncio.to_thread`. This is the most common cause of voice latency bugs.
- Use `logging`, not `print`. Mask phone numbers and DOB in logs, even though the data is synthetic.
- Write pytest tests for tools, guardrails and the state machine. Run `pytest` before saying a task is done.

## Git
- After I confirm a task works, suggest a short commit message. Don't commit or push without my OK.

## Safety
- Synthetic data only. The only real phone number allowed is my verified test number, read from `.env`.