# Simula Voice & Agent Evaluation Harness (Kaggle / Colab + Real Audio) — Full Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete, real-model **Simula voice evaluation pipeline** packaged as clean Python modules + a ready-to-run **Kaggle / Google Colab GPU notebook** that generates structured voice scenarios (Algorithms 1–3 from `simula2.pdf`), runs real **playable AI-to-AI voice calls** (TTS → noise/interruption/phone-line chaos → Target Agent on Ollama → TTS → STT), grades them with a **Double-Critic Judge + audio metrics**, and outputs a full **Markdown + JSON report with playable `.wav` recordings**.

**Architecture:** All reasoning/generation/critiquing calls use one OpenAI-compatible client pointing to **NVIDIA NIM** (with two different model families to reduce self-bias per Simula App. B.3). The **Target Agent** runs locally on **Ollama on the Kaggle/Colab GPU** alongside **\$0 open-source speech** (`kokoro` / `piper` TTS, `numpy`/`scipy` audio-chaos mixer, `faster-whisper` STT). Every simulated call is saved as a playable `.wav` file rendered inline in the notebook.

**Tech Stack:** Python 3.11+, Kaggle / Google Colab free T4 GPU, Ollama (`gemma3:4b` default target), NVIDIA NIM REST API (`https://integrate.api.nvidia.com/v1`), `kokoro-onnx` (or `piper-tts` fallback), `faster-whisper`, `numpy`, `soundfile`, `scipy`, `pytest`, Jupyter `.ipynb`.

**Spec:** `/home/antigravity/simula-eval/docs/superpowers/specs/2026-12-29-simula-eval-design.md`  
**Paper:** `/home/antigravity/upload/3b22216c-f2b8-4817-b7d5-4b8252c63236/simula2.pdf` (TMLR 03/2026, arXiv:2603.29791v1)

## Model Lineup (All Free-Tier / \$0)

| Role | Provider | Default Model | Notes |
|---|---|---|---|
| **Generator (Teacher)** | NVIDIA NIM | `nvidia/nemotron-3-ultra-550b-a55b` | Text-only 550B A55B reasoning model (builds taxonomy, scenarios, rubrics) |
| **Critic & Double-Critic** | NVIDIA NIM | `qwen/qwen4-35b-a3b` | Different model family to reduce self-bias (Paper App. B.3) |
| **Optional Audio Judge** | NVIDIA NIM | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Omni-modal (listens to `.wav` for tone/clarity); falls back gracefully |
| **Target Agent Under Test** | Ollama (Kaggle/Colab GPU) | `gemma3:4b` (configurable: `qwen2.5:7b`, `llama3.1:8b`) | Fits comfortably on free T4 (16 GB VRAM) alongside Whisper + TTS |
| **Caller & Agent TTS** | Local GPU/CPU (\$0) | `kokoro-onnx` (2 distinct voices) | Distinct caller vs. agent voice so calls sound like a real 2-person conversation |
| **Speech-to-Text (STT)** | Local GPU (\$0) | `faster-whisper` (`small`) | Transcribes audio through noise/telephony filter & measures latency |

## Global Constraints

- **No secrets in code or chat:** Read `NVIDIA_API_KEY` from Kaggle Secrets (`kaggle_secrets.UserSecretsClient`), Colab Secrets (`google.colab.userdata`), or `os.environ`.
- **Live NIM model preflight:** Notebook runs `GET https://integrate.api.nvidia.com/v1/models` before starting so retired/rotated endpoints are caught immediately (with clear fallback selection).
- **Rate-limit resilience:** NVIDIA NIM free tier is ~40 RPM — all NIM calls must use retry with exponential backoff + jitter on HTTP 429/5xx.
- **No phone bills:** Entire voice loop is AI-to-AI using local `.wav` audio streams (no Twilio/SIP required).
- **Playable audio required:** Every executed scenario saves a mixed `.wav` file (`reports/audio/<scenario_id>.wav`) and displays an inline `IPython.display.Audio` player in the notebook.
- **Real execution, zero mock shortcuts in the notebook:** The notebook always runs real NIM + Ollama + TTS + STT models (unit tests mock HTTP/audio only for fast local CI verification).

## Review Focus

1. **Rotated/retired NVIDIA NIM model IDs** — preflight check validates configured Generator, Critic, and Omni model IDs against `/v1/models` and prints live alternatives if any are missing.
2. **Malformed or fenced JSON from LLMs** — `extract_json()` strips markdown fences and recovers valid JSON objects with retry on parse failure.
3. **HTTP 429 rate limits on NIM free tier (~40 RPM)** — client backs off exponentially and respects `Retry-After` headers without aborting a multi-scenario run.
4. **Audio clipping & mismatched sample rates** — audio chaos mixer resamples/normalizes Caller TTS, Agent TTS, and injected noise to a single sample rate (24 kHz mono float32) and peak-normalizes before saving `.wav` so playback never clips or garbles.
5. **Graceful omni-audio fallback** — if `nemotron-3-nano-omni-30b-a3b-reasoning` rejects audio format or isn't live, the evaluator still finishes using `faster-whisper` transcript + acoustic metrics + `qwen4-35b-a3b` double-critic and notes it in the report.

---

## File Structure

```text
/home/antigravity/simula-eval/
├── simula_eval/
│   ├── __init__.py
│   ├── config.py             # Env/Secrets loader + NIM /v1/models preflight validator
│   ├── llm.py                # OpenAI-compatible client (NIM + Ollama) w/ 429 retry + extract_json
│   ├── models.py             # Pydantic/dataclass schemas (Taxonomy, Scenario, Elo, AudioMetrics, Report)
│   ├── simula/
│   │   ├── taxonomy.py       # Algorithm 1: Factor disentanglement + BFS (Best-of-N + Critic + Plan)
│   │   ├── generator.py      # Algorithm 2: Sampling strategies + Meta-prompts + Complexify + Critic
│   │   ├── complexity.py     # Algorithm 3: Batch-wise relative scoring + pairwise Elo calibration
│   │   └── coverage.py       # Level Ratio Coverage per taxonomy depth
│   ├── audio/
│   │   ├── tts.py            # Kokoro-ONNX (distinct Caller & Agent voices)
│   │   ├── stt.py            # faster-whisper transcription + word-error-rate helper
│   │   └── chaos.py          # Phone bandpass (300-3400Hz), SNR noise mixing, pauses, barge-in overlap
│   ├── runner/
│   │   ├── call_loop.py      # AI-to-AI voice call loop (Caller TTS -> Chaos -> STT -> Target -> TTS -> .wav)
│   │   ├── double_critic.py  # Independent correct/incorrect checks + optional omni-audio judge
│   │   └── pipeline.py       # End-to-end orchestrator (saves checkpoints so long Kaggle runs never lose progress)
│   └── report.py             # Markdown + JSON report (Elo tiers, blind spots, latency, audio file links)
├── tests/
│   ├── test_llm.py
│   ├── test_simula.py
│   ├── test_audio_chaos.py
│   └── test_report.py
├── notebooks/
│   └── simula_voice_eval_kaggle.ipynb   # Turnkey Kaggle/Colab GPU notebook w/ inline audio players
├── pyproject.toml
└── README.md
```

---

### Task 1: Project Scaffold, Config, NIM Preflight & Resilient LLM Client

**Files:**
- Create: `pyproject.toml`, `simula_eval/__init__.py`, `simula_eval/models.py`, `simula_eval/config.py`, `simula_eval/llm.py`
- Test: `tests/test_llm.py`

- [ ] Define data models (`TaxonomyNode`, `Taxonomy`, `SamplingStrategy`, `VoiceScenario`, `TurnRecord`, `AudioMetrics`, `DoubleCriticVerdict`, `EvalReport`).
- [ ] Implement `extract_json(raw)` (handles raw and fenced JSON), `OpenAICompatClient` with HTTP 429/5xx exponential backoff, and `check_nim_models(api_key, required_models)` preflight against `GET /v1/models`.
- [ ] Write & pass unit tests for JSON recovery, retry-on-429, and secret resolution.

---

### Task 2: Simula Core Algorithms (`taxonomy.py`, `generator.py`, `complexity.py`, `coverage.py`)

**Files:**
- Create: `simula_eval/simula/taxonomy.py`, `simula_eval/simula/generator.py`, `simula_eval/simula/complexity.py`, `simula_eval/simula/coverage.py`
- Test: `tests/test_simula.py`

- [ ] **Algorithm 1 (`taxonomy.py`):** Factor disentanglement → BFS expansion to depth `D` (`Best-of-N` child proposals → Critic add/merge/prune → per-level consistency plan).
- [ ] **Algorithm 2 (`generator.py`):** Weighted sampling strategies (preventing incompatible combos) → `K` diverse meta-prompts → `Complexify` (fraction `c`) → point-wise Critic refinement → structured `VoiceScenario` specs (persona, goal, policy constraints, `audio_condition`, `snr_db`, `interruption_style`, `expected_rubric`).
- [ ] **Algorithm 3 (`complexity.py`):** Batch schedule (`BS=5, N=5` configurable) → relative batch scoring → pairwise comparisons → global Elo ratings → `easy` / `medium` / `hard` buckets.
- [ ] **Coverage (`coverage.py`):** Compute `Level Ratio Coverage` per taxonomy depth and list zero-coverage blind-spot nodes.
- [ ] Write & pass unit tests with deterministic fake LLM responses verifying Elo ordering, coverage math, strategy weighting, and critic rejection.

---

### Task 3: Free Audio & Speech Chaos Layer (`audio/tts.py`, `audio/stt.py`, `audio/chaos.py`)

**Files:**
- Create: `simula_eval/audio/tts.py`, `simula_eval/audio/stt.py`, `simula_eval/audio/chaos.py`
- Test: `tests/test_audio_chaos.py`

- [ ] **`chaos.py`:** Pure `numpy`/`scipy`/`soundfile` utilities:
  - Resample & peak-normalize audio to 24 kHz mono float32.
  - Inject realistic background noise (white/pink/office/cafe-like band-limited noise) at configurable `snr_db` (e.g., `25 dB` clean, `12 dB` busy, `5 dB` loud street).
  - Apply optional telephony bandpass filter (300–3400 Hz) to simulate real phone-line quality.
  - Stitch multi-turn conversation tracks with natural pauses and optional **barge-in overlap** (caller interrupts before the agent finishes speaking).
- [ ] **`tts.py`:** `KokoroTTS` wrapper with two distinct voices (Caller vs. Target Agent).
- [ ] **`stt.py`:** `FasterWhisperSTT` wrapper returning transcript + processing latency + simple WER helper.
- [ ] Write & pass unit tests for `chaos.py` (noise SNR accuracy, bandpass filtering, clipping prevention, barge-in overlap stitching, `.wav` write/read round-trip).

---

### Task 4: AI-to-AI Voice Call Loop, Double-Critic Judge & Report (`runner/*`, `report.py`)

**Files:**
- Create: `simula_eval/runner/call_loop.py`, `simula_eval/runner/double_critic.py`, `simula_eval/runner/pipeline.py`, `simula_eval/report.py`
- Test: `tests/test_report.py`

- [ ] **`call_loop.py`:** Runs one real multi-turn AI-to-AI voice call per `VoiceScenario`:
  1. Caller LLM plays customer persona → `Caller TTS` synthesizes speech.
  2. `chaos.py` applies scenario's `audio_condition`, `snr_db`, and optional telephony filter.
  3. `faster-whisper` transcribes the noisy caller audio (so the Target genuinely experiences noise-induced transcription errors!).
  4. Target Agent (Ollama) generates reply with its real system prompt + records **TTFB / response latency**.
  5. `Agent TTS` synthesizes spoken reply → stitched into the call recording `.wav` (with realistic pause or barge-in overlap).
- [ ] **`double_critic.py`:**
  - Independent `is_correct` check and `is_incorrect` check (paper Sec 3.1) using `qwen/qwen4-35b-a3b`.
  - Records acoustic metrics: total duration, average turn latency, STT degradation (WER between clean caller script & noisy transcript), barge-in triggered flag.
  - Optional omni-audio judge call to `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` with graceful fallback.
- [ ] **`pipeline.py`:** Checkpoints after taxonomy, scenarios, Elo, and each call so a Kaggle disconnect never loses progress.
- [ ] **`report.py`:** Generates `eval_report.md` and `eval_report.json` with overall pass rate, pass rate by Elo tier, latency summary, noise/WER impact, Level Ratio Coverage blind spots, and direct links to every `.wav` recording.
- [ ] Write & pass unit tests for report rendering and Elo-tier aggregation.

---

### Task 5: Turnkey Kaggle / Colab Notebook & Documentation

**Files:**
- Create: `notebooks/simula_voice_eval_kaggle.ipynb`, `README.md`

- [ ] Build a clean, step-by-step `.ipynb` notebook with cells for:
  1. **Install dependencies** (Ollama, `kokoro-onnx` + voice weights, `faster-whisper`, `scipy`, `soundfile`, `simula_eval`).
  2. **Load `NVIDIA_API_KEY`** from Kaggle Secrets / Colab Secrets + **run NIM `/v1/models` preflight check**.
  3. **Start Ollama on GPU** and pull Target model (default `gemma3:4b`).
  4. **Configure Agent Under Test** (default example: Africa/MENA banking debt-collection & KYC voice assistant, easy to swap for any agent).
  5. **Run Simula Algorithms 1–3** (Taxonomy → Scenarios + Complexify + Critic → Elo Tiers).
  6. **Run Real AI-to-AI Voice Calls** (generates `.wav` files with noise/telephony/interruptions).
  7. **Play Call Audio Inline** (`IPython.display.Audio` players right in the notebook for Easy / Medium / Hard & failed calls!).
  8. **Display Report & Download Artifacts** (Markdown report + JSON + `.wav` zip).
- [ ] Run full local `pytest` suite and validate `.ipynb` JSON structure cleanly.
