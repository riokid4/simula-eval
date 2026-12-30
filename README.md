# simula-eval — Real-Model Simula Voice & Agent Evaluation (Kaggle / Colab GPU)

Implements all 3 algorithms from **Simula** (*"Reasoning-Driven Synthetic Data Generation and Evaluation"*, TMLR 03/2026) with a **\$0 local AI-to-AI voice audio loop** (`kokoro-onnx` TTS → noise/phone-line/barge-in chaos → `faster-whisper` STT → Ollama target model → playable `.wav` recordings).

## Model Lineup
- **Generator (Teacher):** `nvidia/nemotron-3-ultra-550b-a55b` (NVIDIA NIM)
- **Critic & Double-Critic Judge:** `qwen/qwen4-35b-a3b` (NVIDIA NIM — different model family to reduce self-bias)
- **Optional Audio Judge:** `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (NVIDIA NIM, graceful fallback)
- **Target Model Under Test:** `gemma3:4b` (or `qwen2.5:7b`, `llama3.1:8b`) running on **Ollama on Kaggle/Colab T4 GPU**
- **Audio Layer (\$0):** `kokoro-onnx` (2 distinct voices) + `numpy`/`scipy` chaos mixer + `faster-whisper`

## Quick Start (Kaggle / Colab)
1. Upload the `simula-eval` folder (or unzip it) into your Kaggle/Colab workspace.
2. Add your **`NVIDIA_API_KEY`** to Kaggle Secrets (or Colab Secrets).
3. Open [`notebooks/simula_voice_eval_kaggle.ipynb`](notebooks/simula_voice_eval_kaggle.ipynb) with a **T4 GPU** enabled and run cells 1 → 8.
4. Click Play on the inline audio players to hear every simulated AI-to-AI voice call!

## Local Unit Tests
```bash
pytest -v
```
