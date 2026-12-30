from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

NIM_DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434/v1"

DEFAULT_GENERATOR_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_CRITIC_MODEL = "qwen/qwen4-35b-a3b"
DEFAULT_AUDIO_JUDGE_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
DEFAULT_TARGET_MODEL = "gemma3:4b"


@dataclass
class PipelineConfig:
    nvidia_api_key: str
    nim_base_url: str = NIM_DEFAULT_BASE_URL
    ollama_base_url: str = OLLAMA_DEFAULT_BASE_URL
    generator_model: str = DEFAULT_GENERATOR_MODEL
    critic_model: str = DEFAULT_CRITIC_MODEL
    audio_judge_model: str = DEFAULT_AUDIO_JUDGE_MODEL
    target_model: str = DEFAULT_TARGET_MODEL
    output_dir: str = "outputs"


def load_nvidia_api_key(env_name: str = "NVIDIA_API_KEY") -> str:
    """Resolve NVIDIA_API_KEY from env, Kaggle Secrets, or Colab Secrets."""
    key = os.environ.get(env_name, "").strip()
    if key:
        return key

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        key = (UserSecretsClient().get_secret(env_name) or "").strip()
        if key:
            return key
    except Exception:
        pass

    try:
        from google.colab import userdata  # type: ignore

        key = (userdata.get(env_name) or "").strip()
        if key:
            return key
    except Exception:
        pass

    raise RuntimeError(
        f"{env_name} not found. Add it to Kaggle Secrets, Colab Secrets, or environment variables."
    )


def check_nim_models(
    api_key: str,
    required_models: list[str],
    base_url: str = NIM_DEFAULT_BASE_URL,
    timeout: float = 20.0,
) -> dict[str, object]:
    """Verify configured model IDs are live on NVIDIA NIM /v1/models."""
    url = f"{base_url.rstrip('/')}/models"
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url, headers={"Authorization": f"Bearer {api_key}"})
        resp.raise_for_status()
        payload = resp.json()

    available = sorted(
        {item["id"] for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")}
    )
    available_set = set(available)
    missing = [m for m in required_models if m not in available_set]
    present = [m for m in required_models if m in available_set]

    return {
        "total_available": len(available),
        "present": present,
        "missing": missing,
        "sample_available": available[:40],
    }
