from __future__ import annotations

from src.models.base import BaseTTSModel, TTSResult
from src.models.fish_speech import FishSpeech
from src.models.qwen3_tts import Qwen3TTS
from src.models.vibevoice import VibeVoice

MODEL_REGISTRY: dict[str, type[BaseTTSModel]] = {
    "qwen3-tts": Qwen3TTS,
    "fish-speech": FishSpeech,
    "vibevoice": VibeVoice,
}

ALIASES: dict[str, str] = {
    "qwen": "qwen3-tts",
    "fish": "fish-speech",
    "vibe": "vibevoice",
}


def get_model(name: str) -> type[BaseTTSModel]:
    resolved = ALIASES.get(name.lower(), name.lower())
    if resolved not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model '{name}'. Available: {available}")
    return MODEL_REGISTRY[resolved]


def list_models() -> list[str]:
    return sorted(MODEL_REGISTRY.keys())


__all__ = [
    "BaseTTSModel",
    "TTSResult",
    "Qwen3TTS",
    "FishSpeech",
    "VibeVoice",
    "MODEL_REGISTRY",
    "ALIASES",
    "get_model",
    "list_models",
]
