from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from src.models.base import BaseTTSModel, TTSResult

logger = logging.getLogger(__name__)

# Qwen3-TTS model variant -> HF repo mapping
QWEN3_VARIANTS: dict[str, str] = {
    "base": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "base-0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "custom-voice": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "custom-voice-0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "voice-design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
}

# Predefined speakers for CustomVoice models
QWEN3_SPEAKERS = [
    "Vivian", "Serena", "Uncle_Fu",
    "Dylan", "Eric", "Ryan", "Aiden",
    "Ono_Anna", "Sohee",
]


class Qwen3TTS(BaseTTSModel):
    name = "qwen3-tts"
    supported_voices = ["default"] + QWEN3_SPEAKERS

    def __init__(self, device: str = "cpu", **kwargs):
        super().__init__(device=device, **kwargs)
        self._model = None
        self._variant = "custom-voice"

    @property
    def variant(self) -> str:
        return self._variant

    @variant.setter
    def variant(self, value: str) -> None:
        self._variant = value.lower()

    def _resolve_repo(
        self, model_path: str | Path | None, hf_repo: str | None
    ) -> str:
        if model_path:
            return str(model_path)
        if hf_repo:
            return hf_repo
        return QWEN3_VARIANTS.get(self._variant, QWEN3_VARIANTS["custom-voice"])

    def _build_kwargs(self) -> dict:
        import torch

        kwargs: dict = {}
        if self.device == "cuda":
            kwargs["device_map"] = self.device
            kwargs["dtype"] = torch.bfloat16
        else:
            kwargs["device_map"] = "cpu"
            kwargs["dtype"] = torch.float32
        return kwargs

    def load(self, model_path: str | Path | None = None, hf_repo: str | None = None) -> None:
        logger.info("Loading Qwen3-TTS model...")
        try:
            from qwen_tts import Qwen3TTSModel

            repo_id = self._resolve_repo(model_path, hf_repo)
            logger.info("Loading from: %s", repo_id)

            kwargs = self._build_kwargs()
            self._model = Qwen3TTSModel.from_pretrained(repo_id, **kwargs)
            self._loaded = True
            logger.info("Qwen3-TTS loaded successfully on %s", self.device)
        except ImportError:
            logger.error(
                "qwen-tts package not found. Install it with: pip install qwen-tts"
            )
            raise
        except Exception as e:
            logger.error("Failed to load Qwen3-TTS: %s", e)
            raise

    def synthesize(self, text: str, voice: str = "default") -> TTSResult:
        self.ensure_loaded()

        logger.info("Qwen3-TTS synthesizing: '%s' (voice=%s)", text[:50], voice)

        start = time.perf_counter()
        try:
            if self._variant == "voice-design":
                wavs, sr = self._model.generate_voice_design(
                    text=text, language="Russian", instruct=voice,
                    max_new_tokens=8192,
                )
            elif self._variant == "base" or self._variant == "base-0.6b":
                raise ValueError(
                    "Base variant requires voice cloning (ref_audio). "
                    "Use 'custom-voice' variant instead."
                )
            else:
                speaker = voice if voice != "default" else "Vivian"
                wavs, sr = self._model.generate_custom_voice(
                    text=text, language="Russian", speaker=speaker,
                    max_new_tokens=8192,
                )

            audio = np.array(wavs[0]).astype(np.float32)
            elapsed = time.perf_counter() - start

            return TTSResult(
                audio=audio,
                sample_rate=sr,
                model_name=self.name,
                text=text,
                voice=voice,
                generation_time=elapsed,
            )
        except Exception as e:
            logger.error("Qwen3-TTS synthesis failed: %s", e)
            raise

    def list_voices(self) -> list[str]:
        return self.supported_voices
