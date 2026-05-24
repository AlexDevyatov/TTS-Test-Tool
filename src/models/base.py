from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import soundfile as sf


class TTSResult:
    def __init__(
        self,
        audio: np.ndarray,
        sample_rate: int,
        model_name: str,
        text: str,
        voice: str,
        generation_time: float | None = None,
    ):
        self.audio = audio
        self.sample_rate = sample_rate
        self.model_name = model_name
        self.text = text
        self.voice = voice
        self.generation_time = generation_time

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), self.audio, self.sample_rate)
        return path

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sample_rate


class BaseTTSModel(ABC):
    name: str = "base"
    supported_voices: list[str] = ["default"]

    def __init__(self, device: str = "cpu", **kwargs):
        self.device = device
        self._loaded = False

    @abstractmethod
    def load(self, model_path: str | Path | None = None, hf_repo: str | None = None) -> None:
        ...

    @abstractmethod
    def synthesize(self, text: str, voice: str = "default") -> TTSResult:
        ...

    @abstractmethod
    def list_voices(self) -> list[str]:
        ...

    def is_loaded(self) -> bool:
        return self._loaded

    def ensure_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError(f"Model '{self.name}' is not loaded. Call load() first.")
