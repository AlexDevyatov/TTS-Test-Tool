from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from src.models.base import BaseTTSModel, TTSResult

logger = logging.getLogger(__name__)

# Default model for inference
FISH_DEFAULT_REPO = "fishaudio/s2-pro"
FISH_DECODER_CONFIG = "modded_dac_vq"


class FishSpeech(BaseTTSModel):
    """Fish Speech adapter using TTSInferenceEngine from fish-speech SDK.

    Requires: pip install fish-speech (from GitHub)
    Model weights: fishaudio/s2-pro
    """

    name = "fish-speech"
    supported_voices = ["default"]

    def __init__(self, device: str = "cpu", **kwargs):
        super().__init__(device=device, **kwargs)
        self._engine = None

    def load(self, model_path: str | Path | None = None, hf_repo: str | None = None) -> None:
        logger.info("Loading Fish-Speech model...")
        try:
            import torch
            from fish_speech.inference_engine import TTSInferenceEngine
            from fish_speech.models.dac.inference import load_model as load_decoder_model
            from fish_speech.models.text2semantic.inference import launch_thread_safe_queue

            checkpoint = str(model_path) if model_path else hf_repo or FISH_DEFAULT_REPO
            decoder_path = Path(checkpoint) / "codec.pth"

            precision = torch.float16 if self.device == "cuda" else torch.float32
            if self.device == "cuda":
                precision = torch.bfloat16

            logger.info("Loading Llama model from: %s", checkpoint)
            llama_queue = launch_thread_safe_queue(
                checkpoint_path=checkpoint,
                device=self.device,
                precision=precision,
                compile=False,
            )

            logger.info("Loading decoder model...")
            decoder_model = load_decoder_model(
                config_name=FISH_DECODER_CONFIG,
                checkpoint_path=str(decoder_path),
                device=self.device,
            )

            logger.info("Creating inference engine...")
            self._engine = TTSInferenceEngine(
                llama_queue=llama_queue,
                decoder_model=decoder_model,
                compile=False,
                precision=precision,
            )

            # Note: warmup is skipped here to avoid slow CPU inference.
            # First real synthesis call will initialize the model pipeline.

            self._loaded = True
            logger.info("Fish-Speech loaded successfully on %s", self.device)
        except ImportError:
            logger.error(
                "fish-speech package not found. Install from: "
                "pip install git+https://github.com/fishaudio/fish-speech.git"
            )
            raise
        except Exception as e:
            logger.error("Failed to load Fish-Speech: %s", e)
            raise

    def synthesize(self, text: str, voice: str = "default") -> TTSResult:
        self.ensure_loaded()

        logger.info("Fish-Speech synthesizing: '%s'", text[:50])

        start = time.perf_counter()
        try:
            from fish_speech.utils.schema import ServeTTSRequest

            segments: list[np.ndarray] = []
            sample_rate: int | None = None
            error_msg: str | None = None

            for result in self._engine.inference(ServeTTSRequest(
                text=text,
                max_new_tokens=4096,
                chunk_length=200,
                top_p=0.7,
                repetition_penalty=1.5,
                temperature=0.7,
            )):
                if result.code == "error":
                    error_msg = str(result.error) if result.error else "Unknown error"
                    logger.error("Fish-Speech inference error: %s", error_msg)
                    break

                if result.audio is not None:
                    sr, audio_data = result.audio
                    sample_rate = sr
                    segments.append(audio_data)

            elapsed = time.perf_counter() - start

            if error_msg:
                raise RuntimeError(f"Fish-Speech inference error: {error_msg}")

            if segments and sample_rate is not None:
                combined_audio = np.concatenate(segments, axis=0)
                return TTSResult(
                    audio=combined_audio.astype(np.float32),
                    sample_rate=sample_rate,
                    model_name=self.name,
                    text=text,
                    voice=voice,
                    generation_time=elapsed,
                )

            raise RuntimeError("No audio received from Fish-Speech")

        except Exception as e:
            logger.error("Fish-Speech synthesis failed: %s", e)
            raise

    def list_voices(self) -> list[str]:
        return self.supported_voices
