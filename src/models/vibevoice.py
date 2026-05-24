from __future__ import annotations

import copy
import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast

from src.models.base import BaseTTSModel, TTSResult

logger = logging.getLogger(__name__)

# Default location for voice presets (VibeVoice cloned repo)
_VIBEVOICE_REPO_DIR = Path(
    os.environ.get("VIBEVOICE_REPO_DIR", os.path.join(tempfile.gettempdir(), "VibeVoice-Repo"))
)
VIBEVOICE_VOICES_DIR = _VIBEVOICE_REPO_DIR / "demo" / "voices" / "streaming_model"

DEFAULT_SPEAKER = "Carter"


class VibeVoice(BaseTTSModel):
    """VibeVoice adapter using VibeVoice-Realtime-0.5B streaming model.

    Requires: pip install vibevoice (from github.com/microsoft/VibeVoice)
    Model: microsoft/VibeVoice-Realtime-0.5B
    Voice presets: demo/voices/streaming_model/*.pt
    """

    name = "vibevoice"
    supported_voices = ["Carter", "Davis", "Emma", "Frank", "Grace", "Mike", "Wayne"]

    def __init__(self, device: str = "cpu", **kwargs):
        super().__init__(device=device, **kwargs)
        self._model = None
        self._processor = None
        self._prefilled_cache: dict[str, object] = {}

    def _find_voice_file(self, speaker: str) -> Path:
        if VIBEVOICE_VOICES_DIR.exists():
            for pt_file in VIBEVOICE_VOICES_DIR.glob("**/*.pt"):
                name = pt_file.stem.lower()
                if speaker.lower() in name or name in speaker.lower():
                    return pt_file
        raise FileNotFoundError(
            f"Voice preset not found for '{speaker}'. "
            f"Checked: {VIBEVOICE_VOICES_DIR}"
        )

    def _load_voice_cache(self, speaker: str) -> object:
        if speaker in self._prefilled_cache:
            return self._prefilled_cache[speaker]

        voice_path = self._find_voice_file(speaker)
        target = self.device if self.device != "cpu" else "cpu"
        cache = torch.load(
            str(voice_path), map_location=target, weights_only=False
        )
        self._prefilled_cache[speaker] = cache
        logger.info("Loaded voice preset: %s", speaker)
        return cache

    def load(self, model_path: str | Path | None = None, hf_repo: str | None = None) -> None:
        logger.info("Loading VibeVoice model...")
        try:
            from vibevoice.modular.modeling_vibevoice_streaming_inference import (
                VibeVoiceStreamingForConditionalGenerationInference,
            )
            from vibevoice.processor.vibevoice_streaming_processor import (
                VibeVoiceStreamingProcessor,
            )

            default_repo = "microsoft/VibeVoice-Realtime-0.5B"
            repo_id = str(model_path) if model_path else hf_repo or default_repo
            logger.info("Loading from: %s", repo_id)

            load_dtype = torch.float32
            attn_impl = "sdpa"
            if self.device == "cuda":
                load_dtype = torch.bfloat16
                attn_impl = "flash_attention_2"

            try:
                model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                    repo_id,
                    torch_dtype=load_dtype,
                    attn_implementation=attn_impl,
                    device_map=self.device if self.device != "cpu" else "cpu",
                )
            except Exception:
                logger.warning("flash_attention_2 failed, falling back to sdpa")
                model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                    repo_id,
                    torch_dtype=load_dtype,
                    attn_implementation="sdpa",
                    device_map=self.device if self.device != "cpu" else "cpu",
                )

            if self.device == "mps":
                model.to("mps")

            model.eval()
            model.set_ddpm_inference_steps(num_steps=5)

            self._processor = VibeVoiceStreamingProcessor.from_pretrained(repo_id)
            self._model = model
            self._loaded = True
            logger.info("VibeVoice loaded successfully on %s", self.device)
        except ImportError:
            logger.error(
                "vibevoice package not found. Install from: "
                "git clone https://github.com/microsoft/VibeVoice && "
                "pip install -e .[streamingtts]"
            )
            raise
        except Exception as e:
            logger.error("Failed to load VibeVoice: %s", e)
            raise

    def synthesize(self, text: str, voice: str = "default") -> TTSResult:
        self.ensure_loaded()

        speaker = voice if voice != "default" else DEFAULT_SPEAKER
        logger.info("VibeVoice synthesizing: '%s' (speaker=%s)", text[:50], speaker)

        start = time.perf_counter()
        try:
            cached_prompt = self._load_voice_cache(speaker)
            target_device = self.device if self.device != "cpu" else "cpu"

            inputs = self._processor.process_input_with_cached_prompt(
                text=text,
                cached_prompt=cached_prompt,
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )

            for k, v in inputs.items():
                if torch.is_tensor(v):
                    inputs[k] = v.to(target_device)

            outputs = self._model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=1.5,
                tokenizer=self._processor.tokenizer,
                generation_config={"do_sample": False},
                all_prefilled_outputs=copy.deepcopy(cached_prompt),
            )

            elapsed = time.perf_counter() - start

            if outputs.speech_outputs and outputs.speech_outputs[0] is not None:
                output_path = Path("output") / "vibevoice_temp.wav"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                self._processor.save_audio(
                    outputs.speech_outputs[0], output_path=str(output_path)
                )

                import soundfile as sf

                audio_np, actual_sr = sf.read(str(output_path))
                return TTSResult(
                    audio=audio_np.astype(np.float32),
                    sample_rate=actual_sr,
                    model_name=self.name,
                    text=text,
                    voice=speaker,
                    generation_time=elapsed,
                )

            raise RuntimeError("No audio output from VibeVoice")

        except Exception as e:
            logger.error("VibeVoice synthesis failed: %s", e)
            raise

    def list_voices(self) -> list[str]:
        if VIBEVOICE_VOICES_DIR.exists():
            voices = sorted(
                f.stem for f in VIBEVOICE_VOICES_DIR.glob("**/*.pt")
            )
            if voices:
                return voices
        return self.supported_voices
