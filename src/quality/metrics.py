from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class QualityMetrics:
    model_name: str = ""
    wer: float | None = None
    pesq: float | None = None
    success: bool = True
    error: str | None = None


class QualityEvaluator:
    def __init__(
        self,
        compute_wer: bool = True,
        compute_pesq: bool = False,
        asr_model: str = "openai/whisper-small",
    ):
        self.compute_wer = compute_wer
        self.compute_pesq = compute_pesq
        self.asr_model_name = asr_model
        self._asr_pipeline = None

    def _load_asr(self) -> None:
        if self._asr_pipeline is not None:
            return
        try:
            from transformers import pipeline

            logger.info("Loading ASR model: %s", self.asr_model_name)
            self._asr_pipeline = pipeline(
                "automatic-speech-recognition",
                model=self.asr_model_name,
            )
            logger.info("ASR model loaded")
        except Exception as e:
            logger.error("Failed to load ASR model: %s", e)
            raise

    def compute_wer_score(self, audio: np.ndarray, sample_rate: int, reference_text: str) -> float:
        self._load_asr()
        import jiwer

        result = self._asr_pipeline({"raw": audio, "sampling_rate": sample_rate})
        hypothesis = result["text"].strip()
        reference = reference_text.strip()

        wer_score = jiwer.wer(reference, hypothesis)
        logger.debug("WER: ref='%s' hyp='%s' => %.4f", reference[:30], hypothesis[:30], wer_score)
        return round(wer_score, 4)

    def compute_pesq_score(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference_audio: np.ndarray | None = None,
        reference_path: Path | str | None = None,
    ) -> float:
        try:
            from pesq import pesq as pesq_func

            if reference_audio is not None:
                ref = reference_audio
            elif reference_path is not None:
                import soundfile as sf

                ref, _ = sf.read(str(reference_path))
            else:
                raise ValueError(
                    "Either reference_audio or reference_path "
                    "must be provided for PESQ"
                )

            if ref.ndim > 1:
                ref = ref[:, 0]
            if audio.ndim > 1:
                audio = audio[:, 0]

            min_len = min(len(ref), len(audio))
            ref = ref[:min_len]
            audio = audio[:min_len]

            score = pesq_func(sample_rate, ref, audio, "wb")
            return round(float(score), 4)
        except ImportError:
            logger.warning("pesq package not installed, skipping PESQ evaluation")
            return float("nan")
        except Exception as e:
            logger.error("PESQ evaluation failed: %s", e)
            return float("nan")

    def evaluate(
        self,
        model_name: str,
        audio: np.ndarray,
        sample_rate: int,
        reference_text: str,
        reference_audio: np.ndarray | None = None,
        reference_path: Path | str | None = None,
    ) -> QualityMetrics:
        metrics = QualityMetrics(model_name=model_name)

        if self.compute_wer:
            try:
                metrics.wer = self.compute_wer_score(audio, sample_rate, reference_text)
            except Exception as e:
                metrics.wer = None
                metrics.error = str(e)
                logger.error("WER computation failed for %s: %s", model_name, e)

        if self.compute_pesq and (reference_audio is not None or reference_path is not None):
            try:
                metrics.pesq = self.compute_pesq_score(
                    audio, sample_rate, reference_audio, reference_path
                )
            except Exception as e:
                metrics.pesq = None
                if metrics.error:
                    metrics.error += f"; PESQ: {e}"
                else:
                    metrics.error = str(e)
                logger.error("PESQ computation failed for %s: %s", model_name, e)

        return metrics
