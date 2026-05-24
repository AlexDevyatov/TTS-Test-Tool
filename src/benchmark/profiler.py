from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import psutil

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    pass


@dataclass
class MemorySnapshot:
    rss_mb: float = 0.0
    vms_mb: float = 0.0
    gpu_used_mb: float | None = None
    gpu_total_mb: float | None = None
    gpu_util_pct: float | None = None
    cpu_percent: float = 0.0


@dataclass
class BenchmarkResult:
    model_name: str = ""
    text: str = ""
    voice: str = ""
    generation_time_s: float = 0.0
    audio_duration_s: float = 0.0
    rtf: float = 0.0
    peak_memory_mb: float = 0.0
    peak_vram_mb: float | None = None
    avg_cpu_pct: float = 0.0
    success: bool = True
    error: str | None = None
    snapshots: list[MemorySnapshot] = field(default_factory=list)


class Profiler:
    def __init__(
        self,
        track_memory: bool = True,
        track_cpu: bool = True,
        track_gpu: bool = True,
    ):
        self.track_memory = track_memory
        self.track_cpu = track_cpu
        self.track_gpu = track_gpu
        self._nvml_available = False
        self._nvml_handle = None

        if track_gpu:
            try:
                import pynvml

                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                self._nvml_available = True
            except Exception:
                logger.warning("NVIDIA GPU monitoring unavailable (pynvml)")

    def take_snapshot(self) -> MemorySnapshot:
        process = psutil.Process()
        mem_info = process.memory_info()

        snapshot = MemorySnapshot(
            rss_mb=mem_info.rss / 1024 / 1024,
            vms_mb=mem_info.vms / 1024 / 1024,
            cpu_percent=psutil.cpu_percent(interval=0.0) if self.track_cpu else 0.0,
        )

        if self.track_gpu and self._nvml_available:
            try:
                import pynvml

                mem_info_gpu = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                snapshot.gpu_used_mb = mem_info_gpu.used / 1024 / 1024
                snapshot.gpu_total_mb = mem_info_gpu.total / 1024 / 1024
                snapshot.gpu_util_pct = util.gpu
            except Exception:
                pass

        return snapshot

    def profile_synthesis(
        self,
        model_name: str,
        text: str,
        voice: str,
        synthesize_fn,
        warmup_runs: int = 0,
    ) -> BenchmarkResult:

        for _ in range(warmup_runs):
            try:
                synthesize_fn()
            except Exception:
                pass

        snapshots: list[MemorySnapshot] = []
        cpu_samples: list[float] = []

        self.take_snapshot()

        start = time.perf_counter()
        try:
            result = synthesize_fn()
            elapsed = time.perf_counter() - start

            snap = self.take_snapshot()
            snapshots.append(snap)
            if self.track_cpu:
                cpu_samples.append(snap.cpu_percent)

            peak_mem = max(s.rss_mb for s in snapshots)
            peak_vram = None
            if self.track_gpu:
                gpu_values = [s.gpu_used_mb for s in snapshots if s.gpu_used_mb is not None]
                peak_vram = max(gpu_values) if gpu_values else None

            avg_cpu = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0.0

            audio_duration = result.duration if hasattr(result, "duration") else 0.0
            rtf = elapsed / audio_duration if audio_duration > 0 else float("inf")

            return BenchmarkResult(
                model_name=model_name,
                text=text,
                voice=voice,
                generation_time_s=round(elapsed, 4),
                audio_duration_s=round(audio_duration, 4),
                rtf=round(rtf, 4),
                peak_memory_mb=round(peak_mem, 2),
                peak_vram_mb=round(peak_vram, 2) if peak_vram else None,
                avg_cpu_pct=round(avg_cpu, 2),
                success=True,
                snapshots=snapshots,
            )
        except Exception as e:
            elapsed = time.perf_counter() - start
            logger.error("Benchmark failed for %s: %s", model_name, e)
            return BenchmarkResult(
                model_name=model_name,
                text=text,
                voice=voice,
                generation_time_s=round(elapsed, 4),
                success=False,
                error=str(e),
                snapshots=snapshots,
            )

    def cleanup(self) -> None:
        if self._nvml_available:
            try:
                import pynvml

                pynvml.nvmlShutdown()
            except Exception:
                pass
