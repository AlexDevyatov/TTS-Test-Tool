from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass
class ModelConfig:
    enabled: bool = True
    hf_repo: str = ""
    local_path: str | None = None
    voice: str = "default"
    device: str = "auto"


@dataclass
class BenchmarkConfig:
    warmup_runs: int = 1
    measure_runs: int = 3
    track_memory: bool = True
    track_cpu: bool = True
    track_gpu: bool = True


@dataclass
class QualityConfig:
    compute_wer: bool = True
    compute_pesq: bool = False
    asr_model: str = "openai/whisper-small"


@dataclass
class AppConfig:
    device: str = "auto"
    output_dir: str = "output"
    default_voice: str = "default"
    sample_rate: int = 22050
    models: dict[str, ModelConfig] = field(default_factory=dict)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _parse_model_config(raw: dict[str, Any]) -> ModelConfig:
    return ModelConfig(
        enabled=raw.get("enabled", True),
        hf_repo=raw.get("hf_repo", ""),
        local_path=raw.get("local_path"),
        voice=raw.get("voice", "default"),
        device=raw.get("device", "auto"),
    )


def _parse_benchmark_config(raw: dict[str, Any]) -> BenchmarkConfig:
    return BenchmarkConfig(
        warmup_runs=raw.get("warmup_runs", 1),
        measure_runs=raw.get("measure_runs", 3),
        track_memory=raw.get("track_memory", True),
        track_cpu=raw.get("track_cpu", True),
        track_gpu=raw.get("track_gpu", True),
    )


def _parse_quality_config(raw: dict[str, Any]) -> QualityConfig:
    return QualityConfig(
        compute_wer=raw.get("compute_wer", True),
        compute_pesq=raw.get("compute_pesq", False),
        asr_model=raw.get("asr_model", "openai/whisper-small"),
    )


def load_config(config_path: Path | str | None = None) -> AppConfig:
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH

    config_path = Path(config_path)
    if not config_path.exists():
        return AppConfig()

    with open(config_path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    models_raw = raw.pop("models", {})
    benchmark_raw = raw.pop("benchmark", {})
    quality_raw = raw.pop("quality", {})

    models = {name: _parse_model_config(cfg) for name, cfg in models_raw.items()}

    return AppConfig(
        device=raw.get("device", "auto"),
        output_dir=raw.get("output_dir", "output"),
        default_voice=raw.get("default_voice", "default"),
        sample_rate=raw.get("sample_rate", 22050),
        models=models,
        benchmark=_parse_benchmark_config(benchmark_raw),
        quality=_parse_quality_config(quality_raw),
    )


def apply_cli_overrides(config: AppConfig, **overrides: Any) -> AppConfig:
    for key, value in overrides.items():
        if value is None:
            continue
        if hasattr(config, key):
            setattr(config, key, value)
    return config


def resolve_device(device: str) -> str:
    if device == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"
    return device
