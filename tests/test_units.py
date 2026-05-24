import json
from pathlib import Path

import pytest

from src.config import AppConfig, ModelConfig, load_config, resolve_device
from src.io.text_reader import read_input_file


class TestConfig:
    def test_load_default_config(self):
        config_path = Path(__file__).resolve().parent.parent / "config.yaml"
        cfg = load_config(config_path)
        assert isinstance(cfg, AppConfig)
        assert "qwen3-tts" in cfg.models
        assert "fish-speech" in cfg.models
        assert "vibevoice" in cfg.models

    def test_load_missing_config(self):
        cfg = load_config("/nonexistent/path.yaml")
        assert isinstance(cfg, AppConfig)
        assert cfg.device == "auto"

    def test_resolve_device_auto(self):
        device = resolve_device("auto")
        assert device in ("cpu", "cuda")

    def test_resolve_device_cpu(self):
        assert resolve_device("cpu") == "cpu"

    def test_model_config_defaults(self):
        mc = ModelConfig()
        assert mc.enabled is True
        assert mc.voice == "default"
        assert mc.device == "auto"
        assert mc.local_path is None


class TestTextReader:
    def test_read_txt(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Hello world\nSecond line\n", encoding="utf-8")
        entries = read_input_file(f)
        assert len(entries) == 2
        assert entries[0].text == "Hello world"
        assert entries[1].text == "Second line"

    def test_read_txt_empty(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            read_input_file(f)

    def test_read_json_array_of_strings(self, tmp_path):
        f = tmp_path / "test.json"
        f.write_text(json.dumps(["Hello", "World"]), encoding="utf-8")
        entries = read_input_file(f)
        assert len(entries) == 2
        assert entries[0].text == "Hello"
        assert entries[1].text == "World"

    def test_read_json_array_of_objects(self, tmp_path):
        f = tmp_path / "test.json"
        data = [{"text": "Hello", "voice": "male1"}, {"text": "World"}]
        f.write_text(json.dumps(data), encoding="utf-8")
        entries = read_input_file(f)
        assert len(entries) == 2
        assert entries[0].text == "Hello"
        assert entries[0].voice == "male1"
        assert entries[1].voice == "default"

    def test_read_json_single_object(self, tmp_path):
        f = tmp_path / "test.json"
        f.write_text(json.dumps({"text": "Single"}), encoding="utf-8")
        entries = read_input_file(f)
        assert len(entries) == 1
        assert entries[0].text == "Single"

    def test_read_unsupported_format(self, tmp_path):
        f = tmp_path / "test.csv"
        f.write_text("a,b,c", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported"):
            read_input_file(f)

    def test_read_missing_file(self):
        with pytest.raises(FileNotFoundError):
            read_input_file("/nonexistent/file.txt")


class TestModelRegistry:
    def test_get_model_qwen(self):
        from src.models import get_model

        cls = get_model("qwen3-tts")
        assert cls.name == "qwen3-tts"

    def test_get_model_alias(self):
        from src.models import get_model

        cls = get_model("qwen")
        assert cls.name == "qwen3-tts"

    def test_get_model_fish(self):
        from src.models import get_model

        cls = get_model("fish-speech")
        assert cls.name == "fish-speech"

    def test_get_model_vibevoice(self):
        from src.models import get_model

        cls = get_model("vibevoice")
        assert cls.name == "vibevoice"

    def test_get_unknown_model(self):
        from src.models import get_model

        with pytest.raises(ValueError, match="Unknown model"):
            get_model("nonexistent")

    def test_list_models(self):
        from src.models import list_models

        models = list_models()
        assert "qwen3-tts" in models
        assert "fish-speech" in models
        assert "vibevoice" in models


class TestProfiler:
    def test_profile_synthesis_success(self):
        from src.benchmark.profiler import Profiler

        profiler = Profiler(track_memory=True, track_cpu=True, track_gpu=False)

        def fake_synthesize():
            import numpy as np

            from src.models.base import TTSResult

            return TTSResult(
                audio=np.zeros(22050),
                sample_rate=22050,
                model_name="test",
                text="test",
                voice="default",
            )

        result = profiler.profile_synthesis("test", "hello", "default", fake_synthesize)
        assert result.success is True
        assert result.generation_time_s >= 0
        assert result.audio_duration_s == 1.0
        assert result.rtf >= 0

    def test_profile_synthesis_failure(self):
        from src.benchmark.profiler import Profiler

        profiler = Profiler(track_memory=False, track_cpu=False, track_gpu=False)

        def failing_fn():
            raise RuntimeError("synthesis error")

        result = profiler.profile_synthesis("test", "hello", "default", failing_fn)
        assert result.success is False
        assert "synthesis error" in result.error


class TestReporter:
    def test_export_json(self, tmp_path):
        from src.benchmark.profiler import BenchmarkResult
        from src.io.reporter import export_results_json

        results = [
            BenchmarkResult(
                model_name="test",
                text="hello",
                voice="default",
                generation_time_s=1.5,
                audio_duration_s=3.0,
                rtf=0.5,
                success=True,
            )
        ]
        path = export_results_json(results, output_dir=tmp_path)
        assert path.exists()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert len(data["benchmark"]) == 1
        assert data["benchmark"][0]["model_name"] == "test"

    def test_export_csv(self, tmp_path):
        from src.benchmark.profiler import BenchmarkResult
        from src.io.reporter import export_results_csv

        results = [
            BenchmarkResult(
                model_name="test",
                text="hello",
                voice="default",
                generation_time_s=1.5,
                audio_duration_s=3.0,
                rtf=0.5,
                success=True,
            )
        ]
        path = export_results_csv(results, output_dir=tmp_path)
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "test" in content
        assert "1.5" in content
