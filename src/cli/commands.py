from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.logging import RichHandler
from rich.panel import Panel

from src.benchmark.profiler import BenchmarkResult, Profiler
from src.config import AppConfig, load_config, resolve_device
from src.io.reporter import (
    console,
    export_results_csv,
    export_results_json,
    print_benchmark_table,
    print_quality_table,
)
from src.io.text_reader import TextEntry, read_input_file
from src.models import get_model
from src.quality.metrics import QualityEvaluator

app = typer.Typer(
    name="aitts",
    help="CLI utility for testing and comparing local TTS models.",
    no_args_is_help=True,
)

logger = logging.getLogger("aitts")

_TEXT_OPT = typer.Option("--text", "-t", help="Text to synthesize")
_INPUT_OPT = typer.Option("--input", "-i", help="Input file (.txt or .json)")
_MODEL_OPT = typer.Option("--model", "-m", help="TTS model name")
_VOICE_OPT = typer.Option("--voice", "-v", help="Voice/speaker name")
_OUTPUT_OPT = typer.Option("--output", "-o", help="Output directory")
_DEVICE_OPT = typer.Option("--device", "-d", help="Device (cpu/cuda/auto)")
_CONFIG_OPT = typer.Option("--config", "-c", help="Config file path")
_VERBOSE_OPT = typer.Option("--verbose", help="Enable debug logging")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


def _load_app_config(config_path: Optional[Path]) -> AppConfig:
    return load_config(config_path)


def _get_enabled_models(config: AppConfig) -> list[str]:
    return [name for name, mc in config.models.items() if mc.enabled]


@app.command()
def synthesize(
    text: Annotated[Optional[str], _TEXT_OPT] = None,
    input_file: Annotated[Optional[Path], _INPUT_OPT] = None,
    model: Annotated[Optional[str], _MODEL_OPT] = None,
    voice: Annotated[Optional[str], _VOICE_OPT] = None,
    output_dir: Annotated[Optional[Path], _OUTPUT_OPT] = None,
    device: Annotated[Optional[str], _DEVICE_OPT] = None,
    config_path: Annotated[Optional[Path], _CONFIG_OPT] = None,
    verbose: Annotated[bool, _VERBOSE_OPT] = False,
) -> None:
    _setup_logging(verbose)
    cfg = _load_app_config(config_path)

    if device:
        cfg.device = device
    if voice:
        cfg.default_voice = voice
    if output_dir:
        cfg.output_dir = str(output_dir)

    resolved_device = resolve_device(cfg.device)

    if not text and not input_file:
        console.print("[red]Error: Provide --text or --input file.[/red]")
        raise typer.Exit(1)

    entries: list[TextEntry] = []
    if input_file:
        try:
            entries = read_input_file(input_file)
        except (FileNotFoundError, ValueError) as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)
    else:
        entries = [TextEntry(text=text or "", voice=voice or cfg.default_voice)]

    available = _get_enabled_models(cfg)
    if model:
        model_key = model.lower()
        if model_key not in available and model_key not in cfg.models:
            avail_str = ", ".join(available)
            console.print(
                f"[red]Error: Model '{model}' not in config."
                f" Available: {avail_str}[/red]"
            )
            raise typer.Exit(1)
        models_to_run = [model_key]
    else:
        if not available:
            console.print("[red]Error: No models enabled in config.[/red]")
            raise typer.Exit(1)
        models_to_run = available

    console.print(Panel(
        f"[bold]Synthesize mode[/bold]\n"
        f"Models: {', '.join(models_to_run)}\n"
        f"Device: {resolved_device}\n"
        f"Entries: {len(entries)}\n"
        f"Output: {cfg.output_dir}",
        title="AiModelTester",
    ))

    output_path = Path(cfg.output_dir)
    for model_name in models_to_run:
        mc = cfg.models.get(model_name)
        if not mc:
            continue

        model_cls = get_model(model_name)
        instance = model_cls(device=resolved_device)

        try:
            instance.load(model_path=mc.local_path, hf_repo=mc.hf_repo)
        except Exception as e:
            console.print(f"[red]Failed to load model '{model_name}': {e}[/red]")
            continue

        for entry in entries:
            entry_voice = entry.voice if entry.voice != "default" else (voice or cfg.default_voice)
            try:
                result = instance.synthesize(entry.text, voice=entry_voice)
                ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
                safe_text = entry.text[:30].replace(" ", "_").replace("/", "_")
                audio_file = output_path / model_name / f"{ts}_{safe_text}.wav"
                saved = result.save(audio_file)
                console.print(f"[green]Saved:[/green] {saved} ({result.duration:.2f}s)")
            except Exception as e:
                console.print(f"[red]Synthesis failed for '{model_name}': {e}[/red]")


@app.command()
def benchmark(
    text: Annotated[Optional[str], _TEXT_OPT] = None,
    input_file: Annotated[Optional[Path], _INPUT_OPT] = None,
    model: Annotated[Optional[str], _MODEL_OPT] = None,
    all_models: Annotated[bool, typer.Option("--all-models", help="Run all")] = False,
    voice: Annotated[Optional[str], _VOICE_OPT] = None,
    output_dir: Annotated[Optional[Path], _OUTPUT_OPT] = None,
    device: Annotated[Optional[str], _DEVICE_OPT] = None,
    warmup: Annotated[int, typer.Option("--warmup", help="Number of warmup runs")] = 0,
    runs: Annotated[int, typer.Option("--runs", help="Number of measurement runs")] = 3,
    compute_wer: Annotated[bool, typer.Option("--wer/--no-wer", help="Compute WER")] = True,
    compute_pesq: Annotated[bool, typer.Option("--pesq/--no-pesq", help="Compute PESQ")] = False,
    config_path: Annotated[Optional[Path], _CONFIG_OPT] = None,
    export_json: Annotated[bool, typer.Option("--json", help="Export results to JSON")] = True,
    export_csv: Annotated[bool, typer.Option("--csv", help="Export results to CSV")] = False,
    verbose: Annotated[bool, _VERBOSE_OPT] = False,
) -> None:
    _setup_logging(verbose)
    cfg = _load_app_config(config_path)

    if device:
        cfg.device = device
    if voice:
        cfg.default_voice = voice
    if output_dir:
        cfg.output_dir = str(output_dir)
    cfg.benchmark.warmup_runs = warmup
    cfg.benchmark.measure_runs = runs
    cfg.quality.compute_wer = compute_wer
    cfg.quality.compute_pesq = compute_pesq

    resolved_device = resolve_device(cfg.device)

    if not text and not input_file:
        console.print("[red]Error: Provide --text or --input file.[/red]")
        raise typer.Exit(1)

    entries: list[TextEntry] = []
    if input_file:
        try:
            entries = read_input_file(input_file)
        except (FileNotFoundError, ValueError) as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)
    else:
        entries = [TextEntry(text=text or "", voice=voice or cfg.default_voice)]

    available = _get_enabled_models(cfg)
    if model:
        models_to_run = [model.lower()]
    elif all_models:
        models_to_run = available
    else:
        if not available:
            console.print(
                "[red]Error: No models enabled."
                " Use --all-models or specify --model.[/red]"
            )
            raise typer.Exit(1)
        models_to_run = available

    console.print(Panel(
        f"[bold]Benchmark mode[/bold]\n"
        f"Models: {', '.join(models_to_run)}\n"
        f"Device: {resolved_device}\n"
        f"Warmup: {warmup}, Runs: {runs}\n"
        f"Quality: WER={compute_wer}, PESQ={compute_pesq}\n"
        f"Entries: {len(entries)}",
        title="AiModelTester",
    ))

    profiler = Profiler(
        track_memory=cfg.benchmark.track_memory,
        track_cpu=cfg.benchmark.track_cpu,
        track_gpu=cfg.benchmark.track_gpu,
    )

    all_benchmarks: list[BenchmarkResult] = []
    all_quality: list = []
    evaluator = QualityEvaluator(
        compute_wer=cfg.quality.compute_wer,
        compute_pesq=cfg.quality.compute_pesq,
        asr_model=cfg.quality.asr_model,
    )

    output_path = Path(cfg.output_dir)

    for model_name in models_to_run:
        mc = cfg.models.get(model_name)
        if not mc:
            console.print(f"[yellow]Model '{model_name}' not found in config, skipping.[/yellow]")
            continue

        model_cls = get_model(model_name)
        instance = model_cls(device=resolved_device)

        console.print(f"\n[bold cyan]Loading {model_name}...[/bold cyan]")
        try:
            instance.load(model_path=mc.local_path, hf_repo=mc.hf_repo)
        except Exception as e:
            console.print(f"[red]Failed to load '{model_name}': {e}[/red]")
            failed_bm = BenchmarkResult(
                model_name=model_name, success=False, error=str(e)
            )
            all_benchmarks.append(failed_bm)
            continue

        for entry in entries:
            entry_voice = entry.voice if entry.voice != "default" else (voice or cfg.default_voice)
            console.print(f"  [dim]Text: '{entry.text[:60]}...' Voice: {entry_voice}[/dim]")

            bm = profiler.profile_synthesis(
                model_name=model_name,
                text=entry.text,
                voice=entry_voice,
                synthesize_fn=lambda e=entry, v=entry_voice: instance.synthesize(e.text, voice=v),
                warmup_runs=cfg.benchmark.warmup_runs,
            )
            all_benchmarks.append(bm)

            if bm.success:
                ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
                safe_text = entry.text[:30].replace(" ", "_").replace("/", "_")
                audio_file = output_path / f"benchmark_{ts}" / f"{model_name}_{safe_text}.wav"

                try:
                    result = instance.synthesize(entry.text, voice=entry_voice)
                    result.save(audio_file)
                    console.print(f"  [green]Audio saved:[/green] {audio_file}")

                    if cfg.quality.compute_wer or cfg.quality.compute_pesq:
                        qm = evaluator.evaluate(
                            model_name=model_name,
                            audio=result.audio,
                            sample_rate=result.sample_rate,
                            reference_text=entry.text,
                        )
                        all_quality.append(qm)
                except Exception as e:
                    console.print(f"  [red]Save/quality failed: {e}[/red]")

    profiler.cleanup()

    console.print()
    print_benchmark_table(all_benchmarks)

    if all_quality:
        console.print()
        print_quality_table(all_quality)

    if export_json:
        json_path = export_results_json(all_benchmarks, all_quality or None, output_path)
        console.print(f"\n[green]JSON exported:[/green] {json_path}")

    if export_csv:
        csv_path = export_results_csv(all_benchmarks, output_path)
        console.print(f"[green]CSV exported:[/green] {csv_path}")


@app.command("models")
def list_available_models(
    config_path: Annotated[Optional[Path], _CONFIG_OPT] = None,
) -> None:
    cfg = _load_app_config(config_path)

    from rich.table import Table

    table = Table(title="Available TTS Models")
    table.add_column("Model")
    table.add_column("Enabled")
    table.add_column("HF Repo")
    table.add_column("Voice")
    table.add_column("Device")

    for name, mc in cfg.models.items():
        table.add_row(
            name,
            "[green]Yes[/green]" if mc.enabled else "[red]No[/red]",
            mc.hf_repo or "N/A",
            mc.voice,
            mc.device,
        )

    console.print(table)


@app.command()
def voices(
    model: Annotated[str, _MODEL_OPT],
    config_path: Annotated[Optional[Path], _CONFIG_OPT] = None,
) -> None:
    cfg = _load_app_config(config_path)
    resolved_device = resolve_device(cfg.device)

    model_cls = get_model(model)
    mc = cfg.models.get(model.lower())
    if not mc:
        console.print(f"[red]Model '{model}' not found in config.[/red]")
        raise typer.Exit(1)

    instance = model_cls(device=resolved_device)
    try:
        instance.load(model_path=mc.local_path, hf_repo=mc.hf_repo)
        voices_list = instance.list_voices()
        console.print(f"[bold]{model} voices:[/bold] {', '.join(voices_list)}")
    except Exception as e:
        console.print(f"[red]Failed to load model: {e}[/red]")
        raise typer.Exit(1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
