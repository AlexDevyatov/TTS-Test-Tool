from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.benchmark.profiler import BenchmarkResult
from src.quality.metrics import QualityMetrics

logger = logging.getLogger(__name__)

console = Console()


def print_benchmark_table(results: list[BenchmarkResult]) -> None:
    if not results:
        console.print("[yellow]No results to display.[/yellow]")
        return

    table = Table(title="Benchmark Results", show_lines=True)
    table.add_column("Model", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Time (s)", justify="right")
    table.add_column("Audio (s)", justify="right")
    table.add_column("RTF", justify="right")
    table.add_column("RAM (MB)", justify="right")
    table.add_column("VRAM (MB)", justify="right")
    table.add_column("CPU %", justify="right")

    for r in results:
        status = "[green]OK[/green]" if r.success else f"[red]FAIL[/red]\n{r.error or 'unknown'}"
        vram_str = f"{r.peak_vram_mb:.0f}" if r.peak_vram_mb is not None else "N/A"

        table.add_row(
            r.model_name,
            status,
            f"{r.generation_time_s:.2f}",
            f"{r.audio_duration_s:.2f}",
            f"{r.rtf:.3f}",
            f"{r.peak_memory_mb:.0f}",
            vram_str,
            f"{r.avg_cpu_pct:.1f}",
        )

    console.print(table)


def print_quality_table(results: list[QualityMetrics]) -> None:
    if not results:
        console.print("[yellow]No quality results to display.[/yellow]")
        return

    table = Table(title="Quality Metrics", show_lines=True)
    table.add_column("Model", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("WER", justify="right")
    table.add_column("PESQ", justify="right")

    for r in results:
        status = "[green]OK[/green]" if r.success else "[red]FAIL[/red]"
        wer_str = f"{r.wer:.4f}" if r.wer is not None else "N/A"
        pesq_str = f"{r.pesq:.2f}" if r.pesq is not None else "N/A"

        table.add_row(
            r.model_name,
            status,
            wer_str,
            pesq_str,
        )

    console.print(table)


def export_results_json(
    benchmark_results: list[BenchmarkResult],
    quality_results: list[QualityMetrics] | None = None,
    output_dir: Path | str = "output",
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    filename = f"benchmark_{timestamp}.json"
    filepath = output_dir / filename

    data = {
        "timestamp": timestamp,
        "benchmark": [asdict(r) for r in benchmark_results],
        "quality": [asdict(r) for r in quality_results] if quality_results else [],
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Results exported to %s", filepath)
    return filepath


def export_results_csv(
    benchmark_results: list[BenchmarkResult],
    output_dir: Path | str = "output",
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    filename = f"benchmark_{timestamp}.csv"
    filepath = output_dir / filename

    if not benchmark_results:
        logger.warning("No results to export")
        return filepath

    fieldnames = [
        "model_name",
        "success",
        "generation_time_s",
        "audio_duration_s",
        "rtf",
        "peak_memory_mb",
        "peak_vram_mb",
        "avg_cpu_pct",
        "error",
    ]

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in benchmark_results:
            writer.writerow(asdict(r))

    logger.info("Results exported to %s", filepath)
    return filepath
