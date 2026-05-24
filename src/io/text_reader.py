from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class TextEntry:
    text: str
    voice: str = "default"


def read_txt_file(path: Path | str) -> list[TextEntry]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".txt":
        raise ValueError(f"Unsupported file format: {path.suffix}. Supported: .txt, .json")

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"File is empty: {path}")

    entries = []
    for line in content.splitlines():
        line = line.strip()
        if line:
            entries.append(TextEntry(text=line))

    return entries


def read_json_file(path: Path | str) -> list[TextEntry]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".json":
        raise ValueError(f"Unsupported file format: {path.suffix}. Supported: .txt, .json")

    content = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(content, list):
        entries = []
        for item in content:
            if isinstance(item, str):
                entries.append(TextEntry(text=item))
            elif isinstance(item, dict):
                entries.append(
                    TextEntry(
                        text=item.get("text", ""),
                        voice=item.get("voice", "default"),
                    )
                )
            else:
                raise ValueError(f"Invalid JSON item type: {type(item)}")
        return entries
    elif isinstance(content, dict):
        return [TextEntry(text=content.get("text", ""), voice=content.get("voice", "default"))]
    else:
        raise ValueError("JSON must be an array of objects/strings or a single object")


def read_input_file(path: Path | str) -> list[TextEntry]:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return read_txt_file(path)
    elif suffix == ".json":
        return read_json_file(path)
    else:
        raise ValueError(
            f"Unsupported file format: {suffix}. Supported formats: .txt, .json"
        )
