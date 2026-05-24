# AiModelTester

CLI-утилита для тестирования и сравнения локальных TTS-моделей. Поддерживает Qwen3-TTS, Fish-Speech и VibeVoice-7B.

## Установка

```bash
pip install -e ".[dev]"
```

Основные зависимости установятся автоматически (`torch`, `torchaudio`, `transformers`, `typer`, `rich` и др.).

## Быстрый старт

```bash
aitts synthesize -m qwen3-tts -t "Привет мир"
aitts benchmark -t "Привет мир" --all-models
```

## Команды

### `aitts synthesize` — синтез речи

Синтезирует аудио из текста одной или несколькими моделями.

```bash
aitts synthesize -m qwen3-tts -t "Привет мир"
aitts synthesize -m fish-speech -t "Привет мир" -v female1
aitts synthesize -i phrases.txt -m vibevoice
aitts synthesize -i phrases.json -m qwen3-tts --output ./results
```

| Опция | Сокращение | Описание |
|-------|------------|----------|
| `--text` | `-t` | Текст для синтеза |
| `--input` | `-i` | Входной файл (.txt или .json) |
| `--model` | `-m` | Модель: `qwen3-tts`, `fish-speech`, `vibevoice` |
| `--voice` | `-v` | Голос/спикер |
| `--output` | `-o` | Директория для сохранения аудио |
| `--device` | `-d` | Устройство: `cpu`, `cuda`, `auto` |
| `--config` | `-c` | Путь к конфигурационному файлу |
| `--verbose` | | Включить debug-логирование |

Если не указать `--model`, синтез будет запущен на всех включённых моделях из конфига.

### `aitts benchmark` — бенчмарк и сравнение

Запускает синтез с замерами производительности и опциональной оценкой качества.

```bash
aitts benchmark -t "Привет мир" --all-models
aitts benchmark -i phrases.txt --all-models --wer --no-pesq --json --csv
aitts benchmark -t "Привет мир" -m qwen3-tts -m fish-speech --warmup 2 --runs 5
```

| Опция | Описание | По умолчанию |
|-------|----------|--------------|
| `--text` | Текст для синтеза | — |
| `--input` | Входной файл (.txt или .json) | — |
| `--model` | Модель (можно указать несколько раз) | все из конфига |
| `--all-models` | Запустить все включённые модели | — |
| `--warmup` | Количество прогревочных прогонов | `0` |
| `--runs` | Количество замеров | `3` |
| `--wer / --no-wer` | Вычислить WER (требуется Whisper ASR) | `--wer` |
| `--pesq / --no-pesq` | Вычислить PESQ (требуется референс) | `--no-pesq` |
| `--json` | Экспорт результатов в JSON | включён |
| `--csv` | Экспорт результатов в CSV | выключен |
| `--output` | Директория для результатов | `output/` |

Результаты выводятся в таблицу в терминале и сохраняются в файлы.

### `aitts models` — список моделей

Показывает таблицу всех моделей из конфига с их статусом и параметрами.

```bash
aitts models
aitts models -c my_config.yaml
```

### `aitts voices` — список голосов

Показывает доступные голоса для указанной модели.

```bash
aitts voices -m qwen3-tts
aitts voices -m fish-speech
```

## Конфигурация

Файл `config.yaml` в корне проекта — основной источник настроек. CLI-аргументы переопределяют значения из конфига.

```yaml
device: "auto"             # cpu / cuda / auto

output_dir: "output"
default_voice: "default"
sample_rate: 22050

models:
  qwen3-tts:
    enabled: true
    hf_repo: "Qwen/Qwen3-TTS"
    local_path: null        # путь к локальной модели (переопределяет hf_repo)
    voice: "default"
    device: "auto"          # можно задать device для каждой модели отдельно

  fish-speech:
    enabled: true
    hf_repo: "fishaudio/fish-speech-1.5"
    local_path: null
    voice: "default"
    device: "auto"

  vibevoice:
    enabled: true
    hf_repo: "VibeVoice/VibeVoice-7B"
    local_path: null
    voice: "default"
    device: "auto"

benchmark:
  warmup_runs: 1
  measure_runs: 3
  track_memory: true
  track_cpu: true
  track_gpu: true

quality:
  compute_wer: true
  compute_pesq: false
  asr_model: "openai/whisper-small"
```

Чтобы отключить модель, установите `enabled: false`.

## Входные файлы

### Текстовый (.txt)

Одна фраза на строку:

```
Привет мир
Как дела сегодня
Тестовая фраза
```

### JSON (.json)

Массив строк:

```json
[
  "Привет мир",
  "Как дела сегодня"
]
```

Массив объектов с указанием голоса:

```json
[
  {"text": "Привет мир", "voice": "female1"},
  {"text": "Как дела сегодня", "voice": "male1"}
]
```

## Выходные данные

### Структура директории `output/`

```
output/
├── qwen3-tts/
│   ├── 2026-05-23_210000_Привет_мир.wav
│   └── 2026-05-23_210001_Как_дела.wav
├── benchmark_2026-05-23_210000/
│   ├── qwen3-tts_Привет_мир.wav
│   ├── fish-speech_Привет_мир.wav
│   └── vibevoice_Привет_мир.wav
├── benchmark_2026-05-23_210000.json
└── benchmark_2026-05-23_210000.csv
```

### JSON-результат бенчмарка

```json
{
  "timestamp": "2026-05-23_210000",
  "benchmark": [
    {
      "model_name": "qwen3-tts",
      "success": true,
      "generation_time_s": 2.34,
      "audio_duration_s": 3.12,
      "rtf": 0.75,
      "peak_memory_mb": 1024,
      "peak_vram_mb": 2048,
      "avg_cpu_pct": 45.2
    }
  ],
  "quality": [
    {
      "model_name": "qwen3-tts",
      "wer": 0.05,
      "pesq": null,
      "success": true
    }
  ]
}
```

## Оборудование

- **CPU** — работает на любом оборудовании
- **NVIDIA GPU (CUDA)** — автоматическое определение при `device: auto`
- При отсутствии драйвера CUDA утилита автоматически переключится на CPU с предупреждением

## Разработка

```bash
pip install -e ".[dev]"
ruff check src/ tests/
pytest tests/ -v
```

## Метрики качества

- **WER (Word Error Rate)** — вычисляется через Whisper ASR. Чем ниже, тем лучше. `0.0` — идеал.
- **PESQ (Perceptual Evaluation of Speech Quality)** — требует референсного аудио. Шкала от `-0.5` до `4.5`. Чем выше, тем лучше.
