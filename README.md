# kv_compress

Сбор KV-кэша LLM на агентских сценариях для экспериментов со сжатием.

## Сбор KV-кэша через vLLM

Нужны Linux, видеокарта NVIDIA и vLLM 0.35.0 (`pip install -r requirements.txt`).
API KV-коннекторов в vLLM экспериментальный и меняется между версиями, поэтому версия закреплена.

```bash
# проверка: поднять сервер, отправить 2 запроса с общим префиксом, проверить файлы, остановить
scripts/serve_kv_dump.sh --model Qwen/Qwen3-0.6B --smoke-test

# обычный запуск: OpenAI-совместимый API на :8000, KV всех запросов пишется в kv_cache/
scripts/serve_kv_dump.sh --model Qwen/Qwen3-0.6B
```

Скрипт берёт `python3` из `PATH`; другой интерпретатор с vLLM задаётся переменной `PYTHON`,
например `PYTHON=~/venvs/vllm/bin/python scripts/serve_kv_dump.sh ...`.

Агенты и бенчмарки подключаются к `http://<host>:8000/v1` как к обычному `vllm serve`.

Опции скрипта (`--help`): `--kv-dir`, `--chunk-size` (4096), `--host`, `--port`, `-tp`,
`--batch-invariant` (одинаковые префиксы дают побитово одинаковый KV независимо от батча),
`--no-save-decode`, `--no-prompt-tail`, `--enforce-eager`, `--smoke-test`, `--dry-run`.
Всё после `--` и все неизвестные скрипту опции передаются в `vllm serve`, например
`-- --max-model-len 32768`.

Сводка по уже собранному дампу: `python -m kv_compress.dump_report kv_cache`.

## Что сохраняется

```
kv_cache/
  chunks/ab/<hash>.tp0-pp0.safetensors   KV одного чанка (4096 токенов) на одном GPU
  requests/<время>-dp0-pid<N>.jsonl      по строке на запрос: чанки по порядку и токены
  runs/<время>-pid<N>.json               команда и параметры запуска
```

Хеш чанка — цепочка SHA-256 по токенам всех предыдущих чанков. Общий префикс шагов
агента (system prompt, схемы инструментов, история) поэтому пишется один раз, а в
манифесте запроса указывается ссылкой.

В файлах чанков только тензоры KV. Токены лежат в манифесте запроса (`token_ids`):
чанк `i` хранит KV токенов `token_ids[i * chunk_size : (i + 1) * chunk_size]`.

Тензоры в файле чанка:

- `<layer>.key`, `<layer>.value` — `[T, H, D]` для каждого слоя внимания, в dtype кэша
  vLLM (обычно bf16); ключи после RoPE, как они лежат в кэше;
- `<layer>.kv_latent` — `[T, C]` для MLA-моделей вместо `key`/`value`;
- `<layer>.kv_packed` — `[T, H, C]` для форматов кэша, которые коннектор не распаковывает.

В метаданных заголовка: модель, dtype, позиция начала (`start`), номер чанка, хеш родителя,
`partial` (неполный хвост промпта), сколько токенов из промпта, ранги TP/PP, список слоёв.

Пример чтения:

```python
import json
from pathlib import Path
from safetensors import safe_open

kv_dir = Path("kv_cache")
manifest = sorted((kv_dir / "requests").glob("*.jsonl"))[-1]
request = json.loads(manifest.read_text().splitlines()[0])
chunk = request["chunks"][0]
with safe_open(kv_dir / "chunks" / chunk[:2] / f"{chunk}.tp0-pp0.safetensors", "pt") as f:
    layers = json.loads(f.metadata()["layers"])
    key = f.get_tensor(f"{layers[0]}.key")  # [4096, H, D]
```

## Ограничения

- Модели с одной группой KV-кэша: обычное внимание (Qwen3, Llama и т. п.) и MLA (DeepSeek).
  Гибриды с линейным вниманием или Mamba (Qwen3-Next, Qwen3.5) не поддерживаются.
- Запросы с картинками и `prompt_embeds` не сохраняются.
- Неполный последний чанк сгенерированного текста не сохраняется (хвост промпта сохраняется).
- Хвост промпта (до `chunk_size - 1` токенов) пишется отдельным файлом на каждый запрос и не
  переиспользуется следующим шагом агента. При чанках по 4096 хвосты могут занимать больше
  места, чем полные чанки; для длинных агентских траекторий есть `--no-prompt-tail`.
- При квантованном KV (`--kv-cache-dtype fp8`) сохраняется сырой кэш без масштабов.

## Тесты

```bash
python -m pytest tests -q
```

Работают на CPU без скачивания моделей. Проверяют планировщик коннектора на настоящих
объектах vLLM, выборку KV — на представлениях кэша, которые строит сам vLLM, а
`serve_kv_dump.sh --smoke-test` целиком — против `tests/fake_vllm_server.py`, который
подменяет `vllm serve`.
