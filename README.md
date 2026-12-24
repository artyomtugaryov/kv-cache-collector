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

## Агентский прогон: mini-SWE-agent без Docker

```bash
scripts/serve.sh Qwen/Qwen3-8B        # терминал 1: сервер с дампом KV и вызовом инструментов
scripts/run_mini_swe_agent.sh         # терминал 2: 3 задачи SWE-bench Lite (dev)
scripts/run_mini_swe_agent.sh --subset verified --filter django -n 20 -w 4
```

`scripts/serve.sh MODEL` запускает `serve_kv_dump.sh --no-prompt-tail` с
`--enable-auto-tool-choice` и парсером вызовов, выбранным по имени модели: Qwen3 —
`hermes` и `--reasoning-parser qwen3`, Qwen3-Coder — `qwen3_coder`, Llama — `llama3_json`,
Mistral/Devstral — `mistral`, gpt-oss — `openai`. Опции до `--` идут в `serve_kv_dump.sh`,
после — в `vllm serve`, и они перекрывают выбор скрипта (`-- --tool-call-parser qwen3_xml`).
Хвосты промптов выключены, потому что агент на каждом шаге заново отправляет всю историю.
Цена этого: последний неполный чанк каждой траектории (до 4095 токенов) не сохраняется.

`scripts/run_mini_swe_agent.sh` при первом запуске ставит mini-SWE-agent
(`requirements-agent.txt`) в отдельное окружение `.venv-agent`, чтобы не менять пакеты
vLLM. Для каждой задачи он скачивает репозиторий на базовом коммите (shallow fetch с GitHub)
в `swe_runs/<время>/<instance_id>/repo` и запускает агента с SWE-bench-промптами
mini-SWE-agent. Команды агента выполняются прямо на машине. Первым в `PATH` стоит
отдельный venv задачи, поэтому `pip install` остаётся в нём. `HOME` указывает в каталог
задачи, а из окружения передаются только локаль, прокси и сертификаты. Это не песочница:
команды выполняются от вашего пользователя, так что надёжнее запускать от отдельного
пользователя или в контейнере. Готового окружения у задач нет, поэтому тесты репозитория
запустятся, только если агент сам поставит зависимости.

Результаты лежат в `swe_runs/<время>/`:

- `results.jsonl` — статус, число вызовов модели, время начала и конца задачи. По этому
  окну запросы задачи находятся в манифестах KV (`arrival_time`); однозначно при `-w 1`.
- `preds.json` — патчи в формате SWE-bench.
- `<instance_id>/<instance_id>.traj.json` — траектория, перезаписывается после каждого шага.

Ctrl-C даёт закончить текущие шаги и останавливает прогон; запуск с тем же `-o` продолжает
его. Остальные опции: `scripts/run_mini_swe_agent.sh --help`.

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

- `<layer>.key`, `<layer>.value` — `[T, H, D]` для каждого слоя полного внимания, в dtype кэша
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

- Сохраняются слои полного внимания, обычного (Qwen3, Llama и т. п.) и MLA (DeepSeek).
  У гибридов с линейным вниманием или Mamba (Qwen3.5, Qwen3-Next) это каждый четвёртый
  слой: остальные (Gated DeltaNet) хранят не KV по токенам, а одно рекуррентное состояние на
  запрос, и в дамп не попадают. Таким моделям нужен гибридный менеджер KV-кэша vLLM, и
  коннектор его поддерживает.
- KV слоёв со скользящим окном (gpt-oss, Gemma 3) гибридный менеджер освобождает за пределами
  окна, поэтому по умолчанию эти слои не сохраняются (в логе будет предупреждение). Чтобы
  сохранить и их, добавьте `--disable-hybrid-kv-cache-manager`: тогда vLLM держит их KV
  целиком. Для моделей с Mamba-слоями этот флаг не подходит, без менеджера они не запускаются.
- Запросы с картинками и `prompt_embeds` не сохраняются.
- Неполный последний чанк сгенерированного текста не сохраняется (хвост промпта сохраняется).
- Хвост промпта (до `chunk_size - 1` токенов) пишется отдельным файлом на каждый запрос и не
  переиспользуется следующим шагом агента. При чанках по 4096 хвосты могут занимать больше
  места, чем полные чанки; для длинных агентских траекторий есть `--no-prompt-tail`
  (`scripts/serve.sh` включает его сам).
- При квантованном KV (`--kv-cache-dtype fp8`) сохраняется сырой кэш без масштабов.

## Тесты

```bash
python -m pytest tests -q
```

Работают на CPU без скачивания моделей. Проверяют планировщик коннектора на настоящих
объектах vLLM, выборку KV — на представлениях кэша, которые строит сам vLLM, а
`serve_kv_dump.sh --smoke-test` целиком — против `tests/fake_vllm_server.py`, который
подменяет `vllm serve`. `tests/test_mini_swe_local.py` гоняет `run_mini_swe_agent.sh`
против того же поддельного сервера (его «модель» по сценарию чинит баг в локальном
репозитории). Этим тестам нужно `.venv-agent`, без него они пропускаются: создайте его
командой `scripts/run_mini_swe_agent.sh --help`.
