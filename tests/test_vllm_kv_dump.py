"""CPU tests for kv_compress.vllm_kv_dump (no GPU, no model download).

Scheduler planning runs on real vLLM `Request` / `SchedulerOutput` objects; the
worker gathers from KV views built by vLLM's own `create_kv_cache_views` and is
checked against how vLLM's attention backends read K and V from that view.

    python -m pytest tests/test_vllm_kv_dump.py -q
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_compress.dump_report import report_dump  # noqa: E402
from kv_compress.vllm_kv_dump import (  # noqa: E402
    KVDumpConnector,
    KVDumpMetadata,
    chunk_path,
)

BLOCK = 16  # manager block size
HYBRID_BLOCK = 32  # block size of the hybrid-model tests
CHUNK = 64  # tokens per dumped chunk (small to keep tests fast)
NUM_BLOCKS = 64


def make_config(out_dir: Path, **extra) -> SimpleNamespace:
    kv_transfer = KVTransferConfig(
        kv_connector="KVDumpConnector",
        kv_connector_module_path="kv_compress.vllm_kv_dump",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "output_dir": str(out_dir),
            "chunk_size": CHUNK,
            **extra,
        },
    )
    return SimpleNamespace(
        kv_transfer_config=kv_transfer,
        model_config=SimpleNamespace(model="test/tiny", dtype=torch.bfloat16),
        cache_config=SimpleNamespace(block_size=BLOCK, cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_rank=0
        ),
    )


def kv_cache_config(specs: dict[str, object]) -> SimpleNamespace:
    """One full-attention group, as vLLM makes for a model without hybrid layers."""
    group = KVCacheGroup(specs, FullAttentionManager.config(), BLOCK)
    return SimpleNamespace(kv_cache_groups=[group])


def hybrid_kv_cache_config(pattern: str, hma: bool = True) -> SimpleNamespace:
    """The KV cache groups vLLM's planner makes for layers repeating `pattern`
    twice: f full attention, l linear attention (a Mamba state, like the Gated
    DeltaNet layers of Qwen3.5), s sliding window."""
    att = AttentionSpec(
        block_size=HYBRID_BLOCK, num_kv_heads=2, head_size=8, dtype=torch.bfloat16
    )
    state = MambaSpec(
        block_size=HYBRID_BLOCK, shapes=((4, 16),), dtypes=(torch.float32,),
        page_size_padded=att.page_size_bytes,
    )
    layers = {}
    for i in range(2 * len(pattern)):
        kind = pattern[i % len(pattern)]
        if kind == "l":
            layers[f"model.layers.{i}.linear_attn"] = MambaManager.layer_config(state)
        elif kind == "s":
            layers[f"model.layers.{i}.self_attn.attn"] = (
                SlidingWindowManager.layer_config(att, sliding_window=32)
            )
        else:
            layers[f"model.layers.{i}.self_attn.attn"] = (
                FullAttentionManager.layer_config(att)
            )
    vllm_config = SimpleNamespace(  # the fields get_kv_cache_groups reads
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=not hma),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC
        ),
    )
    return SimpleNamespace(kv_cache_groups=get_kv_cache_groups(vllm_config, layers))


def new_request(req_id: str, prompt: list[int]) -> Request:
    return Request(
        request_id=req_id,
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
    )


class Engine:
    """Drives the scheduler-side connector the way vLLM's scheduler does."""

    def __init__(self, connector: KVDumpConnector, block_sizes: Sequence[int] = (BLOCK,)):
        self.connector = connector
        self.block_sizes = list(block_sizes)  # one per KV cache group
        self.block_tables: dict[str, list[list[int]]] = {}  # request -> group -> ids
        self.free = list(range(1, NUM_BLOCKS))  # one pool; block 0 is the null block

    def add(self, request: Request, cached_tokens: int = 0, share_with=None):
        """Admit `request`; with `share_with`, reuse its first blocks (prefix hit)."""
        self.connector.on_new_request(request)
        tables = [[] for _ in self.block_sizes]
        if share_with is not None:
            shared = zip(self.block_tables[share_with], self.block_sizes, strict=True)
            tables = [table[: cached_tokens // size] for table, size in shared]
        self.block_tables[request.request_id] = tables
        request.num_computed_tokens = len(tables[0]) * self.block_sizes[0]
        self.connector.update_state_after_alloc(request, None, 0)

    def step(self, scheduled: dict[Request, int]) -> KVDumpMetadata:
        for request, num_new in scheduled.items():
            tables = self.block_tables[request.request_id]
            for table, size in zip(tables, self.block_sizes, strict=True):
                needed = -(-(request.num_computed_tokens + num_new) // size)
                while len(table) < needed:
                    table.append(self.free.pop(0))
        out = SchedulerOutput.make_empty()
        out.num_scheduled_tokens = {r.request_id: n for r, n in scheduled.items()}
        out.kv_connector_block_state = KVConnectorBlockState(
            req_ids=set(out.num_scheduled_tokens),
            resolve_block_ids=lambda rid: tuple(map(list, self.block_tables[rid])),
            boundary_state_offloads={},
        )
        meta = self.connector.build_connector_meta(out)
        for request, num_new in scheduled.items():  # _update_after_schedule
            request.num_computed_tokens += num_new
        return meta


@pytest.fixture
def scheduler(tmp_path):
    return KVDumpConnector(
        make_config(tmp_path), KVConnectorRole.SCHEDULER, kv_cache_config({})
    )


def test_chunked_prefill_decode_and_prefix_reuse(scheduler, tmp_path):
    engine = Engine(scheduler)
    prompt_a = list(range(1000, 1000 + 150))  # 2 full chunks + 22-token tail
    a = new_request("a", prompt_a)
    engine.add(a)

    m1 = engine.step({a: 100})  # chunked prefill: only chunk 0 is complete
    assert [(s.index, s.start, s.partial) for s in m1.saves] == [(0, 0, False)]
    assert m1.saves[0].num_tokens == len(m1.saves[0].slots[0]) == CHUNK
    table = engine.block_tables["a"][0]
    assert m1.saves[0].slots[0][:3] == [table[0] * BLOCK + i for i in range(3)]
    assert m1.saves[0].slots[0][-1] == table[3] * BLOCK + 15

    m2 = engine.step({a: 50})  # prompt done: chunk 1 and the 22-token tail
    assert [(s.index, s.start, s.partial) for s in m2.saves] == [
        (1, 64, False),
        (2, 128, True),
    ]
    assert m2.saves[1].num_tokens == len(m2.saves[1].slots[0]) == 22

    # Decode: chunk 2 completes once generated tokens fill positions 150..191.
    for step in range(42):
        a.append_output_token_ids(5000 + step)
        meta = engine.step({a: 1})
        expect = [(2, 128, False)] if step == 41 else []
        assert [(s.index, s.start, s.partial) for s in meta.saves] == expect
    a_chunk2 = meta.saves[0]

    # Next agent step: same 150-token prefix (prefix-cache hit on 144 tokens).
    b = new_request("b", prompt_a + [7] * 120)  # 270 tokens
    engine.add(b, cached_tokens=144, share_with="a")
    mb = engine.step({b: 126})
    # Chunks 0 and 1 are already saved; chunk 2 differs from a's (tokens
    # 150.. are new input, not a's outputs); chunk 3 and the tail are new.
    assert [(s.index, s.partial) for s in mb.saves] == [(2, False), (3, False), (4, True)]
    assert mb.saves[0].chunk_hash != a_chunk2.chunk_hash
    assert mb.saves[0].parent_hash == a_chunk2.parent_hash  # same 128-token prefix

    scheduler.request_finished(a, [])
    scheduler.request_finished(b, [])
    manifest = next((tmp_path / "requests").glob("*.jsonl"))
    rec_a, rec_b = (json.loads(line) for line in manifest.read_text().splitlines())
    assert rec_a["chunks"][:2] == rec_b["chunks"][:2]
    assert len(rec_a["chunks"]) == 3 and rec_a["prompt_tail"]["num_tokens"] == 22
    assert rec_a["token_ids"] == prompt_a + list(range(5000, 5042))
    assert rec_b["chunks_reused"] == 2 and rec_b["chunks_written"] == 3
    assert len(rec_b["chunks"]) == 4 and rec_b["prompt_tail"]["num_tokens"] == 14


def test_no_decode_option(tmp_path):
    conn = KVDumpConnector(
        make_config(tmp_path, save_decode=False, save_prompt_tail=False),
        KVConnectorRole.SCHEDULER,
        kv_cache_config({}),
    )
    engine = Engine(conn)
    a = new_request("a", list(range(100)))
    engine.add(a)
    assert [s.index for s in engine.step({a: 100}).saves] == [0]
    for _ in range(40):
        a.append_output_token_ids(1)
        assert engine.step({a: 1}).saves == []


def build_views(
    spec, layout: KVCacheLayout, num_layers: int = 0, kernel_block=None, names=None
):
    names = names or [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]
    num_layers = len(names)
    page = spec.page_size_bytes
    if layout.is_layer_compact:
        layer_stride, block_stride = page * NUM_BLOCKS, page
    else:
        layer_stride, block_stride = page, page * num_layers
    tensor = KVCacheTensor(
        size=page * NUM_BLOCKS * num_layers,
        layers=names,
        layer_stride=layer_stride,
        block_stride=block_stride,
    )
    raw = torch.zeros(tensor.size, dtype=torch.int8)
    views = create_kv_cache_views(
        raw, spec, NUM_BLOCKS, layout, tensor, kernel_block_size=kernel_block
    )
    torch.manual_seed(0)
    for view in views:
        view.copy_(torch.randn(view.shape).to(view.dtype))
    return dict(zip(names, views, strict=True))


def run_worker(tmp_path, specs, views, saves):
    worker = KVDumpConnector(
        make_config(tmp_path), KVConnectorRole.WORKER, kv_cache_config(specs)
    )
    worker.bind_connector_metadata(KVDumpMetadata(saves=saves))
    for name, view in views.items():
        worker.save_kv_layer(name, view, attn_metadata=None)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    worker.shutdown()  # flushes the writer thread
    return worker


def plan_two_requests(tmp_path):
    scheduler = KVDumpConnector(
        make_config(tmp_path), KVConnectorRole.SCHEDULER, kv_cache_config({})
    )
    engine = Engine(scheduler)
    a, b = new_request("a", list(range(130))), new_request("b", list(range(200, 290)))
    engine.add(a)
    engine.add(b)
    meta = engine.step({a: 130, b: 90})
    return meta.saves


@pytest.mark.parametrize(
    "layout", [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC, KVCacheLayout.BLNHC]
)
@pytest.mark.parametrize("kernel_block", [None, 8])
def test_worker_matches_vllm_attention_view(tmp_path, layout, kernel_block):
    if kernel_block and not layout.is_layer_compact:
        pytest.skip("vLLM splits blocks into kernel blocks only in layer-compact layouts")
    spec = AttentionSpec(
        block_size=BLOCK, num_kv_heads=2, head_size=8, dtype=torch.bfloat16
    )
    views = build_views(spec, layout, num_layers=3, kernel_block=kernel_block)
    saves = plan_two_requests(tmp_path)
    assert len(saves) == 5  # a: 2 chunks + tail, b: 1 chunk + tail
    run_worker(tmp_path, {name: spec for name in views}, views, saves)

    for save in saves:
        path = chunk_path(str(tmp_path), save.chunk_hash, 0, 0)
        with safe_open(path, "pt") as f:
            meta = f.metadata()
            assert meta["start"] == str(save.start)
            assert meta["partial"] == ("1" if save.partial else "0")
            assert "token_ids" not in f.keys()  # KV tensors only
            assert meta["num_tokens"] == str(save.num_tokens)
            for name, view in views.items():
                # How vLLM's FlashAttention/Triton backends read the cache:
                # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
                key_cache, value_cache = view.transpose(1, 2).split(8, dim=-1)
                n = view.shape[2]
                slots = torch.tensor(save.slots[0])
                want_k = key_cache[slots // n, slots % n]
                want_v = value_cache[slots // n, slots % n]
                assert torch.equal(f.get_tensor(f"{name}.key"), want_k)
                assert torch.equal(f.get_tensor(f"{name}.value"), want_v)
                assert f.get_tensor(f"{name}.key").shape == (save.num_tokens, 2, 8)


def test_worker_mla(tmp_path):
    spec = MLAAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=24, dtype=torch.bfloat16
    )
    views = build_views(spec, KVCacheLayout.LBHNC, num_layers=2)
    saves = plan_two_requests(tmp_path)
    run_worker(tmp_path, {name: spec for name in views}, views, saves)
    save = saves[0]
    with safe_open(chunk_path(str(tmp_path), save.chunk_hash, 0, 0), "pt") as f:
        for name, view in views.items():
            slots = torch.tensor(save.slots[0])
            want = view[slots // BLOCK, 0, slots % BLOCK]
            assert torch.equal(f.get_tensor(f"{name}.kv_latent"), want)
        assert json.loads(f.metadata()["layer_specs"])[name]["kind"] == "mla"


def test_vllm_keeps_the_hybrid_kv_cache_manager_for_this_connector(tmp_path):
    """vLLM turns the hybrid KV cache manager (HMA) off for connectors without
    HMA support, and then cannot plan the cache of linear-attention models:
    Qwen3.5 failed with exactly this error."""
    with pytest.raises(ValueError, match="Failed to promote local KV cache specs"):
        hybrid_kv_cache_config("lllf", hma=False)
    kv_transfer_config = make_config(tmp_path).kv_transfer_config
    assert KVConnectorFactory.supports_hma_config(kv_transfer_config)


def full_attention_groups(config) -> list[int]:
    groups = config.kv_cache_groups
    return [i for i, g in enumerate(groups) if g.manager_cls is FullAttentionManager]


def run_hybrid(tmp_path, config, prompt_len: int):
    """Plan one prompt, then write it from views of the full-attention layers.

    Calls save_kv_layer for every layer of the model, like vLLM would if all
    of them were attention layers: those of the other groups must be ignored.
    """
    groups = config.kv_cache_groups
    scheduler = KVDumpConnector(make_config(tmp_path), KVConnectorRole.SCHEDULER, config)
    engine = Engine(scheduler, [g.block_size for g in groups])
    request = new_request("a", list(range(prompt_len)))
    engine.add(request)
    saves = engine.step({request: prompt_len}).saves
    scheduler.request_finished_all_groups(request, tuple(engine.block_tables["a"]))

    spec = next(iter(groups[full_attention_groups(config)[0]].kv_cache_specs.values()))
    names = [name for g in groups for name in g.kv_cache_specs]
    views = build_views(spec, KVCacheLayout.LBHNC, names=names)  # one buffer per layer
    worker = KVDumpConnector(make_config(tmp_path), KVConnectorRole.WORKER, config)
    worker.bind_connector_metadata(KVDumpMetadata(saves=saves))
    for name, view in views.items():
        worker.save_kv_layer(name, view, attn_metadata=None)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    worker.shutdown()
    return engine, saves, views


def assert_chunk_holds(tmp_path, save, layer_groups: dict[str, int], views):
    with safe_open(chunk_path(str(tmp_path), save.chunk_hash, 0, 0), "pt") as f:
        assert json.loads(f.metadata()["layers"]) == list(layer_groups)
        assert len(f.keys()) == 2 * len(layer_groups)  # key and value, nothing else
        for name, group in layer_groups.items():
            key_cache, value_cache = views[name].transpose(1, 2).split(8, dim=-1)
            n = views[name].shape[2]
            slots = torch.tensor(save.slots[group])
            rows = (slots // n, slots % n)
            assert torch.equal(f.get_tensor(f"{name}.key"), key_cache[rows])
            assert torch.equal(f.get_tensor(f"{name}.value"), value_cache[rows])


def test_linear_attention_model_dumps_its_full_attention_layers(tmp_path):
    """Qwen3.5 / Qwen3-Next: three Gated DeltaNet layers per full-attention layer."""
    config = hybrid_kv_cache_config("lllf")
    assert full_attention_groups(config) == [3]  # after the 3 Mamba groups
    engine, saves, views = run_hybrid(tmp_path, config, prompt_len=130)

    assert [(s.index, s.num_tokens, s.partial) for s in saves] == [
        (0, 64, False), (1, 64, False), (2, 2, True),
    ]
    assert all(list(s.slots) == [3] for s in saves)  # slots of the attention group
    table = engine.block_tables["a"][3]
    assert saves[1].slots[3][:2] == [table[2] * 32, table[2] * 32 + 1]  # token 64
    for save in saves:
        layers = {"model.layers.3.self_attn.attn": 3, "model.layers.7.self_attn.attn": 3}
        assert_chunk_holds(tmp_path, save, layers, views)
    [record] = (
        json.loads(line)
        for line in next((tmp_path / "requests").glob("*.jsonl")).read_text().splitlines()
    )
    assert record["chunks"] == [s.chunk_hash for s in saves[:2]]
    assert record["prompt_tail"]["num_tokens"] == 2


def test_full_attention_groups_use_their_own_block_tables(tmp_path):
    config = hybrid_kv_cache_config("ffl")  # two full-attention groups, one Mamba
    assert full_attention_groups(config) == [0, 1]
    _, saves, views = run_hybrid(tmp_path, config, prompt_len=100)
    assert saves[0].slots[0] != saves[0].slots[1]  # other blocks of the same pool
    groups = {0: 0, 1: 1, 3: 0, 4: 1}  # layer index -> its full-attention group
    layers = {f"model.layers.{i}.self_attn.attn": g for i, g in groups.items()}
    for save in saves:
        assert_chunk_holds(tmp_path, save, layers, views)


def test_sliding_window_layers_are_not_dumped_under_hma(tmp_path, caplog):
    """gpt-oss / Gemma 3 style: vLLM frees sliding-window KV outside the window."""
    config = hybrid_kv_cache_config("sf")
    assert full_attention_groups(config) == [1]
    with caplog.at_level(logging.WARNING):
        _, saves, views = run_hybrid(tmp_path, config, prompt_len=70)
    assert "2 sliding-window" in caplog.text
    assert "--disable-hybrid-kv-cache-manager" in caplog.text
    layers = {"model.layers.1.self_attn.attn": 1, "model.layers.3.self_attn.attn": 1}
    for save in saves:
        assert_chunk_holds(tmp_path, save, layers, views)


SCRIPT = REPO_ROOT / "scripts" / "serve_kv_dump.sh"


def run_script(*args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": sys.executable, **env},
        timeout=600,
    )


def test_script_dry_run(tmp_path):
    out = run_script(
        "--model=Qwen/Qwen3-0.6B",
        "--kv-dir",
        str(tmp_path / "kv dir"),
        "--chunk-size",
        "128",
        "-tp",
        "2",
        "--no-save-decode",
        "--max-model-len",
        "4096",
        "--dry-run",
        "--",
        "--served-model-name",
        "my model",
    )
    assert out.returncode == 0, out.stderr
    argv = shlex.split(out.stdout)
    assert argv[0] == f"PYTHONPATH={REPO_ROOT}"
    serve = argv[argv.index("serve") :]
    assert serve[1] == "Qwen/Qwen3-0.6B"
    assert serve[serve.index("--tensor-parallel-size") + 1] == "2"
    assert serve[-4:] == ["--max-model-len", "4096", "--served-model-name", "my model"]
    config = json.loads(serve[serve.index("--kv-transfer-config") + 1])
    assert config["kv_connector_module_path"] == "kv_compress.vllm_kv_dump"
    assert config["kv_connector_extra_config"] == {
        "output_dir": str(tmp_path / "kv dir"),
        "chunk_size": 128,
        "save_decode": False,
        "save_prompt_tail": True,
    }
    # vLLM resolves the connector class from this config.
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    assert KVConnectorFactory.get_connector_class(
        KVTransferConfig(**config)
    ) is KVDumpConnector


def test_script_default_chunk_size(tmp_path):
    out = run_script("--model", "m", "--kv-dir", str(tmp_path), "--dry-run")
    argv = shlex.split(out.stdout)
    config = json.loads(argv[argv.index("--kv-transfer-config") + 1])
    assert config["kv_connector_extra_config"]["chunk_size"] == 4096


def test_script_rejects_bad_arguments():
    assert run_script("--dry-run").returncode == 2
    assert run_script("--model", "m", "--chunk-size", "0", "--dry-run").returncode == 2


SERVE = REPO_ROOT / "scripts" / "serve.sh"


def serve_dry_run(model: str, *args: str) -> list[str]:
    """The `vllm serve ...` arguments scripts/serve.sh would run."""
    out = subprocess.run(
        ["bash", str(SERVE), model, "--dry-run", *args],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": sys.executable},
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    argv = shlex.split(out.stdout)
    return argv[argv.index("serve") :]


def last_value(argv: list[str], option: str) -> str | None:
    values = [argv[i + 1] for i, arg in enumerate(argv) if arg == option]
    return values[-1] if values else None


@pytest.mark.parametrize(
    "model, tool_parser, reasoning_parser",
    [
        ("Qwen/Qwen3-8B", "hermes", "qwen3"),
        ("/models/qwen3-0.6b", "hermes", "qwen3"),
        ("Qwen/Qwen3-4B-Instruct-2507", "hermes", None),
        ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3_coder", None),
        ("Qwen/Qwen3.5-9B", "qwen3_coder", "qwen3"),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3_coder", "qwen3"),
        ("Qwen/Qwen2.5-7B-Instruct", "hermes", None),
        ("meta-llama/Llama-3.1-8B-Instruct", "llama3_json", None),
        ("meta-llama/Llama-4-Scout-17B-16E-Instruct", "llama4_pythonic", None),
        ("mistralai/Devstral-Small-2507", "mistral", None),
        ("openai/gpt-oss-20b", "openai", None),
    ],
)
def test_serve_sh_agent_flags(model, tool_parser, reasoning_parser):
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    serve = serve_dry_run(model)
    assert serve[1] == model and "--enable-auto-tool-choice" in serve
    assert last_value(serve, "--tool-call-parser") == tool_parser
    assert last_value(serve, "--reasoning-parser") == reasoning_parser
    assert tool_parser in ToolParserManager.list_registered()
    if reasoning_parser:
        assert reasoning_parser in ReasoningParserManager.list_registered()
    config = json.loads(last_value(serve, "--kv-transfer-config"))
    assert config["kv_connector_extra_config"]["save_prompt_tail"] is False


def test_serve_sh_caller_options_win():
    serve = serve_dry_run(
        "Qwen/Qwen3-8B", "--port", "8001", "--max-model-len", "16384",
        "--", "--tool-call-parser", "qwen3_xml", "--served-model-name", "m",
    )
    assert last_value(serve, "--port") == "8001"
    assert last_value(serve, "--max-model-len") == "16384"
    assert last_value(serve, "--tool-call-parser") == "qwen3_xml"  # after hermes
    assert serve[-2:] == ["--served-model-name", "m"]


def test_serve_sh_usage():
    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(SERVE), *args], capture_output=True, text=True)

    assert run().returncode == 2
    assert run("--port", "1").returncode == 2  # MODEL comes first
    usage = run("-h")
    assert usage.returncode == 0 and "--tool-call-parser" in usage.stdout


def test_script_smoke_test_with_fake_server(tmp_path, fake_python, free_port):
    """--smoke-test end to end, with tests/fake_vllm_server.py as `vllm serve`."""
    port = free_port
    kv_dir = tmp_path / "kv"
    out = run_script(
        "--model", "fake/model", "--smoke-test", "--port", str(port),
        "--host", "127.0.0.1", "--kv-dir", str(kv_dir), "--chunk-size", "64",
        "--smoke-timeout", "300",
        PYTHON=str(fake_python),
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "[smoke] request 2" in out.stdout and out.stdout.rstrip().endswith("OK")
    assert "reused=0" in out.stdout and "chunks=" in out.stdout
    assert not list(kv_dir.glob(".smoke-start-*"))  # marker cleaned up
    with socket.socket() as sock:  # the server was stopped
        assert sock.connect_ex(("127.0.0.1", port)) != 0
    assert len(list((kv_dir / "runs").glob("*.json"))) == 1


def test_scheduler_worker_end_to_end_and_smoke_report(tmp_path, capsys):
    """Two agent steps sharing a prefix: files, manifest and the dump report."""
    spec = AttentionSpec(
        block_size=BLOCK, num_kv_heads=2, head_size=8, dtype=torch.bfloat16
    )
    views = build_views(spec, KVCacheLayout.LBHNC, num_layers=2)
    scheduler = KVDumpConnector(
        make_config(tmp_path), KVConnectorRole.SCHEDULER, kv_cache_config({})
    )
    engine = Engine(scheduler)
    step1 = new_request("step1", list(range(300)))
    engine.add(step1)
    saves1 = engine.step({step1: 300}).saves
    scheduler.request_finished(step1, [])
    step2 = new_request("step2", list(range(300)) + list(range(900, 1000)))
    engine.add(step2, cached_tokens=288, share_with="step1")
    saves2 = engine.step({step2: 112}).saves
    scheduler.request_finished(step2, [])
    run_worker(tmp_path, {name: spec for name in views}, views, saves1 + saves2)

    files = set((tmp_path / "chunks").glob("*/*.safetensors"))
    assert len(files) == len(saves1) + len(saves2) == 5 + 3  # step 1: 4 + tail

    manifests = set((tmp_path / "requests").glob("*.jsonl"))
    assert report_dump(tmp_path, files, manifests, expect_reuse=True)
    report = capsys.readouterr().out
    assert "written=5 reused=0" in report and "written=3 reused=4" in report
