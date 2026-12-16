"""Stand-in for `vllm serve` that lets tests run scripts/serve_kv_dump.sh on CPU.

It accepts the same command line, serves /health, /v1/models, /tokenize and
/v1/completions, and dumps KV with the real KVDumpConnector (scheduler and
worker side) from random CPU KV views. Tokens are whitespace-separated words.
"""

from __future__ import annotations

import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheTensor, create_kv_cache_views
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kv_compress.vllm_kv_dump import KVDumpConnector, KVDumpMetadata  # noqa: E402

BLOCK = 16
NUM_BLOCKS = 512
LAYERS = [f"model.layers.{i}.self_attn.attn" for i in range(2)]


def option(argv: list[str], name: str, default: str) -> str:
    return argv[argv.index(name) + 1] if name in argv else default


class FakeVLLM:
    def __init__(self, model: str, kv_transfer: dict):
        config = SimpleNamespace(
            kv_transfer_config=KVTransferConfig(**kv_transfer),
            model_config=SimpleNamespace(model=model, dtype=torch.bfloat16),
            cache_config=SimpleNamespace(block_size=BLOCK, cache_dtype="auto"),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_rank=0
            ),
        )
        spec = AttentionSpec(
            block_size=BLOCK, num_kv_heads=2, head_size=8, dtype=torch.bfloat16
        )
        specs = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    kv_cache_specs={name: spec for name in LAYERS}, block_size=BLOCK
                )
            ]
        )
        self.scheduler = KVDumpConnector(config, KVConnectorRole.SCHEDULER, specs)
        self.worker = KVDumpConnector(config, KVConnectorRole.WORKER, specs)
        page = spec.page_size_bytes
        tensor = KVCacheTensor(
            size=page * NUM_BLOCKS * len(LAYERS),
            layers=LAYERS,
            layer_stride=page * NUM_BLOCKS,
            block_stride=page,
        )
        raw = torch.zeros(tensor.size, dtype=torch.int8)
        self.views = create_kv_cache_views(
            raw, spec, NUM_BLOCKS, KVCacheLayout.LBHNC, tensor
        )
        for view in self.views:
            view.copy_(torch.randn(view.shape).to(view.dtype))
        self.lock = threading.Lock()
        self.count = 0

    def complete(self, prompt: str) -> int:
        tokens = [hash(word) % 50_000 for word in prompt.split()]
        with self.lock:
            self.count += 1
            request = Request(
                request_id=f"cmpl-{self.count}",
                prompt_token_ids=tokens,
                sampling_params=SamplingParams(max_tokens=1),
                pooling_params=None,
            )
            self.scheduler.on_new_request(request)
            blocks = list(range(1, -(-len(tokens) // BLOCK) + 1))
            out = SchedulerOutput.make_empty()
            out.num_scheduled_tokens = {request.request_id: len(tokens)}
            out.kv_connector_block_state = KVConnectorBlockState(
                req_ids={request.request_id},
                resolve_block_ids=lambda _rid: (blocks,),
                boundary_state_offloads={},
            )
            meta = self.scheduler.build_connector_meta(out)
            request.num_computed_tokens = len(tokens)
            self.worker.bind_connector_metadata(meta)
            for name, view in zip(LAYERS, self.views, strict=True):
                self.worker.save_kv_layer(name, view, attn_metadata=None)
            self.worker.wait_for_save()
            self.worker.clear_connector_metadata()
            self.scheduler.request_finished(request, blocks)
        assert isinstance(meta, KVDumpMetadata)
        return len(tokens)


def main(argv: list[str]) -> None:
    assert argv[0] == "serve", argv
    model = argv[1]
    engine = FakeVLLM(model, json.loads(option(argv, "--kv-transfer-config", "{}")))

    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send({})
            elif self.path == "/v1/models":
                self._send({"object": "list", "data": [
                    {"id": model, "object": "model",
                     "permission": [{"id": "modelperm-test"}]}]})
            else:
                self.send_error(404)

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["model"] == model, body["model"]
            if self.path == "/tokenize":
                count = len(body["prompt"].split())
                self._send({"count": count, "max_model_len": 1_000_000, "tokens": []})
            elif self.path == "/v1/completions":
                n = engine.complete(body["prompt"])
                self._send({"choices": [{"text": " ok"}],
                            "usage": {"prompt_tokens": n, "completion_tokens": 1}})
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    address = (option(argv, "--host", "127.0.0.1"), int(option(argv, "--port", "8000")))
    server = HTTPServer(address, Handler)

    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    server.serve_forever()
    engine.worker.shutdown()


if __name__ == "__main__":
    main(sys.argv[1:])
