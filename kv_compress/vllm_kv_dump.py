"""Save-only vLLM KV connector that dumps the KV cache to safetensors files.

The connector never loads anything back into vLLM. It only copies the KV cache
that vLLM itself computed, so serving behaves exactly as without it.

Output directory layout::

    <output_dir>/
      chunks/<h[:2]>/<h>.tp<T>-pp<P>.safetensors   one file per chunk and worker
      requests/<start>-dp<D>-pid<N>.jsonl          one line per finished request

A chunk is `chunk_size` (default 4096) consecutive tokens of one sequence. Its id `h` is a
SHA-256 chain over the token ids of the chunk and of every chunk before it,
seeded with the model, dtypes and parallel layout. Identical prefixes of
different requests (e.g. the system prompt and tool schemas shared by all
steps of an agent) therefore map to the same file, and each chunk is written
once. The request manifest lists, in order, the chunk ids each request covers,
and the request's token ids (chunk files hold KV tensors only).

Each chunk file holds, for every full-attention layer of the worker, one of:

    "<layer>.key" [T, H, D] and "<layer>.value" [T, H, Dv]
        standard attention; keys are stored after RoPE, exactly as in vLLM
    "<layer>.kv_latent" [T, C]
        MLA models: the compressed latent (kv_lora_rank + rope dims)
    "<layer>.kv_packed" [T, H, C]
        cache formats this connector does not unpack (e.g. some quantized
        KV caches): the raw rows of vLLM's [blocks, heads, tokens, C] view

Hybrid models run with vLLM's hybrid KV cache manager (the connector supports
it), which gives every kind of layer its own KV cache group and block table.
Only full-attention groups are dumped: Mamba / linear-attention layers (e.g.
the Gated DeltaNet layers of Qwen3.5 and Qwen3-Next) keep one recurrent state
per request instead of per-token KV, and vLLM frees the KV of sliding-window
layers outside their window (start vLLM with --disable-hybrid-kv-cache-manager
to keep and dump it; not possible when the model also has Mamba layers).

String metadata in the safetensors header describes the chunk (see
`KVDumpConnector._chunk_metadata`).

Written against vLLM 0.35 (`KVConnectorBase_V1`, `SupportsHMA`, standardized
per-layer `[B, H, N, C]` KV views). The KV connector API is experimental and
changes between vLLM releases.

Enable it with:

    --kv-transfer-config '{"kv_connector": "KVDumpConnector",
        "kv_connector_module_path": "kv_compress.vllm_kv_dump",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"output_dir": "kv_cache"}}'

Extra config keys: `output_dir` (default "kv_cache"), `chunk_size` (4096),
`save_decode` (true: also save chunks completed by generated tokens),
`save_prompt_tail` (true: also save the incomplete last chunk of each prompt),
`writer_queue_size` (4: steps whose KV may wait in host memory for the disk).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import queue
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from safetensors.torch import save_file

import vllm
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import init_logger

try:
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
except ImportError:  # older vLLM
    from contextlib import nullcontext as gpu_sync_allowed

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

FORMAT_NAME = "vllm-kv-dump"
FORMAT_VERSION = 1
TESTED_VLLM_SERIES = "0.35."

_TAIL_DOMAIN = b"prompt-tail"
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")


# ---------------------------------------------------------------------------
# Helpers shared by both roles
# ---------------------------------------------------------------------------


def chunk_path(output_dir: str, chunk_hash: str, tp_rank: int, pp_rank: int) -> str:
    """Path of the file holding `chunk_hash` for one (TP, PP) worker."""
    return os.path.join(
        output_dir,
        "chunks",
        chunk_hash[:2],
        f"{chunk_hash}.tp{tp_rank}-pp{pp_rank}.safetensors",
    )


def _token_bytes(token_ids: Sequence[int]) -> bytes:
    return np.asarray(token_ids, dtype="<i4").tobytes()


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _layer_sort_key(name: str) -> tuple[int, str]:
    match = _LAYER_INDEX.search(name)
    return (int(match.group(1)) if match else 1 << 30, name)


def _parallel_ranks() -> tuple[int, int]:
    """(TP rank, PP rank) of this worker; (0, 0) when not initialized."""
    try:
        from vllm.distributed.parallel_state import (
            get_pp_group,
            get_tensor_model_parallel_rank,
        )

        return get_tensor_model_parallel_rank(), get_pp_group().rank_in_group
    except Exception:  # not initialized (unit tests, single process tools)
        return 0, 0


def _dtype_name(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


# KV cache managers that keep the KV of every token of a request in its blocks.
_FULL_KV_MANAGERS = frozenset({"FullAttentionManager", "SinkFullAttentionManager"})
# Managers that free (or overwrite) the KV of tokens outside an attention window.
_WINDOW_MANAGERS = frozenset(
    {
        "SlidingWindowManager",
        "DFlashSlidingWindowManager",
        "ChunkedLocalAttentionManager",
        "RSWAManager",
        "CircularBufferManager",
    }
)


def _group_kind(group: Any) -> str:
    """What a KV cache group holds; only "kv" groups are dumped.

    "kv": full attention (dense or MLA), the KV of every token stays in the
    group's blocks; "state": Mamba / linear attention, one recurrent state per
    request; "window": sliding-window or chunked-local attention, whose KV vLLM
    frees outside the window; "other": any other cache.
    """
    from vllm.v1.kv_cache_interface import AttentionSpec, HiddenStateCacheSpec, MambaSpec

    specs = list(group.kv_cache_specs.values())
    if any(isinstance(spec, MambaSpec) for spec in specs):
        return "state"
    manager = getattr(getattr(group, "manager_cls", None), "__name__", None)
    if manager in _WINDOW_MANAGERS:
        return "window"
    if manager not in (None, *_FULL_KV_MANAGERS):
        return "other"
    if str(getattr(group, "role", "default")) != "default":
        return "other"  # e.g. a HiSparse indexer cache
    if not all(
        isinstance(spec, AttentionSpec) and not isinstance(spec, HiddenStateCacheSpec)
        for spec in specs
    ):
        return "other"
    return "kv"


def _dumped_groups(kv_cache_config: KVCacheConfig | None) -> list[int]:
    """Indices of the KV cache groups whose KV is dumped."""
    if kv_cache_config is None:
        return [0]  # vLLM without a KV cache config here: a single group
    groups = kv_cache_config.kv_cache_groups
    return [i for i, group in enumerate(groups) if _group_kind(group) == "kv"]


# ---------------------------------------------------------------------------
# Scheduler -> worker metadata
# ---------------------------------------------------------------------------


@dataclass
class ChunkSave:
    """One chunk that the workers write during the current step."""

    chunk_hash: str
    parent_hash: str  # chain digest of the previous chunk (or of the root)
    index: int  # chunk index within its sequence
    start: int  # position of the first token in the sequence
    num_tokens: int
    # KV cache group -> KV cache slot of each token in that group's blocks
    # (block_id * block_size + offset); one entry per dumped group.
    slots: dict[int, list[int]]
    partial: bool  # True for the incomplete last chunk of a prompt
    num_prompt_tokens: int  # prompt length of the request that produced it
    request_id: str


@dataclass
class KVDumpMetadata(KVConnectorMetadata):
    saves: list[ChunkSave] = field(default_factory=list)


@dataclass
class _RequestState:
    request: Request
    root: bytes
    digests: list[bytes] = field(default_factory=list)  # one per full chunk
    next_chunk: int = 0  # chunks [0, next_chunk) are handled
    tail: tuple[str, int] | None = None  # (hash, num tokens) of the prompt tail
    tail_done: bool = False
    written: int = 0  # chunks this request sent to disk
    reused: int = 0  # chunks that were already on disk
    # Block table per KV cache group; fallback when vLLM gives no block state.
    block_ids: list[list[int]] | None = None
    skip_reason: str | None = None


@dataclass(frozen=True)
class _LayerInfo:
    kind: str  # "kv" | "mla" | "packed" | "skip"
    head_size: int
    head_size_v: int
    num_kv_heads: int
    dtype: str
    spec_class: str


@dataclass
class _WriteJob:
    saves: list[ChunkSave]
    # layer name -> (rows on the host [T_total, H, C], copy-done CUDA event or None)
    layers: dict[str, tuple[torch.Tensor, Any]]


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------


class KVDumpConnector(KVConnectorBase_V1, SupportsHMA):
    """Writes every KV chunk vLLM computes to safetensors files; loads nothing.

    SupportsHMA keeps vLLM's hybrid KV cache manager on, which models with
    Mamba / linear-attention layers (Qwen3.5, Qwen3-Next, ...) need to start.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(
            vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config
        )
        extra = dict(self._kv_transfer_config.kv_connector_extra_config or {})
        self._output_dir = os.path.abspath(
            os.path.expanduser(str(extra.get("output_dir", "kv_cache")))
        )
        self._chunk_size = int(extra.get("chunk_size", 4096))
        if self._chunk_size <= 0:
            raise ValueError("kv_connector_extra_config.chunk_size must be > 0")
        self._save_decode = _as_bool(extra.get("save_decode"), True)
        self._save_prompt_tail = _as_bool(extra.get("save_prompt_tail"), True)

        parallel = vllm_config.parallel_config
        self._tp_size = int(parallel.tensor_parallel_size)
        self._pp_size = int(parallel.pipeline_parallel_size)
        model_config = vllm_config.model_config
        self._model = str(model_config.model) if model_config is not None else ""
        self._model_dtype = (
            _dtype_name(model_config.dtype) if model_config is not None else ""
        )
        self._kv_cache_dtype = str(vllm_config.cache_config.cache_dtype)
        self._warned: set[str] = set()

        if not vllm.__version__.startswith(TESTED_VLLM_SERIES):
            logger.warning(
                "KVDumpConnector was written for vLLM %sx, running on %s. "
                "The KV connector API is experimental; check the dumps.",
                TESTED_VLLM_SERIES,
                vllm.__version__,
            )
        os.makedirs(os.path.join(self._output_dir, "chunks"), exist_ok=True)

        if role == KVConnectorRole.SCHEDULER:
            self._init_scheduler(vllm_config)
        else:
            self._init_worker(extra)

    # ------------------------------------------------------------------
    # Generic
    # ------------------------------------------------------------------

    @property
    def requires_kv_delivery(self) -> bool:
        # Best-effort dump: a save lost to preemption is simply not on disk.
        return False

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        # save_kv_layer() must run eagerly; full CUDA graphs would skip it.
        return True

    def _warn_once(self, key: str, msg: str, *args: Any) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning("KVDumpConnector: " + msg, *args)

    # ------------------------------------------------------------------
    # Scheduler side
    # ------------------------------------------------------------------

    def _init_scheduler(self, vllm_config: VllmConfig) -> None:
        groups = (
            list(self._kv_cache_config.kv_cache_groups)
            if self._kv_cache_config is not None
            else []
        )
        self._save_groups = _dumped_groups(self._kv_cache_config)
        if not self._save_groups:
            raise ValueError(
                "KVDumpConnector: the model has no full-attention layers, so there "
                "is no per-token KV cache to dump (KV cache groups: "
                f"{[_group_kind(g) for g in groups]})."
            )
        self._block_sizes = [int(g.block_size) for g in groups] or [
            int(vllm_config.cache_config.block_size)
        ]
        self._log_skipped_layers(groups)
        self._requests: dict[str, _RequestState] = {}
        self._known_chunks: set[str] = set()
        self._root_prefix = (
            f"{FORMAT_NAME}/v{FORMAT_VERSION}|model={self._model}"
            f"|dtype={self._model_dtype}|kv_cache_dtype={self._kv_cache_dtype}"
            f"|chunk_size={self._chunk_size}|tp={self._tp_size}|pp={self._pp_size}"
        ).encode()

        parallel = vllm_config.parallel_config
        dp_rank = int(getattr(parallel, "data_parallel_rank", 0) or 0)
        requests_dir = os.path.join(self._output_dir, "requests")
        os.makedirs(requests_dir, exist_ok=True)
        self._manifest_path = os.path.join(
            requests_dir,
            f"{time.strftime('%Y%m%d-%H%M%S')}-dp{dp_rank}-pid{os.getpid()}.jsonl",
        )
        logger.info(
            "KVDumpConnector: saving KV of %s to %s (chunk_size=%d, KV cache "
            "groups %s with block sizes %s, save_decode=%s, save_prompt_tail=%s); "
            "request manifest: %s",
            self._model,
            self._output_dir,
            self._chunk_size,
            self._save_groups,
            [self._block_sizes[g] for g in self._save_groups],
            self._save_decode,
            self._save_prompt_tail,
            self._manifest_path,
        )

    @staticmethod
    def _log_skipped_layers(groups: list[Any]) -> None:
        skipped: dict[str, list[str]] = {}
        for group in groups:
            kind = _group_kind(group)
            if kind != "kv":
                skipped.setdefault(kind, []).extend(group.kv_cache_specs)
        if "state" in skipped:
            logger.info(
                "KVDumpConnector: %d Mamba / linear-attention layers keep one "
                "recurrent state per request instead of per-token KV; they are "
                "not dumped.",
                len(skipped["state"]),
            )
        if "window" in skipped:
            logger.warning(
                "KVDumpConnector: %d sliding-window / chunked-local attention "
                "layers are not dumped: with the hybrid KV cache manager vLLM "
                "frees their KV outside the window. Start vLLM with "
                "--disable-hybrid-kv-cache-manager to keep and dump it (not "
                "possible if the model also has Mamba / linear-attention layers).",
                len(skipped["window"]),
            )
        if "other" in skipped:
            logger.warning(
                "KVDumpConnector: layers %s have no per-token KV cache that this "
                "connector reads; they are not dumped.",
                skipped["other"],
            )

    def _root_digest(self, request: Request) -> bytes:
        h = hashlib.sha256(self._root_prefix)
        lora = getattr(request, "lora_request", None)
        if lora is not None:
            h.update(b"|lora=" + str(getattr(lora, "lora_name", lora)).encode())
        salt = getattr(request, "cache_salt", None)
        if salt:
            h.update(b"|cache_salt=" + str(salt).encode())
        return h.digest()

    def _ensure_state(self, request: Request) -> _RequestState:
        state = self._requests.get(request.request_id)
        if state is not None:
            return state
        state = _RequestState(request=request, root=self._root_digest(request))
        if getattr(request, "prompt_embeds", None) is not None:
            state.skip_reason = "prompt_embeds"
        elif getattr(request, "mm_features", None):
            state.skip_reason = "multimodal"
        if state.skip_reason is not None:
            self._warn_once(
                state.skip_reason,
                "requests with %s are not dumped (their KV does not follow from "
                "token ids alone).",
                state.skip_reason,
            )
        self._requests[request.request_id] = state
        return state

    def on_new_request(self, request: Request) -> None:
        self._ensure_state(request)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        return 0, False  # never loads

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        self._ensure_state(request)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        meta = KVDumpMetadata()
        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        if block_state is None:
            self._track_block_ids(scheduler_output)
        spec_tokens = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        spec_tokens = spec_tokens or {}
        for req_id, num_new in scheduler_output.num_scheduled_tokens.items():
            state = self._requests.get(req_id)
            if state is None or state.skip_reason is not None:
                continue
            # Draft tokens may be rejected; save only verified tokens.
            num_new -= len(spec_tokens.get(req_id, ()))
            try:
                self._plan_request(state, num_new, block_state, meta)
            except Exception:
                logger.exception(
                    "KVDumpConnector: cannot plan saves for request %s; it will "
                    "not be dumped further.",
                    req_id,
                )
                state.skip_reason = "error"
        return meta

    def _plan_request(
        self,
        state: _RequestState,
        num_new: int,
        block_state: Any,
        meta: KVDumpMetadata,
    ) -> None:
        req = state.request
        size = self._chunk_size
        # Tokens whose KV is in the cache once this step has run. Chunks made
        # of earlier tokens (prefix cache hits, tokens generated in previous
        # steps) are still resident in this request's blocks.
        computed = req.num_computed_tokens + max(num_new, 0)
        limit = min(computed, req.num_tokens)  # token ids must be known too
        if not self._save_decode:
            limit = min(limit, req.num_prompt_tokens)

        block_ids: Sequence[list[int]] | None = None  # per KV cache group
        num_full = limit // size
        if num_full > state.next_chunk:
            self._extend_digests(state, num_full)
            for index in range(state.next_chunk, num_full):
                chunk_hash = state.digests[index].hex()
                if self._chunk_exists(chunk_hash):
                    state.reused += 1
                    continue
                if block_ids is None:
                    block_ids = self._block_ids(state, block_state)
                parent = state.digests[index - 1] if index else state.root
                meta.saves.append(
                    self._make_save(
                        req,
                        chunk_hash,
                        parent.hex(),
                        index,
                        index * size,
                        (index + 1) * size,
                        block_ids,
                        partial=False,
                    )
                )
                self._known_chunks.add(chunk_hash)
                state.written += 1
            state.next_chunk = num_full

        if (
            self._save_prompt_tail
            and not state.tail_done
            and computed >= req.num_prompt_tokens
        ):
            state.tail_done = True
            start = (req.num_prompt_tokens // size) * size
            if start < req.num_prompt_tokens:
                prefix_chunks = start // size
                self._extend_digests(state, prefix_chunks)
                parent = state.digests[prefix_chunks - 1] if prefix_chunks else state.root
                tokens = req.all_token_ids[start : req.num_prompt_tokens]
                tail_hash = hashlib.sha256(
                    _TAIL_DOMAIN + parent + _token_bytes(tokens)
                ).hexdigest()
                state.tail = (tail_hash, len(tokens))
                if self._chunk_exists(tail_hash):
                    state.reused += 1
                else:
                    if block_ids is None:
                        block_ids = self._block_ids(state, block_state)
                    meta.saves.append(
                        self._make_save(
                            req,
                            tail_hash,
                            parent.hex(),
                            prefix_chunks,
                            start,
                            req.num_prompt_tokens,
                            block_ids,
                            partial=True,
                        )
                    )
                    self._known_chunks.add(tail_hash)
                    state.written += 1

    def _extend_digests(self, state: _RequestState, num_chunks: int) -> None:
        size = self._chunk_size
        tokens = state.request.all_token_ids
        prev = state.digests[-1] if state.digests else state.root
        for index in range(len(state.digests), num_chunks):
            chunk = tokens[index * size : (index + 1) * size]
            prev = hashlib.sha256(prev + _token_bytes(chunk)).digest()
            state.digests.append(prev)

    def _chunk_exists(self, chunk_hash: str) -> bool:
        if chunk_hash in self._known_chunks:
            return True
        if all(
            os.path.exists(chunk_path(self._output_dir, chunk_hash, tp, pp))
            for tp in range(self._tp_size)
            for pp in range(self._pp_size)
        ):
            self._known_chunks.add(chunk_hash)
            return True
        return False

    def _block_ids(self, state: _RequestState, block_state: Any) -> Sequence[list[int]]:
        """The request's block table of every KV cache group."""
        req_id = state.request.request_id
        if block_state is not None:
            groups = block_state.get_block_ids(req_id)
            if groups is not None:
                return groups
        if state.block_ids is not None:
            return state.block_ids
        raise RuntimeError(f"block table of request {req_id} is unknown")

    def _track_block_ids(self, scheduler_output: SchedulerOutput) -> None:
        """Fallback for vLLM versions without `kv_connector_block_state`."""
        for new_req in scheduler_output.scheduled_new_reqs:
            state = self._requests.get(new_req.req_id)
            if state is not None:
                state.block_ids = [list(ids) for ids in new_req.block_ids]
        cached = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            state = self._requests.get(req_id)
            new_block_ids = cached.new_block_ids[i]
            if state is None or new_block_ids is None:
                continue
            if state.block_ids is None:
                state.block_ids = [[] for _ in new_block_ids]
            for table, ids in zip(state.block_ids, new_block_ids, strict=True):
                table.extend(ids)

    def _make_save(
        self,
        req: Request,
        chunk_hash: str,
        parent_hash: str,
        index: int,
        start: int,
        end: int,
        block_ids: Sequence[list[int]],
        partial: bool,
    ) -> ChunkSave:
        positions = np.arange(start, end, dtype=np.int64)
        slots: dict[int, list[int]] = {}
        for group in self._save_groups:
            block_size = self._block_sizes[group]
            needed = (end - 1) // block_size + 1
            if len(block_ids[group]) < needed:
                raise RuntimeError(
                    f"request {req.request_id} holds {len(block_ids[group])} blocks "
                    f"in KV cache group {group}, tokens up to {end} need {needed}"
                )
            blocks = np.asarray(block_ids[group], dtype=np.int64)
            group_slots = blocks[positions // block_size] * block_size
            slots[group] = (group_slots + positions % block_size).tolist()
        return ChunkSave(
            chunk_hash=chunk_hash,
            parent_hash=parent_hash,
            index=index,
            start=start,
            num_tokens=end - start,
            slots=slots,
            partial=partial,
            num_prompt_tokens=int(req.num_prompt_tokens),
            request_id=req.request_id,
        )

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        state = self._requests.pop(request.request_id, None)
        if state is not None:
            self._write_manifest(state)
        return False, None  # the KV was copied at save time: free blocks now

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        # vLLM calls this instead of request_finished when HMA is on.
        return self.request_finished(request, [])

    def _write_manifest(self, state: _RequestState) -> None:
        req = state.request
        status = getattr(req, "status", None)
        record = {
            "request_id": req.request_id,
            "model": self._model,
            "arrival_time": getattr(req, "arrival_time", None),
            "finish_time": time.time(),
            "status": getattr(status, "name", str(status)),
            "num_prompt_tokens": int(req.num_prompt_tokens),
            "num_output_tokens": int(getattr(req, "num_output_tokens", 0)),
            "chunk_size": self._chunk_size,
            # In sequence order: chunk i covers tokens [i * chunk_size, ...).
            "chunks": [d.hex() for d in state.digests[: state.next_chunk]],
            "prompt_tail": (
                {"chunk_hash": state.tail[0], "num_tokens": state.tail[1]}
                if state.tail is not None
                else None
            ),
            "chunks_written": state.written,
            "chunks_reused": state.reused,
            "skipped": state.skip_reason,
            # Prompt + generated tokens; chunk i holds the KV of
            # token_ids[i * chunk_size : (i + 1) * chunk_size].
            "token_ids": [int(t) for t in req.all_token_ids],
        }
        try:
            with open(self._manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.exception("KVDumpConnector: cannot write %s", self._manifest_path)

    # ------------------------------------------------------------------
    # Worker side
    # ------------------------------------------------------------------

    def _init_worker(self, extra: dict[str, Any]) -> None:
        self._tp_rank, self._pp_rank = _parallel_ranks()
        self._layer_info = self._build_layer_info()
        groups = (
            self._kv_cache_config.kv_cache_groups
            if self._kv_cache_config is not None
            else []
        )
        # Layer -> its KV cache group, for the layers of dumped groups.
        save_groups = set(_dumped_groups(self._kv_cache_config))
        self._layer_group: dict[str, int] = {
            name: index
            for index, group in enumerate(groups)
            if index in save_groups
            for name in group.kv_cache_specs
        }
        self._step_meta_id: int | None = None
        self._step_saves: list[ChunkSave] = []
        self._pending: dict[str, tuple[torch.Tensor, Any]] = {}
        self._seen_ptrs: dict[tuple[int, int], str] = {}
        self._slot_cache: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._write_errors = 0
        self._closed = False
        self._queue: queue.Queue[_WriteJob | None] = queue.Queue(
            maxsize=max(1, int(extra.get("writer_queue_size", 4)))
        )
        self._writer = threading.Thread(
            target=self._writer_loop, name="kv-dump-writer", daemon=True
        )
        self._writer.start()
        atexit.register(self.shutdown)
        if self._kv_cache_dtype not in ("auto", "bfloat16", "float16", "half"):
            self._warn_once(
                "quantized",
                "kv_cache_dtype=%s: the raw quantized cache is saved, without the "
                "quantization scales.",
                self._kv_cache_dtype,
            )
        logger.info(
            "KVDumpConnector worker tp=%d pp=%d writes to %s",
            self._tp_rank,
            self._pp_rank,
            self._output_dir,
        )

    def _build_layer_info(self) -> dict[str, _LayerInfo]:
        info: dict[str, _LayerInfo] = {}
        if self._kv_cache_config is None:
            return info
        try:
            from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec
        except ImportError:  # pragma: no cover - other vLLM versions
            AttentionSpec = MLAAttentionSpec = ()  # type: ignore[assignment]
        for group in self._kv_cache_config.kv_cache_groups:
            for name, spec in group.kv_cache_specs.items():
                if MLAAttentionSpec and isinstance(spec, MLAAttentionSpec):
                    kind = "mla"
                elif AttentionSpec and isinstance(spec, AttentionSpec):
                    dense = (
                        getattr(spec, "num_head_slots", None) is None
                        and getattr(spec, "state_content_bytes", None) is None
                        and int(getattr(spec, "kv_quant_mode", 0)) in (0, 1)
                        and getattr(spec, "tokens_per_state", 1) == 1
                    )
                    kind = "kv" if dense else "packed"
                else:
                    kind = "skip"  # e.g. Mamba state, not a KV cache
                info[name] = _LayerInfo(
                    kind=kind,
                    head_size=int(getattr(spec, "head_size", 0) or 0),
                    head_size_v=int(getattr(spec, "head_size_v", 0) or 0),
                    num_kv_heads=int(getattr(spec, "num_kv_heads", 0) or 0),
                    dtype=_dtype_name(getattr(spec, "dtype", "")),
                    spec_class=type(spec).__name__,
                )
        return info

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        return  # never loads

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        if not self.has_connector_metadata():
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, KVDumpMetadata) or not meta.saves:
            return
        if id(meta) != self._step_meta_id:
            self._start_step(meta)
        if self._kv_cache_config is None:
            group = 0
        elif (group := self._layer_group.get(layer_name)) is None:
            # Not in a dumped group: sliding window under HMA, or a layer that
            # reads the KV cache of another layer. (Mamba layers never get here.)
            return
        if not isinstance(kv_layer, torch.Tensor) or kv_layer.dim() != 4:
            self._warn_once(
                "shape",
                "expected a [blocks, heads, tokens, channels] KV view, got %s; "
                "layer %s is not dumped.",
                getattr(kv_layer, "shape", type(kv_layer)),
                layer_name,
            )
            return
        info = self._layer_info.get(layer_name)
        if info is not None and info.kind == "skip":
            return
        # The same view twice within a group: a layer sharing another's KV.
        # (Under HMA one buffer holds a layer of every group, at other blocks.)
        owner = self._seen_ptrs.setdefault((kv_layer.data_ptr(), group), layer_name)
        if owner != layer_name:
            return
        slots = self._slots_on(kv_layer.device, group)
        tokens_per_block = kv_layer.shape[2]
        rows = kv_layer[slots // tokens_per_block, :, slots % tokens_per_block]
        self._pending[layer_name] = self._copy_to_host(rows)

    def _start_step(self, meta: KVDumpMetadata) -> None:
        self._step_meta_id = id(meta)
        self._step_saves = meta.saves
        self._pending = {}
        self._seen_ptrs = {}
        self._slot_cache = {}

    def _slots_on(self, device: torch.device, group: int) -> torch.Tensor:
        """Slots of all of this step's chunks in `group`'s blocks, on `device`."""
        slots = self._slot_cache.get((device, group))
        if slots is None:
            flat = np.concatenate(
                [np.asarray(s.slots[group], dtype=np.int64) for s in self._step_saves]
            )
            with gpu_sync_allowed():
                slots = torch.from_numpy(flat).to(device, non_blocking=True)
            self._slot_cache[(device, group)] = slots
        return slots

    @staticmethod
    def _copy_to_host(rows: torch.Tensor) -> tuple[torch.Tensor, Any]:
        if rows.device.type == "cuda":
            host = torch.empty(
                rows.shape, dtype=rows.dtype, device="cpu", pin_memory=True
            )
            host.copy_(rows, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            return host, event
        if rows.device.type == "cpu":
            return rows, None  # advanced indexing already made a copy
        with gpu_sync_allowed():
            return rows.to("cpu"), None

    def wait_for_save(self) -> None:
        saves, pending = self._step_saves, self._pending
        self._step_meta_id = None
        self._step_saves = []
        self._pending = {}
        self._seen_ptrs = {}
        self._slot_cache = {}
        if not saves:
            if self.has_connector_metadata():
                meta = self._get_connector_metadata()
                if isinstance(meta, KVDumpMetadata) and meta.saves:
                    self._warn_once(
                        "no_forward",
                        "a step with %d planned chunks ran no attention layer; "
                        "those chunks are not saved.",
                        len(meta.saves),
                    )
            return
        if not pending:
            self._warn_once("no_layers", "no KV layer was captured for a step.")
            return
        if self._closed:
            return
        # Wait for the device-to-host copies before returning: once this step
        # ends, vLLM may hand the source blocks to other requests.
        with gpu_sync_allowed():
            for _, event in pending.values():
                if event is not None:
                    event.synchronize()
        # Disk writes run in the background; put() blocks when the queue is
        # full, which throttles serving to the disk speed.
        self._queue.put(_WriteJob(saves=saves, layers=pending))

    def _writer_loop(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                self._write_job(job)
            except Exception:
                self._write_errors += 1
                logger.exception("KVDumpConnector: failed to write KV chunks")
            finally:
                self._queue.task_done()

    def _write_job(self, job: _WriteJob) -> None:
        layer_names = sorted(job.layers, key=_layer_sort_key)
        offset = 0
        for save in job.saves:
            rows_slice = slice(offset, offset + save.num_tokens)
            offset += save.num_tokens
            tensors: dict[str, torch.Tensor] = {}
            kinds: dict[str, str] = {}
            for name in layer_names:
                rows = job.layers[name][0][rows_slice]
                kinds[name] = self._add_layer_tensors(tensors, name, rows)
            path = chunk_path(
                self._output_dir, save.chunk_hash, self._tp_rank, self._pp_rank
            )
            metadata = self._chunk_metadata(save, layer_names, kinds)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.tmp-{os.getpid()}"
            save_file(tensors, tmp, metadata=metadata)
            os.replace(tmp, path)

    def _add_layer_tensors(
        self, tensors: dict[str, torch.Tensor], name: str, rows: torch.Tensor
    ) -> str:
        info = self._layer_info.get(name)
        if (
            info is not None
            and info.kind == "kv"
            and rows.shape[-1] == info.head_size + info.head_size_v
        ):
            tensors[f"{name}.key"] = rows[..., : info.head_size].contiguous()
            tensors[f"{name}.value"] = rows[..., info.head_size :].contiguous()
            return "kv"
        if info is not None and info.kind == "mla" and rows.shape[1] == 1:
            tensors[f"{name}.kv_latent"] = rows[:, 0].clone()
            return "mla"
        tensors[f"{name}.kv_packed"] = rows.clone()
        return "packed"

    def _chunk_metadata(
        self, save: ChunkSave, layer_names: list[str], kinds: dict[str, str]
    ) -> dict[str, str]:
        end = save.start + save.num_tokens
        prompt_tokens = max(0, min(end, save.num_prompt_tokens) - save.start)
        specs = {
            name: {
                "kind": kinds[name],
                "spec": info.spec_class,
                "num_kv_heads": info.num_kv_heads,
                "head_size": info.head_size,
                "head_size_v": info.head_size_v,
                "dtype": info.dtype,
            }
            for name in layer_names
            if (info := self._layer_info.get(name)) is not None
        }
        return {
            "format": FORMAT_NAME,
            "format_version": str(FORMAT_VERSION),
            "vllm_version": vllm.__version__,
            "model": self._model,
            "model_dtype": self._model_dtype,
            "kv_cache_dtype": self._kv_cache_dtype,
            "chunk_hash": save.chunk_hash,
            "parent_hash": save.parent_hash,
            "chunk_index": str(save.index),
            "start": str(save.start),
            "num_tokens": str(save.num_tokens),
            "chunk_size": str(self._chunk_size),
            "partial": "1" if save.partial else "0",
            "num_prompt_tokens_in_chunk": str(prompt_tokens),
            "keys": "post_rope",
            "tp_rank": str(self._tp_rank),
            "tp_size": str(self._tp_size),
            "pp_rank": str(self._pp_rank),
            "pp_size": str(self._pp_size),
            "layers": json.dumps(layer_names),
            "layer_specs": json.dumps(specs),
            "first_request_id": save.request_id,
            "created_unix": f"{time.time():.3f}",
        }

    def shutdown(self) -> None:
        if self.role != KVConnectorRole.WORKER or self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._writer.join(timeout=600)
        if self._write_errors:
            logger.error(
                "KVDumpConnector: %d write jobs failed, see the log above.",
                self._write_errors,
            )
