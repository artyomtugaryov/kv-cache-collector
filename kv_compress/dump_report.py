"""Summarize a KV dump directory written by kv_compress.vllm_kv_dump.

    python -m kv_compress.dump_report kv_cache
    python -m kv_compress.dump_report kv_cache --newer kv_cache/.smoke-start --expect-reuse

Only the standard library is used, so it runs without torch or vLLM.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path


def read_safetensors_header(path: Path) -> dict:
    """Header of a safetensors file: tensor dtypes/shapes and `__metadata__`."""
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(size))


def _files(pattern_root: Path, pattern: str, newer_than: float | None) -> set[Path]:
    return {
        path
        for path in pattern_root.glob(pattern)
        if newer_than is None or path.stat().st_mtime > newer_than
    }


def report_dump(
    kv_dir: Path,
    chunk_files: Iterable[Path],
    manifests: Iterable[Path],
    expect_reuse: bool = False,
) -> bool:
    """Print what was dumped; False if nothing was, or reuse was expected but absent."""
    chunk_files = sorted(chunk_files)
    print(f"chunk files: {len(chunk_files)} in {kv_dir / 'chunks'}")
    if not chunk_files:
        print("FAIL: no KV chunks were written")
        return False
    total = sum(path.stat().st_size for path in chunk_files)
    print(f"bytes: {total / 2**20:.1f} MiB")
    sample = chunk_files[0]
    header = read_safetensors_header(sample)
    meta = header.pop("__metadata__", {})
    print(f"sample {sample.name}:")
    for key in ("model", "chunk_index", "start", "num_tokens", "partial",
                "kv_cache_dtype", "tp_rank", "keys"):
        print(f"  {key} = {meta.get(key)}")
    for name in list(header)[:3]:
        print(f"  tensor {name}: {header[name]['dtype']} {header[name]['shape']}")
    print(f"  ... {len(header)} tensors in total")

    records = [
        json.loads(line)
        for path in sorted(manifests)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    for record in records:
        print(
            f"request {record['request_id']}: prompt={record['num_prompt_tokens']} "
            f"chunks={len(record['chunks'])} written={record['chunks_written']} "
            f"reused={record['chunks_reused']}"
        )
    if expect_reuse:
        if len(records) < 2:
            print("FAIL: expected at least 2 records in the request manifest")
            return False
        if not any(record["chunks_reused"] > 0 for record in records):
            print("FAIL: the shared prefix was written twice")
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kv_dir", type=Path)
    parser.add_argument(
        "--newer",
        type=Path,
        help="count only files modified after this file",
    )
    parser.add_argument(
        "--expect-reuse",
        action="store_true",
        help="fail unless >= 2 requests were recorded and one reused chunks",
    )
    args = parser.parse_args(argv)
    newer_than = args.newer.stat().st_mtime if args.newer else None
    chunks = _files(args.kv_dir / "chunks", "*/*.safetensors", newer_than)
    manifests = _files(args.kv_dir / "requests", "*.jsonl", newer_than)
    ok = report_dump(args.kv_dir, chunks, manifests, args.expect_reuse)
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
