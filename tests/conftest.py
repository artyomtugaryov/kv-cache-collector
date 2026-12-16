from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_python(tmp_path: Path) -> Path:
    """PYTHON for scripts/serve*.sh: runs tests/fake_vllm_server.py as `vllm serve`."""
    path = tmp_path / "python"
    path.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "-m" && "$2" == "vllm.entrypoints.cli.main" ]]; then\n'
        f'  exec "{sys.executable}" "{REPO_ROOT}/tests/fake_vllm_server.py" "${{@:3}}"\n'
        "fi\n"
        f'exec "{sys.executable}" "$@"\n'
    )
    path.chmod(0o755)
    return path


@pytest.fixture
def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
