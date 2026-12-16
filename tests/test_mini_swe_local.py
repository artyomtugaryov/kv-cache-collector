"""scripts/run_mini_swe_agent.sh end to end on CPU.

The model is tests/fake_vllm_server.py (a scripted agent that fixes calc.py)
started by scripts/serve.sh, the task a local git repository. Needs the agent
venv, .venv-agent or AGENT_VENV: `scripts/run_mini_swe_agent.sh --help` creates
it. Skipped without it.

    python -m pytest tests/test_mini_swe_local.py -q
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_VENV = Path(os.environ.get("AGENT_VENV", REPO_ROOT / ".venv-agent"))
pytestmark = pytest.mark.skipif(
    not (AGENT_VENV / "requirements-agent.txt").exists(),
    reason=f"no agent venv in {AGENT_VENV}: run scripts/run_mini_swe_agent.sh --help",
)
FIX = "+    return a + b"


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_agent(*args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_mini_swe_agent.sh"), *args],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "AGENT_VENV": str(AGENT_VENV), **env},
    )


@pytest.fixture
def upstream(tmp_path: Path) -> tuple[Path, str]:
    """A repository with a bug in calc.py, and its commit."""
    repo = tmp_path / "upstream"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    for args in (["init", "-q"], ["add", "calc.py"],
                 ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True)
    return repo, head.stdout.strip()


@pytest.fixture
def server(tmp_path, fake_python, free_port):
    """scripts/serve.sh with the fake vLLM: (base URL, KV dir, request log)."""
    kv_dir, request_log = tmp_path / "kv", tmp_path / "requests.jsonl"
    with (tmp_path / "server.log").open("w") as server_log:
        process = subprocess.Popen(
            ["bash", str(REPO_ROOT / "scripts" / "serve.sh"), "fake/qwen3-model",
             "--host", "127.0.0.1", "--port", str(free_port), "--kv-dir", str(kv_dir),
             "--chunk-size", "32"],
            env={**os.environ, "PYTHON": str(fake_python),
                 "FAKE_REQUEST_LOG": str(request_log)},
            stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    base = f"http://127.0.0.1:{free_port}"
    deadline = time.monotonic() + 300
    while True:
        try:
            urllib.request.urlopen(f"{base}/health", timeout=5).close()
            break
        except OSError:
            assert process.poll() is None, (tmp_path / "server.log").read_text()
            assert time.monotonic() < deadline, "the fake server did not start"
            time.sleep(0.5)
    yield f"{base}/v1", kv_dir, request_log
    os.killpg(process.pid, signal.SIGTERM)
    process.wait(timeout=60)


@pytest.mark.parametrize("mode", ["tools", "text"])
def test_agent_solves_task_and_server_dumps_its_kv(tmp_path, server, upstream, mode):
    base_url, kv_dir, request_log = server
    repo, commit = upstream
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps({"instance_id": "local__calc-1", "repo": str(repo),
                                 "base_commit": commit,
                                 "problem_statement": "add(2, 3) returns -1"}) + "\n")
    out = tmp_path / "out"
    args = ["--base-url", base_url, "--subset", str(tasks), "-o", str(out)]
    run = run_agent(*args, *(["--no-tools"] if mode == "text" else []), FAKE_SECRET="s3")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "local__calc-1: Submitted after 3 model calls" in run.stdout

    [record] = read_jsonl(out / "results.jsonl")
    assert record["exit_status"] == "Submitted" and record["model_calls"] == 3
    assert record["started"] <= record["finished"]
    task = out / "local__calc-1"
    assert FIX in (task / "patch.diff").read_text()
    preds = json.loads((out / "preds.json").read_text())
    assert FIX in preds["local__calc-1"]["model_patch"]
    assert preds["local__calc-1"]["model_name_or_path"] == "hosted_vllm/fake/qwen3-model"

    traj = json.loads((task / "local__calc-1.traj.json").read_text())
    assert traj["info"]["exit_status"] == "Submitted"
    assert FIX in traj["info"]["submission"]
    env_type = traj["info"]["config"]["environment_type"]
    assert env_type == "kv_compress.mini_swe_local.TaskEnvironment"
    messages = traj["messages"]
    prompt = messages[1]["content"]  # /testbed of the SWE-bench prompt -> checkout
    assert f"files in {task / 'repo'} (this is the working directory" in prompt
    first_output = messages[3]["content"]  # of `command -v python; echo HOME, TOKEN`
    assert f"{task / 'venv' / 'bin' / 'python'}\n" in first_output
    assert f"HOME={task / 'home'}\n" in first_output
    assert "TOKEN=unset" in first_output  # the caller's variables stay out

    requests = [r["body"] for r in read_jsonl(request_log)]
    assert len(requests) == 3
    assert {r["model"] for r in requests} == {"fake/qwen3-model"}
    assert all(("tools" in r) == (mode == "tools") for r in requests)
    manifests = [r for f in sorted((kv_dir / "requests").glob("*.jsonl"))
                 for r in read_jsonl(f)]
    assert len(manifests) == 3
    assert all(m["prompt_tail"] is None for m in manifests)  # serve.sh: --no-prompt-tail
    # Every step re-sends the history: its chunks are on disk already.
    assert manifests[1]["chunks_reused"] == len(manifests[0]["chunks"]) > 0
    assert manifests[2]["chunks_reused"] == len(manifests[1]["chunks"])


def test_agent_records_failures_cleans_up_and_resumes(tmp_path, server, upstream):
    base_url, _, _ = server
    repo, commit = upstream
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps(task) + "\n" for task in [
        {"instance_id": "local__calc-1", "repo": str(repo), "base_commit": commit,
         "problem_statement": "add(2, 3) returns -1"},
        {"instance_id": "local__gone-1", "repo": str(tmp_path / "gone"),
         "base_commit": commit, "problem_statement": "no repository"},
    ]))
    out = tmp_path / "out"
    args = ["--base-url", base_url, "--subset", str(tasks), "-n", "0", "-w", "2",
            "--cleanup", "-o", str(out)]
    first = run_agent(*args)
    assert first.returncode == 0, first.stdout + first.stderr
    records = read_jsonl(out / "results.jsonl")
    statuses = {r["instance_id"]: r["exit_status"] for r in records}
    assert statuses == {"local__calc-1": "Submitted", "local__gone-1": "RuntimeError"}
    assert FIX in (out / "local__calc-1" / "patch.diff").read_text()
    assert not (out / "local__calc-1" / "repo").exists()  # --cleanup
    assert not (out / "local__calc-1" / "venv").exists()

    # Again with the same output: the task that never reached the model is redone.
    again = run_agent(*args)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "Tasks to run: 1 (1 done earlier)" in again.stdout
    assert [r["instance_id"] for r in read_jsonl(out / "results.jsonl")][2:] == [
        "local__gone-1"
    ]
