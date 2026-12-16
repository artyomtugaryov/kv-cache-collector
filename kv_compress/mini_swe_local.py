"""mini-SWE-agent on SWE-bench tasks without Docker, against a local vLLM server.

Started by scripts/run_mini_swe_agent.sh, which keeps mini-SWE-agent in its own
venv. For every task the repository is fetched at its base commit into
<output>/<instance_id>/repo and the agent's bash commands run there, on this
machine, with
  * a fresh venv of the task first on PATH, so `pip install` stays in the task;
  * HOME in the task directory, no stdin, git identity and pager variables set;
  * from the caller's environment only locale, proxy and certificate variables.
This is not a sandbox: the commands run as the current user.

The prompts are mini-SWE-agent's SWE-bench ones (config/benchmarks/swebench.yaml,
or swebench_backticks.yaml with --no-tools) with /testbed replaced by the checkout.

Output (--output; run again with the same --output to continue a run):
  run.json        arguments, model id and the agent config
  results.jsonl   per task: exit status, model calls, start and end (unix time,
                  the clock of arrival_time in the KV manifests)
  preds.json      SWE-bench predictions: the submitted patches
  <instance_id>/<instance_id>.traj.json   trajectory, saved after every step
  <instance_id>/patch.diff                `git diff` of the checkout at the end
  <instance_id>/repo, venv, home          checkout and environment (--cleanup
                                          deletes them)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import litellm
import yaml
from minisweagent import __version__ as MINI_SWE_AGENT_VERSION
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import LimitsExceeded
from minisweagent.models import get_model
from minisweagent.utils.serialize import recursive_merge

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "lite": "princeton-nlp/SWE-bench_Lite",
    "verified": "princeton-nlp/SWE-bench_Verified",
    "full": "princeton-nlp/SWE-bench",
}
# The only variables the agent's commands get from the caller's environment.
INHERITED_ENV = frozenset({
    "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "USER", "LOGNAME", "TMPDIR",
    "http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
    "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_TRUSTED_HOST",
})
INTERRUPTED = "Interrupted"
STOP = threading.Event()  # Ctrl-C: agents stop before their next model call
WRITE_LOCK = threading.Lock()  # results.jsonl and preds.json


def log(line: str, stream: Any = None) -> None:
    """One write per line, so lines of parallel tasks do not interleave."""
    stream = stream or sys.stdout
    stream.write(line + "\n")
    stream.flush()


# --- environment of the agent's commands -------------------------------------------


def run_bash(
    command: str, cwd: str, env: dict, timeout: int
) -> subprocess.CompletedProcess:
    """`bash -c command` without stdin; a timeout kills its whole process group."""
    process = subprocess.Popen(
        ["bash", "-c", command], cwd=cwd, env=env, text=True, encoding="utf-8",
        errors="replace", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
        stdout, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        stdout, _ = process.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=stdout) from None
    return subprocess.CompletedProcess(command, process.returncode, stdout)


class TaskEnvironment(LocalEnvironment):
    """mini-SWE-agent's LocalEnvironment with bash, no stdin and a clean environment."""

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        env = {k: v for k, v in os.environ.items() if k in INHERITED_ENV}
        env |= self.config.env
        cwd = cwd or self.config.cwd
        try:
            timeout = timeout or self.config.timeout
            done = run_bash(action.get("command", ""), cwd, env, timeout)
            output = {
                "output": done.stdout, "returncode": done.returncode, "exception_info": ""
            }
        except Exception as e:  # timeout, or bash did not start
            output = {
                "output": getattr(e, "output", None) or "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        # LocalEnvironment's, without the caller's environment variables.
        uname = platform.uname()._asdict()
        return recursive_merge(self.config.model_dump(), uname, kwargs)


class TaskAgent(DefaultAgent):
    """DefaultAgent that prints its commands and stops at the next step after Ctrl-C."""

    def __init__(self, *args: Any, label: str, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.label = label

    def query(self) -> dict:
        if STOP.is_set():
            extra = {"exit_status": INTERRUPTED, "submission": ""}
            raise LimitsExceeded({"role": "exit", "content": INTERRUPTED, "extra": extra})
        message = super().query()
        for action in message.get("extra", {}).get("actions", []):
            command = " ".join(action.get("command", "").split())
            log(f"{self.label} step {self.n_calls}: {command[:110]}")
        return message


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = os.environ | {"GIT_TERMINAL_PROMPT": "0"}  # fail instead of asking for a login
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                            text=True, timeout=1800, env=env)
    if check and result.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result


def checkout(repo: str, commit: str, target: Path) -> None:
    """Fetch `repo` (GitHub owner/name, URL or local path) at `commit` into target."""
    is_url = "://" in repo or Path(repo).is_absolute()
    target.mkdir(parents=True)
    git(target, "init", "-q")
    url = repo if is_url else f"https://github.com/{repo}"
    git(target, "remote", "add", "origin", url)
    # Only the base commit is needed. GitHub serves any commit to a shallow fetch;
    # if a server refuses, the whole history is fetched instead.
    shallow = git(target, "fetch", "-q", "--depth", "1", "origin", commit, check=False)
    if shallow.returncode:
        git(target, "fetch", "-q", "origin")
    git(target, "checkout", "-q", "--detach", commit)


def task_env(task_dir: Path, base: dict[str, str], pip_cache: Path) -> dict[str, str]:
    """Variables set for the agent's commands of the task in task_dir."""
    venv = task_dir / "venv"
    return {
        **base,  # PAGER, LESS, PIP_PROGRESS_BAR, ... of the mini-SWE-agent config
        "PATH": f"{venv / 'bin'}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
        "VIRTUAL_ENV": str(venv),
        "HOME": str(task_dir / "home"),
        "PIP_CACHE_DIR": str(pip_cache),
        "GIT_PAGER": "cat",
        "GIT_AUTHOR_NAME": "mini-swe-agent",
        "GIT_AUTHOR_EMAIL": "agent@localhost",
        "GIT_COMMITTER_NAME": "mini-swe-agent",
        "GIT_COMMITTER_EMAIL": "agent@localhost",
    }


# --- one task ------------------------------------------------------------------------


def run_task(
    instance: dict, label: str, config: dict, output: Path, cleanup: bool
) -> dict:
    """Run the agent on one task; returns its results.jsonl record."""
    iid = instance["instance_id"]
    task_dir = output / iid
    traj_path = task_dir / f"{iid}.traj.json"
    repo = task_dir / "repo"
    shutil.rmtree(task_dir, ignore_errors=True)  # leftovers of an interrupted run
    started = time.time()
    agent = None
    exit_status = submission = error = ""
    try:
        log(f"{label}: fetching {instance['repo']} at {instance['base_commit'][:12]}")
        checkout(instance["repo"], instance["base_commit"], repo)
        made = subprocess.run([sys.executable, "-m", "venv", str(task_dir / "venv")],
                              capture_output=True, text=True, timeout=600)
        if made.returncode:
            raise RuntimeError(f"python -m venv: {made.stderr.strip()}")
        (task_dir / "home").mkdir()
        env_config = config["environment"]
        environment = TaskEnvironment(
            cwd=str(repo), timeout=env_config["timeout"],
            env=task_env(task_dir, env_config.get("env", {}), output / ".pip-cache"),
        )
        agent = TaskAgent(get_model(config=config["model"]), environment, label=label,
                          **{**config["agent"], "output_path": traj_path})
        info = agent.run(task=instance["problem_statement"])
        exit_status = info.get("exit_status", "")
        submission = info.get("submission") or ""
    except Exception as e:  # recorded for this task, the run goes on
        # Ctrl-C also kills git and venv; such a task is redone by the next run.
        exit_status = INTERRUPTED if STOP.is_set() else type(e).__name__
        error = str(e)
        log(f"{label}: {exit_status}: {e}", sys.stderr)
    finished = time.time()

    if agent is not None:
        info = {"exit_status": exit_status, "submission": submission}
        agent.save(traj_path, {"info": info, "instance_id": iid})
    if (repo / ".git").exists():
        (task_dir / "patch.diff").write_text(git(repo, "diff", check=False).stdout)
    record = {
        "instance_id": iid,
        "exit_status": exit_status,
        "model_calls": agent.n_calls if agent is not None else 0,
        "started": round(started, 3),
        "finished": round(finished, 3),
        "submission_bytes": len(submission.encode()),
        "error": error,
    }
    with WRITE_LOCK:
        with (output / "results.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        preds_path = output / "preds.json"
        preds = json.loads(preds_path.read_text()) if preds_path.exists() else {}
        preds[iid] = {"model_name_or_path": config["model"]["model_name"],
                      "instance_id": iid, "model_patch": submission}
        preds_path.write_text(json.dumps(preds, indent=2))
    if cleanup:
        for name in ("repo", "venv", "home"):
            shutil.rmtree(task_dir / name, ignore_errors=True)
    duration = format_duration(finished - started)
    log(f"{label}: {exit_status} after {record['model_calls']} model calls, {duration}")
    return record


# --- run -----------------------------------------------------------------------------


def load_instances(subset: str, split: str) -> list[dict]:
    path = Path(subset)
    if path.suffix == ".jsonl":
        with path.open() as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.suffix == ".json":
        with path.open() as f:
            return json.load(f)
    from datasets import load_dataset  # slow to import, only needed here

    return list(load_dataset(DATASETS.get(subset, subset), split=split))


def bypass_proxy(base_url: str) -> None:
    """Reach the server directly even when http(s)_proxy is set (urllib and httpx)."""
    host = urllib.parse.urlsplit(base_url).hostname
    for name in ("no_proxy", "NO_PROXY"):
        hosts = [h for h in os.environ.get(name, "").split(",") if h]
        if host and host not in hosts:
            os.environ[name] = ",".join([*hosts, host])


def wait_for_model(base_url: str, wait: float) -> str:
    """Id of the first model served at base_url; waits up to `wait` seconds."""
    deadline = time.monotonic() + wait
    announced = False
    while True:
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=10) as response:
                return json.load(response)["data"][0]["id"]
        except (OSError, ValueError, KeyError, IndexError) as e:
            if time.monotonic() >= deadline:
                sys.exit(f"error: no model server at {base_url} ({e});"
                         " start one with scripts/serve.sh MODEL")
            if not announced:
                print(f"Waiting for the model server at {base_url} ...")
                announced = True
            time.sleep(5)


def build_config(args: argparse.Namespace, model_id: str) -> dict:
    name = "swebench_backticks.yaml" if args.no_tools else "swebench.yaml"
    config = yaml.safe_load((builtin_config_dir / "benchmarks" / name).read_text())
    agent = config["agent"]
    agent["instance_template"] = agent["instance_template"].replace("/testbed", "{{cwd}}")
    agent |= {"step_limit": args.step_limit, "cost_limit": 0}
    model = config["model"]
    model |= {"model_name": f"hosted_vllm/{model_id}", "cost_tracking": "ignore_errors"}
    model["model_kwargs"] = {**model.get("model_kwargs", {}), "api_base": args.base_url}
    if args.max_tokens > 0:
        model["model_kwargs"]["max_tokens"] = args.max_tokens
    if args.no_tools:
        model["model_class"] = "litellm_textbased"
    env = dict(config.get("environment", {}).get("env", {}))
    env.pop("BASH_ENV", None)  # sources the Docker image's /root/.bashrc
    config["environment"] = {"env": env, "timeout": args.command_timeout}
    return recursive_merge(config, *(get_config_from_spec(spec) for spec in args.config))


def finished_tasks(output: Path) -> set[str]:
    """Tasks of an earlier run in output, except interrupted ones and those that
    failed before the first model call (git, venv, server down): these are redone."""
    path = output / "results.jsonl"
    if not path.exists():
        return set()
    with path.open() as f:
        records = [json.loads(line) for line in f if line.strip()]
    return {
        r["instance_id"]
        for r in records
        if r["exit_status"] != INTERRUPTED and r["model_calls"] > 0
    }


def format_duration(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/run_mini_swe_agent.sh", description=__doc__.split("\n\n")[0]
    )
    add = parser.add_argument
    add("--base-url", default="http://127.0.0.1:8000/v1", help="default: %(default)s")
    add("--model", help="model id on the server (default: the one it serves)")
    add("--subset", default="lite", help="lite (default), verified, full, another "
        "Hugging Face dataset, or a .json/.jsonl file of instances with instance_id, "
        "repo, base_commit and problem_statement")
    add("--split", help="default: test for verified, dev otherwise")
    add("--filter", default="", metavar="REGEX", help="searched in instance_id")
    add("-n", "--num-tasks", type=int, default=3, metavar="N",
        help="first N matching tasks, 0 for all (default: %(default)s)")
    add("--step-limit", type=int, default=50, metavar="N",
        help="model calls per task (default: %(default)s)")
    add("--max-tokens", type=int, default=8192, metavar="N",
        help="tokens per model reply, 0 for no limit (default: %(default)s)")
    add("--command-timeout", type=int, default=60, metavar="SEC",
        help="per agent command (default: %(default)s)")
    add("-w", "--workers", type=int, default=1, metavar="N",
        help="tasks in parallel (default: %(default)s)")
    add("-o", "--output", type=Path, metavar="DIR",
        help="default: swe_runs/<time> in the repo; an earlier one continues that run")
    add("--no-tools", action="store_true",
        help="commands in ```mswea_bash_command blocks instead of tool calls")
    add("--cleanup", action="store_true", help="delete each task's checkout and venv")
    add("--wait", type=float, default=900, metavar="SEC",
        help="for the server to come up (default: %(default)s)")
    add("-c", "--config", action="append", default=[], metavar="KEY=VALUE",
        help="mini-SWE-agent config override or YAML file, repeatable, "
        "e.g. -c model.model_kwargs.temperature=0")
    args = parser.parse_args(argv)
    args.base_url = args.base_url.rstrip("/")
    if args.split is None:
        args.split = "test" if args.subset == "verified" else "dev"
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress lines also through a pipe
    bypass_proxy(args.base_url)
    os.environ.setdefault("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "3")  # default: 10
    litellm.suppress_debug_info = True

    instances = load_instances(args.subset, args.split)
    instances = [i for i in instances if re.search(args.filter, i["instance_id"])]
    if args.num_tasks > 0:
        instances = instances[: args.num_tasks]
    if not instances:
        sys.exit(f"error: no task of {args.subset}/{args.split} matches {args.filter!r}")
    served = wait_for_model(args.base_url, args.wait)
    model_id = args.model or served
    config = build_config(args, model_id)

    output = args.output or REPO_ROOT / "swe_runs" / time.strftime("%Y%m%d-%H%M%S")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    done = finished_tasks(output)
    todo = [i for i in instances if i["instance_id"] not in done]
    run_info = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": sys.argv[1:],
        "model": model_id,
        "mini_swe_agent_version": MINI_SWE_AGENT_VERSION,
        "tasks": [i["instance_id"] for i in todo],
        "config": config,
    }
    (output / "run.json").write_text(json.dumps(run_info, indent=2))
    skipped = len(instances) - len(todo)
    earlier = f" ({skipped} done earlier)" if skipped else ""
    print(f"Model {model_id} at {args.base_url}")
    print(f"Tasks to run: {len(todo)}{earlier}; output: {output}")

    started = time.time()
    records: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = set()
        for n, instance in enumerate(todo, 1):
            label = f"[{n}/{len(todo)}] {instance['instance_id']}"
            task = (instance, label, config, output, args.cleanup)
            futures.add(pool.submit(run_task, *task))
        try:
            for future in concurrent.futures.as_completed(futures):
                futures.discard(future)
                records.append(future.result())
        except KeyboardInterrupt:
            STOP.set()
            for future in futures:
                future.cancel()
            print("\nStopping after the current steps (Ctrl-C again to quit now) ...")
            try:
                for future in concurrent.futures.as_completed(futures):
                    if not future.cancelled():
                        records.append(future.result())
            except KeyboardInterrupt:
                os._exit(130)

    statuses = sorted(Counter(r["exit_status"] for r in records).items())
    summary = ", ".join(f"{status}: {n}" for status, n in statuses)
    duration = format_duration(time.time() - started)
    print(f"Done in {duration}: {summary or 'no tasks run'}")
    print(f"Trajectories, results.jsonl and preds.json: {output}")
    return 130 if STOP.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
