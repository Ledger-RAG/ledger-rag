"""The product benchmark (``evaluation.benchmarks.service``) for any registered model on GPUs.

One container per model serves everything on 127.0.0.1: the pinned LLM, the embedder and the
reranker (all vLLM, the reranker behind the ``compute/reranker.py`` proxy), with Qdrant in
process. Nothing is deployed or exposed. The benchmark runs in a second environment built from
the hash-pinned engine lockfile, so vLLM's dependencies never change the product's. Reports and
resumable progress go to ``ledger-data:/service/<run_id>-*``; ``timeout`` bounds the cost.

Print the plan and the cost ceiling without starting anything::

    uv run --group compute python -m compute.service_bench --dry-run --models qwen3.5-4b

Run (spends GPU credit)::

    ledgerctl modal -- run compute/service_bench.py --models qwen3.5-4b \
        --datasets t2-ragbench-finqa --limit 200
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import modal

from compute.reasoning import CUDA_IMAGE, HF_CACHE, PORT, VLLM_CACHE, VLLM_VERSION, vllm_argv
from compute.reasoning import _wait_ready as wait_ready

HERE = Path(__file__).resolve().parent
DATA = Path("/data")
ENGINE_PYTHON = "/opt/engine/bin/python"
EMBEDDING_MODEL = "Alibaba-NLP/gte-modernbert-base"
EMBEDDING_REVISION = "e7f32e3c00f91d699e8c43b53106206bcc72bb22"
EMBEDDING_DIMENSIONS = 768
RERANKER_KEY = "0.6b"
EMBED_PORT, RERANK_PORT, PROXY_PORT = 8003, 8001, 8002
# Shares of one GPU; vLLM sizes each server against what the earlier ones left free.
MEMORY_SHARE = {"llm": "0.65", "embedding": "0.10", "reranker": "0.15"}
STARTUP_SECONDS = 20 * 60
TIMEOUT_SECONDS = 60 * 60
CPU_CORES, MEMORY_GIB = 4, 32
# USD per second, https://modal.com/pricing on 2026-12-29 (list rates, before any credit).
GPU_RATES = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
    "H100!": 0.001192,
    "H200": 0.001386,
}
CPU_RATE, MEMORY_RATE = 0.0000131, 0.00000222


def ceiling_usd(gpu: str) -> float:
    """One container running until ``timeout``: the most one model can cost."""
    rate = GPU_RATES[gpu] + CPU_CORES * CPU_RATE + MEMORY_GIB * MEMORY_RATE
    return round(TIMEOUT_SECONDS * rate, 2)


def with_memory_share(argv: list[str], share: str) -> list[str]:
    out = list(argv)
    out[out.index("--gpu-memory-utilization") + 1] = share
    return out


def embedding_argv() -> list[str]:
    return [
        "vllm",
        "serve",
        EMBEDDING_MODEL,
        "--revision",
        EMBEDDING_REVISION,
        "--tokenizer-revision",
        EMBEDDING_REVISION,
        "--runner",
        "pooling",
        "--host",
        "127.0.0.1",
        "--port",
        str(EMBED_PORT),
        "--gpu-memory-utilization",
        MEMORY_SHARE["embedding"],
        "--disable-uvicorn-access-log",
    ]


def engine_env(spec: dict[str, Any], options: dict[str, Any], key: str) -> dict[str, str]:
    """Product settings for the loopback servers and the model's registry generation mode."""
    mode = spec["modes"][options.get("mode") or spec["default_mode"]]
    env = {
        "LEDGER_LLM_TEMPERATURE": str(mode["temperature"]),
        "LEDGER_LLM_MAX_TOKENS": str(mode["max_tokens"]),
        "LEDGER_LLM_EXTRA_BODY": json.dumps(mode["extra_body"]),
        "LEDGER_LLM_SEED": str(options["seed"]),
        "LEDGER_LLM_TOOL_MODE": (
            "native" if "--enable-auto-tool-choice" in spec["vllm_args"] else "prompted"
        ),
        "LEDGER_RERANKER_API_KEY": key,
        "LEDGER_EMBEDDING_SPACE_ID": f"vllm-{VLLM_VERSION}:{EMBEDDING_MODEL}@{EMBEDDING_REVISION}",
        "LEDGER_BENCHMARK_GIT_COMMIT": str(options.get("git_commit") or ""),
    }
    if mode.get("reasoning_effort"):
        env["LEDGER_LLM_REASONING_EFFORT"] = mode["reasoning_effort"]
    return env


def benchmark_argv(
    spec: dict[str, Any], dataset: str, setting: str, options: dict[str, Any], output: Path
) -> list[str]:
    argv = [
        "--dataset",
        dataset,
        "--setting",
        setting,
        "--data-root",
        str(DATA / "datasets"),
        "--llm-base-url",
        f"http://127.0.0.1:{PORT}/v1",
        "--llm-model",
        spec["served_name"],
        "--embedding-url",
        f"http://127.0.0.1:{EMBED_PORT}/v1",
        "--embedding-model",
        EMBEDDING_MODEL,
        "--embedding-dimensions",
        str(EMBEDDING_DIMENSIONS),
        "--reranker-url",
        f"http://127.0.0.1:{PROXY_PORT}",
        "--concurrency",
        str(options["concurrency"]),
        "--seed",
        str(options["seed"]),
        "--output",
        str(output),
    ]
    if options.get("limit"):
        argv += ["--limit", str(options["limit"])]
    if options.get("split"):
        argv += ["--split", options["split"]]
    if options.get("unseal_test"):
        argv.append("--unseal-test")
    if output.with_name(output.name + ".progress.jsonl").exists():
        argv.append("--resume")
    return argv


image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}")
    .add_local_file(HERE / "requirements" / "engine.txt", "/opt/engine.txt", copy=True)
    .run_commands(
        "python -m venv /opt/engine",
        f"{ENGINE_PYTHON} -m pip install --require-hashes -r /opt/engine.txt",
    )
    .env(
        {
            "HF_HOME": HF_CACHE,
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_CACHE_ROOT": VLLM_CACHE,
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
    .add_local_file(HERE / "qwen3_reranker.jinja", "/opt/ledger/qwen3_reranker.jinja")
    .add_local_python_source("ledger_rag", "compute")
)
app = modal.App("ledger-service-benchmark", image=image)
hf_volume = modal.Volume.from_name("ledger-llm-hf-cache", create_if_missing=True)
vllm_volume = modal.Volume.from_name("ledger-llm-vllm-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("ledger-data", create_if_missing=True)


def _serve_proxy(key: str) -> None:
    import uvicorn

    from compute.reranker import create_proxy

    config = uvicorn.Config(
        create_proxy(RERANKER_KEY, key), host="127.0.0.1", port=PROXY_PORT, access_log=False
    )
    threading.Thread(target=uvicorn.Server(config).run, daemon=True).start()


@app.function(
    gpu="L40S",
    volumes={HF_CACHE: hf_volume, VLLM_CACHE: vllm_volume, str(DATA): data_volume},
    timeout=TIMEOUT_SECONDS,
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    retries=0,
)
def run(spec: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    from compute.reranker import vllm_command

    started = time.time()
    servers = [
        (with_memory_share(vllm_argv(spec), MEMORY_SHARE["llm"]), PORT),
        (embedding_argv(), EMBED_PORT),
        (with_memory_share(vllm_command(RERANKER_KEY), MEMORY_SHARE["reranker"]), RERANK_PORT),
    ]
    key = secrets.token_urlsafe(32)  # Loopback only; the reranker settings require one.
    processes: list[subprocess.Popen[bytes]] = []
    results: list[dict[str, Any]] = []
    try:
        for argv, port in servers:  # One at a time: vLLM measures free memory at startup.
            processes.append(subprocess.Popen(argv))
            wait_ready(processes[-1], started + STARTUP_SECONDS, port)
        _serve_proxy(key)
        env = {**os.environ, **engine_env(spec, options, key), "PYTHONPATH": "/root"}
        for dataset in options["datasets"]:
            for setting in options["settings"]:
                name = f"{options['run_id']}-{spec['id']}-{dataset}-{setting}.json"
                output = DATA / "service" / name
                argv = benchmark_argv(spec, dataset, setting, options, output)
                module = "ledger_rag.evaluation.benchmarks.service"
                code = subprocess.run([ENGINE_PYTHON, "-m", module, *argv], env=env).returncode
                data_volume.commit()
                result: dict[str, Any] = {"report": name, "exit_code": code}
                if output.exists():
                    result["aggregate"] = json.loads(output.read_text())
                results.append(result)
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
    return {"model": spec["id"], "seconds": round(time.time() - started, 1), "runs": results}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plan the service benchmark")
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--models", default="qwen3.5-4b")
    parser.add_argument("--datasets", default="t2-ragbench-finqa")
    parser.add_argument("--settings", default="oracle,retrieved")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--split", default="")
    parser.add_argument("--unseal-test", action="store_true")
    return parser


def plan(
    models: str, datasets: str, settings: str, limit: int, split: str, unseal_test: bool
) -> tuple[list[Any], dict[str, Any]]:
    """Validated model specs and options; raises before anything could be started."""
    from ledger_rag.evaluation.benchmarks import service
    from ledger_rag.evaluation.models import load

    def names(value: str) -> list[str]:
        return [part.strip() for part in value.split(",") if part.strip()]

    specs = [load(model) for model in names(models)]
    if hosted := [spec.id for spec in specs if spec.kind != "vllm"]:
        raise ValueError(f"hosted models run locally, not on Modal: {', '.join(hosted)}")
    chosen, kinds = names(datasets), names(settings)
    if not specs or not chosen or set(chosen) - set(service.DATASETS):
        raise ValueError(f"choose models and datasets from: {', '.join(service.DATASETS)}")
    if not kinds or set(kinds) - {"oracle", "retrieved"}:
        raise ValueError("settings are oracle and retrieved")
    if split == "test" and not unseal_test:
        raise ValueError("the test split is sealed; pass --unseal-test with a frozen config")
    for dataset in chosen:  # The benchmark's own rules for splits, before paying for a GPU.
        argv = ["--dataset", dataset, "--output", "unused.json"]
        argv += ["--split", split] if split else []
        try:
            service.parse_args(argv + (["--unseal-test"] if unseal_test else []))
        except SystemExit:
            raise ValueError(f"{dataset} has no split {split!r}") from None
    options = {
        "datasets": chosen,
        "settings": kinds,
        "limit": limit or None,
        "split": split or None,
        "unseal_test": unseal_test,
        "concurrency": 8,
        "seed": 13,
    }
    return specs, options


def describe(specs: list[Any], options: dict[str, Any]) -> str:
    lines = [
        f"datasets={','.join(options['datasets'])} settings={','.join(options['settings'])} "
        f"limit={options['limit'] or 'all'} split={options['split'] or 'default'}",
        f"servers per container: LLM, {EMBEDDING_MODEL}, Qwen3-Reranker-{RERANKER_KEY}",
    ]
    lines += [
        f"{spec.id}: 1 x {spec.gpu}, timeout {TIMEOUT_SECONDS // 60} min, "
        f"at most ${ceiling_usd(spec.gpu):.2f}"
        for spec in specs
    ]
    total = sum(ceiling_usd(spec.gpu) for spec in specs)
    lines.append(f"cost ceiling: ${total:.2f} ({len(specs)} container(s), no retries)")
    return "\n".join(lines)


@app.local_entrypoint()
def main(
    models: str = "qwen3.5-4b",
    datasets: str = "t2-ragbench-finqa",
    settings: str = "oracle,retrieved",
    limit: int = 0,
    split: str = "",
    unseal_test: bool = False,
    run_id: str = "",
    output: str = "",
) -> None:
    from ledger_rag.evaluation.benchmarks.reasoning import git_commit

    specs, options = plan(models, datasets, settings, limit, split, unseal_test)
    print(describe(specs, options))
    options |= {"run_id": run_id or uuid.uuid4().hex, "git_commit": git_commit()}
    print(f"run id {options['run_id']} (pass --run-id to resume)")
    calls = [run.with_options(gpu=spec.gpu).spawn(spec.manifest(), options) for spec in specs]
    results = []
    failed = False
    for spec, call in zip(specs, calls, strict=True):
        try:
            results.append(call.get())
        except Exception as exc:  # One model failing must not discard the others.
            results.append({"model": spec.id, "error": type(exc).__name__})
    for result in results:
        codes = [item["exit_code"] for item in result.get("runs", [])]
        failed = failed or "error" in result or any(codes)
        print(f"{result['model']}: {result.get('error') or f'exit codes {codes}'}")
    if output:
        Path(output).write_text(json.dumps(results, indent=2) + "\n")
    if failed:
        raise SystemExit(1)


def dry_run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        specs, options = plan(
            args.models, args.datasets, args.settings, args.limit, args.split, args.unseal_test
        )
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(describe(specs, options))
    return 0


if __name__ == "__main__":
    raise SystemExit(dry_run())
