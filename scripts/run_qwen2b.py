"""Convenient cross-platform launcher for frozen local Ollama LLM/RAG runs."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.llm_sessions import aggregate_session, unique_run_name, write_session_state


EXPERIMENT_SCRIPT = ROOT / "scripts" / "run_llm_experiments.py"
OUTPUT_ROOT = ROOT / "output" / "llm-experiments"
DEFAULT_MODEL = "qwen3.5:2b"


def find_ollama() -> str:
    executable = shutil.which("ollama")
    if executable:
        return executable

    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe",
        Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        Path("/usr/local/bin/ollama"),
        Path("/opt/homebrew/bin/ollama"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "Ollama was not found. Install/start Ollama, then rerun this launcher."
    )


def ensure_model(ollama: str, model: str) -> None:
    available = subprocess.run(
        [ollama, "show", model],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if available.returncode == 0:
        print(f"Using installed Ollama model: {model}", flush=True)
        return

    print(f"Model {model} is not available; downloading it now...", flush=True)
    pulled = subprocess.run([ollama, "pull", model], cwd=ROOT, check=False)
    if pulled.returncode:
        raise RuntimeError(
            "Ollama could not pull the model. Confirm the Ollama app/server is "
            "running and that the machine has network access."
        )


def display_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the same frozen local Ollama model with and without training-only RAG. "
            "No model training or fine-tuning is performed."
        )
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("smoke", "full"),
        default="full",
        help="smoke runs 8 clean cases on fold 0; full runs all variants on folds 0-3",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--rag-k", type=int, default=3)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the commands without checking Ollama or running inference",
    )
    parser.add_argument(
        "--strict-full",
        action="store_true",
        help="also stop a full run when any individual prediction falls back",
    )
    args = parser.parse_args()

    folds = tuple((0,)) if args.mode == "smoke" else tuple(range(4))
    if args.mode == "full":
        session_name = unique_run_name(OUTPUT_ROOT, f"full_run_{args.model}")
        session_dir = OUTPUT_ROOT / session_name
        run_names = {fold: f"fold_{fold}" for fold in folds}
        run_roots = {fold: session_dir for fold in folds}
    else:
        session_name = unique_run_name(
            OUTPUT_ROOT, f"smoke_fold_0_{args.model}"
        )
        session_dir = OUTPUT_ROOT / session_name
        run_names = {0: session_name}
        run_roots = {0: OUTPUT_ROOT}

    commands: list[list[str]] = []
    for fold in folds:
        command = [
            sys.executable,
            str(EXPERIMENT_SCRIPT),
            "--model",
            args.model,
            "--fold",
            str(fold),
            "--rag-k",
            str(args.rag_k),
            "--num-ctx",
            str(args.num_ctx),
            "--num-predict",
            str(args.num_predict),
            "--timeout-seconds",
            str(args.timeout_seconds),
            "--output",
            str(run_roots[fold]),
            "--run-id",
            run_names[fold],
        ]
        if args.mode == "full":
            command.extend(("--session-id", session_name))
        if args.mode == "smoke":
            command.extend(("--limit", "8", "--strict"))
        elif args.strict_full:
            command.append("--strict")
        commands.append(command)

    expected_calls = 16 if args.mode == "smoke" else 768
    print(
        f"Local LLM launcher: mode={args.mode}, model={args.model}, "
        f"folds={len(commands)}, expected_llm_calls={expected_calls}",
        flush=True,
    )
    print(f"Organized output: {session_dir}", flush=True)
    if args.dry_run:
        for command in commands:
            print(display_command(command))
        return 0

    ollama = find_ollama()
    ensure_model(ollama, args.model)
    completed_folds: list[int] = []
    if args.mode == "full":
        session_dir.mkdir(parents=True)
        write_session_state(
            session_dir,
            mode="full",
            model=args.model,
            status="running",
            folds=folds,
        )
    for index, command in enumerate(commands, start=1):
        fold = int(command[command.index("--fold") + 1])
        print(f"\nRunning fold {fold} ({index}/{len(commands)})...", flush=True)
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode:
            if args.mode == "full":
                write_session_state(
                    session_dir,
                    mode="full",
                    model=args.model,
                    status="failed",
                    folds=folds,
                    completed_folds=completed_folds,
                    failed_fold=fold,
                )
            print(
                f"Run stopped because fold {fold} failed. Partial results remain in "
                f"{session_dir}",
                file=sys.stderr,
            )
            return completed.returncode
        completed_folds.append(fold)
        if args.mode == "full":
            write_session_state(
                session_dir,
                mode="full",
                model=args.model,
                status="running",
                folds=folds,
                completed_folds=completed_folds,
            )

    if args.mode == "full":
        aggregate_session(
            session_dir,
            [session_dir / run_names[fold] for fold in folds],
            mode="full",
            model=args.model,
        )

    print(
        f"\nAll requested runs completed: {session_dir}",
        flush=True,
    )
    if args.mode == "full":
        print(f"Combined summary: {session_dir / 'aggregate-summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
