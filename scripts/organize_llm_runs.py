"""Copy legacy flat fold runs into one organized, validated session directory."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.llm_sessions import (
    aggregate_session,
    read_json,
    unique_run_name,
    write_session_state,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path, help="Existing fold run directories")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "output" / "llm-experiments",
    )
    parser.add_argument("--name", help="Optional parent session folder name")
    args = parser.parse_args()

    sources = [path.resolve() for path in args.runs]
    manifests = [read_json(path / "manifest.json") for path in sources]
    models = {manifest["config"]["model"] for manifest in manifests}
    if len(models) != 1:
        raise ValueError(f"All runs must use one model: {sorted(models)}")
    model = str(next(iter(models)))
    folds = {int(manifest["config"]["fold"]) for manifest in manifests}
    mode = "full" if folds == {0, 1, 2, 3} else "independent"
    if mode == "independent" and len(folds) != 1:
        raise ValueError(
            "Legacy organization accepts either all folds 0-3 or exactly one fold"
        )
    prefix = (
        f"full_run_{model}"
        if mode == "full"
        else f"independent_fold_{next(iter(folds))}_{model}"
    )
    session_name = args.name or unique_run_name(args.output_root, prefix)
    session_dir = args.output_root / session_name
    if session_dir.exists():
        raise FileExistsError(f"Output session already exists: {session_dir}")
    session_dir.mkdir(parents=True)
    write_session_state(
        session_dir,
        mode=mode,
        model=model,
        status="organizing",
        folds=sorted(folds),
    )

    copied: list[Path] = []
    provenance: list[dict[str, object]] = []
    try:
        for source, manifest in sorted(
            zip(sources, manifests), key=lambda item: int(item[1]["config"]["fold"])
        ):
            fold = int(manifest["config"]["fold"])
            destination = session_dir / f"fold_{fold}"
            shutil.copytree(source, destination)
            copied.append(destination)
            provenance.append(
                {
                    "fold": fold,
                    "source_directory": str(source),
                    "source_run_id": manifest["run_id"],
                    "copied_directory": destination.relative_to(session_dir).as_posix(),
                }
            )

        summary = aggregate_session(
            session_dir,
            copied,
            mode=mode,
            model=model,
        )
    except Exception:
        write_session_state(
            session_dir,
            mode=mode,
            model=model,
            status="failed",
            folds=sorted(folds),
            completed_folds=[int(path.name.removeprefix("fold_")) for path in copied],
        )
        raise
    (session_dir / "legacy-source-map.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"session": str(session_dir), "status": summary["status"]}, indent=2))


if __name__ == "__main__":
    main()
