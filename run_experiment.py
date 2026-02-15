from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the minimal Paper 1 frozen protocol pipeline."
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip figure generation (08_make_protocol_frozen_figures.py).",
    )
    return parser


def run_step(python_exec: str, script_path: Path, repo_root: Path, step_name: str) -> None:
    print(f"==> {step_name}")
    result = subprocess.run([python_exec, str(script_path)], cwd=repo_root, check=False)
    if result.returncode != 0:
        raise SystemExit(f"Step failed: {script_path}")


def main() -> None:
    args = build_parser().parse_args()

    this_file = Path(__file__).resolve()
    repro_dir = this_file.parent
    repo_root = this_file.parents[2]
    python_exec = sys.executable

    run_step(
        python_exec,
        repro_dir / "01_select_truth_subset_v1.py",
        repo_root,
        "Select truth subset (01)",
    )
    run_step(
        python_exec,
        repro_dir / "03_build_overlap_reference.py",
        repo_root,
        "Build overlap reference (03)",
    )
    run_step(
        python_exec,
        repro_dir / "07_protocol_frozen_experiment.py",
        repo_root,
        "Run frozen protocol experiment (07)",
    )
    if not args.skip_figures:
        run_step(
            python_exec,
            repro_dir / "08_make_protocol_frozen_figures.py",
            repo_root,
            "Build frozen protocol figures (08)",
        )

    print("")
    print("Pipeline completed.")
    print("Outputs: paper 1/results and paper 1/figures")


if __name__ == "__main__":
    main()
