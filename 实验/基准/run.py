"""Re-run the comparison experiments in an isolated result directory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
BUNDLED = EXPERIMENTS.parent / "结果" / "基准"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New result folder (default: a temporary folder)")
    parser.add_argument("--trees-only", action="store_true", help="Only run the full-panel tree controls")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="urbanev-baselines-"))
    if out.exists() and any(out.iterdir()):
        parser.error(f"Use an empty directory for --out: {out}")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, URBANEV_WORK=str(out / "cache"), URBANEV_BASELINE_OUT=str(out),
               PYTHONPATH=os.pathsep.join([str(EXPERIMENTS), os.environ.get("PYTHONPATH", "")]))
    print(f"Results: {out}", flush=True)
    steps = [(HERE / "trees.py",)]
    if not args.trees_only:
        shutil.copy2(BUNDLED / "causal_source.json", out)
        steps.extend([(EXPERIMENTS / "tabular.py", "fit"), (HERE / "deep.py", "fit"),
                      (EXPERIMENTS / "tabular.py", "test"), (HERE / "deep.py", "test"),
                      (HERE / "evaluate.py",), (HERE / "causal.py",), (HERE / "verify.py",)])
    for step in steps:
        subprocess.run([sys.executable, "-u", *step], env=env, check=True)


if __name__ == "__main__":
    main()
