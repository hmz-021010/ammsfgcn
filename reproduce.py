"""Run the selected main experiments using the bundled configurations."""

import argparse
import csv
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

from experiment_presets import DATASETS, LABELRATES, MAIN_EXPERIMENTS


ROOT = Path(__file__).resolve().parent
SUMMARY_FIELDS = ("dataset", "labelrate", "seed_override", "epoch", "accuracy", "macro_f1", "status", "log")
METRICS = re.compile(r"^epoch:(\d+)\s+acc_max:\s+(\d+\.\d+)\s+f1_max:\s+(\d+\.\d+)$")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dataset", nargs="+", type=str.lower, choices=DATASETS, default=list(DATASETS))
    parser.add_argument("-l", "--labelrate", nargs="+", type=int, choices=LABELRATES, default=LABELRATES)
    parser.add_argument("--gpu", help="CUDA device index or cpu")
    parser.add_argument("--seed", type=int, help="Override the seed in each selected config")
    parser.add_argument("--epochs", type=int, help="Override the epoch count for a smoke run")
    parser.add_argument("--output", type=Path, help="New output directory for logs and summary.csv")
    parser.add_argument("--dry-run", action="store_true", help="Print the training commands")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    return args


def training_command(dataset, rate, args):
    command = [sys.executable, "-u", str(ROOT / "main.py"), "-d", DATASETS[dataset], "-l", str(rate)]
    command.extend(shlex.split(MAIN_EXPERIMENTS[dataset, rate]))
    for flag, value in (("--gpu", args.gpu), ("--seed", args.seed), ("--epochs", args.epochs)):
        if value is not None:
            command.extend((flag, str(value)))
    return command


def command_text(command):
    if os.name == "nt":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def output_directory(path):
    if path is not None:
        path.mkdir(parents=True, exist_ok=False)
        return path.resolve()
    root = ROOT / "results"
    root.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="main-", dir=root))


def run_case(command, log_path):
    with log_path.open("w", encoding="utf-8") as log:
        log.write(command_text(command) + "\n\n")
        log.flush()
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    last_line = log_path.read_text(encoding="utf-8", errors="replace").rstrip().splitlines()[-1]
    metrics = METRICS.fullmatch(last_line)
    if result.returncode == 0 and metrics:
        return (*metrics.groups(), "ok")
    return ("", "", "", "failed")


def main():
    args = parse_args()
    cases = [
        (dataset, rate, training_command(dataset, rate, args))
        for dataset in dict.fromkeys(args.dataset)
        for rate in dict.fromkeys(args.labelrate)
    ]
    if args.dry_run:
        for _, _, command in cases:
            print(command_text(command))
        return 0

    output = output_directory(args.output)
    failed = 0
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as summary:
        writer = csv.writer(summary)
        writer.writerow(SUMMARY_FIELDS)
        for dataset, rate, command in cases:
            log = output / f"{dataset}-{rate}.log"
            epoch, accuracy, f1, status = run_case(command, log)
            writer.writerow((DATASETS[dataset], rate, args.seed, epoch, accuracy, f1, status, log.name))
            summary.flush()
            print(f"{DATASETS[dataset]} {rate} | {status} | {log}", flush=True)
            failed += status == "failed"
    print(f"Summary written to {output / 'summary.csv'}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
