import argparse
import fcntl
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from sysconfig import get_path

sys.dont_write_bytecode = True

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from data import CLASSES, ROOT, SEEDS, TEST_SEED, TRAIN_SEED, select_split

PROFILES = {
    "full": dict(train_size=25_010, test_size=1_000_000, steps=50_000, batch=4096, ghost=1024),
    "quick": dict(train_size=1024, test_size=2048, steps=300, batch=128, ghost=32),
}


def arguments():
    parser = argparse.ArgumentParser(description="Compare TabNet and QSVC over five paired poker runs.")
    parser.add_argument("--profile", choices=PROFILES, help="Default: full official split and paper training budget")
    parser.add_argument("--name", help="Output folder name, defaults to a UTC timestamp")
    parser.add_argument("--resume", metavar="NAME", help="Continue an existing run with its saved settings")
    parser.add_argument("--train-size", type=int, help="Override the number of training hands for both models")
    parser.add_argument("--test-size", type=int, help="Override the number of shared test hands")
    parser.add_argument("--steps", type=int, help="Override the number of TabNet updates per seed")
    parser.add_argument("--device", choices=("gpu", "cpu"), help="Default: first visible NVIDIA GPU")
    parser.add_argument("--cpu-threads", type=int, help="TensorFlow intra-op threads (default: up to 24)")
    parser.add_argument("--q-jobs", type=int, help="Concurrent CPU SVM fits (default: up to 5)")
    parser.add_argument("--kernel-block", type=int, help="Quantum kernel rows per GPU block (default: 1024)")
    parser.add_argument("--shots", type=int, help="0 for exact fidelity (default), positive for small sampled runs")
    args = parser.parse_args()
    if args.resume and any(v is not None for k, v in vars(args).items() if k != "resume"):
        parser.error("Use --resume NAME by itself. Its settings come from Logs/NAME/settings.json.")
    for name in (args.name, args.resume):
        if name is not None and (not name or Path(name).name != name or name in (".", "..")):
            parser.error("Use a single folder name for --name or --resume.")
    for flag in ("train_size", "test_size", "steps", "cpu_threads", "q_jobs", "kernel_block"):
        if getattr(args, flag) is not None and getattr(args, flag) < 1:
            parser.error(f"--{flag.replace('_', '-')} must be positive")
    if args.shots is not None and args.shots < 0:
        parser.error("--shots must be nonnegative")
    return args


def settings(args):
    cpus = len(os.sched_getaffinity(0))
    profile = args.profile or "full"
    cfg = dict(PROFILES[profile], profile=profile, device=args.device or "gpu",
               cpu_threads=args.cpu_threads or min(24, cpus), q_jobs=min(args.q_jobs or cpus, len(SEEDS)),
               kernel_block=args.kernel_block or 1024, shots=args.shots or 0)
    for key in ("train_size", "test_size", "steps"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    cfg["batch"] = min(cfg["batch"], cfg["train_size"])
    cfg["ghost"] = math.gcd(cfg["batch"], cfg["ghost"])
    packages = ("numpy", "scipy", "tensorflow", "tf-keras", "qiskit", "qiskit-machine-learning",
                "scikit-learn", "matplotlib", "threadpoolctl")
    cfg.update(seeds=SEEDS, train_sample_seed=TRAIN_SEED, test_sample_seed=TEST_SEED,
               classes=CLASSES, python=platform.python_version(), platform=platform.platform(),
               available_cpu_threads=cpus, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
               packages={p: version(p) for p in packages})
    return cfg


def environment(logs, cfg):
    cache = logs / "cache"
    paths = {"XDG_CACHE_HOME": cache, "MPLCONFIGDIR": cache / "matplotlib", "KERAS_HOME": cache / "keras",
             "CUDA_CACHE_PATH": cache / "cuda", "TMPDIR": cache / "tmp"}
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TF_USE_LEGACY_KERAS="1",
               TF_CPP_MIN_LOG_LEVEL="2", TF_FORCE_GPU_ALLOW_GROWTH="true",
               TF_NUM_INTRAOP_THREADS=str(cfg["cpu_threads"]), TF_NUM_INTEROP_THREADS="2",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if cfg["device"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        nvidia = Path(get_path("purelib")) / "nvidia"
        libs = [str(p) for p in sorted(nvidia.glob("*/lib"))]
        if libs:
            if env.get("LD_LIBRARY_PATH"):
                libs.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
        compiler = nvidia / "cuda_nvcc"
        if (compiler / "bin" / "ptxas").is_file():
            env["PATH"] = str(compiler / "bin") + os.pathsep + env["PATH"]
    return env


def worker(script, logs, logfile, env, seed=None):
    command = [sys.executable, "-B", "-u", str(ROOT / "Experiments" / script), str(logs)]
    if seed is not None:
        command.append(str(seed))
    print(f"Running {script} | {logfile.name}", flush=True)
    with logfile.open("a", buffering=1) as out:
        out.write(f"\nStarted {datetime.now(timezone.utc).isoformat()}\n")
        out.flush()
        status = subprocess.run(command, cwd=logs, env=dict(env, PYTHONHASHSEED=str(seed or SEEDS[0])),
                                stdout=out, stderr=subprocess.STDOUT)
    if status.returncode:
        raise SystemExit(f"Worker stopped (exit {status.returncode}). See {logfile}")


def summarize(logs, results, cfg):
    from report import MODELS, make_results

    with np.load(logs / "splits.npz") as split:
        truth = split["truth"]
    weights = (np.array(cfg["population_test_counts"]) / np.array(cfg["test_counts"]))[truth]
    records = []
    for seed in SEEDS:
        for name in MODELS:
            with np.load(logs / f"{name}_{seed}.npz") as saved:
                pred = saved["prediction"]
                info = json.loads(saved["info"].item())
            if pred.shape != truth.shape or np.any(pred >= len(CLASSES)):
                raise ValueError(f"Invalid predictions for {name}, seed {seed}")
            accuracy = accuracy_score(truth, pred)
            record = dict(model=name, seed=seed, n_train=cfg["train_size"], n_test=len(truth), **info,
                          accuracy=float(accuracy), error_rate=float(1 - accuracy),
                          macro_f1=float(f1_score(truth, pred, labels=range(10), average="macro", zero_division=0)),
                          balanced_accuracy=float(balanced_accuracy_score(truth, pred)),
                          population_accuracy=float(accuracy_score(truth, pred, sample_weight=weights)),
                          confusion=confusion_matrix(truth, pred, labels=range(10)).tolist())
            records.append(record)
    tmp = logs / "runs.json.tmp"
    tmp.write_text(json.dumps(records, indent=2) + "\n")
    tmp.replace(logs / "runs.json")
    with tempfile.TemporaryDirectory(prefix=".building-", dir=results.parent) as tmpdir:
        staged = Path(tmpdir) / "graphs"
        make_results(records, staged)
        staged.rename(results)


def main():
    args = arguments()
    name = args.resume or args.name or f"{args.profile or 'full'}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    logs, results = ROOT / "Logs" / name, ROOT / "Results" / name
    results.parent.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if not (logs / "settings.json").is_file() or not (logs / "splits.npz").is_file():
            raise SystemExit(f"No initialized run at {logs}")
    else:
        cfg = settings(args)
        if logs.exists() or results.exists():
            raise SystemExit(f"Run '{name}' already exists. Use --resume {name} or a new name.")
        logs.mkdir(parents=True)
    with (logs / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Run '{name}' is already active.") from None
        if results.exists():
            expected = ("scores.png", "confusion.png", "class_recall.png", "runtime.png",
                        "runs.csv", "summary.csv", "class_recall.csv")
            if (logs / "runs.json").is_file() and all((results / f).is_file() for f in expected):
                print(f"Completed results: {results}")
                return
            if results.is_dir() and not any(results.iterdir()):
                results.rmdir()
            else:
                raise SystemExit(f"Incomplete files at {results}. Move that folder aside before resuming.")
        if args.resume:
            cfg = json.loads((logs / "settings.json").read_text())
        else:
            cfg.update(select_split(logs, cfg["train_size"], cfg["test_size"]))
            tmp = logs / "settings.json.tmp"
            tmp.write_text(json.dumps(cfg, indent=2) + "\n")
            tmp.replace(logs / "settings.json")
        print(f"{name} | {cfg['train_size']:,} train / {cfg['test_size']:,} test | logs: {logs}", flush=True)
        env = environment(logs, cfg)
        for seed in SEEDS:
            if not (logs / f"TabNet_{seed}.npz").is_file():
                worker("tabnet.py", logs, logs / f"TabNet_{seed}.log", env, seed)
        if not all((logs / f"QSVC_{s}.npz").is_file() for s in SEEDS):
            worker("quantum.py", logs, logs / "quantum.log", env)
        summarize(logs, results, cfg)
        print(f"Saved tables and graphs to {results}")


if __name__ == "__main__":
    main()
