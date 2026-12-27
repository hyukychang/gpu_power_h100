"""Download the H100 models into the Hugging Face cache, before any session.

    python scripts/download_models.py bridge                 # a group
    python scripts/download_models.py all --dry-run          # sizes and disk, no download
    python scripts/download_models.py gpt2 qwen2.5_7b        # single models
    python scripts/download_models.py all --check            # offline: what is complete

Only what transformers needs to build the model is fetched: top-level config,
tokenizer and weight files. Weights are safetensors when the repo has them (it
falls back to *.bin otherwise); `original/`, Mistral's `consolidated.*`, gguf,
onnx, tflite, flax and tf copies are skipped: each would be a second full copy.

The cache is $HF_HOME (default ~/.cache/huggingface). On a shared server with a
small home quota, point HF_HOME at a larger disk; workload.py and preflight.py
read the same variable. Already-downloaded files are not fetched again, so the
script can simply be re-run after a failure.

Gated models (Llama, Gemma, Mistral) need two things once per account: the
license accepted on the model's page, and a token on this host (`hf auth login`).
A gated model that fails is reported and skipped; the rest still download.

Prints one line per model and finishes with `<repo> <commit>` for each, which
is the revision every later run is pinned against.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, constants, snapshot_download

from catalog import resolve, spec

SKIP_PREFIXES = ("original/", "onnx/", "flax", "tf_", "coreml/", "openvino/")
SKIP_SUFFIXES = (".gguf", ".h5", ".msgpack", ".onnx", ".ot", ".pth", ".pt", ".tflite")
WEIGHT_SUFFIXES = (".safetensors", ".bin")


def wanted(files: list[str]) -> list[str]:
    """Top-level non-weight files plus one weight format, safetensors preferred."""
    top = [
        f for f in files
        if "/" not in f and not f.startswith(SKIP_PREFIXES) and not f.endswith(SKIP_SUFFIXES)
    ]
    weights = [f for f in top if f.endswith(".safetensors")]
    # Mistral ships its own consolidated.safetensors next to the HF shards.
    if any(not f.startswith("consolidated") for f in weights):
        weights = [f for f in weights if not f.startswith("consolidated")]
    if not weights:
        weights = [f for f in top if f.endswith(".bin") and "training_args" not in f]
    return [f for f in top if not f.endswith(WEIGHT_SUFFIXES)] + weights


def gib(n: float) -> str:
    return f"{n / 2**30:6.1f} GiB"


def check(names: list[str]) -> None:
    """Offline: is each model complete in the cache, as workload.py will load it?

    Complete means refs/main points at a snapshot holding config.json and every
    weight file its index names (or the single weight file), and no download of
    that repo is left half-done (*.incomplete blobs).
    """
    cache = Path(constants.HF_HUB_CACHE)
    print(f"cache {cache}  free {gib(shutil.disk_usage(cache).free)}")
    bad = []
    for name in names:
        repo = spec(name)["hf"]
        root = cache / ("models--" + repo.replace("/", "--"))
        ref = root / "refs" / "main"
        if not ref.is_file():
            bad.append(name)
            print(f"{name:24s} {repo:45s} MISSING")
            continue
        snap = root / "snapshots" / ref.read_text().strip()
        need = ["config.json"]
        for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            if (snap / index).exists():
                need += sorted(set(json.loads((snap / index).read_text())["weight_map"].values()))
                break
        else:
            single = [f for f in ("model.safetensors", "pytorch_model.bin") if (snap / f).exists()]
            need += single or ["model.safetensors"]
        lost = [f for f in need if not (snap / f).exists()]  # follows the blob symlink
        partial = list((root / "blobs").glob("*.incomplete"))
        size = sum((snap / f).stat().st_size for f in need if f not in lost)
        if lost or partial:
            bad.append(name)
            why = f"{len(lost)} files missing" if lost else f"{len(partial)} partial blobs"
            print(f"{name:24s} {repo:45s} {gib(size)}  INCOMPLETE ({why})")
        else:
            print(f"{name:24s} {repo:45s} {gib(size)}  ok  {snap.name[:12]}")
    print(f"\n{len(names) - len(bad)}/{len(names)} complete" + (f"; not: {' '.join(bad)}" if bad else ""))
    if bad:
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models", nargs="+", help="model or group names from catalog.py")
    p.add_argument("--dry-run", action="store_true", help="list sizes and disk only")
    p.add_argument("--check", action="store_true", help="offline: which models are complete")
    p.add_argument("--workers", type=int, default=8, help="parallel file downloads")
    a = p.parse_args()
    # The log is a file under nohup: flush every line, so the closing revisions
    # and failures show up even if the process is then slow to exit.
    sys.stdout.reconfigure(line_buffering=True)
    if a.check:
        check(resolve(a.models))
        return

    api = HfApi()
    cache = Path(constants.HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    names = resolve(a.models)
    print(f"cache {cache}  free {gib(shutil.disk_usage(cache).free)}", flush=True)

    plan, failed = [], []
    for name in names:
        repo = spec(name)["hf"]
        try:
            info = api.model_info(repo, files_metadata=True)
        except Exception as e:  # gated, missing, network: report and go on
            failed.append((name, repo, f"{type(e).__name__}: {e}".splitlines()[0]))
            print(f"{name:24s} {repo:45s} INFO FAILED  {failed[-1][2]}", flush=True)
            continue
        sizes = {s.rfilename: s.size or 0 for s in info.siblings}
        files = wanted(list(sizes))
        total = sum(sizes[f] for f in files)
        plan.append((name, repo, info.sha, files, total))
        gate = " gated" if info.gated else ""
        print(f"{name:24s} {repo:45s} {gib(total)}  {len(files)} files{gate}", flush=True)

    need = sum(t for *_, t in plan)
    free = shutil.disk_usage(cache).free
    print(f"total {gib(need)} (upper bound: cached files count too)  free {gib(free)}")
    if a.dry_run:
        return
    if need > free:
        print("WARNING: may not fit; files already cached are not downloaded again")

    done = []
    for name, repo, sha, files, total in plan:
        t0 = time.time()
        try:
            # By branch, not by sha: only then is refs/main written, which the
            # offline lookup in workload.py resolves. The snapshot dir is the sha.
            path = snapshot_download(repo, allow_patterns=files, max_workers=a.workers)
            sha = Path(path).name
        except Exception as e:
            failed.append((name, repo, f"{type(e).__name__}: {e}".splitlines()[0]))
            print(f"{name:24s} FAILED  {failed[-1][2]}", flush=True)
            continue
        done.append((name, repo, sha))
        print(f"{name:24s} ok  {gib(total)} in {time.time() - t0:5.0f} s", flush=True)

    print("\n== revisions")
    for _name, repo, sha in done:
        print(f"{repo} {sha}")
    if failed:
        print("\n== failed")
        for name, repo, why in failed:
            print(f"{name}  {repo}  {why}")
        if any(spec(n).get("gated") for n, *_ in failed):
            print(
                "gated models: accept the license on https://huggingface.co/<repo> "
                "and run `uv run hf auth login` on this host, then re-run"
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
