"""Dry run on the GPU host: where does each model run out of memory?

    python scripts/preflight.py bridge                          # every bridge model, both modes
    python scripts/preflight.py small --modes training --optimizer adafactor
    python scripts/preflight.py large --new-tokens 8 128 1024 --mem-gib 80
    python scripts/preflight.py --report results/preflight/h100.jsonl

No power capture. For every model and mode, the model is loaded once; then for
each sequence length (ascending) the batch is doubled until a step fails, and
the boundary between the last success and the first failure is bisected. Each
probe runs real steps (--train-steps, --infer-steps) on synthetic inputs and
records peak memory and step time:

    ok        fits; peak_alloc_gib, step_s
    oom       torch.OutOfMemoryError
    slow      fits, but one step took longer than --max-step-s (counts as a limit)
    error     anything else (message kept)

Larger sequences never get a larger batch than the previous one fitted, and a
sequence that fails at batch 1 ends that model/mode, so the sweep stays short.
Sequences above the model's max_position_embeddings (BERT 512, GPT-2 1024,
Pythia 2048) are skipped.

Every probe is appended to --out as one JSON line as soon as it finishes, and a
re-run skips every probe already in the file: a crash or a lost ssh session
costs at most one probe. Change any setting (optimizer, precision, ...) and the
probes are new, so one file can hold several sweeps.

--mem-gib is required. Preflight grows every batch until memory runs out, so
without a cap it would take memory that other users' jobs on the same GPU need
next, and their jobs would be the ones to fail. The budget must also be free
when preflight starts (checked), and it is part of every probe's key: a sweep
at another budget is a new sweep, never a resumed one. Free memory at the start
of every model is recorded too. Keep the final manifest well inside the
boundary (EXPERIMENTS.md: "high but safe"). `make gpu-stop` ends a running sweep.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from catalog import resolve, spec
from workload import Runner, add_setup_args, cap_memory, prepare_process, setup_from

DEFAULT_SEQS = [64, 128, 256, 512, 1024, 2048, 4096, 8192]


def key_of(rec: dict) -> str:
    keep = ("setup", "mem_gib", "batch", "seq", "new_tokens", "train_steps", "infer_steps")
    return json.dumps({k: rec.get(k) for k in keep}, sort_keys=True)


def load_done(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if "batch" in rec:
                    done[key_of(rec)] = rec
    return done


class Sweep:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.out = Path(a.out)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.done = load_done(self.out)

    def write(self, rec: dict) -> None:
        with self.out.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def probe(
        self, r: Runner | None, base: dict, batch: int, seq: int, new: int
    ) -> dict:
        rec = dict(base, batch=batch, seq=seq, new_tokens=new)
        k = key_of(rec)
        if k in self.done:
            return self.done[k]
        if r is None:  # the model is not loaded yet; caller loads and retries
            return {}
        import torch

        steps = self.a.train_steps if r.s.mode == "training" else self.a.infer_steps
        status, msg, step_s = "ok", None, None
        torch.cuda.reset_peak_memory_stats(r.dev)
        try:
            r.shape(batch, seq, new)
            for _ in range(steps):
                t = time.perf_counter()
                r.step()
                r.sync()
                step_s = time.perf_counter() - t
            if step_s > self.a.max_step_s:
                status = "slow"
        except torch.OutOfMemoryError:
            status = "oom"
        except Exception as e:  # noqa: BLE001 - record and keep sweeping
            status, msg = "error", f"{type(e).__name__}: {e}"[:500]
            if self.a.verbose:
                traceback.print_exc()
        peak = torch.cuda.max_memory_allocated(r.dev) / 2**30
        reserved = torch.cuda.max_memory_reserved(r.dev) / 2**30
        r.release()
        rec.update(
            status=status,
            error=msg,
            step_s=step_s,
            peak_alloc_gib=round(peak, 3),
            peak_reserved_gib=round(reserved, 3),
            unix=time.time(),
        )
        self.done[k] = rec
        self.write(rec)
        st = f"{step_s:7.3f}s" if step_s else "      -"
        print(
            f"  {r.s.model:22s} {r.s.mode:9s} seq={seq:5d} new={new:4d} "
            f"batch={batch:4d}  {status:5s} {peak:6.1f} GiB {st}"
            + (f"  {msg}" if msg else ""),
            flush=True,
        )
        return rec

    def max_batch(self, get, base: dict, seq: int, new: int, cap: int) -> int:
        """Largest batch <= cap that is ok: doubling, then bisection."""
        ok, bad, b = 0, None, 1
        while b <= cap:
            if get(b, seq, new)["status"] == "ok":
                ok, b = b, b * 2
            else:
                bad = b
                break
        if bad is None:
            if ok < cap and get(cap, seq, new)["status"] == "ok":
                return cap
            bad = cap if ok < cap else None
        if bad is None or not self.a.bisect:
            return ok
        while bad - ok > 1:
            mid = (ok + bad) // 2
            if get(mid, seq, new)["status"] == "ok":
                ok = mid
            else:
                bad = mid
        return ok

    def run_model(self, name: str, mode: str) -> None:
        a = self.a
        s = setup_from(a, name, mode)
        info = spec(name)
        steps = dict(train_steps=a.train_steps, infer_steps=a.infer_steps)
        base = dict(setup=asdict(s), mem_gib=a.mem_gib, **steps)
        news = (
            a.new_tokens if (mode == "inference" and info["kind"] == "causal") else [0]
        )
        holder: dict = {"r": None, "failed": False}

        def get(batch: int, seq: int, new: int) -> dict:
            rec = self.probe(holder["r"], base, batch, seq, new)
            if rec:
                return rec
            if not holder["failed"]:  # first probe not yet in the file: load now
                holder["r"] = self.load(s)
                holder["failed"] = holder["r"] is None
            if holder["failed"]:
                return dict(status="error")
            return self.probe(holder["r"], base, batch, seq, new)

        print(f"== {name} {mode}", flush=True)
        max_len = self.max_len(name)
        for new in news:
            cap = a.max_batch
            for seq in a.seqs:
                if max_len and seq + new > max_len:
                    print(
                        f"  seq={seq} new={new}: beyond max_position_embeddings={max_len}"
                    )
                    break
                best = self.max_batch(get, base, seq, new, cap)
                print(
                    f"  -> {name} {mode} seq={seq} new={new}: max batch {best}",
                    flush=True,
                )
                if best == 0:
                    break
                cap = best
        if holder["r"] is not None:
            self.unload(holder)

    def max_len(self, name: str) -> int:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(spec(name)["hf"]).get_text_config()
        return int(
            getattr(cfg, "max_position_embeddings", None)
            or getattr(cfg, "n_positions", 0)
            or 0
        )

    def load(self, s) -> Runner | None:
        import torch

        free, total = torch.cuda.mem_get_info(s.gpu)
        t = time.time()
        try:
            r = Runner(s)
        except Exception as e:  # noqa: BLE001 - e.g. out of memory while loading
            msg = f"{type(e).__name__}: {e}"[:500]
            print(f"  LOAD FAILED {s.model} {s.mode}: {msg}", flush=True)
            self.write(dict(setup=asdict(s), load_error=msg, unix=time.time()))
            torch.cuda.empty_cache()
            return None
        self.write(
            dict(
                setup=asdict(s),
                loaded=True,
                load_s=round(time.time() - t, 1),
                params=r.params,
                max_len=r.max_len,
                hf_revision=r.revision,
                weights_gib=round(torch.cuda.memory_allocated(r.dev) / 2**30, 3),
                free_gib_before=round(free / 2**30, 2),
                total_gib=round(total / 2**30, 2),
                host=socket.gethostname(),
                unix=time.time(),
            )
        )
        print(
            f"  loaded {s.model} ({r.params / 1e9:.2f} B params) in {time.time() - t:.0f} s",
            flush=True,
        )
        return r

    def unload(self, holder: dict) -> None:
        import gc

        import torch

        holder["r"] = None
        gc.collect()
        torch.cuda.empty_cache()


def report(path: Path) -> None:
    """Per model/mode/new_tokens: the largest ok batch at every sequence length."""
    best: dict[tuple, dict] = {}
    for rec in load_done(path).values():
        s = rec["setup"]
        cfg = (
            s["model"],
            s["mode"],
            s["precision"],
            s["optimizer"],
            s["grad_ckpt"],
            s["kv_cache"],
            rec["new_tokens"],
            rec.get("mem_gib") or 0,  # 0: probed before budgets were recorded
        )
        row = best.setdefault(cfg, {})
        cur = row.get(rec["seq"])
        if rec["status"] == "ok" and (cur is None or rec["batch"] > cur["batch"]):
            row[rec["seq"]] = rec
        elif cur is None and rec["status"] != "ok":
            row.setdefault(rec["seq"], None)
    seqs = sorted({q for row in best.values() for q in row})
    print("max ok batch (peak GiB at that batch) per sequence length")
    print(
        f"{'model':22s} {'mode':9s} {'prec':4s} {'opt':9s} ck kv {'new':>4s} {'mem':>4s} "
        + " ".join(f"{q:>11d}" for q in seqs)
    )
    for cfg in sorted(best):
        row = best[cfg]
        cells = []
        for q in seqs:
            rec = row.get(q, "")
            if rec == "":
                cells.append(f"{'':>11s}")
            elif rec is None:
                cells.append(f"{'0':>11s}")
            else:
                cells.append(f"{rec['batch']:>4d} ({rec['peak_alloc_gib']:4.1f})")
        m, mode, prec, opt, ck, kv, new, mem = cfg
        opt = opt if mode == "training" else "-"
        mem = f"{mem:g}" if mem else "-"
        print(
            f"{m:22s} {mode:9s} {prec:4s} {opt:9s} {'y' if ck else 'n':2s} "
            f"{'y' if kv else 'n':2s} {new:>4d} {mem:>4s} " + " ".join(cells)
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models", nargs="*", help="model or group names from catalog.py")
    p.add_argument("--modes", nargs="+", default=["training", "inference"])
    p.add_argument("--seqs", type=int, nargs="+", default=DEFAULT_SEQS)
    p.add_argument(
        "--new-tokens",
        type=int,
        nargs="+",
        default=[128],
        help="generated tokens per inference step; one sweep per value",
    )
    p.add_argument("--max-batch", type=int, default=64)
    p.add_argument(
        "--bisect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="refine the boundary between the last ok and first failed batch",
    )
    p.add_argument(
        "--train-steps",
        type=int,
        default=3,
        help="steps per training probe; the first allocates optimizer state",
    )
    p.add_argument("--infer-steps", type=int, default=1)
    p.add_argument(
        "--max-step-s",
        type=float,
        default=60,
        help="a step slower than this ends the batch search (status slow)",
    )
    p.add_argument("--out", default=f"results/preflight/{socket.gethostname()}.jsonl")
    p.add_argument(
        "--report", type=Path, help="print the summary table of a jsonl and exit"
    )
    p.add_argument(
        "--verbose", action="store_true", help="tracebacks for non-OOM errors"
    )
    add_setup_args(p)
    p.set_defaults(mode=None)
    a = p.parse_args()
    if a.report:
        report(a.report)
        return
    if not a.models:
        p.error("give model or group names, or --report FILE")
    if not a.mem_gib:
        p.error(
            "--mem-gib is required: preflight grows batches until memory runs out, so "
            "without a cap it takes memory other users' jobs need. Pick a budget well "
            "below the free memory nvidia-smi shows (make gpu CMD='nvidia-smi')"
        )
    a.seqs = sorted(a.seqs)
    prepare_process(a)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    cap_memory(a)
    print(
        f"out {a.out}  ({len(load_done(Path(a.out)))} probes already done)  "
        f"budget {a.mem_gib:g} GiB on GPU {a.gpu}",
        flush=True,
    )
    sweep = Sweep(a)
    for name in resolve(a.models):
        for mode in a.modes:
            if mode == "training" and not spec(name)["train"]:
                print(f"== {name} training: inference-only in catalog.py, skipped")
                continue
            try:
                sweep.run_model(name, mode)
            except (
                Exception
            ) as e:  # noqa: BLE001 - one broken model must not end the sweep
                print(f"== {name} {mode} FAILED: {type(e).__name__}: {e}", flush=True)
                if a.verbose:
                    traceback.print_exc()
    print()
    report(Path(a.out))


if __name__ == "__main__":
    main()
