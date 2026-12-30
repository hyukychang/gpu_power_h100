"""One measured workload cell on the GPU host, for `make work_capture`.

    make work_capture CAPTURE_S=120 CMD='uv run --no-sync python scripts/workload.py \
        --model gpt2 --mode training --batch 4 --seq 256 --seconds 30'

One process = one cell (model, mode, batch, sequence, ...), so the mapping
from trace to label stays unambiguous. Timeline, every line on stdout led by a
UNIX timestamp so that workload.log labels the trace:

    phase load start/end         model built and moved to the GPU
    phase warmup start/end       --warmup steps, not measured
    burst 0..3 on/off            signature: three short bursts and one long one,
                                 a fixed mark to align the trace on (--no-signature)
    phase idle start/end         --idle-before
    measure start / measure end  the measured region: whole steps until --seconds
                                 (or exactly --steps) have passed
    phase idle start/end         --idle-after
    step <i> <t_end> <dur_ms>    every measured step, printed after the fact
    gpus <csv>                   nvidia-smi snapshot before and after: on a
                                 shared host, the other users' load
    summary {json}               config, environment, step statistics, peak memory

Inputs are synthetic and preallocated (random token ids; --inputs prompt for
the RTX bridge, see below), so neither the tokenizer nor data loading is part
of the trace. Model weights come from the
local Hugging Face cache only (HF_HUB_OFFLINE=1 unless --online): a session
never waits on the network. Run scripts/download_models.py first.

A step is
    training   grad_accum x (forward + loss + backward), then optimizer step
    inference  causal LM: one prefill over --seq tokens, then --new-tokens - 1
               greedy decode steps (fixed count, EOS cannot cut it short)
               encoder (BERT): one sequence-classification forward

RTX bridge settings (what every RTX 3090 capture used):
    --precision fp16 --new-tokens 64 --prefill-logits all --inputs prompt --seconds 30
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

from catalog import spec

# The fixed prompt every RTX inference capture used (run_pico_*_matrix.sh).
RTX_PROMPT = "Explain why GPU power changes during neural-network inference."


def log(msg: str, t: float | None = None) -> None:
    print(f"{time.time() if t is None else t:.6f} {msg}", flush=True)


@dataclass(frozen=True)
class Setup:
    """Everything fixed for the lifetime of a loaded model (preflight reuses it)."""

    model: str
    mode: str = "inference"
    precision: str = "bf16"
    tf32: bool = True
    attn: str = "sdpa"
    optimizer: str = "adamw"
    optimizer_impl: str = "default"
    lr: float = 1e-5
    grad_accum: int = 1
    grad_ckpt: bool = False
    kv_cache: bool = True
    prefill_logits: str = "last"
    inputs: str = "random"
    gpu: int = 0
    seed: int = 0


def cached_revision(repo: str) -> str | None:
    """The commit refs/main points at in the HF cache (offline loads leave
    config._commit_hash empty); download_models.py wrote it."""
    from huggingface_hub import constants

    ref = Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.is_file() else None


class Runner:
    """A loaded model plus one step function; shapes can change between steps."""

    def __init__(self, s: Setup):
        import torch

        self.torch, self.s = torch, s
        self.info = spec(s.model)
        if s.mode == "training" and not self.info["train"]:
            raise SystemExit(f"{s.model} is inference-only in catalog.py")
        torch.manual_seed(s.seed)
        torch.backends.cuda.matmul.allow_tf32 = s.tf32
        torch.backends.cudnn.allow_tf32 = s.tf32
        self.dev = torch.device(f"cuda:{s.gpu}")
        torch.cuda.set_device(self.dev)
        self.dtype = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[s.precision]

        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
        )

        # Training keeps fp32 master weights and runs under autocast (as on the
        # RTX); inference loads the weights in the compute dtype directly.
        wdtype = torch.float32 if s.mode == "training" else self.dtype
        kw = dict(dtype=wdtype, attn_implementation=s.attn)
        if self.info["kind"] == "encoder":
            m = AutoModelForSequenceClassification.from_pretrained(
                self.info["hf"], num_labels=2, **kw
            )
        else:
            m = AutoModelForCausalLM.from_pretrained(self.info["hf"], **kw)
        self.model = m.to(self.dev)
        cfg = m.config.get_text_config()
        self.revision = getattr(m.config, "_commit_hash", None) or cached_revision(
            self.info["hf"]
        )
        self.params = sum(p.numel() for p in m.parameters())
        self.max_len = int(
            getattr(cfg, "max_position_embeddings", None)
            or getattr(cfg, "n_positions", 0)
            or 0
        )
        # Random ids stay below every special multimodal id (Gemma 3's image
        # token would otherwise demand pixel values).
        special = [
            getattr(m.config, k, None)
            for k in (
                "image_token_id",
                "image_token_index",
                "boi_token_index",
                "eoi_token_index",
            )
        ]
        self.vocab_hi = min(
            [int(cfg.vocab_size), *[x for x in special if isinstance(x, int)]]
        )
        fwd = inspect.signature(m.forward).parameters
        self.keep_kw = "logits_to_keep" if "logits_to_keep" in fwd else None
        # transformers 5.x renamed past_key_values to cache (old name removed in 5.40).
        self.cache_kw = "cache" if "cache" in fwd else "past_key_values"

        self.opt = self.scaler = None
        if s.mode == "training":
            m.train()
            if s.grad_ckpt:
                m.gradient_checkpointing_enable()
            if self.info["kind"] == "causal":
                m.config.use_cache = False
            self.opt = self._optimizer()
            self.scaler = torch.amp.GradScaler("cuda", enabled=s.precision == "fp16")
            self.step = self.train_step
        else:
            m.eval()
            self.step = (
                self.infer_step if self.info["kind"] == "causal" else self.encode_step
            )
        self.batch = self.seq = 0

    def _optimizer(self):
        torch, s = self.torch, self.s
        impl = {
            "default": {},
            "foreach": dict(foreach=True),
            "loop": dict(foreach=False),
            "fused": dict(fused=True),
        }[s.optimizer_impl]
        params = self.model.parameters()
        if s.optimizer == "adamw":
            return torch.optim.AdamW(params, lr=s.lr, **impl)
        if s.optimizer == "sgd":
            return torch.optim.SGD(params, lr=s.lr, momentum=0.9, **impl)
        if s.optimizer == "adafactor":
            if s.optimizer_impl == "fused":
                raise SystemExit("torch Adafactor has no fused implementation")
            return torch.optim.Adafactor(params, lr=s.lr, **impl)
        raise SystemExit(f"unknown optimizer {s.optimizer}")

    def shape(self, batch: int, seq: int, new_tokens: int = 1) -> None:
        torch = self.torch
        self.batch, self.seq, self.new_tokens = batch, seq, new_tokens
        if self.s.inputs == "prompt" and self.s.mode == "inference":
            self.ids, self.mask = self._prompt(batch, seq)
        else:
            self.ids = torch.randint(100, self.vocab_hi, (batch, seq), device=self.dev)
            self.mask = torch.ones_like(self.ids)
        if self.info["kind"] == "encoder":
            self.labels = torch.randint(0, 2, (batch,), device=self.dev)
        else:
            self.labels = self.ids

    def _prompt(self, batch: int, seq: int):
        """RTX_PROMPT padded to seq (left for decoders), as the RTX runner did."""
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.info["hf"])
        if self.info["kind"] == "causal":
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
        enc = tok(
            [RTX_PROMPT] * batch,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=seq,
        )
        return enc["input_ids"].to(self.dev), enc["attention_mask"].to(self.dev)

    def release(self) -> None:
        """Drop inputs and gradients, e.g. after an out-of-memory step."""
        for k in ("ids", "mask", "labels"):
            self.__dict__.pop(k, None)
        if self.opt is not None:
            self.opt.zero_grad(set_to_none=True)
        gc.collect()
        self.torch.cuda.empty_cache()

    def autocast(self):
        if self.s.precision == "fp32":
            return nullcontext()
        return self.torch.autocast("cuda", dtype=self.dtype)

    def train_step(self) -> None:
        s = self.s
        extra = {} if self.info["kind"] == "encoder" else {"use_cache": False}
        for _ in range(s.grad_accum):
            with self.autocast():
                out = self.model(
                    input_ids=self.ids,
                    attention_mask=self.mask,
                    labels=self.labels,
                    **extra,
                )
            self.scaler.scale(out.loss / s.grad_accum).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)

    def encode_step(self) -> None:
        with self.torch.inference_mode():
            self.model(input_ids=self.ids, attention_mask=self.mask)

    def infer_step(self) -> None:
        torch, s, m = self.torch, self.s, self.model
        last = {self.keep_kw: 1} if self.keep_kw else {}
        prefill = last if s.prefill_logits == "last" else {}
        hi = self.vocab_hi - 1
        with torch.inference_mode():
            if s.kv_cache:
                ck = self.cache_kw
                out = m(
                    input_ids=self.ids,
                    attention_mask=self.mask,
                    use_cache=True,
                    **prefill,
                )
                past = getattr(out, ck)
                tok = out.logits[:, -1:].argmax(-1).clamp_(max=hi)
                for _ in range(self.new_tokens - 1):
                    out = m(input_ids=tok, use_cache=True, **{ck: past}, **last)
                    past = getattr(out, ck)
                    tok = out.logits[:, -1:].argmax(-1).clamp_(max=hi)
            else:
                # No cache: every new token re-runs the whole growing sequence.
                seq = self.ids
                out = m(input_ids=seq, use_cache=False, **prefill)
                tok = out.logits[:, -1:].argmax(-1).clamp_(max=hi)
                for _ in range(self.new_tokens - 1):
                    seq = torch.cat([seq, tok], dim=1)
                    out = m(input_ids=seq, use_cache=False, **last)
                    tok = out.logits[:, -1:].argmax(-1).clamp_(max=hi)

    def sync(self) -> None:
        self.torch.cuda.synchronize(self.dev)


def environment(r: Runner) -> dict:
    import torch
    import transformers

    p = torch.cuda.get_device_properties(r.dev)
    return dict(
        host=socket.gethostname(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        transformers=transformers.__version__,
        gpu_name=p.name,
        gpu_mem_gib=round(p.total_memory / 2**30, 2),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        hf_repo=r.info["hf"],
        hf_revision=r.revision,
        params=r.params,
        max_len=r.max_len,
        logits_to_keep=bool(r.keep_kw),
    )


def gpu_snapshot(tag: str) -> None:
    """Every GPU's load right now, plus the compute processes on them."""
    if shutil.which("nvidia-smi") is None:
        return
    q = (
        "index,name,memory.used,memory.total,utilization.gpu,power.draw,power.limit,"
        "clocks.sm,temperature.gpu,mig.mode.current"
    )
    for args in (
        [f"--query-gpu={q}", "--format=csv,noheader,nounits"],
        [
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
    ):
        try:
            out = subprocess.run(
                ["nvidia-smi", *args], capture_output=True, text=True, timeout=10
            ).stdout
        except (OSError, subprocess.TimeoutExpired):
            return
        for line in out.strip().splitlines():
            log(f"gpus {tag} {line.strip()}")


def signature(r: Runner, size: int = 8192) -> None:
    """Short, short, short, long: fixes the direction, cannot match at a wrong offset."""
    torch = r.torch
    a = torch.randn(size, size, device=r.dev, dtype=torch.bfloat16)
    a @ a
    r.sync()
    for i, on in enumerate((0.5, 0.5, 0.5, 1.5)):
        log(f"burst {i} on")
        t = time.time()
        while time.time() - t < on:
            a @ a
            r.sync()
        log(f"burst {i} off")
        time.sleep(0.5 if i < 3 else 2.0)
    del a
    torch.cuda.empty_cache()


def add_setup_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=("inference", "training"), default="inference")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fp32 matmuls on tensor cores; --no-tf32 for the strict fp32 path",
    )
    p.add_argument("--attn", default="sdpa", help="sdpa, eager, flash_attention_2, ...")
    p.add_argument(
        "--optimizer", choices=("adamw", "sgd", "adafactor"), default="adamw"
    )
    p.add_argument(
        "--optimizer-impl",
        choices=("default", "foreach", "loop", "fused"),
        default="default",
    )
    p.add_argument("--lr", type=float, default=1e-5, help="negative-control axis only")
    p.add_argument(
        "--grad-accum", type=int, default=1, help="micro-batches per optimizer step"
    )
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing")
    p.add_argument("--kv-cache", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--prefill-logits",
        choices=("last", "all"),
        default="last",
        help="last: LM head on the final position only, like generate(); "
        "all: every position, as the RTX runner did",
    )
    p.add_argument(
        "--inputs",
        choices=("random", "prompt"),
        default="random",
        help="inference input: random ids, or the RTX fixed prompt padded to --seq "
        "(the pad positions are masked, which can change the attention kernel)",
    )
    p.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--mem-gib",
        type=float,
        default=None,
        help="cap this process's CUDA memory in GiB; refused if more than is free "
        "on the GPU at start (shared host: stay inside a budget). Required by preflight",
    )
    p.add_argument(
        "--online", action="store_true", help="allow Hugging Face network access"
    )


def setup_from(a: argparse.Namespace, model: str, mode: str | None = None) -> Setup:
    return Setup(
        model=model,
        mode=mode or a.mode,
        precision=a.precision,
        tf32=a.tf32,
        attn=a.attn,
        optimizer=a.optimizer,
        optimizer_impl=a.optimizer_impl,
        lr=a.lr,
        grad_accum=a.grad_accum,
        grad_ckpt=a.grad_ckpt,
        kv_cache=a.kv_cache,
        prefill_logits=a.prefill_logits,
        inputs=a.inputs,
        gpu=a.gpu,
        seed=a.seed,
    )


def prepare_process(a: argparse.Namespace) -> None:
    """Environment that must be set before torch/transformers are imported."""
    if not a.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def cap_memory(a: argparse.Namespace) -> None:
    """Hold this process to --mem-gib, and refuse a budget that is not free now.

    On a shared GPU the memory other users hold is theirs: asking for more than
    is free would take what their jobs need next, and they would be the ones to
    run out of memory. The check is at start; their use can still grow later,
    which is why budgets should stay well below the free amount.
    """
    import torch

    if not a.mem_gib:
        return
    free, total = torch.cuda.mem_get_info(a.gpu)
    if a.mem_gib * 2**30 > free:
        raise SystemExit(
            f"--mem-gib {a.mem_gib:g} is more than the {free / 2**30:.1f} GiB free on "
            f"GPU {a.gpu} right now ({(total - free) / 2**30:.1f} GiB in use by others); "
            "lower it, pick another --gpu, or wait"
        )
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2**30 / total), a.gpu)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--model", required=True, help="catalog name (catalog.py) or HF repo id"
    )
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--seq", type=int, required=True, help="input tokens per sample")
    p.add_argument(
        "--new-tokens", type=int, default=128, help="generated tokens (inference)"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--seconds", type=float, default=30, help="measured duration, whole steps"
    )
    g.add_argument("--steps", type=int, help="exact measured step count instead")
    p.add_argument("--warmup", type=int, default=3, help="unmeasured steps before")
    p.add_argument("--idle-before", type=float, default=3)
    p.add_argument("--idle-after", type=float, default=3)
    p.add_argument("--signature", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--signature-size", type=int, default=8192, help="bf16 matmul size N"
    )
    # Hooks for scripts/pair.py, which runs one workload per GPU at once.
    p.add_argument("--ready-file", help="touch after warm-up (pair.py waits on it)")
    p.add_argument(
        "--go-file", help="after warm-up, wait for this file before going on"
    )
    p.add_argument(
        "--until-file",
        help="measure until this file exists, instead of --seconds/--steps",
    )
    p.add_argument(
        "--max-seconds",
        type=float,
        default=900,
        help="with --go-file/--until-file: give up waiting, or stop measuring, "
        "after this long (a coordinator that died must not leave the GPU busy)",
    )
    add_setup_args(p)
    a = p.parse_args()
    prepare_process(a)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    cap_memory(a)
    s = setup_from(a, a.model)
    log(f"config {json.dumps(asdict(s), sort_keys=True)}")
    gpu_snapshot("before")
    free0, _ = torch.cuda.mem_get_info(a.gpu)

    log("phase load start")
    r = Runner(s)
    if (
        r.max_len
        and a.seq + (a.new_tokens if r.info["kind"] == "causal" else 0) > r.max_len
    ):
        log(f"WARNING seq+new_tokens exceeds max_position_embeddings={r.max_len}")
    r.shape(a.batch, a.seq, a.new_tokens)
    r.sync()
    log("phase load end")

    log("phase warmup start")
    for _ in range(a.warmup):
        r.step()
    r.sync()
    log("phase warmup end")
    torch.cuda.reset_peak_memory_stats(r.dev)

    if a.ready_file:
        Path(a.ready_file).touch()
        log("phase ready")
    if a.go_file:
        t = time.time()
        while not os.path.exists(a.go_file):
            if time.time() - t > a.max_seconds:
                raise SystemExit(f"no {a.go_file} after {a.max_seconds:g} s")
            time.sleep(0.005)
        log("phase go")

    if a.signature:
        signature(r, a.signature_size)
    log("phase idle start")
    time.sleep(a.idle_before)
    log("phase idle end")

    ends: list[float] = []
    r.sync()
    t0 = time.time()
    log("measure start", t0)
    while True:
        r.step()
        r.sync()
        ends.append(time.time())
        if a.until_file:
            if os.path.exists(a.until_file) or ends[-1] - t0 >= a.max_seconds:
                break
        elif (a.steps and len(ends) >= a.steps) or (
            not a.steps and ends[-1] - t0 >= a.seconds
        ):
            break
    log(f"measure end steps={len(ends)}", ends[-1])

    log("phase idle start")
    time.sleep(a.idle_after)
    log("phase idle end")
    gpu_snapshot("after")

    durs = [(e - b) * 1e3 for b, e in zip([t0, *ends], ends, strict=False)]
    for i, (e, d) in enumerate(zip(ends, durs, strict=True)):
        log(f"step {i} {d:.3f}", e)
    tokens = a.batch * a.seq * (a.grad_accum if a.mode == "training" else 1)
    summary = dict(
        config=asdict(s),
        cell=dict(
            batch=a.batch,
            seq=a.seq,
            new_tokens=(
                a.new_tokens
                if a.mode == "inference" and r.info["kind"] == "causal"
                else 0
            ),
            effective_batch=a.batch * a.grad_accum,
        ),
        env=environment(r),
        steps=len(ends),
        measured_s=ends[-1] - t0,
        step_ms_median=statistics.median(durs),
        step_ms_min=min(durs),
        step_ms_max=max(durs),
        input_tokens_per_s=tokens * len(ends) / (ends[-1] - t0),
        peak_alloc_gib=torch.cuda.max_memory_allocated(r.dev) / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved(r.dev) / 2**30,
        free_at_start_gib=free0 / 2**30,
        argv=sys.argv[1:],
    )
    log(f"summary {json.dumps(summary, sort_keys=True)}")


if __name__ == "__main__":
    main()
