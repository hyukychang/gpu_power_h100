"""The H100 model list, shared by download_models.py, preflight.py and workload.py.

Every model has one role in EXPERIMENTS.md; nothing here is crossed with
everything else. `train` says whether full-parameter training is attempted at
all; whether it actually fits is what preflight.py finds out.

    kind     encoder  BERT: sequence classification forward (and training)
             causal   decoder LM: prefill + greedy decode, or LM training
    gated    needs `hf auth login` on the GPU host and the license accepted on
             the model page, once per account
"""

from __future__ import annotations

MODELS: dict[str, dict] = {
    # --- bridge: the RTX 3090 label set, re-measured on the H100 ---------------
    "bert_base": dict(hf="google-bert/bert-base-uncased", kind="encoder", train=True),
    "gpt2": dict(hf="openai-community/gpt2", kind="causal", train=True),
    "pythia_410m": dict(hf="EleutherAI/pythia-410m", kind="causal", train=True),
    "qwen2.5_0.5b": dict(hf="Qwen/Qwen2.5-0.5B", kind="causal", train=True),
    # --- small: architecture and size ladders, training and inference -------------
    "llama3.2_1b": dict(
        hf="meta-llama/Llama-3.2-1B", kind="causal", train=True, gated=True
    ),
    "gemma3_1b": dict(hf="google/gemma-3-1b-pt", kind="causal", train=True, gated=True),
    "qwen2.5_1.5b": dict(hf="Qwen/Qwen2.5-1.5B", kind="causal", train=True),
    "deepseek_r1_qwen_1.5b": dict(
        hf="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", kind="causal", train=True
    ),
    "qwen2.5_3b": dict(hf="Qwen/Qwen2.5-3B", kind="causal", train=True),
    "llama3.2_3b": dict(
        hf="meta-llama/Llama-3.2-3B", kind="causal", train=True, gated=True
    ),
    "phi3.5_mini": dict(
        hf="microsoft/Phi-3.5-mini-instruct", kind="causal", train=True
    ),
    "gemma3_4b": dict(hf="google/gemma-3-4b-pt", kind="causal", train=True, gated=True),
    # --- large: inference only ----------------------------------------------------
    "mistral_7b": dict(
        hf="mistralai/Mistral-7B-v0.3", kind="causal", train=False, gated=False
    ),
    "qwen2.5_7b": dict(hf="Qwen/Qwen2.5-7B", kind="causal", train=False),
    "deepseek_r1_qwen_7b": dict(
        hf="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", kind="causal", train=False
    ),
    "llama3.1_8b": dict(
        hf="meta-llama/Llama-3.1-8B", kind="causal", train=False, gated=True
    ),
    "deepseek_r1_llama_8b": dict(
        hf="deepseek-ai/DeepSeek-R1-Distill-Llama-8B", kind="causal", train=False
    ),
    "gemma3_12b": dict(
        hf="google/gemma-3-12b-pt", kind="causal", train=False, gated=True
    ),
    "qwen2.5_14b": dict(hf="Qwen/Qwen2.5-14B", kind="causal", train=False),
    "deepseek_r1_qwen_14b": dict(
        hf="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", kind="causal", train=False
    ),
    "qwen2.5_32b": dict(hf="Qwen/Qwen2.5-32B", kind="causal", train=False),
}

GROUPS: dict[str, list[str]] = {
    "bridge": ["bert_base", "gpt2", "pythia_410m", "qwen2.5_0.5b"],
    "small": [
        "llama3.2_1b",
        "gemma3_1b",
        "qwen2.5_1.5b",
        "deepseek_r1_qwen_1.5b",
        "qwen2.5_3b",
        "llama3.2_3b",
        "phi3.5_mini",
        "gemma3_4b",
    ],
    "large": [
        "mistral_7b",
        "qwen2.5_7b",
        "deepseek_r1_qwen_7b",
        "llama3.1_8b",
        "deepseek_r1_llama_8b",
        "gemma3_12b",
        "qwen2.5_14b",
        "deepseek_r1_qwen_14b",
        "qwen2.5_32b",
    ],
    # Qwen2.5 at 0.5/1.5/3/7/14/32 B: architecture fixed, size varies.
    "qwen_ladder": [
        "qwen2.5_0.5b",
        "qwen2.5_1.5b",
        "qwen2.5_3b",
        "qwen2.5_7b",
        "qwen2.5_14b",
        "qwen2.5_32b",
    ],
    # Same architecture, only the weights differ: must NOT be separable.
    "controls": [
        "qwen2.5_1.5b",
        "deepseek_r1_qwen_1.5b",
        "qwen2.5_7b",
        "deepseek_r1_qwen_7b",
        "llama3.1_8b",
        "deepseek_r1_llama_8b",
    ],
}
GROUPS["all"] = GROUPS["bridge"] + GROUPS["small"] + GROUPS["large"]


def resolve(names: list[str]) -> list[str]:
    """Expand group names, keep order, drop duplicates. Unknown names fail loudly.

    A name containing "/" is taken as a raw Hugging Face repo id (for smoke tests
    with tiny models); it is not in the catalog and is treated as causal.
    """
    out: list[str] = []
    for n in names:
        for m in GROUPS.get(n, [n]):
            if m not in MODELS and "/" not in m:
                known = ", ".join([*GROUPS, *MODELS])
                raise SystemExit(f"unknown model or group {m!r}; known: {known}")
            if m not in out:
                out.append(m)
    return out


def spec(name: str) -> dict:
    """Catalog entry, or a causal, trainable stand-in for a raw repo id."""
    if name in MODELS:
        return {"gated": False, **MODELS[name]}
    return dict(hf=name, kind="causal", train=True, gated=False)
