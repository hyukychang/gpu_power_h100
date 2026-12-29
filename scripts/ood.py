"""Strict parameter-OOD evaluation of the H100 captures with QDA and Arsenal.

    uv run --extra analysis python scripts/ood.py results/20261228T072300Z_sweep
    uv run --extra analysis python scripts/ood.py results/<sweep> \
        --train-batches 4,6 --train-seqs 128,256 --windows-per-run 16
    uv run --extra analysis python scripts/ood.py results/<sweep> --retrain

Protocol, after the RTX 3090 study (gpu_power_consumption/RESEARCH_STATUS.md §4):

1. Every captured run (one model, mode, batch, seq cell) is cut into
   --windows-per-run random windows of --window-s seconds inside its measured
   region (`measure start` .. `measure end` in workload.log), with --guard-s
   removed at both ends. The windows of one run never cross the train/test line.
2. Training runs: the cells inside the rectangle --train-batches x --train-seqs.
   Test runs: every cell outside it (strict parameter OOD).
3. Two labels are fitted separately:
     mode   training vs inference, 2-way (the question asked here)
     joint  model and mode together, 8-way (the RTX headline); its prediction
            is also collapsed to mode and to model
4. Classifiers:
     qda       regularized QDA on the RTX `enhanced` 55 features (same feature
               code, power_features.py), shrinkage toward identity chosen by
               grouped CV over the training cells
     arsenal   aeon Arsenal on the raw 2000-sample windows (fold-level
               standardization, as on the RTX)
     ensemble  mean of the two classifiers' window probabilities
   A run's prediction is the argmax of its windows' mean probabilities.

Models are cached in results/ood/_model_cache/, keyed on everything that
determines the fit (classifier and its parameters, label, training windows and
their labels, feature set, window settings). A repeat run loads the cached fit
instead of training again; --retrain fits anew and overwrites it. Windows and
their features are cached the same way in results/ood/_windows/.

Outputs in --out (default results/ood/<sweep or "runs">_b<..>_s<..>/):
    summary.json            every score below, per label and classifier
    predictions_run.csv     one row per test run and classifier
    predictions_window.csv  one row per test window and classifier
and a console report: overall, per class, per model, worst cell, normalized,
and a batch x seq grid of run accuracy per model with the training cells marked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sweep import parse_workload, work_dirs  # noqa: E402
from power_features import (  # noqa: E402
    ENHANCED_CLASSIFIER_FEATURES,
    SHAPE_CLASSIFIER_FEATURES,
    extract_window_features,
)

# QDA feature sets. `enhanced` is the RTX default. `shape` drops every feature
# that depends on the absolute level or on the idle reference (load_normalized_*
# divide by mean_above_idle_w): a check that the classifier is not reading slow
# drift of the rail, which a sweep that ran all of one mode first confounds
# with the label.
FEATURE_SETS = {
    "enhanced": list(ENHANCED_CLASSIFIER_FEATURES),
    "shape": [f for f in SHAPE_CLASSIFIER_FEATURES if not f.startswith("load_normalized")],
}

CACHE_VERSION = 1  # bump when the windowing or a classifier's code changes
SMOOTHING_MS = 5.0  # RTX feature settings
BURST_MAD = 1.5
QDA_SHRINKAGES = (0.10, 0.25, 0.50, 0.75)

# Arsenal: the configuration that led the RTX study (79.9 % on its hardest
# region): 25 ROCKET members of 2000 kernels, dilations up to 32 per kernel.
# Plain ROCKET, not MiniRocket: on these traces its random dilated kernels and
# per-series normalisation already carry the scale invariance the CNNs lacked.
ARSENAL_PARAMS = dict(
    n_kernels=2000,
    n_estimators=25,
    rocket_transform="rocket",
    max_dilations_per_kernel=32,
)


@dataclass(frozen=True)
class WindowConfig:
    window_s: float = 2.0
    windows_per_run: int = 16
    guard_s: float = 0.5
    seed: int = 0


# --------------------------------------------------------------------------- data


def load_run(d: Path) -> dict | None:
    w = parse_workload(d / "workload.log")
    s = w.get("summary")
    if not s or "measure" not in w or "measure_end" not in w or w.get("exit") != "0":
        print(f"skip {d.name}: incomplete workload.log", file=sys.stderr)
        return None
    cell, conf = s["cell"], s["config"]
    meta = json.loads((d / "trace.meta.json").read_text())
    return dict(
        run_id=d.name,
        dir=str(d),
        model=conf["model"],
        mode=conf["mode"],
        batch=int(cell["batch"]),
        seq=int(cell["seq"]),
        new_tokens=int(cell.get("new_tokens") or 0),
        hz=float(meta["actual_sampling_frequency_hz"]),
        measure=(w["measure"], w["measure_end"]),
        idle=(w.get("idle0"), w.get("idle1")),
    )


def cut_windows(run: dict, wc: WindowConfig) -> tuple[np.ndarray, float, list[float]]:
    """Random windows inside the guarded measured region, and the idle median."""
    tr = pd.read_csv(
        Path(run["dir"]) / "trace.csv", usecols=["unix_time_s_estimated", "power_w"]
    )
    t = tr["unix_time_s_estimated"].to_numpy()
    p = tr["power_w"].to_numpy(dtype=np.float64)
    a, z = run["measure"]
    main = p[(t >= a + wc.guard_s) & (t <= z - wc.guard_s)]
    i0, i1 = run["idle"]
    idle = p[(t >= i0) & (t <= i1)] if i0 is not None else p[t < a - 1]
    # The RTX used the last 2 s of the post-warmup idle.
    idle_median = float(np.median(idle[-int(2 * run["hz"]) :]))
    n = round(wc.window_s * run["hz"])
    span = len(main) - n
    if span < 0:
        raise ValueError(f"{run['run_id']}: measured region shorter than one window")
    # One generator per run, seeded by the run name: the same run always gets
    # the same windows, whatever else is in the dataset.
    rng = np.random.default_rng(
        [wc.seed, int(hashlib.sha256(run["run_id"].encode()).hexdigest()[:8], 16)]
    )
    k = min(wc.windows_per_run, span + 1)
    starts = sorted(int(x) for x in rng.choice(span + 1, k, replace=False))
    return np.stack([main[s : s + n] for s in starts]), idle_median, starts


def build_dataset(runs: list[dict], wc: WindowConfig, cache_dir: Path):
    """Windows (N, samples) float32 and one metadata+features row per window."""
    key = digest([CACHE_VERSION, asdict(wc), sorted(r["run_id"] for r in runs)])
    npz, csv = cache_dir / f"{key}.npz", cache_dir / f"{key}.csv"
    if npz.exists() and csv.exists():
        print(f"windows: cached {npz.name}")
        return np.load(npz)["values"], pd.read_csv(csv)
    t0 = time.time()
    values, rows = [], []
    for r in runs:
        win, idle_median, starts = cut_windows(r, wc)
        for i, (x, s) in enumerate(zip(win, starts)):
            f = extract_window_features(
                x,
                sampling_hz=r["hz"],
                idle_median=idle_median,
                smoothing_ms=SMOOTHING_MS,
                burst_mad_multiplier=BURST_MAD,
            )
            rows.append(
                dict(
                    run_id=r["run_id"],
                    model=r["model"],
                    mode=r["mode"],
                    batch=r["batch"],
                    seq=r["seq"],
                    new_tokens=r["new_tokens"],
                    window=i,
                    start_sample=s,
                    idle_median_w=idle_median,
                    **{k: f[k] for k in dict.fromkeys(ENHANCED_CLASSIFIER_FEATURES + SHAPE_CLASSIFIER_FEATURES)},
                )
            )
            values.append(x.astype(np.float32))
    cache_dir.mkdir(parents=True, exist_ok=True)
    values = np.stack(values)
    meta = pd.DataFrame(rows)
    np.savez_compressed(npz, values=values)
    meta.to_csv(csv, index=False)
    print(f"windows: {len(values)} from {len(runs)} runs in {time.time() - t0:.0f} s -> {npz.name}")
    return values, meta


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- QDA


class RegularizedQDA:
    """The RTX QDA: covariance shrunk toward identity, on standardized features.

    NaN/inf are replaced by the training median, then features are z-scored with
    training statistics (windowed_power_analysis._prepare_matrix), so the fitted
    object carries everything a later prediction needs.
    """

    def __init__(self, shrinkage: float = 0.25):
        self.shrinkage = shrinkage

    def fit(self, x: np.ndarray, y: np.ndarray) -> RegularizedQDA:
        med = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
        self.median_ = np.where(np.isfinite(med), med, 0.0)
        x = self._fill(x)
        self.mean_ = x.mean(axis=0)
        sd = x.std(axis=0)
        self.scale_ = np.where(sd > np.finfo(float).eps, sd, 1.0)
        z = (x - self.mean_) / self.scale_
        self.classes_ = np.unique(y)
        self.means_, self.inv_, self.logdet_ = [], [], []
        eye = np.eye(z.shape[1])
        for c in self.classes_:
            zc = z[y == c]
            mu = zc.mean(axis=0)
            r = zc - mu
            cov = r.T @ r / max(len(zc) - 1, 1)
            cov = (1 - self.shrinkage) * cov + self.shrinkage * eye
            sign, logdet = np.linalg.slogdet(cov)
            self.means_.append(mu)
            self.inv_.append(np.linalg.pinv(cov))
            self.logdet_.append(logdet if sign > 0 else np.log(1e-12))
        return self

    def _fill(self, x: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(x), x, self.median_)

    def decision(self, x: np.ndarray) -> np.ndarray:
        z = (self._fill(x) - self.mean_) / self.scale_
        cols = []
        for mu, inv, ld in zip(self.means_, self.inv_, self.logdet_):
            r = z - mu
            cols.append(-0.5 * (ld + np.einsum("ij,jk,ik->i", r, inv, r)))
        return np.column_stack(cols)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        s = self.decision(x)
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.decision(x), axis=1)]


def balanced_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def choose_shrinkage(x: np.ndarray, y: np.ndarray, cells: np.ndarray) -> float:
    """Leave-one-training-cell-out inside the training set (RTX: grouped CV)."""
    folds = np.unique(cells)
    if len(folds) < 3:
        return 0.25
    best = None
    for sh in QDA_SHRINKAGES:
        ys, ps = [], []
        for f in folds:
            tr, te = cells != f, cells == f
            if set(y[tr]) != set(y):
                continue
            ys.append(y[te])
            ps.append(RegularizedQDA(sh).fit(x[tr], y[tr]).predict(x[te]))
        if ys:
            score = balanced_accuracy(np.concatenate(ys), np.concatenate(ps))
            if best is None or (score, -abs(sh - 0.25)) > best[:2]:
                best = (score, -abs(sh - 0.25), sh)
    return best[2] if best else 0.25


# --------------------------------------------------------------------------- Arsenal


class StandardizedArsenal:
    """Arsenal behind the RTX fold-level standardization (one mean/std over the
    training windows), so the saved object predicts from raw watts."""

    def __init__(self, seed: int, n_jobs: int, **params):
        self.seed, self.n_jobs, self.params = seed, n_jobs, params

    def fit(self, x: np.ndarray, y: np.ndarray) -> StandardizedArsenal:
        from aeon.classification.convolution_based import Arsenal

        self.mean_ = float(np.mean(x, dtype=np.float64))
        sd = float(np.std(x, dtype=np.float64))
        self.scale_ = sd if np.isfinite(sd) and sd > 1e-8 else 1.0
        self.model_ = Arsenal(random_state=self.seed, n_jobs=self.n_jobs, **self.params)
        # Each member's RidgeClassifierCV sees far more ROCKET features than
        # windows, so sklearn warns about ill-conditioned solves; the ridge
        # penalty handles that and the warnings are only noise.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(self._z(x), y)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def _z(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean_) / self.scale_).astype(np.float32)[:, None, :]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(self._z(x))


# --------------------------------------------------------------------------- cache


def fit_or_load(name: str, factory, x, y, spec: dict, cache: Path, retrain: bool):
    import joblib

    key = digest(spec)
    path = cache / f"{name}_{spec['label']}_{key}.joblib"
    if path.exists() and not retrain:
        print(f"  {name:8s} {spec['label']:5s}: cached {path.name}")
        return joblib.load(path), path, 0.0
    t0 = time.time()
    model = factory().fit(x, y)
    took = time.time() - t0
    cache.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    path.with_suffix(".json").write_text(json.dumps({**spec, "fit_s": took}, indent=1, default=str))
    print(f"  {name:8s} {spec['label']:5s}: fitted in {took:.0f} s -> {path.name}")
    return model, path, took


# --------------------------------------------------------------------------- scoring


def run_votes(meta: pd.DataFrame, proba: np.ndarray, classes: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(proba, columns=classes)
    df["run_id"] = meta["run_id"].to_numpy()
    mean = df.groupby("run_id", sort=False)[list(classes)].mean()
    return pd.DataFrame({"run_id": mean.index, "predicted": mean.idxmax(axis=1).to_numpy()})


def scores(df: pd.DataFrame, truth: str, pred: str) -> dict:
    ok = df[truth] == df[pred]
    cells = df.assign(ok=ok).groupby(["model", "batch", "seq"])["ok"].mean()
    per_class = df.assign(ok=ok).groupby(truth)["ok"].mean().round(4).to_dict()
    per_model = df.assign(ok=ok).groupby("model")["ok"].mean().round(4).to_dict()
    worst = cells.idxmin()
    return dict(
        n=int(len(df)),
        accuracy=round(float(ok.mean()), 4),
        balanced=round(balanced_accuracy(df[truth].to_numpy(), df[pred].to_numpy()), 4),
        normalized=round(float(cells.mean()), 4),
        worst_cell=dict(model=worst[0], batch=int(worst[1]), seq=int(worst[2]), acc=round(float(cells.min()), 4)),
        per_class=per_class,
        per_model=per_model,
    )


def grid(df: pd.DataFrame, truth: str, pred: str, train: set) -> str:
    """Run accuracy per model in a batch x seq grid; * marks training cells."""
    out = []
    df = df.assign(ok=df[truth] == df[pred])
    batches = sorted(set(df["batch"]) | {b for b, _ in train})
    seqs = sorted(set(df["seq"]) | {s for _, s in train})
    for m, g in df.groupby("model"):
        acc = g.groupby(["batch", "seq"])["ok"].mean()
        out.append(f"  {m}  (rows batch, columns seq; * = training cell)")
        out.append("      " + "".join(f"{s:>7d}" for s in seqs))
        for b in batches:
            cells = []
            for s in seqs:
                if (b, s) in train:
                    cells.append("      *")
                elif (b, s) in acc.index:
                    cells.append(f"{100 * acc[(b, s)]:6.0f}%")
                else:
                    cells.append("      .")
            out.append(f"  {b:4d}" + "".join(cells))
    return "\n".join(out)


# --------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("paths", nargs="+", help="*_sweep folders or *_work folders")
    p.add_argument("--train-batches", default="4,6")
    p.add_argument("--train-seqs", default="128,256")
    p.add_argument("--window-s", type=float, default=2.0)
    p.add_argument("--windows-per-run", type=int, default=16)
    p.add_argument("--guard-s", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--labels", default="mode,joint")
    p.add_argument("--classifiers", default="qda,arsenal")
    p.add_argument("--features", choices=sorted(FEATURE_SETS), default="enhanced", help="QDA feature set")
    p.add_argument("--n-jobs", type=int, default=-1, help="Arsenal workers")
    p.add_argument("--retrain", action="store_true", help="fit again, overwrite the cache")
    p.add_argument("--cache", default="results/ood", help="holds _windows/ and _model_cache/")
    p.add_argument("--out")
    a = p.parse_args()

    wc = WindowConfig(a.window_s, a.windows_per_run, a.guard_s, a.seed)
    tb = [int(x) for x in a.train_batches.split(",")]
    ts = [int(x) for x in a.train_seqs.split(",")]
    train_cells = {(b, s) for b in tb for s in ts}
    labels = [x.strip() for x in a.labels.split(",") if x.strip()]
    clfs = [x.strip() for x in a.classifiers.split(",") if x.strip()]
    cache = Path(a.cache)

    runs = [r for d in work_dirs(a.paths) if (r := load_run(d))]
    if not runs:
        sys.exit("no usable runs")
    tag = next((Path(x).name.removesuffix("_sweep") for x in a.paths if x.rstrip("/").endswith("_sweep")), "runs")
    name = f"{tag}_b{'-'.join(map(str, tb))}_s{'-'.join(map(str, ts))}"
    name += "" if a.features == "enhanced" else f"_{a.features}"
    # A partial run (one classifier, one label) must not overwrite a full one.
    name += "" if a.classifiers == "qda,arsenal" else "_" + a.classifiers.replace(",", "-")
    name += "" if a.labels == "mode,joint" else "_" + a.labels.replace(",", "-")
    out = Path(a.out) if a.out else cache / name
    out.mkdir(parents=True, exist_ok=True)

    # The dataset, as the RTX study asked for before every experiment.
    rdf = pd.DataFrame(runs)
    rdf["joint"] = rdf["model"] + "__" + rdf["mode"]
    per_cell = rdf.groupby(["batch", "seq"])["joint"].nunique()
    full = per_cell[per_cell == rdf["joint"].nunique()]
    rdf = rdf.merge(full.reset_index()[["batch", "seq"]], on=["batch", "seq"])
    print(
        f"dataset: {len(rdf)} runs, {rdf['joint'].nunique()} classes, {len(full)} cells "
        f"(batch {sorted(map(int, rdf['batch'].unique()))}, seq {sorted(map(int, rdf['seq'].unique()))}), "
        f"{rdf.groupby(['batch', 'seq', 'joint']).size().max()} run(s) per class per cell"
    )
    runs = [r for r in runs if r["run_id"] in set(rdf["run_id"])]
    values, meta = build_dataset(runs, wc, cache / "_windows")
    meta["joint"] = meta["model"] + "__" + meta["mode"]
    meta["cell"] = "b" + meta["batch"].astype(str) + "_s" + meta["seq"].astype(str)
    is_train = np.array([(b, s) in train_cells for b, s in zip(meta["batch"], meta["seq"])])
    if not is_train.any() or is_train.all():
        sys.exit("the training rectangle selects no runs, or all of them")
    tr_m, te_m = meta[is_train].reset_index(drop=True), meta[~is_train].reset_index(drop=True)
    print(
        f"split: train {tr_m['run_id'].nunique()} runs / {len(tr_m)} windows "
        f"(batch {tb} x seq {ts}), test {te_m['run_id'].nunique()} runs / {len(te_m)} windows"
    )
    feats = FEATURE_SETS[a.features]
    fx = meta[feats].to_numpy(dtype=float)
    train_ids = sorted(tr_m["run_id"].unique())

    summary = dict(
        dataset=dict(runs=len(rdf), test_runs=int(te_m["run_id"].nunique()), train_runs=len(train_ids)),
        window=asdict(wc),
        train_batches=tb,
        train_seqs=ts,
        arsenal=ARSENAL_PARAMS,
        results={},
    )
    run_rows, win_rows = [], []
    run_info = rdf.set_index("run_id")[["model", "mode", "batch", "seq", "joint"]]
    for label in labels:
        y = meta[label].to_numpy()
        base = dict(
            version=CACHE_VERSION, label=label, window=asdict(wc), train_runs=train_ids,
            classes=sorted(set(y[is_train])),
        )
        probas = {}
        if "qda" in clfs:
            sh = choose_shrinkage(fx[is_train], y[is_train], meta["cell"].to_numpy()[is_train])
            model, path, _ = fit_or_load(
                "qda", lambda sh=sh: RegularizedQDA(sh), fx[is_train], y[is_train],
                {**base, "clf": "qda", "shrinkage": sh, "features": feats}, cache / "_model_cache", a.retrain,
            )
            probas["qda"] = (model.predict_proba(fx[~is_train]), model.classes_)
            summary["results"].setdefault(label, {})["qda_shrinkage"] = model.shrinkage
        if "arsenal" in clfs:
            model, path, _ = fit_or_load(
                "arsenal", lambda: StandardizedArsenal(a.seed, a.n_jobs, **ARSENAL_PARAMS),
                values[is_train], y[is_train],
                {**base, "clf": "arsenal", "params": ARSENAL_PARAMS, "seed": a.seed}, cache / "_model_cache", a.retrain,
            )
            probas["arsenal"] = (model.predict_proba(values[~is_train]), model.classes_)
        if len(probas) == 2:
            (pq, cq), (pa, ca) = probas["qda"], probas["arsenal"]
            pa = pd.DataFrame(pa, columns=ca)[list(cq)].to_numpy()  # same class order
            probas["ensemble"] = ((pq + pa) / 2, cq)

        for clf, (proba, classes) in probas.items():
            wp = classes[np.argmax(proba, axis=1)]
            wdf = te_m[["run_id", "model", "mode", "batch", "seq", "joint", "window"]].assign(
                label=label, clf=clf, predicted=wp
            )
            rv = run_votes(te_m, proba, classes).join(run_info, on="run_id").assign(label=label, clf=clf)
            res = {}
            for level, df in (("window", wdf), ("run", rv)):
                df = df.copy()
                if label == "joint":
                    df["pred_mode"] = df["predicted"].str.split("__").str[1]
                    df["pred_model"] = df["predicted"].str.split("__").str[0]
                    res[level] = dict(
                        joint=scores(df, "joint", "predicted"),
                        mode=scores(df, "mode", "pred_mode"),
                        model=scores(df, "model", "pred_model"),
                    )
                else:
                    res[level] = dict(mode=scores(df, "mode", "predicted"))
            summary["results"].setdefault(label, {})[clf] = res
            run_rows.append(rv)
            win_rows.append(wdf)

    pd.concat(run_rows).to_csv(out / "predictions_run.csv", index=False)
    pd.concat(win_rows).to_csv(out / "predictions_window.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # ---- report
    print("\nstrict parameter OOD -- test cells only (accuracy %; window-level | run-level)")
    print(f"{'label':6s} {'clf':9s} {'score':6s} {'win':>6s} {'run':>6s} {'balanced':>8s} {'normalized':>10s}  worst cell (run)")
    for label, byclf in summary["results"].items():
        for clf, res in byclf.items():
            if clf == "qda_shrinkage":
                continue
            for score in res["run"]:
                w, r = res["window"][score], res["run"][score]
                wc_ = r["worst_cell"]
                print(
                    f"{label:6s} {clf:9s} {score:6s} {100 * w['accuracy']:6.1f} {100 * r['accuracy']:6.1f} "
                    f"{100 * r['balanced']:8.1f} {100 * r['normalized']:10.1f}  "
                    f"{wc_['model']} b{wc_['batch']} s{wc_['seq']} {100 * wc_['acc']:.0f}%"
                )
    print("\nmode accuracy per true class and per model (run-level)")
    for label, byclf in summary["results"].items():
        for clf, res in byclf.items():
            if clf == "qda_shrinkage":
                continue
            m = res["run"]["mode"]
            pc = "  ".join(f"{k} {100 * v:.0f}%" for k, v in m["per_class"].items())
            pm = "  ".join(f"{k} {100 * v:.0f}%" for k, v in m["per_model"].items())
            print(f"  {label:6s} {clf:9s} {pc}  |  {pm}")
    allrun = pd.concat(run_rows)
    for label in labels:
        for clf in allrun[allrun["label"] == label]["clf"].unique():
            df = allrun[(allrun["label"] == label) & (allrun["clf"] == clf)].copy()
            if label == "joint":
                df["predicted"] = df["predicted"].str.split("__").str[1]
            print(f"\nmode accuracy grid, label={label}, {clf} (run-level)")
            print(grid(df, "mode", "predicted", train_cells))
    print(f"\nresults: {out}")


if __name__ == "__main__":
    main()
