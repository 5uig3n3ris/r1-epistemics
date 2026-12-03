"""Layer-wise linear probe with held-out layer selection, vs. black-box baselines (bootstrap CIs).

Protocol: split by question id -> choose the layer by CV on the dev split only -> score once on
the untouched test split. Baselines are scored on those same test examples, and the probe-minus-
baseline gap gets a paired bootstrap CI.
"""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from r1epi.calibration import auroc_error_detection, bootstrap_ci, paired_bootstrap_diff
from r1epi.config import add_model_args, run_dir
from r1epi.probing import heldout_probe
from r1epi.results import load_jsonl, load_run, num

# (name, key in baselines.jsonl, converts the stored value to "higher = less trustworthy")
BASELINES = [
    ("token_entropy", "token_entropy", lambda v: v),
    ("semantic_entropy", "semantic_entropy", lambda v: v),
    ("verbalized", "verbalized_conf", lambda v: 1 - v),
]


def main():
    ap = add_model_args(argparse.ArgumentParser())
    ap.add_argument("--dataset", default="triviaqa")
    ap.add_argument("--test-size", type=float, default=0.25, help="held-out fraction (0.25 -> exactly 25%%)")
    ap.add_argument("--C", type=float, default=0.01, help="inverse L2 strength of the probe")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d = run_dir(a.out, a.model, a.dataset)
    recs, X = load_run(d)
    y = np.array([r["correct"] for r in recs]).astype(int)
    ids = np.array([r["id"] for r in recs])
    print(f"N={len(y)}, accuracy={y.mean():.3f}, hidden={X.shape}")

    h = heldout_probe(X, y, groups=ids, test_size=a.test_size, C=a.C, seed=a.seed)
    ti, yt = h["test_idx"], y[h["test_idx"]]
    unc_probe = 1 - h["test_scores"]  # probe's P(wrong); AUROC identical to predicting correctness
    probe_ci = bootstrap_ci(auroc_error_detection, unc_probe, yt, n_boot=a.n_boot, seed=a.seed)
    print(f"Layer {h['best_layer']} chosen on dev (dev CV AUROC {h['dev_layer_auroc'][h['best_layer']]:.3f}); "
          f"held-out test AUROC {probe_ci['point']:.3f} "
          f"[{probe_ci['lo']:.3f}, {probe_ci['hi']:.3f}] (n_test={len(ti)})")

    heldout_baselines = {}
    bpath = d / "baselines.jsonl"
    if bpath.exists():
        by_id = {r["id"]: r for r in load_jsonl(bpath)}
        for name, key, to_unc in BASELINES:
            raw = np.array([num(by_id[i][key]) if i in by_id else np.nan for i in ids[ti]])
            unc = to_unc(raw)
            m = np.isfinite(unc)
            if m.sum() < 20 or len(np.unique(yt[m])) < 2:
                print(f"  {name}: too few usable test examples ({int(m.sum())}); skipped")
                continue
            ci = bootstrap_ci(auroc_error_detection, unc[m], yt[m], n_boot=a.n_boot, seed=a.seed)
            diff = paired_bootstrap_diff(auroc_error_detection, unc_probe[m], unc[m], yt[m],
                                         n_boot=a.n_boot, seed=a.seed)
            heldout_baselines[name] = {"auroc": {**ci, "n": int(m.sum())},
                                       "probe_minus_baseline": diff}
            print(f"  {name:17s} AUROC {ci['point']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}]  "
                  f"probe - baseline = {diff['point']:+.3f} [{diff['lo']:+.3f}, {diff['hi']:+.3f}]  (n={int(m.sum())})")
    else:
        print("No baselines.jsonl found; run scripts/02_baselines.py to compare against baselines.")

    plt.figure(figsize=(6, 3.5))
    plt.plot(h["dev_layer_auroc"], label="probe, dev-split CV")
    plt.axvline(h["best_layer"], c="gray", lw=0.8, ls="-.", label=f"selected layer {h['best_layer']}")
    plt.scatter([h["best_layer"]], [probe_ci["point"]], c="C3", zorder=3,
                label=f"held-out test AUROC {probe_ci['point']:.2f}")
    plt.vlines(h["best_layer"], probe_ci["lo"], probe_ci["hi"], colors="C3")
    for (name, _, _), c, ls in zip(BASELINES, ["C2", "C1", "C4"], [":", "--", "-."]):
        if name in heldout_baselines:
            plt.axhline(heldout_baselines[name]["auroc"]["point"], c=c, ls=ls, lw=1,
                        label=f"{name.replace('_', ' ')} (test)")
    plt.xlabel("layer"); plt.ylabel("AUROC (error detection)"); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(d / "probe_vs_baselines.png", dpi=150)

    out = {
        "n": len(y), "n_dev": len(h["dev_idx"]), "n_test": len(ti),
        "accuracy_test": float(yt.mean()),
        "selected_layer": h["best_layer"],
        "dev_layer_auroc": h["dev_layer_auroc"].tolist(),
        "test_auroc": probe_ci,
        "heldout_baselines": heldout_baselines,
        "config": {"test_size": a.test_size, "C": a.C, "seed": a.seed, "n_boot": a.n_boot},
    }
    json.dump(out, open(d / "probe_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
