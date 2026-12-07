"""Compare held-out probe vs. baseline AUROC (with bootstrap CIs) across every model that has results."""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAN = float("nan")


def ci_of(d):
    """dict with point/lo/hi -> (point, lo, hi); None -> NaNs."""
    if not d or d.get("point") is None:
        return (NAN, NAN, NAN)
    return tuple(NAN if d.get(k) is None else d[k] for k in ("point", "lo", "hi"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="triviaqa")
    ap.add_argument("--out", default="results")
    ap.add_argument("--vs", default="semantic_entropy", choices=["semantic_entropy", "token_entropy", "verbalized"],
                    help="baseline for the probe-minus-baseline gap (H3)")
    a = ap.parse_args()

    rows = []
    for pm in sorted(pathlib.Path(a.out).glob(f"*/{a.dataset}/probe_metrics.json")):
        m = json.load(open(pm))
        if "test_auroc" not in m:
            print(f"Skipping {pm}: old format (no held-out result). Re-run scripts/03_probe.py.")
            continue
        hb = m["heldout_baselines"]
        rows.append({
            "model": pm.parent.parent.name,
            "probe": ci_of(m["test_auroc"]),
            "semantic_entropy": ci_of(hb.get("semantic_entropy", {}).get("auroc")),
            "token_entropy": ci_of(hb.get("token_entropy", {}).get("auroc")),
            "gap": ci_of(hb.get(a.vs, {}).get("probe_minus_baseline")),
            "layer": m["selected_layer"], "n_test": m["n_test"],
        })
    if not rows:
        raise SystemExit("No results found. Run scripts 01-03 first.")

    f = lambda t: "   n/a" if np.isnan(t[0]) else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    print(f"{'model':36s} {'probe (held-out)':22s} {'sem. entropy':22s} {'tok. entropy':22s} gap vs {a.vs}")
    for r in rows:
        g = "n/a" if np.isnan(r["gap"][0]) else f"{r['gap'][0]:+.3f} [{r['gap'][1]:+.3f}, {r['gap'][2]:+.3f}]"
        print(f"{r['model']:36s} {f(r['probe']):22s} {f(r['semantic_entropy']):22s} {f(r['token_entropy']):22s} {g}"
              f"   (layer {r['layer']}, n_test={r['n_test']})")

    x = np.arange(len(rows))
    plt.figure(figsize=(6, 3.5))
    for i, (lab, key) in enumerate([("probe (held-out)", "probe"), ("semantic entropy", "semantic_entropy"),
                                    ("token entropy", "token_entropy")]):
        pt = np.array([r[key][0] for r in rows])
        lo = np.array([r[key][1] for r in rows]); hi = np.array([r[key][2] for r in rows])
        plt.bar(x + (i - 1) * 0.27, pt, 0.27, label=lab,
                yerr=np.vstack([pt - lo, hi - pt]), capsize=2, error_kw={"lw": 0.8})
    plt.xticks(x, [r["model"].replace("DeepSeek-R1-Distill-", "R1-") for r in rows], rotation=15, fontsize=7)
    plt.ylim(0.4, 1); plt.ylabel("AUROC (error detection), 95% CI"); plt.legend(fontsize=7); plt.tight_layout()
    out = pathlib.Path(a.out) / f"scaling_{a.dataset}.png"
    plt.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main()
