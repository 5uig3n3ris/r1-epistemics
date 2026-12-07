"""Black-box baselines: token entropy, semantic entropy, verbalized confidence (with bootstrap CIs)."""
import argparse
import json

import numpy as np
from tqdm import tqdm

from r1epi import model as M
from r1epi.calibration import auroc_error_detection, bootstrap_ci, ece
from r1epi.config import add_model_args, run_dir
from r1epi.results import load_generations, load_jsonl, num
from r1epi.uncertainty import (CONF_PROMPT, NLIClusterer, mean_token_entropy,
                               parse_confidence, semantic_entropy)


def main():
    ap = add_model_args(argparse.ArgumentParser())
    ap.add_argument("--dataset", default="triviaqa")
    ap.add_argument("--nli-device", default=None, help="cpu/cuda for the NLI clusterer (default: auto)")
    ap.add_argument("--k", type=int, default=10, help="samples for semantic entropy")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="budget per sampled answer (default 64; 1024 with --think so traces can finish)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true",
                    help="skip sampling; recompute metrics from an existing baselines.jsonl")
    a = ap.parse_args()
    budget = a.max_new_tokens or (1024 if a.think else 64)

    d = run_dir(a.out, a.model, a.dataset)
    rows = []
    if a.reuse and (d / "baselines.jsonl").exists():
        rows = load_jsonl(d / "baselines.jsonl")
        recs = []
    else:
        recs, _ = load_generations(d, drop_truncated=True)
        tok, model = M.load(a.model, a.dtype, a.device, a.int8)
        nli = NLIClusterer(device=a.nli_device)
    for r in tqdm(recs):
        samples = M.sample_answers(model, tok, r["question"], k=a.k, think=a.think, max_new_tokens=budget)
        valid = [s for s in samples if s]  # drop truncated think-samples ("") instead of clustering them
        se = semantic_entropy(nli.cluster(r["question"], valid)) if len(valid) >= 2 else None
        conf = parse_confidence(
            M.generate_text(model, tok, CONF_PROMPT.format(q=r["question"], a=r["answer"]), think=False))
        te = mean_token_entropy(r["entropies"], r["think_end_idx"])
        rows.append({
            "id": r["id"], "correct": r["correct"],
            "token_entropy": None if np.isnan(te) else te,
            "semantic_entropy": se, "n_valid_samples": len(valid),
            "verbalized_conf": conf,
        })
    if recs:  # only rewrite baselines.jsonl if we actually sampled
        with open(d / "baselines.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    y = np.array([r["correct"] for r in rows]).astype(int)
    te = np.array([num(r["token_entropy"]) for r in rows])
    se = np.array([num(r["semantic_entropy"]) for r in rows])
    vc = np.array([num(r["verbalized_conf"]) for r in rows])

    def auroc(unc, label=None):
        m = np.isfinite(unc)
        try:
            out = bootstrap_ci(auroc_error_detection, unc[m], y[m], n_boot=a.n_boot, seed=a.seed)
        except ValueError:  # e.g. no parsed rows, or only one class among them
            out = {"point": None, "lo": None, "hi": None, "n_boot_valid": 0,
                   "note": f"undefined: {int(m.sum())} usable rows, classes={sorted(set(y[m].tolist()))}"}
            print(f"WARNING: AUROC undefined ({out['note']})")
        out["n"] = int(m.sum())
        return out

    parsed = np.isfinite(vc)
    res = {
        "n": len(rows),
        "accuracy": bootstrap_ci(lambda c: c.mean(), y, n_boot=a.n_boot, seed=a.seed),
        "auroc": {
            "token_entropy": auroc(te),
            "semantic_entropy": auroc(se),
            "verbalized": auroc(1 - vc),  # parsed rows only
            "verbalized_imputed_0.5": auroc(1 - np.where(parsed, vc, 0.5)),  # sensitivity check
        },
        "ece_verbalized": bootstrap_ci(ece, vc[parsed], y[parsed], n_boot=a.n_boot, seed=a.seed)
                          if parsed.any() else None,
        "verbalized_parse_fail_rate": float(1 - parsed.mean()),
    }
    json.dump(res, open(d / "baseline_metrics.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
