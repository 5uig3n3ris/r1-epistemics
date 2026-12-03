"""Linear probes on hidden states: does layer l linearly encode 'this answer will be correct'?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _clf(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def layerwise_auroc(X, y, C: float = 0.01, folds: int = 5, seed: int = 0, groups=None):
    """X: (N, L, d), y: (N,) 1=correct. Returns cross-validated AUROC per layer
    for predicting correctness from the hidden state.

    This curve is *descriptive*: taking its max and reporting it as performance is
    optimistically biased (the layer is chosen on the same folds it is scored on).
    Use ``heldout_probe`` for an honest number. If ``groups`` is given (e.g. question
    ids), no group is split across folds.
    """
    y = np.asarray(y).astype(int)
    if groups is None:
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    else:
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    out = []
    for l in range(X.shape[1]):
        p = cross_val_predict(_clf(C), X[:, l].astype(np.float32), y, cv=cv,
                              groups=groups, method="predict_proba")[:, 1]
        out.append(roc_auc_score(y, p))
    return np.array(out)


def heldout_probe(X, y, groups=None, test_size: float = 0.25, C: float = 0.01,
                  folds: int = 5, seed: int = 0) -> dict:
    """Pick the best layer on a dev split only, then score it once on a held-out test split.

    1. Split by group (default: each example is its own group), stratified by label.
       The test fraction is 1/round(1/test_size), so 0.25 -> exactly 25%.
    2. On the dev split only: cross-validated per-layer AUROC -> choose the best layer.
    3. Fit one probe on all dev data at that layer; score the untouched test split.

    The test split never influences layer choice or probe weights, so ``test_auroc`` is an
    unbiased estimate (unlike max-over-layers of a CV curve). Returns the test indices and
    scores so baselines can be compared on exactly the same examples.
    """
    y = np.asarray(y).astype(int)
    N = len(y)
    groups = np.arange(N) if groups is None else np.asarray(groups)
    n_splits = max(2, round(1 / test_size))
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    dev, test = next(splitter.split(np.zeros(N), y, groups))
    if len(np.unique(y[test])) < 2 or len(np.unique(y[dev])) < 2:
        raise ValueError("Need both correct and incorrect answers in dev and test splits.")

    dev_curve = layerwise_auroc(X[dev], y[dev], C=C, folds=folds, seed=seed, groups=groups[dev])
    best = int(dev_curve.argmax())
    clf = _clf(C).fit(X[dev, best].astype(np.float32), y[dev])
    scores = clf.predict_proba(X[test, best].astype(np.float32))[:, 1]
    return {
        "best_layer": best,
        "dev_layer_auroc": dev_curve,
        "dev_idx": dev,
        "test_idx": test,
        "test_scores": scores,  # P(correct)
        "test_auroc": float(roc_auc_score(y[test], scores)),
    }


def probe_direction(X_layer, y, C: float = 0.01):
    """Fit a probe on one layer; return the unit 'correctness direction' in raw
    activation space (for steering / patching experiments)."""
    clf = _clf(C).fit(X_layer.astype(np.float32), np.asarray(y).astype(int))
    scaler, lr = clf.steps[0][1], clf.steps[1][1]
    w = lr.coef_[0] / scaler.scale_
    return w / np.linalg.norm(w)
