import numpy as np

from r1epi.calibration import auroc_error_detection, ece
from r1epi.grading import extract_answer, is_correct
from r1epi.probing import layerwise_auroc, probe_direction
from r1epi.uncertainty import mean_token_entropy, parse_confidence, semantic_entropy


def test_grading():
    assert is_correct("The Eiffel Tower.", ["Eiffel Tower"])
    assert not is_correct("Big Ben", ["Eiffel Tower"])
    assert not is_correct("", ["x"])
    assert extract_answer("<think>hmm</think>\n\nParis") == "Paris"


def test_ece_and_auroc():
    assert ece([1.0, 0.0], [1, 0]) == 0.0
    assert ece([1.0, 1.0], [0, 0]) == 1.0
    assert auroc_error_detection([0.9, 0.8, 0.1, 0.2], [0, 0, 1, 1]) == 1.0


def test_semantic_entropy():
    assert semantic_entropy([0, 0, 0, 0]) == 0.0
    assert abs(semantic_entropy([0, 1]) - np.log(2)) < 1e-9


def test_misc():
    assert parse_confidence("85") == 0.85
    assert parse_confidence("no idea") is None
    assert mean_token_entropy([5, 5, 1, 1], think_end_idx=1) == 1.0


def test_probe_recovers_planted_signal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    X = rng.normal(size=(300, 3, 16))
    X[:, 1, 0] += 3 * y  # only layer 1 carries signal
    au = layerwise_auroc(X, y)
    assert au.argmax() == 1 and au[1] > 0.9
    w = probe_direction(X[:, 1], y)
    assert abs(np.linalg.norm(w) - 1) < 1e-6 and np.argmax(np.abs(w)) == 0


def test_config(tmp_path):
    from r1epi.config import resolve_model, run_dir

    assert resolve_model("base").endswith("DeepSeek-R1-Distill-Qwen-7B")
    assert resolve_model("org/custom") == "org/custom"
    assert run_dir(str(tmp_path), "small", "triviaqa").parts[-2:] == ("DeepSeek-R1-Distill-Qwen-1.5B", "triviaqa")


# ---------------------------------------------------------------- bootstrap CIs
def test_bootstrap_ci_and_paired_diff():
    from r1epi.calibration import bootstrap_ci, paired_bootstrap_diff

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = y + rng.normal(0, 0.8, 400)   # informative score (higher = more likely y=1)
    noise = rng.normal(size=400)
    f = lambda s, c: auroc_error_detection(-s, c)  # -s: high score = correct = *less* uncertain

    ci = bootstrap_ci(f, good, y, n_boot=300)
    assert ci["lo"] <= ci["point"] <= ci["hi"] and ci["hi"] - ci["lo"] < 0.15
    assert ci["n_boot_valid"] == 300

    d = paired_bootstrap_diff(f, good, noise, y, n_boot=300)
    assert d["point"] > 0.2 and d["lo"] > 0           # informative beats noise, CI excludes 0
    d0 = paired_bootstrap_diff(f, good, good, y, n_boot=50)
    assert d0["point"] == 0 and d0["lo"] == 0 == d0["hi"]


def test_bootstrap_skips_single_class_resamples_but_fails_loudly_on_full_data():
    import pytest
    from r1epi.calibration import bootstrap_ci

    y = np.array([1] * 19 + [0])          # many resamples contain no negative -> skipped
    s = np.linspace(0, 1, 20)
    ci = bootstrap_ci(lambda u, c: auroc_error_detection(u, c), s, y, n_boot=200)
    assert 0 < ci["n_boot_valid"] < 200
    with pytest.raises(ValueError):       # full sample single-class -> error, not silent NaN
        bootstrap_ci(lambda u, c: auroc_error_detection(u, c), s, np.ones(20, int))


# ---------------------------------------------------------------- held-out layer selection
def test_heldout_probe_planted_signal_and_disjoint_splits():
    from r1epi.probing import heldout_probe

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    X = rng.normal(size=(400, 4, 16))
    X[:, 2, 0] += 3 * y                   # only layer 2 carries signal
    h = heldout_probe(X, y, test_size=0.25)
    assert h["best_layer"] == 2 and h["test_auroc"] > 0.9
    assert not set(h["dev_idx"]) & set(h["test_idx"])
    assert len(h["dev_idx"]) + len(h["test_idx"]) == 400
    assert len(h["test_idx"]) == 100      # test_size=0.25 -> exactly 1/4
    assert len(h["test_scores"]) == len(h["test_idx"])


def test_heldout_probe_has_no_selection_bias_on_pure_noise():
    from r1epi.probing import heldout_probe

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    X = rng.normal(size=(400, 30, 8))     # 30 layers of pure noise: true AUROC = 0.5
    h = heldout_probe(X, y)
    assert abs(h["test_auroc"] - 0.5) < 0.12  # held-out score stays near chance
    # the dev curve's max is, by construction, the optimistic number we refuse to report
    assert h["dev_layer_auroc"].max() >= h["dev_layer_auroc"].mean()


def test_heldout_probe_never_splits_a_group():
    from r1epi.probing import heldout_probe

    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(100), 3)  # 3 examples per question
    y = np.repeat(rng.integers(0, 2, 100), 3)
    X = rng.normal(size=(300, 2, 8))
    h = heldout_probe(X, y, groups=groups)
    assert not set(groups[h["dev_idx"]]) & set(groups[h["test_idx"]])


# ---------------------------------------------------------------- think-mode answer extraction
def test_answer_from_ids():
    from r1epi.grading import answer_from_ids

    dec = lambda ids: " ".join(map(str, ids))
    END = 99
    assert answer_from_ids([1, 2, END, 7, 8], END, dec, think=True) == "7 8"
    assert answer_from_ids([1, 2, END, 7, 8], END, dec, think=False) == "7 8"
    assert answer_from_ids([1, 2, 3], END, dec, think=True) == ""        # truncated trace: no answer
    assert answer_from_ids([1, 2, 3], END, dec, think=False) == "1 2 3"  # no-think: whole text
    assert answer_from_ids([1, 2, 3], None, dec, think=True) == "1 2 3"  # tokenizer has no </think>
    assert is_correct(answer_from_ids([1, 2, 3], END, dec, think=True), ["1 2 3"]) is False


# ---------------------------------------------------------------- loading
def test_load_run_drops_truncated_consistently(tmp_path):
    import json
    from r1epi.results import load_run

    recs = [{"id": "a", "correct": True}, {"id": "b", "correct": False, "truncated": True},
            {"id": "c", "correct": False, "truncated": False}]
    (tmp_path / "generations.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    np.save(tmp_path / "hidden_last_prompt_token.npy", np.arange(3 * 2 * 4).reshape(3, 2, 4))
    kept, X = load_run(tmp_path)
    assert [r["id"] for r in kept] == ["a", "c"]
    assert X.shape == (2, 2, 4) and X[1, 0, 0] == 2 * 2 * 4   # row 'c' (index 2), not row 'b'
