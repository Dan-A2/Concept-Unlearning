"""Known-answer tests for the retain-overlap helpers (experiments/retain_overlap/overlap.py)."""
import numpy as np

from experiments.retain_overlap import overlap as ov


def test_ngram_hashes_detect_shared_13gram():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 128000, 100)
    b = np.concatenate([rng.integers(0, 128000, 40), a[30:43], rng.integers(0, 128000, 40)])
    ha, hb = ov.ngram_hashes(a), ov.ngram_hashes(b)
    assert len(ha) == 88 and len(ov.ngram_hashes(a[:12])) == 0
    shared = np.isin(hb, ha)
    assert shared.sum() == 1 and shared[40]                 # exactly the copied 13-gram
    assert not np.isin(ov.ngram_hashes(a[:50] + 1), ha).any()


def test_member_splits_per_window():
    ref = np.array([1, 5, 9], np.uint64)
    hs = [np.array([1, 2], np.uint64), np.array([], np.uint64), np.array([9, 9, 4], np.uint64)]
    m = ov.member(hs, np.unique(ref))
    assert [x.tolist() for x in m] == [[True, False], [], [True, True, False]]


def test_consumed_prefix():
    # WMDP-like: 2 topics, forget far larger than 500 steps -> 250 batches of 4 per topic.
    assert ov.consumed_chunks("RMU", 2, [6111, 1500], [12221, 3000], [2900, 2100]) == [1000, 1000]
    # LoKU importance (200 batches of 2 = 400 chunks) stays inside the main-loop prefix.
    assert ov.consumed_chunks("LoKU+FILA", 2, [6111, 1500], [12221, 3000], [2900, 2100]) == [1000, 1000]
    # TOFU-like: 400 forget items -> 100 steps -> first 400 of 3600 retain items.
    assert ov.consumed_chunks("NPO", 1, [100], [200], [3600]) == [400]
    # A retain list shorter than the steps is wrapped, i.e. fully used.
    assert ov.consumed_chunks("GA", 1, [475], [950], [120]) == [120]


def test_stratified_subsets_disjoint_proportional_and_binned():
    from experiments.retain_overlap import stratified_windows as w
    n_win = {0: 300, 1: 250, 2: 230, 3: 170}                   # four "books", 950 windows
    pool = {d: list(range(m)) for d, m in n_win.items()}
    rec, notes = w.stratified_subsets(pool, n_win, "test")
    assert rec["R"] == 10 and all(len(s) == 60 for s in rec["subsets"])
    flat = [tuple(x) for s in rec["subsets"] for x in s]
    assert len(set(flat)) == 600                                 # disjoint
    assert rec["quota_per_subset"] == {0: 19, 1: 16, 2: 14, 3: 11}   # 60 x length share, largest remainder
    for d, m in n_win.items():                                   # even over the 5 position bins
        counts = np.bincount([int(5 * x / m) for dd, x in flat if dd == d], minlength=5)
        assert counts.max() - counts.min() <= 1, (d, counts)
    assert rec == w.stratified_subsets(pool, n_win, "test")[0]   # seeded


def test_stratified_subsets_small_corpus():
    from experiments.retain_overlap import stratified_windows as w
    n_win = {d: 15 + d % 3 for d in range(12)}                   # ~ books-retain1: 12 docs, 192 windows
    rec, _ = w.stratified_subsets({d: list(range(m)) for d, m in n_win.items()}, n_win, "small")
    assert rec["R"] == 3
    flat = [tuple(x) for s in rec["subsets"] for x in s]
    assert len(set(flat)) == 180
