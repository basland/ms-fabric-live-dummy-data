import subprocess
import sys

import numpy as np
import pytest

from brick_and_batch.core.rng import Stream, keyed_int, keyed_u64, keyed_unit, name_key

# Golden values pin the raw outputs. A change here changes all generated data and needs a
# WORLD_VERSION bump (which itself changes these values).
GOLDEN_RAW = [1977733369293136756, 15219000720888636167, 878945375519355307, 13221939998815887591]
GOLDEN_KEYED = [10670752412437929073, 10818816110754702237, 5128990002843078882, 428283430742777081]


def test_golden_raw_stream():
    assert [int(x) for x in Stream(42, "golden", 20000, 3).raw(4)] == GOLDEN_RAW


def test_golden_keyed():
    assert [int(x) for x in keyed_u64(42, "golden", np.arange(4))] == GOLDEN_KEYED


def test_golden_samplers():
    s = Stream(42, "golden.samplers", 1)
    assert s.integers(0, 100, 5).tolist() == [29, 53, 25, 83, 46]
    assert s.poisson(4.0, 5).tolist() == [3, 7, 3, 2, 1]
    assert s.poisson(50.0, 3).tolist() == [56, 48, 58]
    assert s.bernoulli(0.5, 6).tolist() == [False, False, True, False, True, True]
    assert s.choice([1, 2, 7], 5).tolist() == [2, 2, 2, 2, 1]
    assert s.geometric(0.3, 5).tolist() == [6, 5, 2, 2, 3]
    assert s.permutation(6).tolist() == [0, 3, 1, 2, 4, 5]


def test_streams_independent_by_name_and_key():
    a = Stream(1, "a", 5).raw(8)
    assert not np.array_equal(a, Stream(1, "b", 5).raw(8))
    assert not np.array_equal(a, Stream(1, "a", 6).raw(8))
    assert not np.array_equal(a, Stream(2, "a", 5).raw(8))
    assert np.array_equal(a, Stream(1, "a", 5).raw(8))


def test_keyed_order_independent():
    ids = np.arange(1000)
    full = keyed_u64(7, "x", ids)
    perm = np.random.default_rng(0).permutation(1000)
    assert np.array_equal(keyed_u64(7, "x", ids[perm]), full[perm])
    assert int(keyed_u64(7, "x", 5)[0]) == int(full[5])


def test_keyed_ranges():
    u = keyed_unit(3, "u", np.arange(10000))
    assert u.min() >= 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.02
    k = keyed_int(3, "k", 10, 20, np.arange(10000))
    assert k.min() == 10 and k.max() == 19


@pytest.mark.parametrize("lam", [0.0, 0.5, 4.0, 25.0, 31.0, 200.0])
def test_poisson_moments(lam):
    x = Stream(9, "poisson", int(lam * 10)).poisson(lam, 200_000)
    assert x.min() >= 0
    assert abs(x.mean() - lam) < 0.02 * max(lam, 1) + 0.01
    assert abs(x.var() - lam) < 0.05 * max(lam, 1) + 0.01


def test_sampler_moments():
    s = Stream(9, "moments")
    n = 200_000
    u = s.uniform(n)
    assert u.min() >= 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.005
    z = s.normal(n)
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01
    e = s.exponential(n, 2.0)
    assert abs(e.mean() - 2.0) < 0.03
    g = s.geometric(0.25, n)
    assert g.min() >= 1 and abs(g.mean() - 4.0) < 0.05
    b = s.bernoulli(0.3, n)
    assert abs(b.mean() - 0.3) < 0.005
    c = s.choice([1, 3], n)
    assert abs(c.mean() - 0.75) < 0.005
    i = s.integers(0, 6, n)
    assert set(np.unique(i)) == set(range(6))
    ln = s.lognormal(n, 0.0, 0.5)
    assert abs(np.median(ln) - 1.0) < 0.02


def test_permutation_and_sample():
    s = Stream(1, "perm")
    p = s.permutation(1000)
    assert sorted(p.tolist()) == list(range(1000))
    smp = s.sample(50, 10)
    assert len(set(smp.tolist())) == 10


def test_same_values_across_processes():
    code = (
        "from brick_and_batch.core.rng import Stream, keyed_u64, name_key;"
        "print(int(Stream(42,'golden',20000,3).raw(1)[0]), int(keyed_u64(42,'golden',3)[0]), name_key('abc'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert [int(v) for v in out] == [GOLDEN_RAW[0], GOLDEN_KEYED[3], name_key("abc")]
