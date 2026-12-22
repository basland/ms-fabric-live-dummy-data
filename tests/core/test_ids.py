import datetime as dt
import re

import numpy as np

from brick_and_batch.core import ids


def test_id_ranges():
    c = ids.Counters()
    a = ids.allocate_ids(c, "customer", 3, 5)
    assert a.tolist() == [3 * 10**11 + i for i in range(1, 6)]
    assert ids.company_of_id(a).tolist() == [3] * 5 and ids.seq_of_id(a).tolist() == [1, 2, 3, 4, 5]
    b = ids.allocate_ids(c, "customer", 3, 2)
    assert b.tolist() == [3 * 10**11 + 6, 3 * 10**11 + 7]
    assert ids.allocate_ids(c, "customer", 0, 1).tolist() == [1]


def test_allocate_by_company_keeps_row_order():
    c = ids.Counters()
    got = ids.allocate_ids_by_company(c, "t", np.array([2, 1, 2, 1, 2]))
    assert got.tolist() == [2 * 10**11 + 1, 10**11 + 1, 2 * 10**11 + 2, 10**11 + 2, 2 * 10**11 + 3]


def test_headroom_does_not_shift_regular_ids():
    clean, dirty = ids.Counters(), ids.Counters()
    ids.allocate_headroom_ids(dirty, "customer", 1, 3)
    assert (
        ids.allocate_ids(clean, "customer", 1, 4).tolist()
        == ids.allocate_ids(dirty, "customer", 1, 4).tolist()
    )
    h = ids.allocate_headroom_ids(dirty, "customer", 1, 1)
    assert ids.seq_of_id(h)[0] >= ids.HEADROOM_START and ids.company_of_id(h)[0] == 1


def test_formats():
    assert ids.customer_number(3, 12345).to_pylist() == ["C3-0012345"]
    assert ids.guest_customer_number(3) == "C3-GUEST"
    assert ids.document_number("SO", "DE", 2026, [1234]) == ["SO-DE-26-0001234"]
    assert ids.invoice_number("DE", 2026, [123]) == ["INV-DE-2026-0000123"]
    assert ids.receipt_number("DE014", 3, dt.date(2026, 10, 5), 187) == "DE014-03-20261005-00187"


def test_receipt_numbers_match_the_single_form():
    codes = ["NL001", "DE014", "DE015"]
    stores, registers = np.array([1, 0, 2, 1, 1]), np.array([3, 1, 99, 12, 3])
    seqs, day = np.array([1, 99_999, 7, 123_456, 2]), dt.date(2026, 10, 5)
    many = ids.receipt_numbers(codes, stores, registers, day, seqs)
    assert many.to_pylist() == [
        ids.receipt_number(codes[s], r, day, q) for s, r, q in zip(stores, registers, seqs)
    ]
    assert ids.store_code("DE", 14) == "DE014" and ids.dc_code("DE") == "DE900"
    assert ids.supplier_number(42) == ["S00042"]
    assert ids.crm_account_number(3, 123).to_pylist() == ["ACC-DE-0000123"]
    assert ids.quote_number(3, 2026 * ids.QUOTE_YEAR + 1234) == ["QUO-DE-26-001234"]


def test_gapless_invoice_series():
    c = ids.Counters()
    nums = []
    for n in (3, 0, 5, 1):
        nums += ids.invoice_number("NL", 2026, c.take("inv:NL:2026", n))
    seqs = [int(x.rsplit("-", 1)[1]) for x in nums]
    assert seqs == list(range(1, 10))
    assert ids.invoice_number("NL", 2027, c.take("inv:NL:2027", 1)) == ["INV-NL-2027-0000001"]


def test_skus_unique_seven_digits():
    s = ids.sku_numbers(42, np.arange(50_000))
    assert len(np.unique(s)) == 50_000
    assert s.min() >= 1_000_000 and s.max() <= 9_999_999
    assert not np.array_equal(s, ids.sku_numbers(43, np.arange(50_000)))
    assert np.array_equal(s, ids.sku_numbers(42, np.arange(50_000)))


def test_guids_stable_and_valid():
    g = ids.guids(42, "account", np.arange(1000)).to_pylist()
    assert g == ids.guids(42, "account", np.arange(1000)).to_pylist()
    assert len(set(g)) == 1000
    pat = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
    assert all(pat.match(x) for x in g)
    assert g != ids.guids(43, "account", np.arange(1000)).to_pylist()


def test_keyed_permutation_is_exact_in_64_bits():
    """The fast path gives the same numbers as plain Python integers, and stays a bijection."""
    for space in (9_000_000, 9 * 10**9, 10**12):
        x = np.r_[np.arange(2000), space - 1 - np.arange(2000), np.arange(1, 2000) * (space // 2000)]
        a = ids.keyed_permutation(42, "t", x, space)
        zero, one = ids.keyed_permutation(42, "t", [0, 1], space).tolist()
        step = (one - zero) % space
        assert a.tolist() == [(zero + step * v) % space for v in x.tolist()]
        assert np.unique(a).size == np.unique(x).size
