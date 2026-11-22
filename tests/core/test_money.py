from decimal import Decimal

import numpy as np
import pyarrow as pa

from brick_and_batch.core import money


def test_decimal_exactness():
    arr = money.to_decimal_array([2675, -1, 0, 123456789012345678 // 10], 3)
    assert arr.type == pa.decimal128(18, 3)
    assert arr.to_pylist()[:3] == [Decimal("2.675"), Decimal("-0.001"), Decimal("0.000")]
    assert money.from_decimal_array(arr).tolist() == [2675, -1, 0, 12345678901234567]


def test_decimal_nulls_and_roundtrip():
    arr = money.to_decimal_array([100, 200, 300], 2, mask=[False, True, False])
    assert arr.to_pylist() == [Decimal("1.00"), None, Decimal("3.00")]
    assert money.from_decimal_array(arr.slice(1)).tolist() == [0, 300]


def test_round_half_up():
    assert money.div_round_half_up([5, 15, 25, -5, -15, 14], 10).tolist() == [1, 2, 3, -1, -2, 1]
    assert money.rescale([26750, 26749], 4, 2).tolist() == [268, 267]


def test_line_amount_and_vat():
    # 2.675 per unit (price scale 4) x 3 units (quantity scale 3) = 8.025 -> 8.03
    assert money.line_amount([26750], [3000]).tolist() == [803]
    net, vat = money.vat_from_gross([12100], [210000])
    assert net.tolist() == [10000] and vat.tolist() == [2100]
    vat2, gross = money.vat_from_net([10000], [190000])
    assert vat2.tolist() == [1900] and gross.tolist() == [11900]
    assert money.percent_of([999], [100000]).tolist() == [100]


def test_price_points():
    assert money.price_point([1234, 1200, 1299, 50], "EUR").tolist() == [1299, 1199, 1299, 50]
    assert money.price_point([12340, 12000, 12900], "SEK").tolist() == [12900, 11900, 12900]
    assert money.price_point([12340], "CZK").tolist() == [12900]
    assert all(p % 100 == 99 for p in money.price_point(np.arange(100, 100000, 37), "CHF").tolist())
    assert all(p % 1000 == 900 for p in money.price_point(np.arange(1000, 1000000, 371), "CZK").tolist())
