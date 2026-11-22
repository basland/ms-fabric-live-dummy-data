"""Money, prices and quantities as exact integers.

Internally every decimal value is an int64 in minor units of its logical type's scale:
money (scale 2, cents), price (scale 4), quantity (scale 3), rate (scale 6), percent (scale 4).
Conversion to Arrow ``decimal128`` builds the 128-bit values directly from the integers, so
values never pass through floats (2.675 stays 2.675).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa

SCALE = {"money": 2, "price": 4, "quantity": 3, "rate": 6, "percent": 4}
PRECISION = {"money": 18, "price": 18, "quantity": 18, "rate": 18, "percent": 9}

# Local price points: EUR/CHF/PLN end in .99; CZK/SEK whole numbers ending in 9.
PRICE_POINT_STYLE = {"EUR": "99", "CHF": "99", "PLN": "99", "CZK": "9", "SEK": "9", "USD": "99"}


def to_decimal_array(units: Any, scale: int, precision: int = 18, mask: Any = None) -> pa.Array:
    """Arrow decimal128 array from int64 unscaled values (exact)."""
    values = np.ascontiguousarray(np.asarray(units, dtype=np.int64))
    n = values.size
    pairs = np.empty((n, 2), dtype=np.int64)
    pairs[:, 0] = values
    pairs[:, 1] = np.where(values < 0, -1, 0)
    validity = None
    null_count = 0
    if mask is not None:
        valid = ~np.asarray(mask, dtype=bool)
        null_count = int(n - valid.sum())
        if null_count:
            validity = pa.py_buffer(np.packbits(valid, bitorder="little"))
    return pa.Array.from_buffers(
        pa.decimal128(precision, scale), n, [validity, pa.py_buffer(pairs.tobytes())], null_count=null_count
    )


def from_decimal_array(arr: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Unscaled int64 values of a decimal128 array (nulls become 0)."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    raw = np.frombuffer(arr.buffers()[1], dtype=np.int64)[2 * arr.offset : 2 * (arr.offset + len(arr))]
    out = raw[0::2].copy()
    if arr.null_count:
        out[~np.asarray(arr.is_valid())] = 0
    return out


def div_round_half_up(num: Any, den: Any) -> np.ndarray:
    """Integer division rounding half away from zero (vectorized, exact)."""
    num = np.asarray(num, dtype=np.int64)
    den = np.asarray(den, dtype=np.int64)
    sign = np.where((num < 0) ^ (den < 0), -1, 1)
    q = (2 * np.abs(num) + np.abs(den)) // (2 * np.abs(den))
    return sign * q


def rescale(units: Any, from_scale: int, to_scale: int) -> np.ndarray:
    units = np.asarray(units, dtype=np.int64)
    if to_scale >= from_scale:
        return units * 10 ** (to_scale - from_scale)
    return div_round_half_up(units, 10 ** (from_scale - to_scale))


def float_to_units(values: Any, scale: int) -> np.ndarray:
    """Round floats half-up to integer units (only for generated values, never for arithmetic)."""
    v = np.asarray(values, dtype=np.float64) * 10**scale
    return (np.sign(v) * np.floor(np.abs(v) + 0.5 + 1e-9)).astype(np.int64)


def line_amount(price_units: Any, quantity_units: Any) -> np.ndarray:
    """price (scale 4) x quantity (scale 3) -> money (scale 2), half-up."""
    return div_round_half_up(
        np.asarray(price_units, np.int64) * np.asarray(quantity_units, np.int64), 100_000
    )


def percent_of(amount_cents: Any, percent_units: Any) -> np.ndarray:
    """amount (scale 2) x percent (scale 4, e.g. 21.0000) -> money (scale 2)."""
    return div_round_half_up(
        np.asarray(amount_cents, np.int64) * np.asarray(percent_units, np.int64), 1_000_000
    )


def vat_from_gross(gross_cents: Any, rate_percent_units: Any) -> tuple[np.ndarray, np.ndarray]:
    """Split a gross amount into (net, vat) for a VAT rate in percent units (scale 4)."""
    gross = np.asarray(gross_cents, dtype=np.int64)
    rate = np.asarray(rate_percent_units, dtype=np.int64)
    net = div_round_half_up(gross * 1_000_000, 1_000_000 + rate)
    return net, gross - net


def vat_from_net(net_cents: Any, rate_percent_units: Any) -> tuple[np.ndarray, np.ndarray]:
    """(vat, gross) for a net amount."""
    vat = percent_of(net_cents, rate_percent_units)
    net = np.asarray(net_cents, dtype=np.int64)
    return vat, net + vat


def price_point(price_cents: Any, currency: str) -> np.ndarray:
    """Round prices up to local price points.

    EUR/CHF/PLN/USD: x.99 (12.34 -> 12.99, 12.00 -> 11.99); CZK/SEK: whole numbers ending in 9
    (123.40 -> 129, 120 -> 119). Prices below one unit stay at two decimals.
    """
    cents = np.asarray(price_cents, dtype=np.int64)
    if PRICE_POINT_STYLE.get(currency, "99") == "99":
        whole = -((-cents) // 100)  # ceil to whole units
        out = whole * 100 - 1
        return np.where(cents < 100, np.maximum(cents, 1), out)
    tens = -((-cents) // 1000)  # ceil to tens
    out = tens * 1000 - 100
    return np.where(cents < 1000, np.maximum(-((-cents) // 100) * 100, 100), out)
