"""Surrogate ids, business numbers and deterministic GUIDs.

Surrogate ids mirror ERP number ranges per company: ``company_index * 10**11 + seq`` with the
holding/world at index 0 and the country companies NL=1 ... SE=8. Duplicable tables get their
duplicate rows from a separate headroom range at the top of each company block, so the ids of
regular rows are identical at any dirty-data rate.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from typing import Any

import numpy as np

from brick_and_batch.core.rng import keyed_u64

COMPANY_CODES = ("HQ", "NL", "BE", "DE", "AT", "CH", "CZ", "PL", "SE")
COMPANY_INDEX = {code: i for i, code in enumerate(COMPANY_CODES)}

ID_BLOCK = 10**11
HEADROOM_START = 9 * 10**10  # duplicates: company_index * ID_BLOCK + HEADROOM_START + seq


def make_id(company_index: Any, seq: Any) -> np.ndarray:
    return np.asarray(company_index, dtype=np.int64) * ID_BLOCK + np.asarray(seq, dtype=np.int64)


def company_of_id(ids: Any) -> np.ndarray:
    return np.asarray(ids, dtype=np.int64) // ID_BLOCK


def seq_of_id(ids: Any) -> np.ndarray:
    return np.asarray(ids, dtype=np.int64) % ID_BLOCK


class Counters:
    """Named monotonically increasing counters (part of the generator state)."""

    def __init__(self, values: dict[str, int] | None = None) -> None:
        self.values: dict[str, int] = dict(values or {})

    def take(self, key: str, n: int) -> np.ndarray:
        """Next n sequence numbers (1-based) for a key."""
        start = self.values.get(key, 0)
        self.values[key] = start + int(n)
        return np.arange(start + 1, start + int(n) + 1, dtype=np.int64)

    def peek(self, key: str) -> int:
        return self.values.get(key, 0)

    def to_dict(self) -> dict[str, int]:
        return dict(sorted(self.values.items()))


def allocate_ids(counters: Counters, table: str, company_index: int, n: int) -> np.ndarray:
    return make_id(company_index, counters.take(f"id:{table}:{company_index}", n))


def allocate_ids_by_company(counters: Counters, table: str, company_indexes: np.ndarray) -> np.ndarray:
    """Ids for rows in the given order, allocated per company in row order."""
    company_indexes = np.asarray(company_indexes, dtype=np.int64)
    out = np.empty(company_indexes.size, dtype=np.int64)
    for ci in np.unique(company_indexes):
        mask = company_indexes == ci
        out[mask] = allocate_ids(counters, table, int(ci), int(mask.sum()))
    return out


def allocate_headroom_ids(counters: Counters, table: str, company_index: int, n: int) -> np.ndarray:
    seq = counters.take(f"dup:{table}:{company_index}", n)
    return make_id(company_index, HEADROOM_START + seq)


# -- business numbers --------------------------------------------------------------------------


def customer_number(company_index: Any, seq: Any) -> list[str]:
    return [f"C{int(c)}{int(s):06d}" for c, s in np.broadcast(company_index, seq)]


def document_number(prefix: str, country: str, year: int, seq: Iterable[int], width: int = 7) -> list[str]:
    """``SO-DE-26-0001234`` style numbers (two-digit year)."""
    return [f"{prefix}-{country}-{year % 100:02d}-{int(s):0{width}d}" for s in seq]


def invoice_number(country: str, year: int, seq: Iterable[int]) -> list[str]:
    """Gapless ``INV-DE-2026-000123`` numbers (per company and year)."""
    return [f"INV-{country}-{year:04d}-{int(s):06d}" for s in seq]


def credit_note_number(country: str, year: int, seq: Iterable[int]) -> list[str]:
    return [f"CN-{country}-{year:04d}-{int(s):06d}" for s in seq]


def receipt_number(store_code: str, register: int, day: dt.date, seq: int) -> str:
    """``DE014-03-20261005-0187``."""
    return f"{store_code}-{register:02d}-{day:%Y%m%d}-{seq:04d}"


def receipt_numbers(
    store_codes: np.ndarray, registers: np.ndarray, day: dt.date, seqs: np.ndarray
) -> list[str]:
    d = f"{day:%Y%m%d}"
    return [f"{s}-{int(r):02d}-{d}-{int(q):04d}" for s, r, q in zip(store_codes, registers, seqs)]


def store_code(country: str, number: int) -> str:
    return f"{country}{number:03d}"


def dc_code(country: str) -> str:
    return f"{country}900"


def supplier_number(seq: Any) -> list[str]:
    return [f"S{int(s):05d}" for s in np.atleast_1d(seq)]


def crm_account_number(seq: Any) -> list[str]:
    return [f"ACC-{int(s):06d}" for s in np.atleast_1d(seq)]


def quote_number(year: int, seq: Any) -> list[str]:
    return [f"QUO-{year % 100:02d}-{int(s):06d}" for s in np.atleast_1d(seq)]


# -- SKUs ---------------------------------------------------------------------------------------

_SKU_SPACE = 9_000_000  # 7-digit numbers 1000000..9999999


def sku_numbers(seed: int, index: Any) -> np.ndarray:
    """7-digit SKUs via a keyed affine permutation of the product index (bijective)."""
    idx = np.asarray(index, dtype=np.int64)
    a = int(keyed_u64(seed, "sku.multiplier")[0] % _SKU_SPACE)
    # make a coprime to 9,000,000 = 2^6 * 3^2 * 5^6
    while a % 2 == 0 or a % 3 == 0 or a % 5 == 0 or a < 1000:
        a += 1
    b = int(keyed_u64(seed, "sku.offset")[0] % _SKU_SPACE)
    return 1_000_000 + (idx * a + b) % _SKU_SPACE


# -- GUIDs ---------------------------------------------------------------------------------------


def guids(seed: int, name: str, keys: Any) -> list[str]:
    """Deterministic RFC 4122 version-4-style GUIDs from keyed hashes."""
    keys = np.asarray(keys, dtype=np.int64)
    hi = keyed_u64(seed, f"guid.hi.{name}", keys)
    lo = keyed_u64(seed, f"guid.lo.{name}", keys)
    out = []
    for h, low in zip(hi.tolist(), lo.tolist()):
        h = (h & ~(0xF << 12)) | (0x4 << 12)  # version 4
        low = (low & ~(0x3 << 62)) | (0x2 << 62)  # variant 10
        x = f"{h:016x}{low:016x}"
        out.append(f"{x[0:8]}-{x[8:12]}-{x[12:16]}-{x[16:20]}-{x[20:32]}")
    return out
