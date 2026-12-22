"""Surrogate ids, business numbers and deterministic GUIDs.

Surrogate ids mirror ERP number ranges per company: ``company_index * 10**11 + seq`` with the
holding/world at index 0 and the country companies NL=1 ... SE=8. Duplicable tables get their
duplicate rows from a separate headroom range at the top of each company block, so the ids of
regular rows are identical at any dirty-data rate.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pyarrow as pa

from brick_and_batch.core import text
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
    seq = counters.take(f"id:{table}:{company_index}", n)
    if seq.size and seq[-1] >= HEADROOM_START:
        raise OverflowError(f"id range of {table} for company {company_index} is exhausted")
    return make_id(company_index, seq)


def allocate_ids_by_company(counters: Counters, table: str, company_indexes: np.ndarray) -> np.ndarray:
    """Ids for rows in the given order, allocated per company in row order."""
    company_indexes = np.asarray(company_indexes, dtype=np.int64)
    out = np.empty(company_indexes.size, dtype=np.int64)
    for ci in np.unique(company_indexes):
        mask = company_indexes == ci
        out[mask] = allocate_ids(counters, table, int(ci), int(mask.sum()))
    return out


def rank_in_group(groups: Any) -> np.ndarray:
    """0-based position of each row among the rows of its group, in row order.

    Used instead of a global row position wherever a value must not depend on other companies."""
    groups = np.asarray(groups)
    order = np.argsort(groups, kind="stable")
    g = groups[order]
    starts = np.r_[0, np.nonzero(g[1:] != g[:-1])[0] + 1] if g.size else np.zeros(0, np.int64)
    rank = np.empty(groups.size, np.int64)
    rank[order] = np.arange(groups.size) - np.repeat(starts, np.diff(np.r_[starts, groups.size]))
    return rank


def allocate_headroom_ids(counters: Counters, table: str, company_index: int, n: int) -> np.ndarray:
    seq = counters.take(f"dup:{table}:{company_index}", n)
    if seq.size and seq[-1] >= ID_BLOCK - HEADROOM_START:
        raise OverflowError(f"duplicate id range of {table} for company {company_index} is exhausted")
    return make_id(company_index, HEADROOM_START + seq)


# -- business numbers --------------------------------------------------------------------------


def _company_numbers(prefixes: list[str | None], company_index: Any, seq: Any, width: int) -> pa.Array:
    company, seq = np.broadcast_arrays(
        np.atleast_1d(np.asarray(company_index, dtype=np.int64)), np.asarray(seq, dtype=np.int64)
    )
    return text.join(text.pick(prefixes, company), text.digits(seq, width))


def customer_number(company_index: Any, seq: Any) -> pa.Array:
    """``C3-0012345``: company index and a 7-digit sequence (ten million customers per company)."""
    return _company_numbers([f"C{c}-" for c in range(len(COMPANY_CODES))], company_index, seq, 7)


def guest_customer_number(company_index: int) -> str:
    """The one-time customer of a company (outside the numbered range)."""
    return f"C{int(company_index)}-GUEST"


def duplicate_customer_number(company_index: Any, seq: Any) -> list[str]:
    """Numbers of duplicate customers made by the dirty-data step (outside the numbered range)."""
    return [f"C{int(c)}-D{int(s):07d}" for c, s in np.broadcast(company_index, seq)]


def document_number(prefix: str, country: str, year: int, seq: Iterable[int], width: int = 7) -> list[str]:
    """``SO-DE-26-0001234`` style numbers (two-digit year)."""
    return [f"{prefix}-{country}-{year % 100:02d}-{int(s):0{width}d}" for s in seq]


def invoice_number(country: str, year: int, seq: Iterable[int]) -> list[str]:
    """Gapless ``INV-DE-2026-0000123`` numbers (per company and year)."""
    return [f"INV-{country}-{year:04d}-{int(s):07d}" for s in seq]


def credit_note_number(country: str, year: int, seq: Iterable[int]) -> list[str]:
    return [f"CN-{country}-{year:04d}-{int(s):07d}" for s in seq]


def receipt_number(store_code: str, register: int, day: dt.date, seq: int) -> str:
    """``DE014-03-20261005-00187``."""
    return f"{store_code}-{register:02d}-{day:%Y%m%d}-{seq:05d}"


def receipt_numbers(
    store_codes: Sequence[str], stores: np.ndarray, registers: np.ndarray, day: dt.date, seqs: np.ndarray
) -> pa.Array:
    """:func:`receipt_number` of many receipts as an Arrow array; ``stores`` index ``store_codes``."""
    registers = np.asarray(registers, dtype=np.int64)
    seqs = np.asarray(seqs, dtype=np.int64)
    # one prefix per store and register (there are few), then the sequence number
    width = int(registers.max(initial=0)) + 1
    key = np.asarray(stores, dtype=np.int64) * width + registers
    used = np.flatnonzero(np.bincount(key))
    prefixes = pa.array(
        [f"{store_codes[k // width]}-{k % width:02d}-{day:%Y%m%d}-" for k in used.tolist()], pa.string()
    )
    return text.join(text.pick(prefixes, np.searchsorted(used, key)), text.digits(seqs, 5))


def store_code(country: str, number: int) -> str:
    return f"{country}{number:03d}"


def dc_code(country: str) -> str:
    return f"{country}900"


def supplier_number(seq: Any) -> list[str]:
    return [f"S{int(s):05d}" for s in np.atleast_1d(seq)]


QUOTE_YEAR = 10**7  # quote numbers are stored as year * QUOTE_YEAR + sequence


def crm_account_number(company_index: Any, seq: Any) -> pa.Array:
    """``ACC-DE-0000123`` (per company)."""
    return _company_numbers([f"ACC-{code}-" for code in COMPANY_CODES], company_index, seq, 7)


def quote_number(company_index: Any, stored: Any) -> list[str]:
    """``QUO-DE-26-000123``: company, year of the first quote and sequence (revisions share it)."""
    return [
        f"QUO-{COMPANY_CODES[int(c)]}-{int(q) // QUOTE_YEAR % 100:02d}-{int(q) % QUOTE_YEAR:06d}"
        for c, q in np.broadcast(company_index, stored)
    ]


# -- SKUs ---------------------------------------------------------------------------------------

_SKU_SPACE = 9_000_000  # 7-digit numbers 1000000..9999999
NAME_KEY_OFFSET = 5 * 10**10  # name keys of CRM prospects: lead id + offset (never a customer's)


def keyed_permutation(seed: int, name: str, x: Any, space: int) -> np.ndarray:
    """A keyed bijection of 0..space-1 (affine with a multiplier coprime to ``space``): distinct
    inputs give distinct outputs, so business keys made this way never collide."""
    x = np.asarray(x, dtype=np.int64)
    if x.size and (x.min() < 0 or x.max() >= space):
        raise ValueError(f"{name}: input outside 0..{space - 1}")
    a = int(keyed_u64(seed, f"{name}.multiplier")[0]) % space | 1
    while math.gcd(a, space) != 1:
        a += 2
    b = int(keyed_u64(seed, f"{name}.offset")[0]) % space
    if space > 2**41:
        return ((x.astype(object) * a + b) % space).astype(np.int64)  # Python ints: no overflow
    # multiply by 20 bits of ``a`` at a time: every intermediate value stays below 2**63
    r = np.zeros_like(x)
    for shift in (40, 20, 0):
        r = ((r << 20) + x * (a >> shift & 0xFFFFF)) % space
    return (r + b) % space


def person_number(keys: Any, space: int) -> np.ndarray:
    """A dense index of a customer or prospect name key for :func:`keyed_permutation`: customers
    map to their sequence number, prospects (``NAME_KEY_OFFSET``) to the upper half of ``space``."""
    seq = np.asarray(keys, dtype=np.int64) % ID_BLOCK
    half = space // 2
    out = np.where(seq >= NAME_KEY_OFFSET, half + (seq - NAME_KEY_OFFSET), seq)
    if out.size and (np.where(seq >= NAME_KEY_OFFSET, out - half, out).max() >= half):
        raise ValueError("too many customers for the number format")
    return out


def sku_numbers(seed: int, index: Any) -> np.ndarray:
    """7-digit SKUs via a keyed affine permutation of the product index (bijective)."""
    idx = np.asarray(index, dtype=np.int64)
    a = int(keyed_u64(seed, "sku.multiplier")[0]) % _SKU_SPACE
    # make a coprime to 9,000,000 = 2^6 * 3^2 * 5^6
    while a % 2 == 0 or a % 3 == 0 or a % 5 == 0 or a < 1000:
        a += 1
    b = int(keyed_u64(seed, "sku.offset")[0]) % _SKU_SPACE
    return 1_000_000 + (idx * a + b) % _SKU_SPACE


# -- GUIDs ---------------------------------------------------------------------------------------


def guids(seed: int, name: str, keys: Any) -> pa.Array:
    """Deterministic RFC 4122 version-4-style GUIDs from keyed hashes."""
    keys = np.asarray(keys, dtype=np.int64)
    hi = np.broadcast_to(keyed_u64(seed, f"guid.hi.{name}", keys), keys.shape)
    lo = np.broadcast_to(keyed_u64(seed, f"guid.lo.{name}", keys), keys.shape)
    hi = (hi & np.uint64(0xFFFFFFFFFFFF0FFF)) | np.uint64(0x4000)  # version 4
    lo = (lo & np.uint64(0x3FFFFFFFFFFFFFFF)) | np.uint64(0x8000000000000000)  # variant 10
    return text.guid_text(hi, lo)
