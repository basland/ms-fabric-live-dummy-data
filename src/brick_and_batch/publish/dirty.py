"""Dirty data and duplicates, applied deterministically when rows are published.

Every defect decision is a keyed hash of (seed, defect, table, column, primary key)::

    keyed_u64(seed, defect, table, column, pk) / 2**64 < min(cap, weight x share x dirty_data_rate)

so the same row always gets the same defects (also when a patch re-publishes it), and rate 0
leaves the output byte-identical to clean output. Keys, foreign keys, numbers and transactional
dates are never touched; only text columns tagged as dirty in the schema registry are.

Intensity: CRM high, ERP master data medium, ERP transactions only in free-text columns.
No answer key is stored anywhere.

Duplicates get ids from the headroom range of the company block (original id + 9 * 10**10), so
the ids of all regular rows are identical at any dirty-data rate.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from brick_and_batch.core.ids import HEADROOM_START
from brick_and_batch.core.rng import keyed_u64
from brick_and_batch.schema.registry import Table

CAP = 0.5
TWO64 = float(2**64)
INTENSITY = {"crm": 3.0, "erp_master": 1.0, "erp_transaction": 0.5}
ERP_MASTER = {"customer", "supplier", "product", "customer_address", "warehouse"}
SHARE = {
    "typo": 0.30,
    "case": 0.20,
    "whitespace": 0.20,
    "null": 0.15,
    "placeholder": 0.10,
    "format": 0.40,
    "country_text": 0.30,
    "erp_number": 0.60,
    "noise": 0.30,
}
PLACEHOLDERS = ["N/A", "-", "unknown", ".", "n.a.", "xxx", "TBD"]
EMAIL_PLACEHOLDERS = ["test@test.com", "noemail@none.example", "x@x.example", "info@"]
PHONE_PLACEHOLDERS = ["0000000000", "123456", "+00 000", "n/a"]
NOISE = [" !!", " (see email)", " -- call back", "  ", " ???", " [copied]", "\n", " tel."]
DUPLICATE_SHARE = {
    "erp.customer": 0.5,
    "crm.account": 1.0,
    "crm.contact": 1.0,
    "crm.lead": 1.0,
    "erp.pos_transaction": 0.3,
}


def intensity(table: Table) -> float:
    if table.schema == "crm":
        return INTENSITY["crm"]
    if table.name in ERP_MASTER:
        return INTENSITY["erp_master"]
    return INTENSITY["erp_transaction"]


def _unit(seed: int, name: str, keys: np.ndarray) -> np.ndarray:
    return (keyed_u64(seed, name, keys) >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def _pick(seed: int, name: str, keys: np.ndarray, n: int) -> np.ndarray:
    return (keyed_u64(seed, name, keys) % np.uint64(n)).astype(np.int64)


# -- single-value transforms ----------------------------------------------------------------------


def typo(s: str, r: int) -> str:
    if len(s) < 3:
        return s
    i = 1 + r % (len(s) - 2)
    kind = (r >> 8) % 3
    if kind == 0:
        return s[:i] + s[i + 1] + s[i] + s[i + 2 :]  # swap
    if kind == 1:
        return s[:i] + s[i + 1 :]  # drop
    return s[:i] + s[i] + s[i:]  # double


def case(s: str, r: int) -> str:
    return s.upper() if r % 2 else s.lower()


def whitespace(s: str, r: int) -> str:
    k = r % 3
    if k == 0:
        return " " + s
    if k == 1:
        return s + "  "
    return s.replace(" ", "  ", 1) if " " in s else s + " "


def fmt(column: str, s: str, r: int) -> str:
    k = r % 3
    if "postal" in column:
        if k == 0:
            return s.replace(" ", "").replace("-", "")
        if k == 1:
            return s.lower()
        return f"{s[:2]}-{s}" if s[:1].isdigit() else s
    if "phone" in column:
        digits = "".join(ch for ch in s if ch.isdigit() or ch == "+")
        if k == 0:
            return digits
        if k == 1:
            return digits.replace("+", "00", 1)
        return "0" + digits[3:] if digits.startswith("+") else digits
    if "vat" in column:
        if k == 0:
            return " ".join(s[i : i + 3] for i in range(0, len(s), 3))
        if k == 1:
            return s.lower()
        return s[2:] if s[:2].isalpha() else s
    if "invoice_number" in column:
        return s.replace("-", "") if k == 0 else s.lower() if k == 1 else f" {s}"
    return s


def erp_number(s: str, r: int, seed_digits: int) -> str | None:
    k = r % 6
    if k == 0:
        return s[1:]  # digits only
    if k == 1:
        return s.lower()
    if k == 2:
        return f"{s[0]}-{s[1:]}"
    if k == 3:
        return f" {s} "
    if k == 4:
        return None  # not filled in after all
    return f"C{seed_digits % 8 + 1}-9{seed_digits % 1_000_000:06d}"  # a number that does not exist


def country_text(s: str, r: int) -> str:
    k = r % 3
    return s.lower() if k == 0 else s.upper() if k == 1 else s + " "


# -- table level -----------------------------------------------------------------------------------


def apply(table: Table, data: pa.Table, seed: int, rate: float) -> pa.Table:
    """Apply text defects to the dirty-tagged columns of a table (rows or patches)."""
    if rate <= 0 or data.num_rows == 0:
        return data
    weight = intensity(table)
    pk = data.column(table.primary_key).to_numpy().astype(np.int64)
    for col in table.all_columns:
        if not col.dirty or col.name not in data.column_names or col.type not in ("text", "code"):
            continue
        # decide the hit cells first; only those are converted to Python strings
        plans = []
        for defect in col.dirty:
            if defect == "placeholder" and table.schema != "crm":
                continue
            p = min(CAP, weight * SHARE[defect] * rate)
            hit = np.nonzero(_unit(seed, f"dirty.{defect}.{table.full_name}.{col.name}", pk) < p)[0]
            if hit.size:
                plans.append((defect, hit))
        if not plans:
            continue
        touched = np.unique(np.concatenate([h for _, h in plans]))
        column = data.column(col.name).combine_chunks()
        values = dict(zip(touched.tolist(), column.take(pa.array(touched)).to_pylist()))
        changed = False
        for defect, hit in plans:
            rnd = keyed_u64(seed, f"dirty.{defect}.how.{col.name}", pk[hit])
            for i, r in zip(hit.tolist(), (rnd % np.uint64(2**31)).astype(np.int64).tolist()):
                v = values[i]
                if defect == "null":
                    if col.nullable:
                        values[i] = None if r % 2 else ""
                        changed = True
                    continue
                if defect == "erp_number":
                    if v is not None:
                        values[i] = erp_number(v, r, int(r * 7919))
                        changed = True
                    continue
                if v is None or v == "":
                    continue
                if defect == "typo":
                    values[i] = typo(v, r)
                elif defect == "case":
                    values[i] = case(v, r)
                elif defect == "whitespace":
                    values[i] = whitespace(v, r)
                elif defect == "placeholder":
                    if not col.nullable and col.name in ("name", "last_name"):
                        continue
                    pool = (
                        EMAIL_PLACEHOLDERS
                        if "email" in col.name
                        else PHONE_PLACEHOLDERS
                        if "phone" in col.name
                        else PLACEHOLDERS
                    )
                    values[i] = pool[r % len(pool)]
                elif defect == "format":
                    values[i] = fmt(col.name, v, r)
                elif defect == "country_text":
                    values[i] = country_text(v, r)
                elif defect == "noise":
                    values[i] = v + NOISE[r % len(NOISE)]
                changed = True
        if changed:
            new = [values[i] for i in touched.tolist()]
            if not col.nullable:
                new = [v if v is not None else "" for v in new]
            mask = np.zeros(data.num_rows, bool)
            mask[touched] = True
            merged = pc.replace_with_mask(
                column.cast(pa.string()), pa.array(mask), pa.array(new, pa.string())
            )
            data = data.set_column(data.column_names.index(col.name), col.name, merged)
    return data


def duplicate_mask(
    table: Table, pk: np.ndarray, seed: int, rate: float, keys: np.ndarray | None = None
) -> np.ndarray:
    share = DUPLICATE_SHARE.get(table.full_name, 0.0)
    if rate <= 0 or share == 0 or pk.size == 0:
        return np.zeros(pk.size, bool)
    p = min(CAP, intensity(table) * share * rate * 0.2)
    k = pk if keys is None else keys
    return _unit(seed, f"duplicate.{table.full_name}", k) < p


def headroom(ids: np.ndarray) -> np.ndarray:
    return np.asarray(ids, dtype=np.int64) + HEADROOM_START


def make_duplicates(
    table: Table,
    data: pa.Table,
    mask: np.ndarray,
    seed: int,
    delay_us: np.ndarray,
    fk_maps: dict | None = None,
) -> pa.Table:
    """Copies of the masked rows with headroom ids, varied spelling and a later created_on."""
    if not mask.any():
        return data.slice(0, 0)
    dup = data.filter(pa.array(mask))
    pk = dup.column(table.primary_key).to_numpy().astype(np.int64)
    dup = dup.set_column(
        dup.column_names.index(table.primary_key), table.primary_key, pa.array(headroom(pk), pa.int64())
    )
    for col, mapping in (fk_maps or {}).items():
        vals = dup.column(col).to_numpy(zero_copy_only=False).astype(np.int64)
        dup = dup.set_column(dup.column_names.index(col), col, pa.array(mapping(vals), pa.int64()))
    for name in ("created_on", "modified_on"):
        ts = dup.column(name).cast(pa.int64()).to_numpy() + delay_us[mask]
        dup = dup.set_column(
            dup.column_names.index(name),
            name,
            pa.array(ts, pa.int64()).cast(pa.timestamp("us")).cast(pa.timestamp("us", "UTC")),
        )
    # varied spelling of the first dirty text column with typo/case tags
    for col in table.columns:
        if (
            col.type == "text"
            and ("typo" in col.dirty or "case" in col.dirty)
            and col.name in dup.column_names
        ):
            vals = dup.column(col.name).to_pylist()
            rnd = (keyed_u64(seed, "duplicate.spelling", pk) % np.uint64(2**31)).astype(np.int64).tolist()
            vals = [typo(v, r) if (v and r % 2) else (case(v, r) if v else v) for v, r in zip(vals, rnd)]
            dup = dup.set_column(dup.column_names.index(col.name), col.name, pa.array(vals, pa.string()))
            break
    for guid_col in [c.name for c in table.columns if c.type == "guid"]:
        vals = dup.column(guid_col).to_pylist()
        dup = dup.set_column(
            dup.column_names.index(guid_col), guid_col, pa.array([_new_guid(v) for v in vals], pa.string())
        )
    return dup


def _new_guid(g: str) -> str:
    h = f"{int(keyed_u64(1, 'duplicate.guid', int(g[:8], 16))[0]):016x}"
    return h[:8] + g[8:]
