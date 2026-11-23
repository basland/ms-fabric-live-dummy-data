"""Schema registry: every table and column the generator writes, with its metadata.

The registry is the single source of truth for Arrow/Delta schemas, documentation (data
dictionary, ERDs, ``schema.json``) and consistency tests. Every table automatically gets the
audit columns ``created_on``, ``modified_on`` and ``is_deleted``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pyarrow as pa

from brick_and_batch.core.money import PRECISION, SCALE

LogicalType = Literal[
    "id",
    "guid",
    "code",
    "text",
    "date",
    "timestamp",
    "money",
    "price",
    "quantity",
    "rate",
    "percent",
    "bool",
    "int",
]
WriteMode = Literal["static", "append", "upsert"]

ARROW_TYPES: dict[str, pa.DataType] = {
    "id": pa.int64(),
    "guid": pa.string(),
    "code": pa.string(),
    "text": pa.string(),
    "date": pa.date32(),
    "timestamp": pa.timestamp("us", tz="UTC"),
    "money": pa.decimal128(PRECISION["money"], SCALE["money"]),
    "price": pa.decimal128(PRECISION["price"], SCALE["price"]),
    "quantity": pa.decimal128(PRECISION["quantity"], SCALE["quantity"]),
    "rate": pa.decimal128(PRECISION["rate"], SCALE["rate"]),
    "percent": pa.decimal128(PRECISION["percent"], SCALE["percent"]),
    "bool": pa.bool_(),
    "int": pa.int32(),
}

DECIMAL_TYPES = frozenset({"money", "price", "quantity", "rate", "percent"})


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str
    nullable: bool = True
    fk: str | None = None  # "schema.table" (references that table's primary key)
    code_list: str | None = None
    mutable: bool = False
    dirty: tuple[str, ...] = ()
    pii: bool = False

    @property
    def arrow_type(self) -> pa.DataType:
        return ARROW_TYPES[self.type]

    @property
    def arrow_field(self) -> pa.Field:
        return pa.field(self.name, self.arrow_type, nullable=self.nullable)


AUDIT_COLUMNS = (
    Column("created_on", "timestamp", "When the row was created in the source system (UTC).", nullable=False),
    Column(
        "modified_on",
        "timestamp",
        "When the row was last changed in the source system (UTC).",
        nullable=False,
        mutable=True,
    ),
    Column(
        "is_deleted",
        "bool",
        "Soft-delete flag; rows are never physically deleted.",
        nullable=False,
        mutable=True,
    ),
)


PARTITION_COLUMN = Column(
    "partition_month",
    "int",
    "Technical: business month (yyyymm) in which the source system created the row. The table is "
    "partitioned on it; filter on it to read only the months you need.",
    nullable=False,
)

# Transactional tables are partitioned by month: updates follow creation closely, so a nightly MERGE
# only rewrites the current and the previous month (decision 0002).
PARTITIONED_TABLES = frozenset(
    {
        "erp.pos_transaction",
        "erp.pos_transaction_line",
        "erp.pos_payment",
        "erp.sales_order",
        "erp.sales_order_line",
        "erp.shipment",
        "erp.shipment_line",
        "erp.sales_invoice",
        "erp.sales_invoice_line",
        "erp.customer_payment",
        "erp.purchase_order",
        "erp.purchase_order_line",
        "erp.goods_receipt",
        "erp.goods_receipt_line",
        "erp.supplier_invoice",
        "erp.supplier_invoice_line",
        "erp.supplier_payment",
        "erp.transfer_order",
        "erp.transfer_order_line",
        "erp.stock_movement",
        "erp.stock_count",
        "erp.stock_count_line",
        "erp.journal_entry",
        "erp.journal_entry_line",
        "crm.activity",
        "crm.loyalty_transaction",
    }
)


@dataclass(frozen=True)
class Table:
    schema: str
    name: str
    description: str
    grain: str
    columns: tuple[Column, ...]
    primary_key: str
    business_key: tuple[str, ...] = ()
    write_mode: WriteMode = "append"
    validity: tuple[str, str] | None = None
    subject_area: str = ""
    notes: tuple[str, ...] = field(default=())

    @property
    def full_name(self) -> str:
        return f"{self.schema}.{self.name}"

    @property
    def partitioned(self) -> bool:
        return self.full_name in PARTITIONED_TABLES

    @property
    def partition_by(self) -> list[str]:
        return [PARTITION_COLUMN.name] if self.partitioned else []

    @property
    def id_counter(self) -> str:
        """Name of the id counter the primary key is allocated from (see ``core.ids``)."""
        return self.name if self.schema == "erp" else self.full_name

    @property
    def all_columns(self) -> tuple[Column, ...]:
        return self.columns + AUDIT_COLUMNS + ((PARTITION_COLUMN,) if self.partitioned else ())

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.all_columns]

    def column(self, name: str) -> Column:
        for c in self.all_columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.full_name}.{name}")

    @property
    def mutable_columns(self) -> list[str]:
        """Columns a patch carries (besides the primary key): all mutable columns incl. audit."""
        return [c.name for c in self.all_columns if c.mutable]

    @property
    def arrow_schema(self) -> pa.Schema:
        return pa.schema([c.arrow_field for c in self.all_columns])

    @property
    def patch_schema(self) -> pa.Schema:
        """Primary key, partition column (if any) and all mutable columns."""
        cols = [
            self.column(self.primary_key),
            *(self.column(n) for n in self.partition_by),
            *(self.column(n) for n in self.mutable_columns),
        ]
        return pa.schema([c.arrow_field for c in cols])


TABLES: dict[str, Table] = {}


def define(
    schema: str,
    name: str,
    description: str,
    grain: str,
    columns: list[Column],
    *,
    business_key: tuple[str, ...] = (),
    write_mode: WriteMode = "append",
    validity: tuple[str, str] | None = None,
    subject_area: str = "",
) -> Table:
    """Register a table. The first column is the primary key."""
    table = Table(
        schema=schema,
        name=name,
        description=description,
        grain=grain,
        columns=tuple(columns),
        primary_key=columns[0].name,
        business_key=business_key,
        write_mode=write_mode,
        validity=validity,
        subject_area=subject_area,
    )
    if table.full_name in TABLES:
        raise ValueError(f"duplicate table {table.full_name}")
    TABLES[table.full_name] = table
    return table


# -- column helpers -------------------------------------------------------------------------------


def pk(name: str, description: str) -> Column:
    return Column(name, "id", description, nullable=False)


def fk(name: str, target: str, description: str, *, nullable: bool = False, mutable: bool = False) -> Column:
    return Column(name, "id", description, nullable=nullable, fk=target, mutable=mutable)


def code(name: str, code_list: str | None, description: str, **kw) -> Column:
    kw.setdefault("nullable", False)
    return Column(name, "code", description, code_list=code_list, **kw)


def text(name: str, description: str, **kw) -> Column:
    return Column(name, "text", description, **kw)


def col(name: str, type_: str, description: str, **kw) -> Column:
    return Column(name, type_, description, **kw)


# -- validation -------------------------------------------------------------------------------------


def validate(tables: dict[str, Table] | None = None) -> list[str]:
    """Consistency problems of the registry (empty list = consistent)."""
    tables = TABLES if tables is None else tables
    problems: list[str] = []
    from brick_and_batch.schema.code_lists import CODE_LISTS
    from brick_and_batch.schema.option_sets import OPTION_SETS

    for t in tables.values():
        names = t.column_names
        if len(names) != len(set(names)):
            problems.append(f"{t.full_name}: duplicate column names")
        if not t.description or not t.grain:
            problems.append(f"{t.full_name}: missing description or grain")
        pkc = t.column(t.primary_key)
        if pkc.nullable or pkc.type != "id":
            problems.append(f"{t.full_name}: primary key must be a non-null id")
        for c in t.all_columns:
            if c.type not in ARROW_TYPES:
                problems.append(f"{t.full_name}.{c.name}: unknown type {c.type}")
            if not c.description:
                problems.append(f"{t.full_name}.{c.name}: missing description")
            if c.type == "timestamp" and c.arrow_type.tz != "UTC":
                problems.append(f"{t.full_name}.{c.name}: timestamp without UTC time zone")
            if c.fk is not None and c.fk not in tables:
                problems.append(f"{t.full_name}.{c.name}: FK target {c.fk} missing")
            if c.code_list is not None and c.code_list not in CODE_LISTS and c.code_list not in OPTION_SETS:
                problems.append(f"{t.full_name}.{c.name}: code list {c.code_list} missing")
        for bk in t.business_key:
            if bk not in names:
                problems.append(f"{t.full_name}: business key column {bk} missing")
        if t.validity:
            for v in t.validity:
                if v not in names:
                    problems.append(f"{t.full_name}: validity column {v} missing")
        if t.write_mode == "append" and any(c.mutable for c in t.columns):
            problems.append(f"{t.full_name}: append-only table has mutable columns")
        for audit in ("created_on", "modified_on", "is_deleted"):
            if audit not in names:
                problems.append(f"{t.full_name}: audit column {audit} missing")
    return problems
