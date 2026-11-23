import pyarrow as pa

from brick_and_batch.schema import TABLES, validate


def test_registry_consistent():
    assert validate() == []


def test_first_tables_present():
    for name in [
        "erp.company",
        "erp.warehouse",
        "erp.product_category",
        "erp.product",
        "erp.list_price",
        "erp.customer",
        "erp.code_list",
        "erp.pos_transaction",
        "erp.pos_transaction_line",
        "erp.pos_payment",
    ]:
        assert name in TABLES


def test_arrow_schemas():
    for t in TABLES.values():
        schema = t.arrow_schema
        assert schema.names[0] == t.primary_key
        audit = ["created_on", "modified_on", "is_deleted"]
        if t.partitioned:
            assert schema.names[-4:] == [*audit, "partition_month"] and t.partition_by == ["partition_month"]
            assert t.patch_schema.names[1] == "partition_month"
        else:
            assert schema.names[-3:] == audit
        for f in schema:
            if pa.types.is_timestamp(f.type):
                assert f.type.tz == "UTC" and f.type.unit == "us"
        patch = t.patch_schema
        assert (
            patch.names[0] == t.primary_key and "modified_on" in patch.names and "is_deleted" in patch.names
        )


def test_validation_catches_problems():
    from brick_and_batch.schema.registry import Column, Table

    bad = Table(
        "erp",
        "bad",
        "",
        "",
        (Column("x", "text", "x"), Column("y", "id", "y", fk="erp.nope")),
        primary_key="x",
    )
    problems = validate({"erp.bad": bad})
    assert any("primary key" in p for p in problems)
    assert any("FK target" in p for p in problems)
    assert any("missing description or grain" in p for p in problems)
