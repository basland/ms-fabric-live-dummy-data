"""Table definitions. Importing this package registers all tables."""

from brick_and_batch.schema import crm, erp, erp_finance, erp_inventory, erp_sales  # noqa: F401
from brick_and_batch.schema.registry import TABLES, Column, Table, validate

__all__ = ["TABLES", "Column", "Table", "validate"]
