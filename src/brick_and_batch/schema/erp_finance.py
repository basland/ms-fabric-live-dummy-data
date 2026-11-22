"""ERP tables: general ledger (schema ``erp``)."""

from __future__ import annotations

from brick_and_batch.schema.registry import code, col, define, fk, pk, text

S = "erp"

GL_ACCOUNT = define(
    S,
    "gl_account",
    "Group chart of accounts (shared by all companies).",
    "One row per account.",
    [
        pk("gl_account_id", "Surrogate key."),
        code("account_number", None, "Account number."),
        text("name", "Account name.", nullable=False),
        code("account_type", "account_type", "ASSET, LIABILITY, EQUITY, REVENUE or EXPENSE."),
        code("normal_balance", "normal_balance", "DEBIT or CREDIT."),
    ],
    business_key=("account_number",),
    write_mode="static",
    subject_area="finance",
)

COST_CENTER = define(
    S,
    "cost_center",
    "Cost centers: one per store, one per DC and one head office per country company.",
    "One row per cost center.",
    [
        pk("cost_center_id", "Surrogate key."),
        code("cost_center_code", None, "Cost center code (CC-<warehouse code> or CC-<country>-HQ)."),
        text("name", "Name.", nullable=False),
        fk("company_id", "erp.company", "Company."),
        fk("warehouse_id", "erp.warehouse", "Store or DC; empty for head offices.", nullable=True),
        code("cost_center_type", "cost_center_type", "STORE, DC or HEAD_OFFICE."),
        col("valid_from", "date", "First day in use.", nullable=False),
        col("valid_to", "date", "Last day in use (closed stores).", mutable=True),
    ],
    business_key=("cost_center_code",),
    write_mode="upsert",
    subject_area="finance",
)

JOURNAL_ENTRY = define(
    S,
    "journal_entry",
    "Journal entries derived from operational events by the nightly posting batch. Posting date = business date; created_on = posting batch time.",
    "One row per journal entry.",
    [
        pk("journal_entry_id", "Surrogate key."),
        code("entry_number", None, "Entry number (JE-<country>-<yy>-<seq>)."),
        fk("company_id", "erp.company", "Company."),
        col("posting_date", "date", "Posting (business) date.", nullable=False),
        col("fiscal_year", "int", "Fiscal year (= calendar year).", nullable=False),
        col("fiscal_period", "int", "Fiscal period (= calendar month).", nullable=False),
        code("journal_type", "journal_type", "Posting template."),
        text("description", "Description.", nullable=False),
        code("source_type", "reference_type", "Source document type.", nullable=True),
        col("source_id", "id", "Source document id.", nullable=True),
        code("currency_code", "currency", "Company currency."),
    ],
    business_key=("entry_number",),
    subject_area="finance",
)

JOURNAL_ENTRY_LINE = define(
    S,
    "journal_entry_line",
    "Journal entry lines in company currency, with the transaction-currency amount and rate. Every entry balances.",
    "One row per journal entry line.",
    [
        pk("journal_entry_line_id", "Surrogate key."),
        fk("journal_entry_id", "erp.journal_entry", "Journal entry."),
        col("line_number", "int", "Line number.", nullable=False),
        fk("gl_account_id", "erp.gl_account", "Account."),
        fk("cost_center_id", "erp.cost_center", "Cost center."),
        col("debit_amount", "money", "Debit in company currency.", nullable=False),
        col("credit_amount", "money", "Credit in company currency.", nullable=False),
        code("transaction_currency_code", "currency", "Transaction currency."),
        col(
            "transaction_amount",
            "money",
            "Signed amount in transaction currency (debit positive).",
            nullable=False,
        ),
        col("exchange_rate", "rate", "Company currency per transaction-currency unit.", nullable=False),
    ],
    business_key=("journal_entry_id", "line_number"),
    subject_area="finance",
)
