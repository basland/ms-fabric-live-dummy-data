"""ERP tables: inventory, transfers, purchasing and accounts payable (schema ``erp``)."""

from __future__ import annotations

from brick_and_batch.schema.registry import code, col, define, fk, pk

S = "erp"

REPLENISHMENT_RULE = define(
    S,
    "replenishment_rule",
    "Min/max replenishment rules per warehouse and product; also defines the assortment of each store and DC. Soft-deleted when a product is discontinued or a store closes.",
    "One row per warehouse and product.",
    [
        pk("replenishment_rule_id", "Surrogate key."),
        fk("warehouse_id", "erp.warehouse", "Store or DC."),
        fk("product_id", "erp.product", "Product."),
        col(
            "min_quantity",
            "quantity",
            "Reorder point in sales units: replenish when the stock position falls to or below it.",
            nullable=False,
        ),
        col("max_quantity", "quantity", "Order-up-to level in sales units.", nullable=False),
    ],
    business_key=("warehouse_id", "product_id"),
    write_mode="upsert",
    subject_area="inventory",
)

STOCK_MOVEMENT = define(
    S,
    "stock_movement",
    "Stock ledger: every change of stock on hand. Store sales are aggregated per store, product and day. The sum of quantities per warehouse and product equals the stock on hand.",
    "One row per stock movement.",
    [
        pk("stock_movement_id", "Surrogate key."),
        fk("warehouse_id", "erp.warehouse", "Warehouse."),
        fk("product_id", "erp.product", "Product."),
        code("movement_type", "movement_type", "Type of movement."),
        col("movement_date", "date", "Business date of the movement.", nullable=False),
        col("quantity", "quantity", "Signed quantity in sales units (+ in, - out).", nullable=False),
        col(
            "unit_cost",
            "price",
            "Standard cost per unit in company currency at the movement date.",
            nullable=False,
        ),
        code("reference_type", "reference_type", "Source document type.", nullable=True),
        col("reference_id", "id", "Source document id (header).", nullable=True),
    ],
    subject_area="inventory",
)

TRANSFER_ORDER = define(
    S,
    "transfer_order",
    "Replenishment transfers from the country DC to its stores (never store to store or DC to DC). Created by the nightly store review, shipped next morning, received the same or the next day.",
    "One row per transfer order.",
    [
        pk("transfer_order_id", "Surrogate key."),
        code("transfer_number", None, "Transfer number (TO-<country>-<yy>-<seq>)."),
        fk("company_id", "erp.company", "Company."),
        fk("from_warehouse_id", "erp.warehouse", "Shipping DC."),
        fk("to_warehouse_id", "erp.warehouse", "Receiving store."),
        col("order_date", "date", "Date of the review that created the transfer.", nullable=False),
        col("shipped_on", "date", "Ship date.", mutable=True),
        col("received_on", "date", "Receipt date at the store.", mutable=True),
        code("status", "transfer_status", "CREATED, SHIPPED or RECEIVED.", mutable=True),
    ],
    business_key=("transfer_number",),
    write_mode="upsert",
    subject_area="inventory",
)

TRANSFER_ORDER_LINE = define(
    S,
    "transfer_order_line",
    "Transfer order lines.",
    "One row per transfer order line.",
    [
        pk("transfer_order_line_id", "Surrogate key."),
        fk("transfer_order_id", "erp.transfer_order", "Transfer order."),
        col("line_number", "int", "Line number.", nullable=False),
        fk("product_id", "erp.product", "Product."),
        col("quantity", "quantity", "Quantity in sales units.", nullable=False),
    ],
    business_key=("transfer_order_id", "line_number"),
    subject_area="inventory",
)

PURCHASE_ORDER = define(
    S,
    "purchase_order",
    "Purchase orders of a country company for its DC (never for a store). Created on the supplier's order days when the DC stock position falls to the reorder point.",
    "One row per purchase order.",
    [
        pk("purchase_order_id", "Surrogate key."),
        code("po_number", None, "PO number (PO-<country>-<yy>-<seq>)."),
        fk("company_id", "erp.company", "Ordering company."),
        fk("warehouse_id", "erp.warehouse", "Receiving DC."),
        fk("supplier_id", "erp.supplier", "Supplier."),
        col("order_date", "date", "Order date.", nullable=False),
        col("expected_date", "date", "Expected delivery date (first delivery).", nullable=False),
        code("currency_code", "currency", "Order currency (supplier currency)."),
        col("total_amount", "money", "Order value excl. VAT.", nullable=False),
        code(
            "status",
            "po_status",
            "OPEN, PARTIALLY_RECEIVED, RECEIVED or CLOSED (remainder cancelled).",
            mutable=True,
        ),
    ],
    business_key=("po_number",),
    write_mode="upsert",
    subject_area="purchasing",
)

PURCHASE_ORDER_LINE = define(
    S,
    "purchase_order_line",
    "Purchase order lines. quantity_received and status are updated in place as goods arrive.",
    "One row per purchase order line.",
    [
        pk("purchase_order_line_id", "Surrogate key."),
        fk("purchase_order_id", "erp.purchase_order", "Purchase order."),
        col("line_number", "int", "Line number.", nullable=False),
        fk("product_id", "erp.product", "Product."),
        code("purchase_unit_of_measure", "unit_of_measure", "Purchase unit."),
        col("quantity_purchase_units", "quantity", "Ordered quantity in purchase units.", nullable=False),
        col("quantity", "quantity", "Ordered quantity in sales units.", nullable=False),
        col("unit_cost", "price", "Agreed price per sales unit (supplier currency).", nullable=False),
        col("line_amount", "money", "Line value excl. VAT.", nullable=False),
        col(
            "quantity_received",
            "quantity",
            "Quantity received so far (sales units).",
            nullable=False,
            mutable=True,
        ),
        col(
            "quantity_cancelled",
            "quantity",
            "Quantity cancelled (sales units).",
            nullable=False,
            mutable=True,
        ),
        code("status", "po_line_status", "OPEN, PARTIALLY_RECEIVED, RECEIVED or CANCELLED.", mutable=True),
    ],
    business_key=("purchase_order_id", "line_number"),
    write_mode="upsert",
    subject_area="purchasing",
)

GOODS_RECEIPT = define(
    S,
    "goods_receipt",
    "Goods receipts at the DCs (one per purchase order and delivery).",
    "One row per goods receipt.",
    [
        pk("goods_receipt_id", "Surrogate key."),
        code("receipt_number", None, "Receipt number (GR-<country>-<yy>-<seq>)."),
        fk("purchase_order_id", "erp.purchase_order", "Purchase order."),
        fk("warehouse_id", "erp.warehouse", "Receiving DC."),
        fk("supplier_id", "erp.supplier", "Supplier."),
        col("receipt_date", "date", "Receipt date.", nullable=False),
    ],
    business_key=("receipt_number",),
    subject_area="purchasing",
)

GOODS_RECEIPT_LINE = define(
    S,
    "goods_receipt_line",
    "Goods receipt lines.",
    "One row per goods receipt line.",
    [
        pk("goods_receipt_line_id", "Surrogate key."),
        fk("goods_receipt_id", "erp.goods_receipt", "Goods receipt."),
        fk("purchase_order_line_id", "erp.purchase_order_line", "Purchase order line."),
        fk("product_id", "erp.product", "Product."),
        col("quantity", "quantity", "Received quantity in sales units.", nullable=False),
    ],
    subject_area="purchasing",
)

SUPPLIER_INVOICE = define(
    S,
    "supplier_invoice",
    "Supplier invoices (accounts payable), one per goods receipt, arriving 0-10 days after the receipt. VAT only for domestic suppliers.",
    "One row per supplier invoice.",
    [
        pk("supplier_invoice_id", "Surrogate key."),
        code("supplier_invoice_number", None, "The supplier's invoice number.", dirty=("format",)),
        fk("supplier_id", "erp.supplier", "Supplier."),
        fk("company_id", "erp.company", "Invoiced company."),
        fk("goods_receipt_id", "erp.goods_receipt", "Goods receipt being invoiced."),
        col("invoice_date", "date", "Invoice date.", nullable=False),
        col("due_date", "date", "Due date (payment terms).", nullable=False),
        code("currency_code", "currency", "Invoice currency."),
        col("net_amount", "money", "Amount excl. VAT.", nullable=False),
        col("vat_amount", "money", "VAT amount.", nullable=False),
        col("total_amount", "money", "Amount incl. VAT.", nullable=False),
        col("open_amount", "money", "Amount still to be paid.", nullable=False, mutable=True),
        code("payment_status", "payment_status", "OPEN or PAID.", mutable=True),
    ],
    business_key=("supplier_id", "supplier_invoice_number"),
    write_mode="upsert",
    subject_area="purchasing",
)

SUPPLIER_INVOICE_LINE = define(
    S,
    "supplier_invoice_line",
    "Supplier invoice lines. Prices normally equal the agreement price; about 5% deviate by 1-5% (purchase price variance).",
    "One row per supplier invoice line.",
    [
        pk("supplier_invoice_line_id", "Surrogate key."),
        fk("supplier_invoice_id", "erp.supplier_invoice", "Supplier invoice."),
        fk("goods_receipt_line_id", "erp.goods_receipt_line", "Invoiced receipt line."),
        fk("product_id", "erp.product", "Product."),
        col("quantity", "quantity", "Invoiced quantity in sales units.", nullable=False),
        col("unit_price", "price", "Invoiced price per sales unit.", nullable=False),
        col("line_amount", "money", "Line amount excl. VAT.", nullable=False),
        col("vat_rate", "percent", "VAT rate.", nullable=False),
    ],
    subject_area="purchasing",
)

SUPPLIER_PAYMENT = define(
    S,
    "supplier_payment",
    "Payments to suppliers from the weekly Thursday payment run, in the invoice currency with the exchange rate of the payment date.",
    "One row per payment (one per invoice).",
    [
        pk("supplier_payment_id", "Surrogate key."),
        code("payment_number", None, "Payment number."),
        fk("supplier_id", "erp.supplier", "Supplier."),
        fk("company_id", "erp.company", "Paying company."),
        fk("supplier_invoice_id", "erp.supplier_invoice", "Paid invoice."),
        col("payment_date", "date", "Payment date.", nullable=False),
        code("currency_code", "currency", "Payment currency (invoice currency)."),
        col("amount", "money", "Paid amount in payment currency.", nullable=False),
        col(
            "exchange_rate",
            "rate",
            "Company currency per payment-currency unit at the payment date.",
            nullable=False,
        ),
        col("amount_company_currency", "money", "Paid amount in company currency.", nullable=False),
    ],
    business_key=("payment_number",),
    subject_area="purchasing",
)

STOCK_COUNT = define(
    S,
    "stock_count",
    "Stock counts: stores count one subcategory twice a week, DCs one subcategory every working day, and DCs count everything on the last working day of the year.",
    "One row per count.",
    [
        pk("stock_count_id", "Surrogate key."),
        code("count_number", None, "Count number."),
        fk("warehouse_id", "erp.warehouse", "Warehouse."),
        col("count_date", "date", "Count date.", nullable=False),
        code("count_type", "count_type", "CYCLE or FULL."),
        fk(
            "product_category_id",
            "erp.product_category",
            "Counted subcategory (cycle counts).",
            nullable=True,
        ),
    ],
    business_key=("count_number",),
    subject_area="inventory",
)

STOCK_COUNT_LINE = define(
    S,
    "stock_count_line",
    "Stock count lines: book quantity, counted quantity and difference (posted as an adjustment).",
    "One row per count and product.",
    [
        pk("stock_count_line_id", "Surrogate key."),
        fk("stock_count_id", "erp.stock_count", "Count."),
        fk("product_id", "erp.product", "Product."),
        col("book_quantity", "quantity", "Book quantity before the count.", nullable=False),
        col("counted_quantity", "quantity", "Counted quantity.", nullable=False),
        col("difference_quantity", "quantity", "Counted minus book.", nullable=False),
    ],
    subject_area="inventory",
)
