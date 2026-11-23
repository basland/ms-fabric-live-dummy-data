"""ERP tables: webshop/B2B orders, fulfilment, billing and receivables (schema ``erp``)."""

from __future__ import annotations

from brick_and_batch.schema.registry import code, col, define, fk, pk, text

S = "erp"

SALES_ORDER = define(
    S,
    "sales_order",
    "Webshop orders (the B2B portal is the webshop) and return orders. Private customers authorise an online payment at checkout, captured when each shipment is invoiced; business customers with a credit account buy on invoice. Return orders carry negative amounts and quantities, like their credit notes.",
    "One row per order.",
    [
        pk("sales_order_id", "Surrogate key."),
        code("order_number", None, "Order number (SO-<country>-<yy>-<seq>)."),
        code("order_type", "order_type", "STANDARD or RETURN."),
        code("channel", "sales_channel", "Sales channel."),
        fk("company_id", "erp.company", "Selling company."),
        fk("customer_id", "erp.customer", "Customer (a per-company one-time customer for guest checkouts)."),
        fk("original_sales_order_id", "erp.sales_order", "Original order of a return order.", nullable=True),
        col("order_date", "date", "Order date (local).", nullable=False),
        col("ordered_at", "timestamp", "Order moment (UTC).", nullable=False),
        code("delivery_method", "delivery_method", "HOME_DELIVERY or STORE_PICKUP."),
        fk("pickup_store_id", "erp.warehouse", "Pickup store.", nullable=True),
        fk(
            "delivery_address_id",
            "erp.customer_address",
            "Delivery address (project site) when it differs from the customer address.",
            nullable=True,
        ),
        text("delivery_street", "Delivery street.", dirty=("typo", "case")),
        text("delivery_house_number", "Delivery house number."),
        text("delivery_postal_code", "Delivery postal code.", dirty=("format",)),
        text("delivery_city", "Delivery city.", dirty=("typo", "case")),
        code("delivery_country_code", "country", "Delivery country.", nullable=True),
        code("payment_method", "order_payment_method", "ONLINE (paid when ordering) or INVOICE."),
        text(
            "customer_reference",
            "Customer's free-text reference (PO number, project, ...).",
            dirty=("whitespace", "case"),
        ),
        code("currency_code", "currency", "Currency."),
        col("total_amount", "money", "Order total incl. VAT.", nullable=False),
        col("vat_amount", "money", "VAT included in the total.", nullable=False),
        code("status", "sales_order_status", "Order status.", mutable=True),
    ],
    business_key=("order_number",),
    write_mode="upsert",
    subject_area="sales",
)

SALES_ORDER_LINE = define(
    S,
    "sales_order_line",
    "Order lines. Shipped and cancelled quantities and the status are updated in place.",
    "One row per order line.",
    [
        pk("sales_order_line_id", "Surrogate key."),
        fk("sales_order_id", "erp.sales_order", "Order."),
        col("line_number", "int", "Line number.", nullable=False),
        fk("product_id", "erp.product", "Product."),
        col("quantity", "quantity", "Ordered quantity in sales units.", nullable=False),
        col("unit_price", "price", "Shelf price per unit incl. VAT.", nullable=False),
        col("discount_percent", "percent", "Customer or promotion discount.", nullable=False),
        col("discount_amount", "money", "Discount on the line.", nullable=False),
        col("line_amount", "money", "Line amount incl. VAT after discount.", nullable=False),
        col("vat_rate", "percent", "VAT rate.", nullable=False),
        col("vat_amount", "money", "VAT included in the line amount.", nullable=False),
        fk("promotion_id", "erp.promotion", "Promotion that gave the discount, if any.", nullable=True),
        fk(
            "original_sales_order_line_id",
            "erp.sales_order_line",
            "Returned line (return orders, whose quantities and amounts are negative).",
            nullable=True,
        ),
        col(
            "quantity_shipped",
            "quantity",
            "Quantity shipped so far (returns: received back).",
            nullable=False,
            mutable=True,
        ),
        col("quantity_cancelled", "quantity", "Quantity cancelled.", nullable=False, mutable=True),
        code("status", "sales_order_line_status", "Line status.", mutable=True),
    ],
    business_key=("sales_order_id", "line_number"),
    write_mode="upsert",
    subject_area="sales",
)

SHIPMENT = define(
    S,
    "shipment",
    "Shipments (packing slips) from the DC: home deliveries and deliveries to the pickup store.",
    "One row per shipment.",
    [
        pk("shipment_id", "Surrogate key."),
        code("shipment_number", None, "Shipment number (SH-<country>-<yy>-<seq>)."),
        fk("sales_order_id", "erp.sales_order", "Order."),
        fk("warehouse_id", "erp.warehouse", "Shipping DC."),
        col("shipped_on", "date", "Ship date.", nullable=False),
        code("carrier", "carrier", "Carrier."),
        text("tracking_number", "Carrier tracking number."),
        col("delivered_on", "date", "Delivery date (or collection date for store pickup).", mutable=True),
        code("status", "shipment_status", "SHIPPED, DELIVERED, READY_FOR_PICKUP or COLLECTED.", mutable=True),
    ],
    business_key=("shipment_number",),
    write_mode="upsert",
    subject_area="sales",
)

SHIPMENT_LINE = define(
    S,
    "shipment_line",
    "Shipment lines.",
    "One row per shipment line.",
    [
        pk("shipment_line_id", "Surrogate key."),
        fk("shipment_id", "erp.shipment", "Shipment."),
        fk("sales_order_line_id", "erp.sales_order_line", "Order line."),
        fk("product_id", "erp.product", "Product."),
        col("quantity", "quantity", "Shipped quantity.", nullable=False),
    ],
    subject_area="sales",
)

SALES_INVOICE = define(
    S,
    "sales_invoice",
    "Sales invoices and credit notes (accounts receivable): one invoice per shipment, one per on-account store receipt, credit notes for returns. Invoice numbers are gapless per company and year.",
    "One row per invoice or credit note.",
    [
        pk("sales_invoice_id", "Surrogate key."),
        code("invoice_number", None, "Invoice number (INV-<country>-<yyyy>-<seq>; credit notes CN-...)."),
        code("invoice_type", "invoice_type", "INVOICE or CREDIT_NOTE."),
        fk("company_id", "erp.company", "Company."),
        fk("customer_id", "erp.customer", "Customer."),
        fk("sales_order_id", "erp.sales_order", "Order (webshop invoices).", nullable=True),
        fk("shipment_id", "erp.shipment", "Invoiced shipment.", nullable=True),
        fk(
            "pos_transaction_id",
            "erp.pos_transaction",
            "Invoiced store receipt (on-account sales).",
            nullable=True,
        ),
        fk("original_invoice_id", "erp.sales_invoice", "Credited invoice (credit notes).", nullable=True),
        col("invoice_date", "date", "Invoice date.", nullable=False),
        col("due_date", "date", "Due date.", nullable=False),
        code("payment_terms", "payment_terms", "Payment terms."),
        code("currency_code", "currency", "Currency."),
        col("net_amount", "money", "Amount excl. VAT (negative for credit notes).", nullable=False),
        col("vat_amount", "money", "VAT amount.", nullable=False),
        col("total_amount", "money", "Amount incl. VAT.", nullable=False),
        col("open_amount", "money", "Amount still open.", nullable=False, mutable=True),
        code("payment_status", "ar_status", "OPEN, OVERDUE, PARTIAL or PAID.", mutable=True),
    ],
    business_key=("invoice_number",),
    write_mode="upsert",
    subject_area="sales",
)

SALES_INVOICE_LINE = define(
    S,
    "sales_invoice_line",
    "Invoice and credit note lines (net prices).",
    "One row per invoice line.",
    [
        pk("sales_invoice_line_id", "Surrogate key."),
        fk("sales_invoice_id", "erp.sales_invoice", "Invoice."),
        col("line_number", "int", "Line number.", nullable=False),
        fk("product_id", "erp.product", "Product."),
        col("quantity", "quantity", "Quantity (negative on credit notes).", nullable=False),
        col("unit_price", "price", "Net price per unit after discount.", nullable=False),
        col("line_amount", "money", "Net line amount.", nullable=False),
        col("vat_rate", "percent", "VAT rate.", nullable=False),
        col("vat_amount", "money", "VAT amount.", nullable=False),
    ],
    business_key=("sales_invoice_id", "line_number"),
    subject_area="sales",
)

CUSTOMER_PAYMENT = define(
    S,
    "customer_payment",
    "Incoming customer payments and refunds, allocated to one invoice each (full or partial).",
    "One row per payment.",
    [
        pk("customer_payment_id", "Surrogate key."),
        code("payment_number", None, "Payment number."),
        fk("company_id", "erp.company", "Company."),
        fk("customer_id", "erp.customer", "Customer."),
        fk("sales_invoice_id", "erp.sales_invoice", "Settled invoice."),
        col("payment_date", "date", "Payment (value) date.", nullable=False),
        code("payment_method", "customer_payment_method", "Payment method."),
        code("currency_code", "currency", "Currency."),
        col("amount", "money", "Amount (negative for refunds).", nullable=False),
    ],
    business_key=("payment_number",),
    subject_area="sales",
)

CUSTOMER_ADDRESS = define(
    S,
    "customer_address",
    "Additional delivery addresses of business customers (project sites).",
    "One row per address.",
    [
        pk("customer_address_id", "Surrogate key."),
        fk("customer_id", "erp.customer", "Customer."),
        code("address_type", "address_type", "Address type."),
        text("name", "Site name (project sites: the name of the CRM opportunity).", dirty=("case",)),
        text("street", "Street.", dirty=("typo", "case")),
        text("house_number", "House number."),
        text("postal_code", "Postal code.", dirty=("format",)),
        text("city", "City.", dirty=("typo", "case")),
        code("country_code", "country", "Country."),
        col("valid_until", "date", "Last day the address is used (end of the project).", mutable=True),
    ],
    write_mode="upsert",
    subject_area="customer",
)
