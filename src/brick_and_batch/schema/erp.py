"""ERP tables (schema ``erp``)."""

from __future__ import annotations

from brick_and_batch.schema.registry import Column, code, col, define, fk, pk, text

S = "erp"

# -- organisation ------------------------------------------------------------------------------

COMPANY = define(
    S,
    "company",
    "Legal entities of the group: the holding (negotiates group supplier agreements) and one company per country.",
    "One row per legal entity.",
    [
        pk("company_id", "Surrogate key."),
        code("company_code", None, "Short company code (HQ, NL, BE, ...)."),
        text("name", "Company name.", nullable=False),
        code("country_code", "country", "Country of registration."),
        code("currency_code", "currency", "Functional (company) currency."),
        text("vat_number", "VAT identification number."),
        text("registration_number", "Chamber of commerce / trade register number."),
        fk(
            "parent_company_id",
            "erp.company",
            "Parent company (the holding); empty for the holding itself.",
            nullable=True,
        ),
        col("is_holding", "bool", "True for the holding company.", nullable=False),
    ],
    business_key=("company_code",),
    write_mode="static",
    subject_area="organisation",
)

WAREHOUSE = define(
    S,
    "warehouse",
    "Stores and distribution centres. Stores sell to customers; each country has one distribution centre (DC) that buys from suppliers and replenishes the stores.",
    "One row per store or distribution centre.",
    [
        pk("warehouse_id", "Surrogate key."),
        fk("company_id", "erp.company", "Owning company."),
        code("warehouse_code", None, "Store code (DE014) or DC code (DE900)."),
        text("name", "Display name.", nullable=False),
        code("warehouse_type", "warehouse_type", "STORE or DC."),
        text("street", "Street name."),
        text("house_number", "House number."),
        text("postal_code", "Postal code."),
        text("city", "City."),
        code("country_code", "country", "Country."),
        col(
            "opened_on",
            "date",
            "Opening date (rows appear about six months ahead of opening).",
            nullable=False,
        ),
        col("closed_on", "date", "Closing date; empty while open.", mutable=True),
        col("sales_area_m2", "int", "Sales area in square meters (stores only)."),
        col("register_count", "int", "Number of checkout registers (stores only)."),
    ],
    business_key=("warehouse_code",),
    write_mode="upsert",
    subject_area="organisation",
)

# -- product -----------------------------------------------------------------------------------

PRODUCT_CATEGORY = define(
    S,
    "product_category",
    "Product hierarchy: department > category > subcategory (parent-child).",
    "One row per hierarchy node.",
    [
        pk("product_category_id", "Surrogate key."),
        fk(
            "parent_category_id", "erp.product_category", "Parent node; empty for departments.", nullable=True
        ),
        code("category_code", None, "Hierarchy code (D01, D01C01, D01C01S01)."),
        text("name", "Name.", nullable=False),
        col("level", "int", "1 = department, 2 = category, 3 = subcategory.", nullable=False),
    ],
    business_key=("category_code",),
    write_mode="static",
    subject_area="product",
)

PRODUCT = define(
    S,
    "product",
    "Article master (SKUs). Products are launched and phased out over time.",
    "One row per SKU.",
    [
        pk("product_id", "Surrogate key."),
        code("sku", None, "7-digit article number."),
        text("name", "Article name.", nullable=False, dirty=("whitespace",)),
        fk("product_category_id", "erp.product_category", "Subcategory (level 3)."),
        fk("brand_id", "erp.brand", "Brand."),
        code("unit_of_measure", "unit_of_measure", "Sales unit."),
        code("purchase_unit_of_measure", "unit_of_measure", "Purchase unit."),
        col("purchase_unit_factor", "int", "Sales units per purchase unit.", nullable=False),
        text("ean", "EAN-13 barcode."),
        col("is_own_label", "bool", "True for the Brick & Batch own label.", nullable=False),
        col("launch_date", "date", "First day the article can be sold.", nullable=False),
        col("phase_out_date", "date", "Day the article went into phase-out (no reorders).", mutable=True),
        code("status", "product_status", "ACTIVE, PHASE_OUT or DISCONTINUED.", mutable=True),
    ],
    business_key=("sku",),
    write_mode="upsert",
    subject_area="product",
)

LIST_PRICE = define(
    S,
    "list_price",
    "Validity-dated shelf prices incl. VAT: the central EUR list (holding) and local price lists of the non-EUR companies.",
    "One row per product, price list (company) and validity period.",
    [
        pk("list_price_id", "Surrogate key."),
        fk("product_id", "erp.product", "Product."),
        fk(
            "company_id",
            "erp.company",
            "Price list owner: the holding for the central EUR list, a country company for a local list.",
        ),
        code("currency_code", "currency", "Price currency."),
        col("unit_price", "price", "Shelf price per sales unit incl. VAT.", nullable=False),
        col("valid_from", "date", "First day the price is valid.", nullable=False),
        col("valid_to", "date", "Last day the price is valid; empty = open-ended.", mutable=True),
    ],
    business_key=("product_id", "company_id", "valid_from"),
    write_mode="upsert",
    validity=("valid_from", "valid_to"),
    subject_area="product",
)

# -- customer ----------------------------------------------------------------------------------

CUSTOMER = define(
    S,
    "customer",
    "Customer master. The ERP masters all customers; addresses and contact details are overwritten in place when they change.",
    "One row per customer account (per company).",
    [
        pk("customer_id", "Surrogate key."),
        code("customer_number", None, "Customer number (C + company digit + 6 digits)."),
        fk("company_id", "erp.company", "Company the customer buys from."),
        code("customer_type", "customer_type", "PRIVATE or BUSINESS."),
        text(
            "first_name",
            "First name (private customers and business contact).",
            dirty=("typo", "case", "whitespace", "null"),
            pii=True,
        ),
        text(
            "last_name",
            "Last name (private customers and business contact).",
            dirty=("typo", "case", "whitespace"),
            pii=True,
        ),
        text("company_name", "Company name (business customers).", dirty=("typo", "case", "whitespace")),
        text("vat_number", "VAT number (business customers).", dirty=("format", "null")),
        text("email", "Email address.", mutable=True, dirty=("case", "null", "whitespace"), pii=True),
        text("phone", "Phone number.", mutable=True, dirty=("format", "null"), pii=True),
        text("street", "Street.", mutable=True, dirty=("typo", "case", "whitespace"), pii=True),
        text("house_number", "House number.", mutable=True, pii=True),
        text("postal_code", "Postal code.", mutable=True, dirty=("format",), pii=True),
        text("city", "City.", mutable=True, dirty=("typo", "case")),
        code("country_code", "country", "Country."),
        fk("home_store_id", "erp.warehouse", "Store the customer usually visits.", nullable=True),
        text(
            "loyalty_card_number",
            "Loyalty card number (private customers in the loyalty program).",
            mutable=True,
        ),
        code("customer_segment", "customer_segment", "Segment.", mutable=True),
        col(
            "credit_limit",
            "money",
            "Credit limit in company currency (business customers buying on account).",
            mutable=True,
        ),
        code("payment_terms", "payment_terms", "Payment terms.", mutable=True),
        col("is_blocked", "bool", "Blocked for buying on account.", nullable=False, mutable=True),
        code(
            "customer_status",
            "customer_status",
            "ACTIVE, DORMANT (no purchases for 24 months) or CLOSED.",
            mutable=True,
        ),
        col("registered_on", "date", "Registration date.", nullable=False),
    ],
    business_key=("customer_number",),
    write_mode="upsert",
    subject_area="customer",
)

CODE_LIST = define(
    S,
    "code_list",
    "Allowed values and descriptions of coded columns (statuses, types, reasons, currencies, ...).",
    "One row per code list and code.",
    [
        pk("code_list_id", "Surrogate key."),
        code("list_name", None, "Code list name."),
        code("code", None, "Code."),
        text("description", "Description.", nullable=False),
        col("sort_order", "int", "Display order within the list.", nullable=False),
    ],
    business_key=("list_name", "code"),
    write_mode="static",
    subject_area="reference",
)

# -- point of sale ------------------------------------------------------------------------------

POS_TRANSACTION = define(
    S,
    "pos_transaction",
    "Store receipts (point of sale). Stores sync their receipts to the ERP in a nightly batch, so created_on is the batch time, not the sale time.",
    "One row per receipt.",
    [
        pk("pos_transaction_id", "Surrogate key."),
        code("receipt_number", None, "Receipt number: store-register-date-sequence."),
        fk("store_id", "erp.warehouse", "Store."),
        col("register_number", "int", "Checkout register.", nullable=False),
        code("transaction_type", "pos_transaction_type", "SALE or RETURN."),
        fk(
            "customer_id",
            "erp.customer",
            "Identified customer; empty for anonymous sales (can be filled later when a receipt is claimed).",
            nullable=True,
            mutable=True,
        ),
        col("business_date", "date", "Business date (local).", nullable=False),
        col("transaction_at", "timestamp", "Moment of sale (UTC).", nullable=False),
        code("currency_code", "currency", "Currency."),
        col("total_amount", "money", "Receipt total incl. VAT.", nullable=False),
        col("vat_amount", "money", "VAT included in the total.", nullable=False),
        col("discount_amount", "money", "Total discount on the receipt.", nullable=False),
        col("line_count", "int", "Number of lines.", nullable=False),
        fk(
            "original_pos_transaction_id",
            "erp.pos_transaction",
            "Original receipt of a return.",
            nullable=True,
        ),
    ],
    business_key=("receipt_number",),
    write_mode="upsert",
    subject_area="sales",
)

POS_TRANSACTION_LINE = define(
    S,
    "pos_transaction_line",
    "Receipt lines.",
    "One row per receipt line.",
    [
        pk("pos_transaction_line_id", "Surrogate key."),
        fk("pos_transaction_id", "erp.pos_transaction", "Receipt."),
        col("line_number", "int", "Line number within the receipt.", nullable=False),
        fk("product_id", "erp.product", "Product."),
        col("quantity", "quantity", "Quantity in sales units (negative for returns).", nullable=False),
        col("unit_price", "price", "Shelf price per unit incl. VAT.", nullable=False),
        col("discount_amount", "money", "Discount on the line.", nullable=False),
        col("line_amount", "money", "Line amount incl. VAT after discount.", nullable=False),
        col("vat_rate", "percent", "VAT rate in percent.", nullable=False),
        col("vat_amount", "money", "VAT included in the line amount.", nullable=False),
        fk("promotion_id", "erp.promotion", "Promotion that gave the discount, if any.", nullable=True),
    ],
    business_key=("pos_transaction_id", "line_number"),
    write_mode="append",
    subject_area="sales",
)

POS_PAYMENT = define(
    S,
    "pos_payment",
    "Payments on receipts (one or more per receipt).",
    "One row per payment on a receipt.",
    [
        pk("pos_payment_id", "Surrogate key."),
        fk("pos_transaction_id", "erp.pos_transaction", "Receipt."),
        code("payment_method", "payment_method", "Payment method."),
        col("amount", "money", "Paid amount.", nullable=False),
    ],
    write_mode="append",
    subject_area="sales",
)

# -- reference data ---------------------------------------------------------------------------

COUNTRY = define(
    S,
    "country",
    "Countries used in addresses, companies and suppliers.",
    "One row per country.",
    [
        pk("country_id", "Surrogate key."),
        code("country_code", None, "ISO 3166-1 alpha-2 code."),
        text("name", "English name.", nullable=False),
        code("currency_code", "currency", "Currency."),
        col("is_eu_member", "bool", "Member of the European Union.", nullable=False),
    ],
    business_key=("country_code",),
    write_mode="static",
    subject_area="reference",
)

CURRENCY = define(
    S,
    "currency",
    "Currencies.",
    "One row per currency.",
    [
        pk("currency_id", "Surrogate key."),
        code("currency_code", None, "ISO 4217 code."),
        text("name", "Name.", nullable=False),
        col("decimals", "int", "Minor-unit decimals.", nullable=False),
    ],
    business_key=("currency_code",),
    write_mode="static",
    subject_area="reference",
)

UNIT_OF_MEASURE = define(
    S,
    "unit_of_measure",
    "Units of measure for sales and purchasing.",
    "One row per unit.",
    [
        pk("unit_of_measure_id", "Surrogate key."),
        code("unit_code", None, "Unit code (PCE, M, M2, ...)."),
        text("name", "Name.", nullable=False),
        col(
            "allows_decimals",
            "bool",
            "Quantities may have decimals (meters, square meters, kilograms, liters).",
            nullable=False,
        ),
    ],
    business_key=("unit_code",),
    write_mode="static",
    subject_area="reference",
)

VAT_RATE = define(
    S,
    "vat_rate",
    "VAT rates per country and VAT class, validity-dated.",
    "One row per country, VAT class and validity period.",
    [
        pk("vat_rate_id", "Surrogate key."),
        code("country_code", "country", "Country."),
        code("vat_class", "vat_class", "STANDARD or REDUCED."),
        col("rate", "percent", "Rate in percent.", nullable=False),
        col("valid_from", "date", "First day valid.", nullable=False),
        col("valid_to", "date", "Last day valid; empty = open-ended.", mutable=True),
    ],
    business_key=("country_code", "vat_class", "valid_from"),
    write_mode="upsert",
    validity=("valid_from", "valid_to"),
    subject_area="reference",
)

EXCHANGE_RATE = define(
    S,
    "exchange_rate",
    "Exchange rates from EUR: daily reference rates on TARGET days (none on weekends and TARGET holidays) and quarterly pricing rates used for local price lists. Synthetic values.",
    "One row per rate type, currency pair and rate date.",
    [
        pk("exchange_rate_id", "Surrogate key."),
        code("rate_type", "rate_type", "DAILY or PRICING."),
        code("from_currency_code", "currency", "Base currency (always EUR)."),
        code("to_currency_code", "currency", "Quote currency."),
        col("rate_date", "date", "Rate date (DAILY) or first day of the quarter (PRICING).", nullable=False),
        col("rate", "rate", "Units of the quote currency per 1 EUR.", nullable=False),
    ],
    business_key=("rate_type", "from_currency_code", "to_currency_code", "rate_date"),
    subject_area="reference",
)

# -- product (brands, suppliers, purchasing prices, promotions) --------------------------------

BRAND = define(
    S,
    "brand",
    "Brands, including the own label Brick & Batch.",
    "One row per brand.",
    [
        pk("brand_id", "Surrogate key."),
        text("name", "Brand name.", nullable=False),
        code("brand_tier", "brand_tier", "Price tier."),
        col("is_own_label", "bool", "True for the Brick & Batch own label.", nullable=False),
        code("origin_country_code", "country", "Country of origin."),
    ],
    business_key=("name",),
    write_mode="static",
    subject_area="product",
)

SUPPLIER = define(
    S,
    "supplier",
    "Suppliers (vendors). Group supplier agreements are negotiated by the holding; the country companies order from them for their DCs.",
    "One row per supplier.",
    [
        pk("supplier_id", "Surrogate key."),
        code("supplier_number", None, "Supplier number (S + 5 digits)."),
        text("name", "Supplier name.", nullable=False, dirty=("case", "whitespace")),
        code("country_code", "country", "Country."),
        code("currency_code", "currency", "Invoice currency (EUR or USD)."),
        code("payment_terms", "payment_terms", "Payment terms.", mutable=True),
        col("lead_time_min_days", "int", "Minimum lead time in days.", nullable=False),
        col("lead_time_max_days", "int", "Maximum lead time in days.", nullable=False),
        text(
            "order_weekdays",
            "ISO weekdays on which the supplier accepts orders (comma-separated, 1 = Monday).",
            nullable=False,
        ),
        text("vat_number", "VAT number."),
        text("email", "Orders email address.", mutable=True),
        text("street", "Street and number."),
        text("postal_code", "Postal code."),
        text("city", "City."),
    ],
    business_key=("supplier_number",),
    write_mode="upsert",
    subject_area="purchasing",
)

PRODUCT_SUPPLIER = define(
    S,
    "product_supplier",
    "Which supplier delivers which product (exactly one primary supplier per product).",
    "One row per product and supplier.",
    [
        pk("product_supplier_id", "Surrogate key."),
        fk("product_id", "erp.product", "Product."),
        fk("supplier_id", "erp.supplier", "Supplier."),
        code("supplier_item_number", None, "The supplier's article number."),
        col("is_primary", "bool", "Primary supplier of the product.", nullable=False),
        col("min_order_quantity", "int", "Minimum order quantity in purchase units.", nullable=False),
    ],
    business_key=("product_id", "supplier_id"),
    write_mode="upsert",
    subject_area="purchasing",
)

PURCHASE_PRICE = define(
    S,
    "purchase_price",
    "Group purchase prices agreed by the holding with suppliers, validity-dated, in the supplier currency per sales unit.",
    "One row per product, supplier and validity period.",
    [
        pk("purchase_price_id", "Surrogate key."),
        fk("company_id", "erp.company", "Agreement owner (the holding)."),
        fk("product_id", "erp.product", "Product."),
        fk("supplier_id", "erp.supplier", "Supplier."),
        code("currency_code", "currency", "Supplier currency."),
        col("unit_cost", "price", "Purchase price per sales unit, excl. VAT.", nullable=False),
        col("valid_from", "date", "First day valid.", nullable=False),
        col("valid_to", "date", "Last day valid; empty = open-ended.", mutable=True),
    ],
    business_key=("product_id", "supplier_id", "valid_from"),
    write_mode="upsert",
    validity=("valid_from", "valid_to"),
    subject_area="purchasing",
)

STANDARD_COST = define(
    S,
    "standard_cost",
    "Yearly standard cost per company and product (inventory valuation), reset on January 1: December purchase price x planning rate x freight uplift.",
    "One row per company, product and fiscal year.",
    [
        pk("standard_cost_id", "Surrogate key."),
        fk("company_id", "erp.company", "Company."),
        fk("product_id", "erp.product", "Product."),
        col("fiscal_year", "int", "Fiscal year (= calendar year).", nullable=False),
        code("currency_code", "currency", "Company currency."),
        col("unit_cost", "price", "Standard cost per sales unit.", nullable=False),
    ],
    business_key=("company_id", "product_id", "fiscal_year"),
    subject_area="purchasing",
)

PROMOTION = define(
    S,
    "promotion",
    "Flyer promotions per country company (2-4 per month).",
    "One row per promotion.",
    [
        pk("promotion_id", "Surrogate key."),
        fk("company_id", "erp.company", "Company running the promotion."),
        code("promotion_code", None, "Promotion code."),
        text("name", "Promotion name.", nullable=False),
        col("start_date", "date", "First day.", nullable=False),
        col("end_date", "date", "Last day.", nullable=False),
        col("discount_percent", "percent", "Discount on the shelf price.", nullable=False),
    ],
    business_key=("promotion_code",),
    write_mode="upsert",
    subject_area="product",
)

PROMOTION_PRODUCT = define(
    S,
    "promotion_product",
    "Products in a promotion.",
    "One row per promotion and product.",
    [
        pk("promotion_product_id", "Surrogate key."),
        fk("promotion_id", "erp.promotion", "Promotion."),
        fk("product_id", "erp.product", "Product."),
    ],
    business_key=("promotion_id", "product_id"),
    write_mode="upsert",
    subject_area="product",
)

__all__ = ["Column"]
