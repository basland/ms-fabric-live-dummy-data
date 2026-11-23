"""CRM tables (schema ``crm``). Status values are integer option sets (labels in option_set_value)."""

from __future__ import annotations

from brick_and_batch.schema.registry import Column, code, col, define, fk, pk, text

S = "crm"


def guid(name: str, description: str = "Record GUID.") -> Column:
    return Column(name, "guid", description, nullable=False)


def opt(name: str, option_set: str, description: str, **kw) -> Column:
    kw.setdefault("nullable", False)
    return Column(name, "int", description, code_list=option_set, **kw)


SYSTEM_USER = define(
    S,
    "system_user",
    "CRM users: field sales representatives, inside sales and sales managers per country.",
    "One row per user.",
    [
        pk("system_user_id", "Surrogate key."),
        guid("system_user_guid"),
        text("full_name", "Full name.", nullable=False),
        text("email", "Email address."),
        opt("role", "system_user_role", "Role."),
        text("country", "Country (ISO code)."),
        fk("manager_id", "crm.system_user", "Manager.", nullable=True),
        col("is_disabled", "bool", "Disabled user.", nullable=False),
    ],
    business_key=("system_user_guid",),
    write_mode="static",
    subject_area="crm",
)

ACCOUNT = define(
    S,
    "account",
    "Business accounts: ERP business customers with a credit account or high revenue (synced 1-3 days after the ERP) and prospects from qualified leads. The ERP customer number is free text and not always filled in.",
    "One row per account.",
    [
        pk("account_id", "Surrogate key."),
        guid("account_guid"),
        code("account_number", None, "CRM account number (ACC-<6 digits>)."),
        text("name", "Account name.", nullable=False, dirty=("typo", "case", "whitespace")),
        text(
            "erp_customer_number",
            "ERP customer number as typed in the CRM (free text).",
            mutable=True,
            dirty=("erp_number",),
        ),
        opt(
            "relationship_type",
            "account_relationship",
            "Customer, prospect or former customer.",
            mutable=True,
        ),
        opt("industry_code", "account_industry", "Industry.", nullable=True),
        text("address_line1", "Street and number.", mutable=True, dirty=("typo", "case", "null")),
        text("postal_code", "Postal code.", mutable=True, dirty=("format",)),
        text("city", "City.", mutable=True, dirty=("typo", "case")),
        text("country", "Country as typed (name or code).", dirty=("country_text",)),
        text("phone", "Main phone.", mutable=True, dirty=("format", "placeholder")),
        text("email", "Main email.", mutable=True, dirty=("case", "placeholder")),
        text("website", "Website."),
        fk("owner_id", "crm.system_user", "Owner (account manager).", mutable=True),
        opt("statecode", "statecode_record", "0 = active, 1 = inactive.", mutable=True),
    ],
    business_key=("account_guid",),
    write_mode="upsert",
    subject_area="crm",
)

CONTACT = define(
    S,
    "contact",
    "Contact persons of accounts and private loyalty members.",
    "One row per contact.",
    [
        pk("contact_id", "Surrogate key."),
        guid("contact_guid"),
        fk("parent_account_id", "crm.account", "Account (empty for private loyalty members).", nullable=True),
        text("first_name", "First name.", dirty=("typo", "case", "whitespace", "placeholder")),
        text("last_name", "Last name.", nullable=False, dirty=("typo", "case", "whitespace")),
        text("job_title", "Job title."),
        text("email", "Email address.", mutable=True, dirty=("case", "placeholder", "null")),
        text("mobile_phone", "Mobile phone.", mutable=True, dirty=("format", "placeholder")),
        text("erp_customer_number", "ERP customer number (loyalty members).", dirty=("erp_number",)),
        col("is_loyalty_member", "bool", "Member of the loyalty program.", nullable=False),
        fk("owner_id", "crm.system_user", "Owner.", nullable=True),
        opt("statecode", "statecode_record", "0 = active, 1 = inactive.", mutable=True),
    ],
    business_key=("contact_guid",),
    write_mode="upsert",
    subject_area="crm",
)

LEAD = define(
    S,
    "lead",
    "Sales leads; about 25% qualify into an account, contact and opportunity.",
    "One row per lead.",
    [
        pk("lead_id", "Surrogate key."),
        guid("lead_guid"),
        text("subject", "Topic.", nullable=False, dirty=("whitespace",)),
        text("first_name", "First name.", dirty=("typo", "case", "placeholder")),
        text("last_name", "Last name.", dirty=("typo", "case")),
        text("company_name", "Company name.", dirty=("typo", "case", "whitespace")),
        text("email", "Email.", dirty=("case", "placeholder", "null")),
        text("phone", "Phone.", dirty=("format", "placeholder")),
        text("city", "City.", dirty=("typo", "case")),
        text("country", "Country as typed.", dirty=("country_text",)),
        opt("lead_source", "lead_source", "Source."),
        fk("owner_id", "crm.system_user", "Owner."),
        fk(
            "qualified_account_id",
            "crm.account",
            "Account created at qualification.",
            nullable=True,
            mutable=True,
        ),
        opt("statecode", "lead_statecode", "Open, qualified or disqualified.", mutable=True),
        opt("statuscode", "lead_statuscode", "Status reason.", mutable=True),
    ],
    business_key=("lead_guid",),
    write_mode="upsert",
    subject_area="crm",
)

OPPORTUNITY = define(
    S,
    "opportunity",
    "Sales opportunities (construction and renovation projects); about 30% are won. Won projects drive ERP orders.",
    "One row per opportunity.",
    [
        pk("opportunity_id", "Surrogate key."),
        guid("opportunity_guid"),
        text(
            "name",
            "Opportunity (project) name; the ERP project-site address and orders carry the same name.",
            nullable=False,
            dirty=("whitespace", "case"),
        ),
        fk("account_id", "crm.account", "Account."),
        fk("contact_id", "crm.contact", "Main contact.", nullable=True),
        fk("origin_lead_id", "crm.lead", "Originating lead.", nullable=True),
        fk("owner_id", "crm.system_user", "Owner."),
        code("currency", "currency", "Currency."),
        col("estimated_value", "money", "Estimated value.", nullable=False, mutable=True),
        col("estimated_close_date", "date", "Estimated close date.", nullable=False, mutable=True),
        opt("stage", "opportunity_stage", "Sales stage.", mutable=True),
        col("probability", "int", "Win probability in percent.", nullable=False, mutable=True),
        col("actual_close_date", "date", "Actual close date.", mutable=True),
        col("actual_value", "money", "Actual (won) value.", mutable=True),
        opt("statecode", "opportunity_statecode", "Open, won or lost.", mutable=True),
        opt("statuscode", "opportunity_statuscode", "Status reason.", mutable=True),
    ],
    business_key=("opportunity_guid",),
    write_mode="upsert",
    subject_area="crm",
)

QUOTE = define(
    S,
    "quote",
    "Quotes for opportunities (1-3 revisions).",
    "One row per quote revision.",
    [
        pk("quote_id", "Surrogate key."),
        guid("quote_guid"),
        code(
            "quote_number",
            None,
            "Quote number (QUO-<country>-<yy>-<seq>, yy = year of the first quote); revisions share the number.",
        ),
        col("revision_number", "int", "Revision.", nullable=False),
        fk("opportunity_id", "crm.opportunity", "Opportunity."),
        fk("account_id", "crm.account", "Account."),
        fk("owner_id", "crm.system_user", "Owner."),
        code("currency", "currency", "Currency."),
        col("total_amount", "money", "Quote total excl. VAT.", nullable=False),
        col("valid_until", "date", "Valid until.", nullable=False),
        opt(
            "statecode",
            "quote_statecode",
            "Active while the opportunity is open; won or closed (lost, revised) with it.",
            mutable=True,
        ),
        opt("statuscode", "quote_statuscode", "Status reason.", mutable=True),
    ],
    business_key=("quote_guid",),
    write_mode="upsert",
    subject_area="crm",
)

QUOTE_LINE = define(
    S,
    "quote_line",
    "Quote lines; ERP products are referenced by their SKU as text.",
    "One row per quote line.",
    [
        pk("quote_line_id", "Surrogate key."),
        fk("quote_id", "crm.quote", "Quote."),
        col("line_number", "int", "Line number.", nullable=False),
        text("product_number", "ERP SKU as text.", dirty=("whitespace",)),
        text("description", "Product description.", nullable=False),
        col("quantity", "quantity", "Quantity.", nullable=False),
        col("unit_price", "price", "Price per unit excl. VAT.", nullable=False),
        col("discount_percent", "percent", "Discount.", nullable=False),
        col("line_amount", "money", "Line amount excl. VAT.", nullable=False),
    ],
    business_key=("quote_id", "line_number"),
    subject_area="crm",
)

ACTIVITY = define(
    S,
    "activity",
    "Field-rep activities (visits, calls, emails) regarding an account, contact or opportunity. Many are logged days after they happened: created_on is the logging time, activity_date the day it happened.",
    "One row per activity.",
    [
        pk("activity_id", "Surrogate key."),
        guid("activity_guid"),
        opt("activity_type", "activity_type", "Visit, phone call or email."),
        text("subject", "Subject.", nullable=False),
        text("description", "Notes (free text).", dirty=("noise",)),
        text(
            "regarding_type", "Type of the regarding record: account, contact or opportunity.", nullable=False
        ),
        col(
            "regarding_id", "id", "Id of the regarding record (polymorphic, no foreign key).", nullable=False
        ),
        fk("owner_id", "crm.system_user", "Owner."),
        col("activity_date", "date", "Day the activity took place.", nullable=False),
        col("actual_start", "timestamp", "Start (UTC).", nullable=False),
        col("actual_end", "timestamp", "End (UTC).", nullable=False),
        opt("statecode", "activity_statecode", "Completed."),
    ],
    business_key=("activity_guid",),
    subject_area="crm",
)

LOYALTY_ACCOUNT = define(
    S,
    "loyalty_account",
    "Loyalty program memberships (private customers).",
    "One row per membership.",
    [
        pk("loyalty_account_id", "Surrogate key."),
        guid("loyalty_account_guid"),
        fk("contact_id", "crm.contact", "Member."),
        text("card_number", "Loyalty card number.", nullable=False),
        opt("tier", "loyalty_tier", "Tier (recalculated yearly).", mutable=True),
        col("points_balance", "int", "Current points balance.", nullable=False, mutable=True),
        col("enrolled_on", "date", "Enrollment date.", nullable=False),
        opt("statecode", "statecode_record", "0 = active, 1 = inactive.", mutable=True),
    ],
    business_key=("card_number",),
    write_mode="upsert",
    subject_area="crm",
)

LOYALTY_TRANSACTION = define(
    S,
    "loyalty_transaction",
    "Loyalty points: earned on store receipts (1 point per EUR-equivalent, synced the next night), redeemed for vouchers, expired after 24 months (checked January 1) and adjustments.",
    "One row per points movement.",
    [
        pk("loyalty_transaction_id", "Surrogate key."),
        fk("loyalty_account_id", "crm.loyalty_account", "Membership."),
        opt("transaction_type", "loyalty_transaction_type", "Earn, redeem, expire or adjustment."),
        col("points", "int", "Signed points.", nullable=False),
        col("transaction_date", "date", "Business date.", nullable=False),
        text("erp_receipt_number", "ERP receipt number (earn transactions)."),
        text("store_code", "Store code (earn transactions)."),
    ],
    subject_area="crm",
)

OPTION_SET_VALUE = define(
    S,
    "option_set_value",
    "Labels of the integer option sets used in CRM status and type columns.",
    "One row per option set value.",
    [
        pk("option_set_value_id", "Surrogate key."),
        text("option_set_name", "Option set.", nullable=False),
        text("entity_name", "Entity (* = all).", nullable=False),
        text("attribute_name", "Attribute.", nullable=False),
        col("value", "int", "Integer value.", nullable=False),
        text("label", "Label.", nullable=False),
    ],
    business_key=("option_set_name", "value"),
    write_mode="static",
    subject_area="crm",
)
