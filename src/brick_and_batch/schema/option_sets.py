"""CRM option sets: integer values with labels, published as ``crm.option_set_value``."""

from __future__ import annotations

# name -> (entity, attribute, [(value, label)])
OPTION_SETS: dict[str, tuple[str, str, list[tuple[int, str]]]] = {
    "statecode_record": ("*", "statecode", [(0, "Active"), (1, "Inactive")]),
    "system_user_role": (
        "system_user",
        "role",
        [(1, "Field sales representative"), (2, "Inside sales"), (3, "Sales manager")],
    ),
    "account_relationship": (
        "account",
        "relationship_type",
        [(1, "Customer"), (2, "Prospect"), (3, "Former customer")],
    ),
    "account_industry": (
        "account",
        "industry_code",
        [
            (100000000, "General contractor"),
            (100000001, "Installer"),
            (100000002, "Finishing trades"),
            (100000003, "Property management"),
            (100000004, "Landscaping"),
            (100000005, "Institution"),
            (100000006, "Other"),
        ],
    ),
    "lead_source": (
        "lead",
        "lead_source",
        [(1, "Web form"), (2, "Trade fair"), (3, "Referral"), (4, "Phone"), (5, "Store")],
    ),
    "lead_statecode": ("lead", "statecode", [(0, "Open"), (1, "Qualified"), (2, "Disqualified")]),
    "lead_statuscode": (
        "lead",
        "statuscode",
        [
            (1, "New"),
            (2, "Contacted"),
            (3, "Qualified"),
            (4, "Lost"),
            (5, "Cannot contact"),
            (6, "No longer interested"),
        ],
    ),
    "opportunity_stage": (
        "opportunity",
        "stage",
        [(1, "Qualify"), (2, "Develop"), (3, "Propose"), (4, "Close")],
    ),
    "opportunity_statecode": ("opportunity", "statecode", [(0, "Open"), (1, "Won"), (2, "Lost")]),
    "opportunity_statuscode": (
        "opportunity",
        "statuscode",
        [(1, "In progress"), (2, "On hold"), (3, "Won"), (4, "Canceled"), (5, "Out-sold")],
    ),
    "quote_statecode": ("quote", "statecode", [(0, "Draft"), (1, "Active"), (2, "Won"), (3, "Closed")]),
    "quote_statuscode": (
        "quote",
        "statuscode",
        [(1, "In progress"), (2, "Open"), (3, "Won"), (4, "Lost"), (5, "Revised")],
    ),
    "activity_type": ("activity", "activity_type", [(1, "Visit"), (2, "Phone call"), (3, "Email")]),
    "activity_statecode": ("activity", "statecode", [(0, "Open"), (1, "Completed"), (2, "Canceled")]),
    "loyalty_tier": ("loyalty_account", "tier", [(1, "Bronze"), (2, "Silver"), (3, "Gold")]),
    "loyalty_transaction_type": (
        "loyalty_transaction",
        "transaction_type",
        [(1, "Earn"), (2, "Redeem"), (3, "Expire"), (4, "Adjustment")],
    ),
}
