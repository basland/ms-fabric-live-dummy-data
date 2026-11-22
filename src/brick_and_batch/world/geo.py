"""Countries and companies of the group."""

from __future__ import annotations

from dataclasses import dataclass

from brick_and_batch.core.ids import COMPANY_INDEX


@dataclass(frozen=True)
class Country:
    code: str
    company_index: int
    company_name: str
    currency: str
    vat_standard: int  # percent units (scale 4): 21% = 210000
    vat_reduced: int
    price_level: float  # local price level vs the central EUR list
    pricing_rate: float  # planning EUR -> local currency rate
    phone_prefix: str
    store_target: int  # stores in the network by 2026
    vat_format: str
    registration_format: str


COUNTRIES: dict[str, Country] = {
    c.code: c
    for c in [
        Country(
            "NL",
            1,
            "Brick & Batch Nederland B.V.",
            "EUR",
            210000,
            90000,
            1.00,
            1.0,
            "+31",
            10,
            "NL{d9}B01",
            "{d8}",
        ),
        Country(
            "BE", 2, "Brick & Batch Belgium NV", "EUR", 210000, 60000, 1.02, 1.0, "+32", 6, "BE0{d9}", "0{d9}"
        ),
        Country(
            "DE",
            3,
            "Brick & Batch Deutschland GmbH",
            "EUR",
            190000,
            70000,
            0.98,
            1.0,
            "+49",
            18,
            "DE{d9}",
            "HRB {d6}",
        ),
        Country(
            "AT",
            4,
            "Brick & Batch Österreich GmbH",
            "EUR",
            200000,
            100000,
            1.03,
            1.0,
            "+43",
            6,
            "ATU{d8}",
            "FN {d6}a",
        ),
        Country(
            "CH",
            5,
            "Brick & Batch Schweiz AG",
            "CHF",
            81000,
            26000,
            1.30,
            0.95,
            "+41",
            5,
            "CHE-{d3}.{d3}.{d3} MWST",
            "CHE-{d3}.{d3}.{d3}",
        ),
        Country(
            "CZ",
            6,
            "Brick & Batch Česko s.r.o.",
            "CZK",
            210000,
            120000,
            0.86,
            25.0,
            "+420",
            5,
            "CZ{d8}",
            "{d8}",
        ),
        Country(
            "PL",
            7,
            "Brick & Batch Polska sp. z o.o.",
            "PLN",
            230000,
            80000,
            0.84,
            4.30,
            "+48",
            6,
            "PL{d10}",
            "KRS {d10}",
        ),
        Country(
            "SE",
            8,
            "Brick & Batch Sverige AB",
            "SEK",
            250000,
            120000,
            1.10,
            11.20,
            "+46",
            4,
            "SE{d10}01",
            "{d6}-{d4}",
        ),
    ]
}

COUNTRY_CODES = tuple(COUNTRIES)  # in company index order 1..8
HOLDING_NAME = "Brick & Batch Holding B.V."
GROUP_CURRENCY = "EUR"

assert all(COMPANY_INDEX[c] == COUNTRIES[c].company_index for c in COUNTRIES)


def country_of_company(company_index: int) -> Country:
    return COUNTRIES[COUNTRY_CODES[company_index - 1]]


def format_digits(template: str, digits: str) -> str:
    """Fill {dN} placeholders from a digit string (left to right)."""
    out, pos, i = [], 0, 0
    while i < len(template):
        if template[i] == "{" and template[i + 1] == "d":
            j = template.index("}", i)
            n = int(template[i + 2 : j])
            out.append(digits[pos : pos + n])
            pos += n
            i = j + 1
        else:
            out.append(template[i])
            i += 1
    return "".join(out)
