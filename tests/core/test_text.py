"""Column-wise text building gives exactly what the per-row Python formatting would."""

import numpy as np
import pytest

from brick_and_batch.core import text
from brick_and_batch.core.ids import make_id
from brick_and_batch.world import people


@pytest.mark.parametrize("width", [1, 2, 5, 7, 12])
def test_digits(width):
    values = np.r_[0, 1, 9, 10**width - 1, np.random.default_rng(1).integers(0, 10**width, 200)]
    assert text.digits(values, width).to_pylist() == [f"{v:0{width}d}" for v in values.tolist()]


def test_digits_wider_than_the_format():
    assert text.digits([7, 12345], 3).to_pylist() == ["007", "12345"]


def test_digit_groups():
    assert text.digit_groups([12345678], 9, ("+", 2, " ", 3, "-", 2)).to_pylist() == ["+01 234-56"]


def test_guid_text():
    hi, lo = np.array([0x0123456789ABCDEF], np.uint64), np.array([0xFEDCBA9876543210], np.uint64)
    assert text.guid_text(hi, lo).to_pylist() == ["01234567-89ab-cdef-fedc-ba9876543210"]


def test_by_group_keeps_row_order():
    groups = np.array([3, 1, 3, 2, 1])
    out = text.by_group(groups, lambda g, rows: {"x": text.strings(f"{g}:{r}" for r in rows)})
    assert out["x"].to_pylist() == ["3:0", "1:1", "3:2", "2:3", "1:4"]


def test_empty_columns():
    none = np.zeros(0, np.int64)
    assert text.digits(none, 7).to_pylist() == []
    assert text.scatter([], []).to_pylist() == []
    assert people.business_names(42, "DE", none).to_pylist() == []
    assert people.vat_numbers(42, "DE", none).to_pylist() == []


def test_company_domain():
    assert people.company_domain("Müller & Söhne GmbH") == "muller-sohne-gmbh.example"
    assert people.company_domain("Łukasz Bud Sp. z o.o.") == "lukasz-bud-sp-z-oo.example"


@pytest.mark.parametrize("country", ["NL", "DE", "CZ", "PL"])
def test_a_person_does_not_depend_on_the_rows_around_it(country):
    keys = make_id(3, np.arange(1, 400))
    names, one = people.business_names(42, country, keys), people.business_names(42, country, keys[37:38])
    assert one[0].as_py() == names[37].as_py()
    a, b = people.addresses(42, country, keys), people.addresses(42, country, keys[37:38])
    assert [b.street[0], b.house_number[0], b.postal_code[0]] == [
        a.street[37],
        a.house_number[37],
        a.postal_code[37],
    ]
