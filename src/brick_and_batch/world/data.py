"""Access to packaged JSON data (always via importlib.resources, never via __file__)."""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from typing import Any


@cache
def load(*parts: str) -> Any:
    node = resources.files("brick_and_batch") / "data"
    for p in parts:
        node = node / p
    return json.loads(node.read_text(encoding="utf-8"))


def names(country: str) -> dict[str, Any]:
    return load("names", f"{country.lower()}.json")


def places(country: str) -> dict[str, Any]:
    return load("places", f"{country.lower()}.json")


def catalog() -> dict[str, Any]:
    return load("catalog.json")


def brands() -> dict[str, Any]:
    return load("brands.json")


def suppliers() -> dict[str, Any]:
    return load("suppliers.json")
