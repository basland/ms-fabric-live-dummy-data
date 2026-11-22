"""Storage targets in lakehouse layout.

A target exposes Delta tables at ``Tables/<schema>/<table>`` and generator state as a plain
POSIX folder ``Files/_generator`` — locally a directory, in Fabric the default-lakehouse mount.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class Target(ABC):
    kind: str = "abstract"

    @abstractmethod
    def table_uri(self, schema: str, table: str) -> str: ...

    def storage_options(self) -> dict[str, str] | None:
        """Options for deltalake; called before every table operation (tokens may be refreshed)."""
        return None

    @property
    @abstractmethod
    def state_dir(self) -> Path: ...

    @abstractmethod
    def describe(self) -> str: ...


class LocalTarget(Target):
    """A local folder in lakehouse layout (``Tables/erp|crm/<table>``, ``Files/_generator``)."""

    kind = "local"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def table_uri(self, schema: str, table: str) -> str:
        return str(self.root / "Tables" / schema / table)

    @property
    def state_dir(self) -> Path:
        return self.root / "Files" / "_generator"

    def describe(self) -> str:
        return f"local folder {self.root}"
