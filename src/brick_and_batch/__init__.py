"""Brick & Batch: live ERP/CRM dummy data for Microsoft Fabric.

Generates the source-system data of a fictional European DIY and building-materials
retailer-wholesaler into one schema-enabled lakehouse (schemas ``erp`` and ``crm``) and
keeps it up to date day by day.

In a Fabric notebook::

    %pip install --no-deps <release wheel URL>
    import brick_and_batch
    brick_and_batch.install(scale_factor=1)

Locally::

    brick_and_batch.run_local("local_lakehouse", scale_factor=1)
"""

from __future__ import annotations

from typing import Any

from brick_and_batch._version import WORLD_VERSION, __version__

_FABRIC = {"install", "run", "status", "uninstall", "reset", "upgrade"}
_LOCAL = {"run_local": "run_local"}

__all__ = [
    "WORLD_VERSION",
    "__version__",
    "install",
    "reset",
    "run",
    "run_local",
    "status",
    "uninstall",
    "upgrade",
]


def __getattr__(name: str) -> Any:
    if name in _FABRIC:
        from brick_and_batch import fabric

        return getattr(fabric, name)
    if name in _LOCAL:
        from brick_and_batch import api

        return getattr(api, _LOCAL[name])
    raise AttributeError(f"module 'brick_and_batch' has no attribute {name!r}")
