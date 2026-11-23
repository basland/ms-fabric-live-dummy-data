"""The generated (managed) notebook that runs the generator on schedule.

It is a pure-Python Fabric notebook with the generator lakehouse as default lakehouse. The
package is loaded from ``Files/_generator/package/<version>-<content hash>`` (the ``package_path``
in ``config.json``, added to ``sys.path``), so the scheduled run needs no ``%pip`` (inline
installation is disabled in scheduled runs). Each lakehouse has its own notebook.
"""

from __future__ import annotations

import base64
import json
from typing import Any

NOTEBOOK_SUFFIX = "_Generator"
FILES_MOUNT = "/lakehouse/default/Files"
# Python notebook kernel: 3.12 ships deltalake 1.x and pyarrow 22; the 3.10 and 3.11 kernels ship
# deltalake 0.18 (measured on Fabric, 2026-11)
KERNEL = "python3.12"


def notebook_name(lakehouse_name: str) -> str:
    """Name of the managed notebook of one lakehouse (``BrickAndBatch_Generator`` by default)."""
    return f"{lakehouse_name}{NOTEBOOK_SUFFIX}"


def _code(source: str, tags: list[str] | None = None) -> dict[str, Any]:
    cell: dict[str, Any] = {
        "cell_type": "code",
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }
    cell["metadata"] = {"tags": tags} if tags else {}
    return cell


def _markdown(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


NOTEBOOK_SIZES = (2, 4, 8, 16, 32, 64)  # vCores of a Python notebook (8 GB of memory per vCore)
LARGE_NOTEBOOK_FROM_SCALE = 100


def default_vcores(scale_factor: float) -> int:
    """Notebook size for a scale factor: the default 2 vCores up to 100, then 16. Every vCore runs
    a company slice and there are eight companies, so more vCores mainly add memory."""
    return 16 if scale_factor >= LARGE_NOTEBOOK_FROM_SCALE else 2


def check_vcores(vcores: int) -> int:
    if int(vcores) not in NOTEBOOK_SIZES:
        raise ValueError(f"vcores must be one of {', '.join(map(str, NOTEBOOK_SIZES))}, not {vcores}")
    return int(vcores)


def render_notebook(
    *,
    scale_factor: float = 1,
    workspace_id: str = "",
    lakehouse_id: str = "",
    lakehouse_name: str = "",
    time_budget_minutes: int = 100,
    vcores: int | None = None,
) -> str:
    """Render the managed notebook as ipynb JSON text (``vcores``: notebook size; by default
    :func:`default_vcores`)."""
    cells = []
    vcores = check_vcores(vcores) if vcores is not None else default_vcores(scale_factor)
    if vcores != 2:
        cells.append(_code(f'%%configure -f\n{{\n    "vCores": {vcores}\n}}'))
    cells.append(
        _markdown(
            "# Brick & Batch generator\n\n"
            "Managed by `brick_and_batch` — **do not edit**. This notebook is recreated by "
            "`brick_and_batch.install()` / `upgrade()`.\n\n"
            "Every run generates all missing business days up to yesterday into the default lakehouse "
            "(schemas `erp` and `crm`). Reruns are no-ops; a stopped run continues where it left off."
        )
    )
    cells.append(
        _code(
            f"until = None  # 'YYYY-MM-DD' or None for yesterday\ntime_budget_minutes = {int(time_budget_minutes)}\n",
            ["parameters"],
        )
    )
    cells.append(
        _code(
            "import json, sys\n"
            f"FILES = {FILES_MOUNT!r}\n"
            "with open(f'{FILES}/_generator/config.json', encoding='utf-8') as f:\n"
            "    cfg = json.load(f)\n"
            "sys.path.insert(0, f\"{FILES}/{cfg['package_path']}\")\n"
            "import brick_and_batch.fabric as bb\n"
            "result = bb.run(until=until, time_budget_minutes=time_budget_minutes)\n"
            "print(json.dumps(result, indent=2))\n"
        )
    )
    cells.append(_code("notebookutils.notebook.exit(json.dumps(result))\n"))
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernel_info": {"name": "jupyter", "jupyter_kernel_name": KERNEL},
            "kernelspec": {"name": "jupyter", "display_name": "Jupyter"},
            "language_info": {"name": "python"},
            "microsoft": {"language": "python", "language_group": "jupyter_python"},
            "dependencies": {
                "lakehouse": {
                    "default_lakehouse": lakehouse_id,
                    "default_lakehouse_name": lakehouse_name,
                    "default_lakehouse_workspace_id": workspace_id,
                    "known_lakehouses": [{"id": lakehouse_id}],
                }
            },
        },
        "cells": cells,
    }
    return json.dumps(nb, indent=1)


def notebook_definition(ipynb: str) -> dict[str, Any]:
    payload = base64.b64encode(ipynb.encode("utf-8")).decode("ascii")
    return {
        "format": "ipynb",
        "parts": [{"path": "notebook-content.ipynb", "payload": payload, "payloadType": "InlineBase64"}],
    }
