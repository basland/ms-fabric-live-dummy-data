"""The generated (managed) notebook that runs the generator on schedule.

It is a pure-Python Fabric notebook with the generator lakehouse as default lakehouse. The
package is loaded from ``Files/_generator/package/<version>`` (added to ``sys.path``), so the
scheduled run needs no ``%pip`` (inline installation is disabled in scheduled runs).
"""

from __future__ import annotations

import base64
import json
from typing import Any

NOTEBOOK_NAME = "BrickAndBatch_Generator"
STATE_MOUNT = "/lakehouse/default/Files/_generator"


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


def render_notebook(
    *,
    scale_factor: float = 1,
    workspace_id: str = "",
    lakehouse_id: str = "",
    lakehouse_name: str = "",
    time_budget_minutes: int = 100,
) -> str:
    """Render the managed notebook as ipynb JSON text."""
    cells = []
    if scale_factor >= 100:
        cells.append(_code('%%configure -f\n{\n    "vCores": 16\n}'))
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
            f"GEN = {STATE_MOUNT!r}\n"
            "with open(f'{GEN}/config.json', encoding='utf-8') as f:\n"
            "    cfg = json.load(f)\n"
            "sys.path.insert(0, f\"{GEN}/package/{cfg['package_version']}\")\n"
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
            "kernel_info": {"name": "jupyter"},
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
