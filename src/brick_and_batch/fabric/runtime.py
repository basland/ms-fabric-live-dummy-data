"""Access to the Fabric notebook runtime (notebookutils), isolated for testing."""

from __future__ import annotations

from typing import Any


class NotInFabricError(RuntimeError):
    pass


def notebookutils() -> Any:
    try:
        import notebookutils as nbu  # type: ignore[import-not-found]
    except ImportError:
        try:
            from notebookutils import mssparkutils as nbu  # type: ignore[import-not-found,no-redef]
        except ImportError as exc:
            raise NotInFabricError("This function must run inside a Microsoft Fabric notebook.") from exc
    return nbu


def context() -> dict[str, Any]:
    return dict(notebookutils().runtime.context)


def workspace_id() -> str:
    ctx = context()
    ws = ctx.get("currentWorkspaceId") or ctx.get("workspaceId")
    if not ws:
        raise NotInFabricError("Could not determine the current workspace from the notebook runtime context.")
    return str(ws)


def get_token(audience: str) -> str:
    """audience: "storage" (OneLake) or "pbi" (Fabric REST API)."""
    return str(notebookutils().credentials.getToken(audience))


def default_lakehouse_mount() -> str | None:
    """POSIX mount of the default lakehouse, when one is attached."""
    import os

    path = "/lakehouse/default"
    return path if os.path.isdir(path) else None


def exit_notebook(value: str) -> None:
    notebookutils().notebook.exit(value)
