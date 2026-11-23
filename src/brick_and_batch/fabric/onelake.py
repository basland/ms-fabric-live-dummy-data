"""OneLake target and generator-state file access inside Fabric."""

from __future__ import annotations

import posixpath
import time
from collections.abc import Callable
from pathlib import Path

from brick_and_batch.storage.target import Target

ONELAKE_HOST = "onelake.dfs.fabric.microsoft.com"


def onelake_root(workspace_id: str, lakehouse_id: str) -> str:
    return f"abfss://{workspace_id}@{ONELAKE_HOST}/{lakehouse_id}"


TOKEN_REUSE_SECONDS = 10 * 60


class OneLakeTarget(Target):
    """Delta tables via abfss (a storage token reused for 10 minutes); state via the
    default-lakehouse mount (plain POSIX, same code path as a local run)."""

    kind = "onelake"

    def __init__(
        self,
        workspace_id: str,
        lakehouse_id: str,
        mount: str | Path = "/lakehouse/default",
        token_provider: Callable[[], str] | None = None,
    ) -> None:
        self.workspace_id = workspace_id
        self.lakehouse_id = lakehouse_id
        self.mount = Path(mount)
        if token_provider is None:
            from brick_and_batch.fabric.runtime import get_token

            def token_provider() -> str:
                return get_token("storage")

        self.token_provider = token_provider
        self._token: tuple[str, float] | None = None

    def table_uri(self, schema: str, table: str) -> str:
        return posixpath.join(onelake_root(self.workspace_id, self.lakehouse_id), "Tables", schema, table)

    def storage_options(self) -> dict[str, str]:
        now = time.monotonic()
        if self._token is None or now - self._token[1] > TOKEN_REUSE_SECONDS:
            self._token = (self.token_provider(), now)
        return {"bearer_token": self._token[0], "use_fabric_endpoint": "true"}

    @property
    def state_dir(self) -> Path:
        return self.mount / "Files" / "_generator"

    def describe(self) -> str:
        return f"lakehouse {self.lakehouse_id} in workspace {self.workspace_id}"


class LakehouseFiles:
    """Text files and folders under a lakehouse's Files/ area via notebookutils.fs (abfss)."""

    def __init__(self, workspace_id: str, lakehouse_id: str, fs=None) -> None:
        self.root = onelake_root(workspace_id, lakehouse_id) + "/Files"
        if fs is None:
            from brick_and_batch.fabric.runtime import notebookutils

            fs = notebookutils().fs
        self.fs = fs

    def path(self, rel: str) -> str:
        return f"{self.root}/{rel.lstrip('/')}"

    def exists(self, rel: str) -> bool:
        return bool(self.fs.exists(self.path(rel)))

    def read_text(self, rel: str) -> str | None:
        if not self.exists(rel):
            return None
        return str(self.fs.head(self.path(rel), 10_000_000))

    def write_text(self, rel: str, text: str) -> None:
        self.fs.put(self.path(rel), text, True)

    def copy_local_dir(self, local: Path, rel: str) -> None:
        """Copy the local folder ``local`` into Files/<rel> (it lands as Files/<rel>/<local.name>)."""
        self.fs.cp(f"file:{local}", self.path(rel), True)

    def remove(self, rel: str) -> None:
        if self.exists(rel):
            self.fs.rm(self.path(rel), True)
