"""Microsoft Fabric integration: install into a workspace and run on a schedule.

Typical use in a Fabric Python notebook::

    %pip install --no-deps <release wheel URL>
    import brick_and_batch
    brick_and_batch.install(scale_factor=1)
"""

from brick_and_batch.fabric.manage import install, reset, run, status, uninstall, upgrade

__all__ = ["install", "reset", "run", "status", "uninstall", "upgrade"]
