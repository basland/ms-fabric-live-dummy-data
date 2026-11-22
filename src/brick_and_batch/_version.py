"""Package version and world version.

``WORLD_VERSION`` changes whenever a change alters generated data for the same seed and
parameters. It is part of every random stream key, so a bump changes every stream.
"""

__version__ = "0.1.0.dev0"
WORLD_VERSION = 1
