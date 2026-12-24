"""Turn a Microsoft Fabric workspace into a Brick & Batch dummy-data workspace, from one notebook cell.

Paste this into an empty Python notebook in the workspace and run it:

    import urllib.request
    URL = "https://raw.githubusercontent.com/basland/ms-fabric-live-dummy-data/main/fabric_setup.py"
    exec(urllib.request.urlopen(URL).read().decode())
    setup(scale_factor=1, history_start_date="2024-01-01")

``setup()`` downloads the package from GitHub and calls ``brick_and_batch.install()``. It needs only
the Python standard library and no ``%pip``. ``history_start_date`` is the first day of the
backfill. Running it again updates the installation.
"""

import importlib
import io
import re
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

REPO = "https://github.com/basland/ms-fabric-live-dummy-data"


def _latest_release():
    """Tag of the newest release, or None when there is none. GitHub redirects ``releases/latest`` to
    the release page; unlike the GitHub API this has no low rate limit for shared addresses."""
    try:
        with urllib.request.urlopen(f"{REPO}/releases/latest", timeout=60) as page:
            found = re.search(r"/releases/tag/([^/?#]+)$", page.geturl())
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        return None
    return found.group(1) if found else None


def download(version="latest"):
    """Download the package and make it importable. ``version``: ``"latest"`` (the newest release),
    a release such as ``"0.1.0"``, or ``"main"`` (the development version)."""
    tag = None
    if version == "latest":
        tag = _latest_release()
        if tag is None:
            print("There is no release yet; using the development version (main).")
    elif version != "main":
        tag = "v" + str(version).removeprefix("v")
    ref = f"tags/{tag}" if tag else "heads/main"
    try:
        with urllib.request.urlopen(f"{REPO}/archive/refs/{ref}.zip", timeout=300) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ValueError(f"Version {version!r} does not exist, see {REPO}/releases") from None
        raise
    folder = tempfile.mkdtemp(prefix="brick_and_batch_")
    root = archive.namelist()[0].split("/", 1)[0]
    archive.extractall(folder, [n for n in archive.namelist() if n.startswith(f"{root}/src/")])
    for name in [m for m in sys.modules if m.split(".")[0] == "brick_and_batch"]:
        del sys.modules[name]  # an earlier version in the same session
    sys.path.insert(0, f"{folder}/{root}/src")
    importlib.invalidate_caches()
    package = importlib.import_module("brick_and_batch")
    print(f"Downloaded Brick & Batch {package.__version__} ({tag or 'main'})")
    return package


def setup(version="latest", **options):
    """Download the package and install the generator in this workspace. ``options`` are those of
    ``brick_and_batch.install()``: scale_factor, history_start_date, seed, dirty_data_rate,
    lakehouse_name, schedule_time, run_now, reset, vcores, workers."""
    return download(version).install(**options)
