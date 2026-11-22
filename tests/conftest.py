from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.sim_fixtures import mini_lakehouse  # noqa: F401  (shared fixture)


def _ensure_java_home() -> None:
    if os.environ.get("JAVA_HOME") or shutil.which("java") is None:
        return
    if Path("/usr/libexec/java_home").exists():
        res = subprocess.run(["/usr/libexec/java_home", "-v", "21"], capture_output=True, text=True)
        if res.returncode == 0:
            os.environ["JAVA_HOME"] = res.stdout.strip()


@pytest.fixture(scope="session")
def spark():
    """Local Spark 4.1 session with Delta Lake 4.2 (mirror of Fabric Runtime 2.0)."""
    pytest.importorskip("pyspark")
    delta = pytest.importorskip("delta")
    from pyspark.sql import SparkSession

    _ensure_java_home()
    builder = (
        SparkSession.builder.master("local[2]")
        .appName("brick-and-batch-tests")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
    )
    session = delta.configure_spark_with_delta_pip(builder).getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def read_lakehouse_table(spark, lakehouse: Path, schema: str, table: str):
    return spark.read.format("delta").load(str(lakehouse / "Tables" / schema / table))
