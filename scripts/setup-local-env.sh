#!/usr/bin/env bash
# Creates .venv/ in the repository root mirroring Microsoft Fabric Runtime 2.0
# (Python 3.13, Spark 4.1.1, Delta Lake 4.2, Java 21) and installs the package in
# editable mode with the dev and spark extras.
#
#   scripts/setup-local-env.sh            # create or update .venv
#   PYTHON=/path/to/python3.13 scripts/setup-local-env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

want_py="3.13"
want_java="21"

find_python() {
  if [[ -n "${PYTHON:-}" ]]; then echo "$PYTHON"; return; fi
  if command -v uv >/dev/null 2>&1; then uv python find "$want_py" 2>/dev/null && return; fi
  for c in "python$want_py" python3 python; do
    if command -v "$c" >/dev/null 2>&1 &&
       [[ "$("$c" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')" == "$want_py" ]]; then
      command -v "$c"; return
    fi
  done
  return 1
}

py="$(find_python)" || { echo "error: Python $want_py not found (set PYTHON=...)" >&2; exit 1; }

if [[ -z "${JAVA_HOME:-}" && -x /usr/libexec/java_home ]]; then
  JAVA_HOME="$(/usr/libexec/java_home -v "$want_java" 2>/dev/null || true)"
fi
java_bin="${JAVA_HOME:+$JAVA_HOME/bin/}java"
java_major="$("$java_bin" -version 2>&1 | sed -nE 's/.*version "([0-9]+).*/\1/p' | head -1 || true)"
if [[ "$java_major" != "$want_java" ]]; then
  echo "error: JDK $want_java is required for local Spark (found: '${java_major:-none}')." >&2
  echo "       Install e.g. Temurin $want_java and/or set JAVA_HOME." >&2
  exit 1
fi

echo "Python: $py ($("$py" --version))"
echo "Java:   $java_major (${JAVA_HOME:-PATH})"

[[ -d .venv ]] || "$py" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -c ci/fabric-runtime-2.0-constraints.txt -e ".[dev,spark]"

.venv/bin/python - <<'PY'
import sys
from importlib.metadata import version
print("Installed:", f"python {sys.version.split()[0]},",
      ", ".join(f"{p} {version(p)}" for p in ["pyspark", "delta-spark", "deltalake", "numpy", "pyarrow"]))
PY
echo "Done. Activate with: source .venv/bin/activate"
