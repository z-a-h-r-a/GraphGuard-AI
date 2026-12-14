"""The Streamlit entry points must resolve `app` as a package.

`streamlit run` prepends the script's directory to ``sys.path``
(``streamlit/bootstrap.py``), so ``app/app.py`` would otherwise shadow the
``app`` package and every page dies with ``'app' is not a package``.
Streamlit's AppTest does not reproduce that layout, hence this subprocess test.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

HARNESS = """
import runpy
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
script = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))           # `python -m streamlit` puts CWD first
sys.path.insert(0, str(script.parent))  # streamlit/bootstrap.py:59
try:
    runpy.run_path(str(script), run_name="__main__")
finally:
    import app
    print("RESOLVED_AS", "package" if hasattr(app, "__path__") else f"module:{app.__file__}")
"""

ENTRY_POINTS = [
    "app/app.py",
    "app/pages/1_Dashboard.py",
    "app/pages/5_About.py",
]


@pytest.mark.parametrize("rel", ENTRY_POINTS)
def test_entry_point_imports_package_under_streamlit_sys_path(rel: str):
    proc = subprocess.run(
        [sys.executable, "-c", HARNESS, str(ROOT), str(ROOT / rel)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
        timeout=300,
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    assert "RESOLVED_AS package" in combined, combined[-2000:]
    assert "No module named 'app" not in combined, combined[-2000:]
