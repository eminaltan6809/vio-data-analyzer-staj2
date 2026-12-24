"""
Visual-Inertial Navigation Data Analyzer (VIO Data Analyzer).

A modular Python engineering tool for analyzing, filtering, and visualizing
inertial measurement unit (IMU) sensor data used in Visual-Inertial Odometry (VIO).
"""

import os
from pathlib import Path

__version__ = "0.1.0"


def _ensure_writable_mpl_config() -> None:
    """Ensure Matplotlib has a writable config/cache directory."""
    if "MPLCONFIGDIR" in os.environ:
        return
    default_mpl_dir = Path.home() / ".matplotlib"
    try:
        default_mpl_dir.mkdir(parents=True, exist_ok=True)
        test_file = default_mpl_dir / ".write_test"
        test_file.write_text("", encoding="utf-8")
        test_file.unlink()
    except OSError:
        project_root = Path(__file__).resolve().parent.parent
        mpl_cache = project_root / ".matplotlib_cache"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_cache)


_ensure_writable_mpl_config()


