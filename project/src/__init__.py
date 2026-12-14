"""PhotoCurator project paths and optional project-local dependencies."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
packages = ROOT / ".local" / "packages"
if packages.is_dir() and str(packages) not in sys.path:
    sys.path.insert(0, str(packages))
