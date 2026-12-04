import os
import sys
import tomllib
from ipaddress import ip_address
from pathlib import Path


def is_loopback_host(host: str, *, allow_testserver: bool = False) -> bool:
    clean = (host or "").strip().strip("[]").lower()
    try:
        return clean == "localhost" or (allow_testserver and clean == "testserver") or ip_address(clean).is_loopback
    except ValueError:
        return False


def _is_mockery_checkout(directory: Path) -> bool:
    try:
        if not (directory / "src/mockery").is_dir():
            return False
        project = tomllib.loads((directory / "pyproject.toml").read_text(encoding="utf-8")).get("project")
        return isinstance(project, dict) and str(project.get("name") or "").strip().lower() == "mockery"
    except Exception:
        return False


def resolve_data_root(explicit_root: Path | None = None) -> Path:
    if explicit_root is not None or (env_home := os.getenv("MOCKERY_HOME", "").strip()):
        root = Path(explicit_root if explicit_root is not None else env_home).expanduser().resolve()
    elif _is_mockery_checkout(cwd := Path.cwd()):
        return cwd
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support/Mockery"
    else:
        xdg = os.getenv("XDG_DATA_HOME", "").strip()
        root = (Path(xdg).expanduser() if xdg else Path.home() / ".local/share") / "mockery"
    root.mkdir(parents=True, exist_ok=True)
    return root
