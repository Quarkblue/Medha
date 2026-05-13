import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MEDHA_HOME = Path.home() / ".medha"
REGISTRY_FILE = MEDHA_HOME / "workspaces.json"
ACTIVE_FILE = MEDHA_HOME / "active"


def _ensure_home() -> None:
    MEDHA_HOME.mkdir(parents=True, exist_ok=True)


def load_registry() -> dict[str, dict[str, Any]]:
    if not REGISTRY_FILE.exists():
        return {}
    return json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))


def save_registry(registry: dict[str, dict[str, Any]]) -> None:
    _ensure_home()
    REGISTRY_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def get_active_name() -> str | None:
    if not ACTIVE_FILE.exists():
        return None
    return ACTIVE_FILE.read_text(encoding="utf-8").strip() or None


def set_active_name(name: str) -> None:
    _ensure_home()
    ACTIVE_FILE.write_text(name, encoding="utf-8")


def clear_active() -> None:
    ACTIVE_FILE.unlink(missing_ok=True)


DEFAULT_FALKOR_URL = "redis://localhost:6380"


def create_workspace(name: str, store_path: Path, falkor_url: str = DEFAULT_FALKOR_URL) -> dict[str, Any]:
    registry = load_registry()
    if name in registry:
        raise ValueError(f"Workspace '{name}' already exists")
    workspace = {
        "workspace_id": str(uuid.uuid4()),
        "name": name,
        "store_path": str(store_path.expanduser().resolve()),
        "falkor_url": falkor_url,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repositories": [],
    }
    Path(workspace["store_path"]).mkdir(parents=True, exist_ok=True)
    registry[name] = workspace
    save_registry(registry)
    return workspace


def get_workspace(name: str) -> dict[str, Any]:
    registry = load_registry()
    if name not in registry:
        raise KeyError(f"Workspace '{name}' not found")
    return registry[name]


def update_workspace(workspace: dict[str, Any]) -> None:
    registry = load_registry()
    registry[workspace["name"]] = workspace
    save_registry(registry)


def delete_workspace(name: str) -> None:
    registry = load_registry()
    registry.pop(name, None)
    save_registry(registry)
    if get_active_name() == name:
        clear_active()


def resolve(name: str | None) -> dict[str, Any]:
    """Resolve a workspace by explicit name or fall back to active."""
    registry = load_registry()
    if not registry:
        raise RuntimeError("No workspaces exist. Run `medha init` first.")
    target = name or get_active_name()
    if not target:
        raise RuntimeError("No active workspace. Run `medha workspace use <name>`.")
    if target not in registry:
        raise KeyError(f"Workspace '{target}' not found.")
    return registry[target]


def record_repository(workspace: dict[str, Any], repo_id: str, root_path: Path) -> None:
    now = datetime.now(timezone.utc).isoformat()
    existing = next((r for r in workspace["repositories"] if r["repo_id"] == repo_id), None)
    if existing:
        existing["last_indexed"] = now
        existing["root_path"] = str(root_path)
    else:
        workspace["repositories"].append({
            "repo_id": repo_id,
            "root_path": str(root_path),
            "last_indexed": now,
        })
    update_workspace(workspace)


def graph_path(workspace: dict[str, Any], repo_id: str) -> Path:
    return Path(workspace["store_path"]) / "graphs" / f"{repo_id}.json"
