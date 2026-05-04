import uuid
from datetime import datetime, timezone

MEDHA_NAMESPACE = uuid.UUID("c8a3c6d2-7a8e-4d8e-9f2c-2b5e6a8d3c4f")

MEDHA_PYTHON_AST_EXTRACTOR = "medha:python_ast"


def make_id(key: str) -> str:
    return str(uuid.uuid5(MEDHA_NAMESPACE, key))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def workspace_key(workspace_id: str) -> str:
    return f"workspace:{workspace_id}"


def repository_key(workspace_id: str, repository_id: str) -> str:
    return f"workspace:{workspace_id}:repo:{repository_id}"


def file_key(workspace_id: str, repository_id: str, rel_path: str) -> str:
    return f"workspace:{workspace_id}:repo:{repository_id}:file:{rel_path}"


def symbol_key(workspace_id: str, repository_id: str, rel_path: str, qualified_name: str) -> str:
    return (
        f"workspace:{workspace_id}:repo:{repository_id}"
        f":file:{rel_path}::{qualified_name}"
    )


def import_key(
    workspace_id: str, repository_id: str, rel_path: str, imported_name: str, line_no: int
) -> str:
    return (
        f"workspace:{workspace_id}:repo:{repository_id}"
        f":file:{rel_path}:import:{imported_name}:{line_no}"
    )


def edge_key(source_id: str, kind: str, target_id: str, extractor: str) -> str:
    return f"{source_id}|{kind}|{target_id}|{extractor}"
