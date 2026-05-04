from pathlib import Path
from typing import Any, Protocol


class VectorStore(Protocol):
    """Persistent vector store. Swappable: LanceDB local, LanceDB cloud, Chroma, Pinecone, etc."""

    def upsert(self, table: str, records: list[dict[str, Any]]) -> None: ...

    def search(self, table: str, vector: list[float], top_k: int) -> list[dict[str, Any]]: ...

    def list_tables(self) -> list[str]: ...

    def drop_table(self, table: str) -> None: ...


class LanceDBStore:
    """Local LanceDB-backed vector store. The store URI can also point at S3 for cloud-mode later."""

    def __init__(self, uri: str | Path) -> None:
        import lancedb
        self.uri = str(uri)
        self._db = lancedb.connect(self.uri)

    def upsert(self, table: str, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        self._db.create_table(table, data=records, mode="overwrite")

    def search(self, table: str, vector: list[float], top_k: int) -> list[dict[str, Any]]:
        try:
            t = self._db.open_table(table)
        except Exception:
            return []
        return t.search(vector).limit(top_k).to_list()

    def list_tables(self) -> list[str]:
        return self._db.table_names()

    def drop_table(self, table: str) -> None:
        if table in self._db.table_names():
            self._db.drop_table(table)
