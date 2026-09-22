# src/adapters/exploration_memory.py
import json
import os
import time
from pathlib import Path
from src.domain.entities import PinnedMemoryItem
from src.domain.ports import IExplorationMemoryStore

class ExplorationMemoryStore(IExplorationMemoryStore):
    """Session-based memory store for exploration agents with disk persistence."""

    def __init__(self, root_dir: str = "."):
        self.root_dir = Path(root_dir).resolve()
        self.memory_dir = self.root_dir / ".jev" / "memory"
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, PinnedMemoryItem]] = {}

    def _get_session_file(self, session_id: str) -> Path:
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)
        return self.memory_dir / f"{safe_id}.json"

    def _load_session(self, session_id: str) -> dict[str, PinnedMemoryItem]:
        if session_id in self._cache:
            return self._cache[session_id]

        file_path = self._get_session_file(session_id)
        items: dict[str, PinnedMemoryItem] = {}
        if file_path.exists():
            try:
                raw = json.loads(file_path.read_text(encoding="utf-8"))
                for obj in raw:
                    item = PinnedMemoryItem(
                        id=obj.get("id", ""),
                        path=obj.get("path", ""),
                        reason=obj.get("reason", ""),
                        schemas=obj.get("schemas", []),
                        metadata=obj.get("metadata", {}),
                        timestamp=obj.get("timestamp", 0.0),
                    )
                    items[item.path] = item
            except Exception:
                items = {}

        self._cache[session_id] = items
        return items

    def _persist_session(self, session_id: str) -> None:
        file_path = self._get_session_file(session_id)
        items = list(self._load_session(session_id).values())
        payload = [
            {
                "id": it.id,
                "path": it.path,
                "reason": it.reason,
                "schemas": it.schemas,
                "metadata": it.metadata,
                "timestamp": it.timestamp,
            }
            for it in items
        ]
        file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def push(self, session_id: str, item: PinnedMemoryItem) -> PinnedMemoryItem:
        items = self._load_session(session_id)
        if not item.id:
            item.id = item.path.strip("/").replace("/", "--").replace(".", "-").lower()
        if not item.timestamp:
            item.timestamp = round(time.time(), 3)

        # Merge schemas if already present
        if item.path in items:
            existing = items[item.path]
            merged_schemas = list(dict.fromkeys(existing.schemas + item.schemas))
            existing.schemas = merged_schemas
            if item.reason:
                existing.reason = item.reason
            existing.metadata.update(item.metadata)
            existing.timestamp = item.timestamp
            saved = existing
        else:
            items[item.path] = item
            saved = item

        self._persist_session(session_id)
        return saved

    def list_items(self, session_id: str) -> list[PinnedMemoryItem]:
        items = self._load_session(session_id)
        return list(items.values())

    def remove(self, session_id: str, item_id_or_path: str) -> bool:
        items = self._load_session(session_id)
        target_path = None
        for path, it in items.items():
            if it.id == item_id_or_path or path == item_id_or_path:
                target_path = path
                break

        if target_path and target_path in items:
            del items[target_path]
            self._persist_session(session_id)
            return True
        return False

    def clear(self, session_id: str) -> None:
        self._cache[session_id] = {}
        file_path = self._get_session_file(session_id)
        if file_path.exists():
            file_path.unlink()
