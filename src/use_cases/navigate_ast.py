# src/use_cases/navigate_ast.py
import os
import time
from dataclasses import asdict
from pathlib import Path
from src.domain.entities import PinnedMemoryItem
from src.domain.ports import IAstNavigator, IExplorationMemoryStore

class NavigateAstUseCase:
    """Orchestrates progressive AST exploration and in-memory pinboard management for agents."""

    def __init__(
        self,
        navigator: IAstNavigator,
        memory_store: IExplorationMemoryStore,
        default_root: str = ".",
    ):
        self.navigator = navigator
        self.memory = memory_store
        self.default_root = os.path.abspath(default_root)

    def tree_overview(self, root_path: str | None = None, depth: int = 1) -> dict:
        r_path = root_path or self.default_root
        return self.navigator.get_tree_overview(r_path, depth=depth)

    def outline(self, target_path: str, root_path: str | None = None) -> dict:
        r_path = root_path or self.default_root
        abs_target = Path(target_path)
        if not abs_target.is_absolute():
            abs_target = (Path(r_path) / target_path).resolve()

        if abs_target.is_dir():
            outlines = self.navigator.get_directory_outline(str(abs_target), r_path)
            return {
                "type": "directory",
                "path": str(target_path),
                "files_count": len(outlines),
                "files": [
                    {
                        "path": o.path,
                        "schemas_count": len(o.schemas),
                        "schemas": [
                            {
                                "name": s.name,
                                "kind": s.kind,
                                "signature": s.signature,
                                "line": s.line,
                                "is_exported": s.is_exported,
                            }
                            for s in o.schemas
                        ],
                        "dependencies": [
                            {
                                "source": d.source,
                                "imported_symbols": d.imported_symbols,
                                "is_relative": d.is_relative,
                                "line": d.line,
                            }
                            for d in o.dependencies
                        ],
                        "exports": o.exports,
                    }
                    for o in outlines
                ],
            }
        else:
            o = self.navigator.get_file_outline(str(abs_target), r_path)
            return {
                "type": "file",
                "path": str(target_path),
                "schemas": [
                    {
                        "name": s.name,
                        "kind": s.kind,
                        "signature": s.signature,
                        "line": s.line,
                        "is_exported": s.is_exported,
                    }
                    for s in o.schemas
                ],
                "dependencies": [
                    {
                        "source": d.source,
                        "imported_symbols": d.imported_symbols,
                        "is_relative": d.is_relative,
                        "line": d.line,
                    }
                    for d in o.dependencies
                ],
                "exports": o.exports,
            }

    def inspect_schema(self, file_path: str, schema_name: str, root_path: str | None = None) -> dict:
        r_path = root_path or self.default_root
        return self.navigator.inspect_schema(file_path, schema_name, r_path)

    def find_dependencies(self, symbol_or_path: str, root_path: str | None = None) -> dict:
        r_path = root_path or self.default_root
        return self.navigator.find_dependencies(symbol_or_path, r_path)

    def push_to_memory(
        self,
        path: str,
        reason: str = "",
        schemas: list[str] | None = None,
        session_id: str = "default",
        metadata: dict | None = None,
    ) -> dict:
        item = PinnedMemoryItem(
            id="",
            path=path,
            reason=reason,
            schemas=schemas or [],
            metadata=metadata or {},
            timestamp=round(time.time(), 3),
        )
        saved = self.memory.push(session_id, item)
        return {
            "status": "pinned",
            "session_id": session_id,
            "item": {
                "id": saved.id,
                "path": saved.path,
                "reason": saved.reason,
                "schemas": saved.schemas,
                "metadata": saved.metadata,
                "timestamp": saved.timestamp,
            },
        }

    def get_memory(self, session_id: str = "default") -> dict:
        items = self.memory.list_items(session_id)
        return {
            "session_id": session_id,
            "count": len(items),
            "items": [
                {
                    "id": it.id,
                    "path": it.path,
                    "reason": it.reason,
                    "schemas": it.schemas,
                    "metadata": it.metadata,
                    "timestamp": it.timestamp,
                }
                for it in items
            ],
        }

    def remove_from_memory(self, item_id_or_path: str, session_id: str = "default") -> dict:
        removed = self.memory.remove(session_id, item_id_or_path)
        return {"session_id": session_id, "removed": removed, "target": item_id_or_path}

    def clear_memory(self, session_id: str = "default") -> dict:
        self.memory.clear(session_id)
        return {"session_id": session_id, "status": "cleared"}
