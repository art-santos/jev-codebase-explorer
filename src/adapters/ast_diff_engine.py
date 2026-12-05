# src/adapters/ast_diff_engine.py
import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
from src.domain.entities import ASTFileIndex, ASTNodeOutline

@dataclass
class FileAstChange:
    file_path: str
    change_type: str  # "added", "deleted", "modified"
    schemas_added: list[str] = field(default_factory=list)
    schemas_removed: list[str] = field(default_factory=list)
    classes_added: list[str] = field(default_factory=list)
    classes_removed: list[str] = field(default_factory=list)
    functions_added: list[str] = field(default_factory=list)
    functions_removed: list[str] = field(default_factory=list)
    imports_added: list[str] = field(default_factory=list)
    imports_removed: list[str] = field(default_factory=list)
    lines_delta: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CodebaseAstDiffResult:
    timestamp: float
    previous_version: str | None
    current_version: str
    summary: dict[str, int]
    files_added: list[dict[str, Any]]
    files_deleted: list[dict[str, Any]]
    files_modified: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AstDiffEngine:
    """Computes semantic diffs between two codebase AST registries."""

    @staticmethod
    def _extract_outline_info(obj: Any) -> tuple[list[str], list[str], list[str], list[str], int]:
        """Extracts (schemas, classes, functions, imports, total_lines) from either ASTFileIndex or dict."""
        if isinstance(obj, ASTFileIndex):
            return (
                list(obj.outline.schemas),
                list(obj.outline.classes),
                list(obj.outline.functions),
                list(obj.outline.imports),
                obj.outline.total_lines,
            )
        elif isinstance(obj, dict):
            outline = obj.get("outline", obj)
            return (
                list(outline.get("schemas", [])),
                list(outline.get("classes", [])),
                list(outline.get("functions", [])),
                list(outline.get("imports", [])),
                outline.get("total_lines", 0),
            )
        return ([], [], [], [], 0)

    @classmethod
    def compute_diff(
        cls,
        old_registry: dict[str, Any],
        new_registry: dict[str, Any],
        previous_version: str | None = None,
        current_version: str | None = None,
    ) -> CodebaseAstDiffResult:
        now = round(time.time(), 3)
        curr_ver = current_version or time.strftime("%Y%m%d_%H%M%S")

        old_keys = set(old_registry.keys())
        new_keys = set(new_registry.keys())

        added_keys = sorted(new_keys - old_keys)
        deleted_keys = sorted(old_keys - new_keys)
        common_keys = sorted(old_keys & new_keys)

        files_added: list[dict[str, Any]] = []
        files_deleted: list[dict[str, Any]] = []
        files_modified: list[dict[str, Any]] = []

        total_schemas_added = 0
        total_schemas_removed = 0
        total_imports_added = 0
        total_imports_removed = 0

        # 1. Added files
        for k in added_keys:
            sch, cls_list, fns, imps, lines = cls._extract_outline_info(new_registry[k])
            change = FileAstChange(
                file_path=k,
                change_type="added",
                schemas_added=sch,
                classes_added=cls_list,
                functions_added=fns,
                imports_added=imps,
                lines_delta=lines,
            )
            files_added.append(change.to_dict())
            total_schemas_added += len(sch)
            total_imports_added += len(imps)

        # 2. Deleted files
        for k in deleted_keys:
            sch, cls_list, fns, imps, lines = cls._extract_outline_info(old_registry[k])
            change = FileAstChange(
                file_path=k,
                change_type="deleted",
                schemas_removed=sch,
                classes_removed=cls_list,
                functions_removed=fns,
                imports_removed=imps,
                lines_delta=-lines,
            )
            files_deleted.append(change.to_dict())
            total_schemas_removed += len(sch)
            total_imports_removed += len(imps)

        # 3. Modified files
        unchanged_count = 0
        for k in common_keys:
            old_item = old_registry[k]
            new_item = new_registry[k]

            # Fast check: content hash match
            old_hash = getattr(old_item, "content_hash", None) or (old_item.get("content_hash") if isinstance(old_item, dict) else None)
            new_hash = getattr(new_item, "content_hash", None) or (new_item.get("content_hash") if isinstance(new_item, dict) else None)

            if old_hash and new_hash and old_hash == new_hash:
                unchanged_count += 1
                continue

            old_sch, old_cls, old_fns, old_imps, old_lines = cls._extract_outline_info(old_item)
            new_sch, new_cls, new_fns, new_imps, new_lines = cls._extract_outline_info(new_item)

            sch_add = [s for s in new_sch if s not in old_sch]
            sch_rem = [s for s in old_sch if s not in new_sch]
            cls_add = [c for c in new_cls if c not in old_cls]
            cls_rem = [c for c in old_cls if c not in new_cls]
            fns_add = [f for f in new_fns if f not in old_fns]
            fns_rem = [f for f in old_fns if f not in new_fns]
            imp_add = [i for i in new_imps if i not in old_imps]
            imp_rem = [i for i in old_imps if i not in new_imps]
            lines_delta = new_lines - old_lines

            has_ast_diff = any([sch_add, sch_rem, cls_add, cls_rem, fns_add, fns_rem, imp_add, imp_rem, lines_delta != 0])

            if has_ast_diff or (old_hash and new_hash and old_hash != new_hash):
                change = FileAstChange(
                    file_path=k,
                    change_type="modified",
                    schemas_added=sch_add,
                    schemas_removed=sch_rem,
                    classes_added=cls_add,
                    classes_removed=cls_rem,
                    functions_added=fns_add,
                    functions_removed=fns_rem,
                    imports_added=imp_add,
                    imports_removed=imp_rem,
                    lines_delta=lines_delta,
                )
                files_modified.append(change.to_dict())
                total_schemas_added += len(sch_add)
                total_schemas_removed += len(sch_rem)
                total_imports_added += len(imp_add)
                total_imports_removed += len(imp_rem)
            else:
                unchanged_count += 1

        summary = {
            "files_added_count": len(files_added),
            "files_deleted_count": len(files_deleted),
            "files_modified_count": len(files_modified),
            "files_unchanged_count": unchanged_count,
            "total_schemas_added": total_schemas_added,
            "total_schemas_removed": total_schemas_removed,
            "total_imports_added": total_imports_added,
            "total_imports_removed": total_imports_removed,
        }

        return CodebaseAstDiffResult(
            timestamp=now,
            previous_version=previous_version,
            current_version=curr_ver,
            summary=summary,
            files_added=files_added,
            files_deleted=files_deleted,
            files_modified=files_modified,
        )
