# src/use_cases/index_codebase.py
import concurrent.futures
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from src.domain.ports import IFileSystem, IASTCodeParser, IASTMarkdownStorage
from src.domain.entities import ASTFileIndex
from src.adapters.ast_md_storage import outline_to_markdown
from src.adapters.structure_exporter import (
    export_structure_tree,
    export_structure_index,
    export_ast_semantic_map,
)

CODE_EXTENSIONS = {
    ".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".rs", ".java",
    ".cs", ".php", ".rb", ".sql", ".sh",
}

@dataclass
class IndexCodebaseRequest:
    root_path: str = "."
    force: bool = False
    ignore_patterns: list[str] = field(default_factory=list)

@dataclass
class IndexCodebaseResult:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    total_files: int = 0
    ast_index_path: str = ".jev/ast_index"
    tree_json_path: str = ".jev/structure_tree.json"
    index_json_path: str = ".jev/structure_index.json"
    ast_json_path: str = ".jev/structure_ast.json"
    duration_ms: float = 0.0


class IndexCodebaseUseCase:
    def __init__(
        self,
        file_system: IFileSystem,
        ast_parser: IASTCodeParser,
        storage: IASTMarkdownStorage,
    ):
        self._fs = file_system
        self._ast = ast_parser
        self._storage = storage

    def execute(self, request: IndexCodebaseRequest) -> IndexCodebaseResult:
        t_start = time.perf_counter()
        abs_root = os.path.abspath(request.root_path)

        existing_manifest = self._storage.load_index_manifest()
        current_files = self._fs.list_files(request.root_path, request.ignore_patterns)

        added: list[str] = []
        updated: list[str] = []
        deleted: list[str] = []
        unchanged_count = 0

        new_manifest: dict[str, ASTFileIndex] = {}
        current_set = set(current_files)

        # Detect deleted files
        for old_path in existing_manifest.keys():
            if old_path not in current_set:
                deleted.append(old_path)

        # Filter files needing processing vs unchanged
        files_to_process: list[tuple[str, str, float, ASTFileIndex | None]] = []
        for rel_path in current_files:
            abs_path = os.path.join(abs_root, rel_path)
            try:
                curr_hash = self._fs.compute_hash(abs_path)
                curr_mtime = self._fs.get_mtime(abs_path)
            except Exception:
                continue

            prev = existing_manifest.get(rel_path)
            if not request.force and prev and prev.content_hash == curr_hash:
                unchanged_count += 1
                new_manifest[rel_path] = prev
            else:
                files_to_process.append((rel_path, curr_hash, curr_mtime, prev))

        # Helper for concurrent processing
        def _process_single_file(item: tuple[str, str, float, ASTFileIndex | None]) -> tuple[str, ASTFileIndex | None, str]:
            rel_p, c_hash, c_mtime, prev_idx = item
            full_p = os.path.join(abs_root, rel_p)
            ext = os.path.splitext(rel_p)[1].lower()

            try:
                content = self._fs.read_text(full_p)
                # Only run full AST parsing on code files
                if ext in CODE_EXTENSIONS:
                    outline = self._ast.parse_outline(rel_p, content)
                else:
                    outline = self._ast.parse_outline(rel_p, "")

                md_content = outline_to_markdown(outline, rel_p)
                self._storage.save_ast_markdown(rel_p, md_content)

                md_rel = f"{rel_p}.md"
                idx = ASTFileIndex(
                    relative_path=rel_p,
                    md_relative_path=md_rel,
                    content_hash=c_hash,
                    mtime=c_mtime,
                    outline=outline,
                )
                action = "updated" if prev_idx else "added"
                return (rel_p, idx, action)
            except Exception:
                return (rel_p, prev_idx, "error")

        if files_to_process:
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
                results = list(executor.map(_process_single_file, files_to_process))

            for rel_p, idx, action in results:
                if idx:
                    new_manifest[rel_p] = idx
                    if action == "added":
                        added.append(rel_p)
                    elif action == "updated":
                        updated.append(rel_p)

        # Save manifest
        self._storage.save_index_manifest(new_manifest)

        # Export JSON structures into .jev
        jev_dir = Path(abs_root) / ".jev"
        jev_dir.mkdir(parents=True, exist_ok=True)

        tree_path = jev_dir / "structure_tree.json"
        index_path = jev_dir / "structure_index.json"
        ast_path = jev_dir / "structure_ast.json"

        tree_data = export_structure_tree(request.root_path, current_files)
        tree_path.write_text(json.dumps(tree_data, indent=2), encoding="utf-8")

        index_data = export_structure_index(request.root_path, current_files)
        index_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")

        ast_data = export_ast_semantic_map(new_manifest)
        ast_path.write_text(json.dumps(ast_data, indent=2), encoding="utf-8")

        duration = round((time.perf_counter() - t_start) * 1000, 2)
        return IndexCodebaseResult(
            added=added,
            updated=updated,
            deleted=deleted,
            unchanged=unchanged_count,
            total_files=len(current_files),
            ast_index_path=str(getattr(self._storage, "index_dir", ".jev/ast_index")),
            tree_json_path=str(tree_path),
            index_json_path=str(index_path),
            ast_json_path=str(ast_path),
            duration_ms=duration,
        )
